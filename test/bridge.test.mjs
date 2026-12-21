// Bridge-level tests: the plugin's real hooks driven against a fake CodeBuddy
// ACP process, so the whole path (request → ACP prompt → MCP tool → SSE) runs
// without the real CLI and without spending credits.

import { test } from "node:test"
import assert from "node:assert/strict"
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { startFakeAcp, AcpClient, waitFor, sseParse, readRecord } from "./testkit.mjs"

// The plugin discovers the CLI through platform.mjs; pointing it at a script we
// write means the fake is what gets spawned.
function fakeLaunch(scenario) {
  const dir = mkdtempSync(join(tmpdir(), "cbc-launch-"))
  const scenarioPath = join(dir, "scenario.json")
  const record = scenario.recordPath ?? join(dir, "acp.jsonl")
  writeFileSync(scenarioPath, JSON.stringify({ ...scenario, recordPath: record, recordSessions: true }))
  // A tiny launcher that runs the fake with this scenario. platform.mjs runs a
  // node shebang script with process.execPath, which is what we want.
  const launcher = join(dir, "codebuddy")
  writeFileSync(
    launcher,
    `#!/usr/bin/env node\nprocess.env.FAKE_ACP_SCENARIO_FILE = ${JSON.stringify(scenarioPath)}\n${scenario.argvRecord ? `const { appendFileSync } = await import('node:fs'); appendFileSync(${JSON.stringify(scenario.argvRecord)}, JSON.stringify(process.argv.slice(2)) + '\\n');\n` : ""}await import(${JSON.stringify(new URL("./fake-acp.mjs", import.meta.url).href)})\n`,
  )
  return { dir, launcher, record }
}

const cleanups = []
const cleanupAll = () => {
  while (cleanups.length) cleanups.pop()()
}

// sseParse hands back each event's data as the raw string; the plugin sends JSON.
const parseEvents = (text) =>
  sseParse(text)
    .map((entry) => {
      try {
        return JSON.parse(entry.data)
      } catch {
        return null
      }
    })
    .filter(Boolean)

// Drive one Anthropic request through the plugin's loader.
async function ask(hooks, body) {
  const loader = await hooks.auth.loader()
  const response = await loader.fetch("codebuddy-cli://local/v1/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  })
  const text = await response.text()
  return { status: response.status, events: response.ok ? parseEvents(text) : null, text }
}

function blocksOf(events) {
  const blocks = []
  for (const event of events ?? []) {
    if (event.type === "content_block_start") blocks[event.index] = { ...event.content_block }
    if (event.type !== "content_block_delta") continue
    const block = blocks[event.index]
    if (!block) continue
    if (event.delta?.type === "text_delta") block.text = (block.text ?? "") + event.delta.text
    if (event.delta?.type === "thinking_delta") block.thinking = (block.thinking ?? "") + event.delta.thinking
    if (event.delta?.type === "input_json_delta") block.__json = (block.__json ?? "") + event.delta.partial_json
  }
  return blocks.filter(Boolean).map((block) => {
    if (block.__json !== undefined) {
      try {
        block.input = JSON.parse(block.__json)
      } catch {
        block.input = {}
      }
      delete block.__json
    }
    return block
  })
}

const stopOf = (events) => (events ?? []).find((event) => event.type === "message_delta")?.delta?.stop_reason

// Feed text chunks straight through the response stream, without spawning an
// ACP process, so every possible split point can be checked cheaply.
async function replyToChunks(chunks, tools, extraBody = {}) {
  const { _internal } = await import("../index.mjs")
  const queue = chunks.map((text) => ({ type: "text", text }))
  queue.push({ type: "turn-end", stopReason: "end_turn" })
  const session = {
    sessionId: "test-session",
    usage: { input: 0, output: 0, reasoning: 0, cacheRead: 0, credits: 0, contextUsed: 0, contextSize: 0 },
    history: [],
    async next() {
      return queue.shift() ?? null
    },
    cancel() {},
  }
  const turn = {
    streaming: false,
    finished: false,
    bridge: { finishTurn() {}, pool: { release() {} }, retireTurn: async () => {} },
  }
  const body = {
    model: "codebuddy-cli/hy3", stream: true,
    messages: [{ role: "user", content: "hi" }], ...extraBody,
  }
  const response = new Response(_internal.anthropicStream(session, turn, body, "msg_test", undefined, tools))
  const text = await response.text()
  const events = parseEvents(text)
  return { events, blocks: blocksOf(events), text, session }
}

const DSML_BAR = "\uff5c"
const dsmlTagOpen = (body) => `<${DSML_BAR}DSML${DSML_BAR} ${body}>`
const dsmlTagClose = (name) => `</${DSML_BAR}DSML${DSML_BAR} ${name}>`
const dsmlWrapBash = (command) =>
  dsmlTagOpen("calls") +
  dsmlTagOpen('invoke name="bash"') +
  dsmlTagOpen('parameter name="command" string="true"') +
  command + dsmlTagClose("parameter") + dsmlTagClose("invoke") + dsmlTagClose("calls")

test("adaptive high reaches the CLI without reusing a low-effort spare", async (t) => {
  const recordsDir = mkdtempSync(join(tmpdir(), "cbc-effort-"))
  const argvRecord = join(recordsDir, "argv.jsonl")
  const { dir, launcher } = fakeLaunch({ argvRecord, prompts: [{ text: ["answer"] }] })
  process.env.CODEBUDDY_PATH = launcher
  const { CodeBuddyCliPlugin } = await import(`../index.mjs?effort=${Date.now()}`)
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(dir, { recursive: true, force: true })
    rmSync(recordsDir, { recursive: true, force: true })
  })
  const body = { model: "codebuddy-cli/hy3", stream: true, messages: [{ role: "user", content: "hi" }] }
  const launches = () => readFileSync(argvRecord, "utf8").trim().split("\n").map(JSON.parse)
  const efforts = () => launches().filter((args) => args.includes("--effort"))
    .map((args) => args[args.indexOf("--effort") + 1])
  assert.equal((await ask(hooks, { ...body, reasoning_effort: "low" })).status, 200)
  await waitFor(() => efforts().filter((level) => level === "low").length >= 2)
  assert.equal((await ask(hooks, {
    ...body, thinking: { type: "adaptive" }, output_config: { effort: "high" },
  })).status, 200)
  assert.ok(efforts().includes("high"), "high must start a high process even when a low spare is ready")
  const models = await hooks.provider.models({ id: "codebuddy-cli", models: {} })
  assert.equal(models.hy3.variants.high.reasoningEffort, "high")
  assert.ok(models.hy3.limit.output >= 16384 + 1024, "catalog must leave room for DSH high thinking and an answer")
})

test("new model or tool schema cannot inherit the previous session or spare", async (t) => {
  const { dir, launcher, record } = fakeLaunch({ prompts: [{ text: ["ok"] }] })
  process.env.CODEBUDDY_PATH = launcher
  const { CodeBuddyCliPlugin } = await import(`../index.mjs?tools=${Date.now()}`)
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => { await hooks.dispose(); delete process.env.CODEBUDDY_PATH; rmSync(dir, { recursive: true, force: true }) })
  const cases = [["hy3", "city"], ["deepseek-v4.1-flash", "city"], ["deepseek-v4.1-flash", "zip"]]
  const sessions = []
  for (const [model, property] of cases) {
    const answer = await ask(hooks, { model: `codebuddy-cli/${model}`, stream: true,
      tools: [{ name: "lookup", input_schema: { type: "object", properties: { [property]: { type: "string" } } } }],
      messages: [{ role: "user", content: "same conversation" }],
    })
    assert.equal(answer.status, 200, answer.text)
    const records = readRecord(record)
    const prompt = records.filter((row) => row.method === "session/prompt").at(-1)
    const opened = records.find((row) => row.type === "session-opened" && row.sessionId === prompt.params.sessionId)
    sessions.push(opened.sessionId)
    assert.equal(opened.argv[opened.argv.indexOf("--model") + 1], model)
    const server = opened.mcpServers[0]
    const result = await (await fetch(server.url, { method: "POST", headers: {
      ...Object.fromEntries(server.headers.map(({name, value}) => [name, value])), "Content-Type": "application/json",
    }, body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }) })).json()
    assert.ok(result.result.tools[0].inputSchema.properties[property], "active process must expose the current tool schema")
    await waitFor(() => readRecord(record).filter((row) => row.type === "session-opened").length >= sessions.length * 2 + 1)
  }
  assert.equal(new Set(sessions).size, 3)
})

test("a tool round survives more tools being added while the tool runs", async (t) => {
  const { dir, launcher, record } = fakeLaunch({ prompts: [
    { mcpCalls: [{ name: "lookup", arguments: {}, fold: false }] },
    { text: ["replayed", " with new tools"] },
  ] })
  process.env.CODEBUDDY_PATH = launcher
  const { CodeBuddyCliPlugin } = await import(`../index.mjs?tools-midturn=${Date.now()}`)
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => { await hooks.dispose(); delete process.env.CODEBUDDY_PATH; rmSync(dir, { recursive: true, force: true }) })
  const body = { model: "codebuddy-cli/hy3", stream: true,
    tools: [{ name: "lookup", input_schema: { type: "object" } }],
    messages: [{ role: "user", content: "look up" }] }
  const first = await ask(hooks, body)
  assert.equal(stopOf(first.events), "tool_use", first.text)
  const call = blocksOf(first.events).find((block) => block.type === "tool_use")
  // The process replayed under the new configuration is a new fake process, so
  // it reads the scenario again: let its first prompt answer instead of calling
  // the tool a second time.
  writeFileSync(join(dir, "scenario.json"), JSON.stringify({
    recordPath: record, recordSessions: true, prompts: [{ text: ["replayed", " with new tools"] }],
  }))
  const added = { name: "schedule_task", input_schema: { type: "object", properties: { title: { type: "string" } } } }
  const second = await ask(hooks, { ...body, tools: [...body.tools, added],
    messages: [...body.messages, { role: "assistant", content: blocksOf(first.events) },
      { role: "user", content: [{ type: "tool_result", tool_use_id: call.id, content: "loaded" }] }] })
  assert.equal(second.status, 200, second.text)
  const text = blocksOf(second.events).filter((block) => block.type === "text").map((block) => block.text).join("")
  assert.equal(text, "replayed with new tools")
  const records = readRecord(record)
  const prompts = records.filter((row) => row.method === "session/prompt")
  assert.equal(prompts.length, 2)
  assert.notEqual(prompts[0].params.sessionId, prompts[1].params.sessionId)
  const opened = records.find((row) => row.type === "session-opened" && row.sessionId === prompts[1].params.sessionId)
  const server = opened.mcpServers[0]
  const listed = await (await fetch(server.url, { method: "POST", headers: {
    ...Object.fromEntries(server.headers.map(({ name, value }) => [name, value])), "Content-Type": "application/json",
  }, body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }) })).json()
  assert.ok(listed.result.tools.some((tool) => tool.name === "schedule_task"),
    "the replayed session must expose the tool added mid-turn")
})

test("a text turn streams through the plugin as Anthropic SSE", async (t) => {
  const { dir, launcher } = fakeLaunch({
    prompts: [{ text: ["Hello", " from", " the fake"], usage: { prompt_tokens: 12, completion_tokens: 5 } }],
  })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const { status, events } = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 100,
    stream: true,
    messages: [{ role: "user", content: "hello" }],
  })

  assert.equal(status, 200)
  const text = blocksOf(events).filter((block) => block.type === "text").map((block) => block.text).join("")
  assert.equal(text, "Hello from the fake")
  assert.equal(stopOf(events), "end_turn")

  const messageDelta = events.find((event) => event.type === "message_delta")
  assert.equal(messageDelta.usage.input_tokens, 12)
  assert.equal(messageDelta.usage.output_tokens, 5)
})

test("one whitespace lead precedes thinking and survives omitted or merged history", async (t) => {
  const { dir, launcher, record } = fakeLaunch({ prompts: [1, 2, 3].map((n) => ({
    thinking: ["pon", "dering"], text: [`answer${n}`],
  })) })
  process.env.CODEBUDDY_PATH = launcher
  const oldLead = process.env.CODEBUDDY_BRIDGE_THINKING_LEAD
  process.env.CODEBUDDY_BRIDGE_THINKING_LEAD = "1"
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose?.()
    delete process.env.CODEBUDDY_PATH
    if (oldLead === undefined) delete process.env.CODEBUDDY_BRIDGE_THINKING_LEAD
    else process.env.CODEBUDDY_BRIDGE_THINKING_LEAD = oldLead
    rmSync(dir, { recursive: true, force: true })
  })

  const messages = [{ role: "user", content: "hi" }]
  for (let n = 1; n <= 3; n++) {
    const { status, events } = await ask(hooks, {
      model: "codebuddy-cli/hy3", max_tokens: 100, stream: true,
      thinking: { type: "enabled", budget_tokens: 1024 }, messages,
    })
    assert.equal(status, 200)
    const blocks = blocksOf(events)
    assert.deepEqual(blocks.map((block) => block.type), ["text", "thinking", "text"])
    assert.equal(blocks[0].text, " ")
    assert.equal(blocks[1].thinking, "pondering")
    assert.equal(blocks[2].text, `answer${n}`)
    assert.deepEqual(events.filter((event) => event.type === "content_block_delta").map((event) => event.delta.type),
      ["text_delta", "thinking_delta", "thinking_delta", "signature_delta", "text_delta"])
    assert.equal(stopOf(events), "end_turn")
    // Both dropping the hidden block and merging it with the answer must reuse
    // the real CLI session rather than silently replaying the whole history.
    const content = n === 1 ? [{ type: "text", text: `answer${n}` }] : ` answer${n}`
    messages.push({ role: "assistant", content }, { role: "user", content: `next${n}` })
  }
  const prompts = readRecord(record).filter((row) => row.method === "session/prompt")
  assert.equal(prompts.length, 3)
  assert.equal(new Set(prompts.map((row) => row.params.sessionId)).size, 1)
})

test("whitespace lead is off by default and never added to a nonstream reply", async (t) => {
  const { dir, launcher } = fakeLaunch({ prompts: [{ thinking: ["pondering"], text: ["answer"] }] })
  process.env.CODEBUDDY_PATH = launcher
  const oldLead = process.env.CODEBUDDY_BRIDGE_THINKING_LEAD
  delete process.env.CODEBUDDY_BRIDGE_THINKING_LEAD
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose?.()
    delete process.env.CODEBUDDY_PATH
    if (oldLead === undefined) delete process.env.CODEBUDDY_BRIDGE_THINKING_LEAD
    else process.env.CODEBUDDY_BRIDGE_THINKING_LEAD = oldLead
    rmSync(dir, { recursive: true, force: true })
  })
  const body = { model: "codebuddy-cli/hy3", max_tokens: 100,
    thinking: { type: "enabled", budget_tokens: 1024 }, messages: [{ role: "user", content: "hi" }] }
  const first = await ask(hooks, { ...body, stream: true })
  assert.equal(first.status, 200)
  assert.deepEqual(blocksOf(first.events).map((block) => block.type), ["thinking", "text"])
  process.env.CODEBUDDY_BRIDGE_THINKING_LEAD = "1"
  const loader = await hooks.auth.loader()
  const response = await loader.fetch("codebuddy-cli://local/v1/messages", {
    method: "POST", body: JSON.stringify({ ...body, stream: false }),
  })
  assert.equal(response.status, 200)
  const json = await response.json()
  assert.deepEqual(json.content.map((block) => block.type), ["thinking", "text"])
  assert.equal(json.content[1].text, "answer")
})

test("a blank line before DSML tool markup is dropped, not sent as a text block", async (t) => {
  const { dir, launcher } = fakeLaunch({
    prompts: [{ thinking: ["pondering"], text: ["\n\n", "<", "｜DSML｜", " calls>", "</", "｜DSML｜", " calls>"] }],
  })
  process.env.CODEBUDDY_PATH = launcher
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(dir, { recursive: true, force: true })
  })
  const { status, events } = await ask(hooks, {
    model: "codebuddy-cli/hy3", max_tokens: 100, stream: true,
    thinking: { type: "enabled", budget_tokens: 1024 }, messages: [{ role: "user", content: "hi" }],
  })
  assert.equal(status, 200)
  const blocks = blocksOf(events)
  assert.deepEqual(blocks.map((block) => block.type), ["thinking", "text"])
  assert.equal(blocks[1].text.startsWith("\n"), false, "the blank line before DSML must not survive")
  assert.equal(blocks[1].text, "<｜DSML｜ calls></｜DSML｜ calls>")
})

test("a paragraph break inside a normal answer is kept", async (t) => {
  const { dir, launcher } = fakeLaunch({
    prompts: [{ text: ["first", "\n\n", "second"] }],
  })
  process.env.CODEBUDDY_PATH = launcher
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(dir, { recursive: true, force: true })
  })
  const { status, events } = await ask(hooks, {
    model: "codebuddy-cli/hy3", max_tokens: 100, stream: true, messages: [{ role: "user", content: "hi" }],
  })
  assert.equal(status, 200)
  assert.equal(blocksOf(events).filter((block) => block.type === "text").map((block) => block.text).join(""), "first\n\nsecond")
})

test("streamed DSML tool call becomes tool_use with a unique toolu_ id", async (t) => {
  const { dir, launcher } = fakeLaunch({
    prompts: [{
      thinking: ["need date"],
      text: [
        "\n\n",
        "<", "｜｜DSML｜｜", " calls", ">\n",
        "<", "｜｜DSML｜｜", " invoke", " name", "=\"", "Bash", "\">\n",
        "<", "｜｜DSML｜｜", " parameter", " name", "=\"command\" string=\"true\">",
        "date",
        "</", "｜｜DSML｜｜", " parameter", ">\n",
        "<", "｜｜DSML｜｜", " parameter", " name", "=\"description\" string=\"true\">",
        "Show date",
        "</", "｜｜DSML｜｜", " parameter", ">\n",
        "</", "｜｜DSML｜｜", " invoke", ">\n",
        "</", "｜｜DSML｜｜", " calls", ">",
      ],
    }],
  })
  process.env.CODEBUDDY_PATH = launcher
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(dir, { recursive: true, force: true })
  })
  const { status, events } = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 100,
    stream: true,
    thinking: { type: "enabled", budget_tokens: 1024 },
    tools: [{ name: "bash", description: "run bash", input_schema: { type: "object", properties: { command: { type: "string" } } } }],
    messages: [{ role: "user", content: "date?" }],
  })
  assert.equal(status, 200)
  const blocks = blocksOf(events)
  assert.deepEqual(blocks.map((block) => block.type), ["thinking", "tool_use"])
  assert.equal(blocks[1].name, "bash")
  assert.match(blocks[1].id, /^toolu_[0-9a-f]{24}$/)
  assert.deepEqual(blocks[1].input, { command: "date", description: "Show date" })
  const stopEvent = events.find((e) => e.type === "message_delta")
  assert.equal(stopEvent?.delta?.stop_reason, "tool_use")
})

test("parallel DSML invokes emit distinct toolu_ ids and coerce typed params", async (t) => {
  const { parseDsmlToolCalls } = await import("../index.mjs")
  const tools = [
    { name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } },
    {
      name: "web_search",
      inputSchema: {
        type: "object",
        properties: {
          queries: { type: "array" },
          numResults: { type: "number" },
        },
      },
    },
  ]
  const raw = [
    "<｜｜DSML｜｜ calls>",
    '<｜｜DSML｜｜ invoke name="Bash">',
    '<｜｜DSML｜｜ parameter name="command" string="true">123</｜｜DSML｜｜ parameter>',
    "</｜｜DSML｜｜ invoke>",
    '<｜｜DSML｜｜ invoke name="web_search">',
    '<｜｜DSML｜｜ parameter name="queries">["a","b"]</｜｜DSML｜｜ parameter>',
    '<｜｜DSML｜｜ parameter name="numResults" string="false">10</｜｜DSML｜｜ parameter>',
    "</｜｜DSML｜｜ invoke>",
    "</｜｜DSML｜｜ calls>",
  ].join("\n")
  const calls = parseDsmlToolCalls(raw, tools)
  assert.equal(calls.length, 2)
  assert.match(calls[0].id, /^toolu_[0-9a-f]{24}$/)
  assert.match(calls[1].id, /^toolu_[0-9a-f]{24}$/)
  assert.notEqual(calls[0].id, calls[1].id)
  assert.equal(calls[0].name, "bash")
  assert.deepEqual(calls[0].args, { command: "123" })
  assert.equal(calls[1].name, "web_search")
  assert.deepEqual(calls[1].args, { queries: ["a", "b"], numResults: 10 })
  // Undeclared tool must be rejected so prose/unknown names stay as text.
  assert.equal(parseDsmlToolCalls(raw.replace('name="Bash"', 'name="UnknownTool"'), tools), null)
  // Empty container must be rejected.
  assert.equal(parseDsmlToolCalls("<｜DSML｜ calls></｜DSML｜ calls>", tools), null)
})

test("quoted DSML in prose and DSML followed by trailing prose stay text", async (t) => {
  const dsml = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">\n<｜DSML｜ parameter name="command" string="true">echo hi</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
  const tools = [{ name: "bash", input_schema: { type: "object", properties: { command: { type: "string" } } } }]

  const f1 = fakeLaunch({ prompts: [{ text: ["Example: `", dsml, "`"] }] })
  process.env.CODEBUDDY_PATH = f1.launcher
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const h1 = await CodeBuddyCliPlugin()
  t.after(async () => {
    await h1.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(f1.dir, { recursive: true, force: true })
  })
  const first = await ask(h1, {
    model: "codebuddy-cli/hy3", max_tokens: 100, stream: true, tools,
    messages: [{ role: "user", content: "show example 1" }],
  })
  assert.equal(first.status, 200)
  assert.deepEqual(blocksOf(first.events).map((b) => b.type), ["text"])
  assert.ok(blocksOf(first.events)[0].text.includes(dsml))

  const f2 = fakeLaunch({ prompts: [{ text: ["\n\n", dsml, " is the format."] }] })
  process.env.CODEBUDDY_PATH = f2.launcher
  const h2 = await CodeBuddyCliPlugin()
  t.after(async () => {
    await h2.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(f2.dir, { recursive: true, force: true })
  })
  const second = await ask(h2, {
    model: "codebuddy-cli/hy3", max_tokens: 100, stream: true, tools,
    messages: [{ role: "user", content: "show example 2" }],
  })
  assert.equal(second.status, 200)
  assert.deepEqual(blocksOf(second.events).map((b) => b.type), ["text"])
  assert.ok(blocksOf(second.events)[0].text.includes("is the format."))
})

test("DSML after newline or HTML in same chunk converts without duplicate ids across turns", async (t) => {
  const dsml = '<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="bash">\n<｜｜DSML｜｜ parameter name="command" string="true">pwd</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>'
  const tools = [{ name: "bash", input_schema: { type: "object", properties: { command: { type: "string" } } } }]

  const f1 = fakeLaunch({ prompts: [{ text: ["Checking.\n", dsml] }] })
  process.env.CODEBUDDY_PATH = f1.launcher
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const h1 = await CodeBuddyCliPlugin()
  t.after(async () => {
    await h1.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(f1.dir, { recursive: true, force: true })
  })
  const r1 = await ask(h1, {
    model: "codebuddy-cli/hy3", max_tokens: 100, stream: true, tools,
    messages: [{ role: "user", content: "turn 1" }],
  })

  const f2 = fakeLaunch({ prompts: [{ text: ["<div>ok</div>\n\n" + dsml] }] })
  process.env.CODEBUDDY_PATH = f2.launcher
  const h2 = await CodeBuddyCliPlugin()
  t.after(async () => {
    await h2.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(f2.dir, { recursive: true, force: true })
  })
  const r2 = await ask(h2, {
    model: "codebuddy-cli/hy3", max_tokens: 100, stream: true, tools,
    messages: [{ role: "user", content: "turn 2" }],
  })
  const b1 = blocksOf(r1.events)
  const b2 = blocksOf(r2.events)
  const t1 = b1.find((b) => b.type === "tool_use")
  const t2 = b2.find((b) => b.type === "tool_use")


  assert.ok(t1 && t2)
  assert.match(t1.id, /^toolu_[0-9a-f]{24}$/)
  assert.match(t2.id, /^toolu_[0-9a-f]{24}$/)
  assert.notEqual(t1.id, t2.id)
  assert.deepEqual(t1.input, { command: "pwd" })
  assert.deepEqual(t2.input, { command: "pwd" })
  assert.equal(b1.filter((b) => b.type === "text").map((b) => b.text).join(""), "Checking.")
  assert.equal(b2.filter((b) => b.type === "text").map((b) => b.text).join(""), "<div>ok</div>")
})

test("four-space and tab indented Markdown examples never become tool calls", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D = '<｜DSML｜ calls><｜DSML｜ invoke name="bash"><｜DSML｜ parameter name="command" string="true">echo TEST</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
  for (const text of ["示例\n\n    " + D, "示例\n\n\t" + D, "     " + D]) {
    for (let cut = 0; cut <= text.length; cut++) {
      const { blocks, events } = await replyToChunks([text.slice(0, cut), text.slice(cut)], tools)
      const label = `split ${cut} of ${JSON.stringify(text.slice(0, 12))}`
      assert.equal(blocks.filter((block) => block.type === "tool_use").length, 0, label)
      assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), text, label)
      assert.equal(stopOf(events), "end_turn", label)
    }
  }
})

test("thinking text sent as the answer keeps line and code context", async (t) => {
  const D = '<｜DSML｜ calls><｜DSML｜ invoke name="bash"><｜DSML｜ parameter name="command" string="true">echo TEST</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
  const tools = [{
    name: "bash", description: "run bash",
    input_schema: { type: "object", properties: { command: { type: "string" } } },
  }]
  const { dir, launcher } = fakeLaunch({ prompts: [{ thinking: ["Example: "], text: [D] }] })
  process.env.CODEBUDDY_PATH = launcher
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  try {
    const { status, events } = await ask(hooks, {
      model: "codebuddy-cli/hy3", max_tokens: 100, stream: true, tools,
      messages: [{ role: "user", content: "format example" }],
    })
    assert.equal(status, 200)
    const blocks = blocksOf(events)
    assert.equal(blocks.filter((block) => block.type === "tool_use").length, 0)
    assert.equal(stopOf(events), "end_turn")
    assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), "Example: " + D)
  } finally {
    await hooks.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(dir, { recursive: true, force: true })
  }
})

test("the same text before a converted call is independent of newline splitting", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D = '<｜DSML｜ calls><｜DSML｜ invoke name="bash"><｜DSML｜ parameter name="command" string="true">pwd</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
  const text = "Checking.\n\n" + D
  for (let cut = 0; cut <= text.length; cut++) {
    const { blocks, events } = await replyToChunks([text.slice(0, cut), text.slice(cut)], tools)
    const calls = blocks.filter((block) => block.type === "tool_use")
    assert.equal(calls.length, 1, `split ${cut}`)
    assert.deepEqual(calls[0].input, { command: "pwd" })
    assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), "Checking.", `split ${cut}`)
    assert.equal(stopOf(events), "tool_use")
  }
})

test("DSML candidate length cap and literal closing tags agree across splits", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const wrap = (command) => `<｜DSML｜ calls><｜DSML｜ invoke name="bash"><｜DSML｜ parameter name="command" string="true">${command}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>`

  const huge = wrap("z".repeat(262145))
  for (const chunks of [[huge], [huge.slice(0, -18), huge.slice(-18)]]) {
    const { blocks, events } = await replyToChunks(chunks, tools)
    assert.equal(blocks.filter((block) => block.type === "tool_use").length, 0)
    assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), huge)
    assert.equal(stopOf(events), "end_turn")
  }

  for (const command of ["literal </calls> tag", "literal </invoke> tag"]) {
    const text = wrap(command)
    for (let cut = 0; cut <= text.length; cut++) {
      const { blocks, events } = await replyToChunks([text.slice(0, cut), text.slice(cut)], tools)
      const calls = blocks.filter((block) => block.type === "tool_use")
      assert.equal(calls.length, 1, `split ${cut} of ${command}`)
      assert.deepEqual(calls[0].input, { command })
      assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), "", `split ${cut}`)
      assert.equal(stopOf(events), "tool_use")
    }
  }
})

test("consecutive standalone DSML containers emit every call in order across splits", async () => {
  const tools = [
    { name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } },
    {
      name: "web_search",
      inputSchema: {
        type: "object",
        properties: { queries: { type: "array" }, numResults: { type: "number" } },
      },
    },
  ]
  const bar = "\uff5c"
  const callsTag = `<${bar}DSML${bar} calls>`
  const closeCalls = `</${bar}DSML${bar} calls>`
  const invoke = (name, body) => `<${bar}DSML${bar} invoke name="${name}">${body}</${bar}DSML${bar} invoke>`
  const param = (attrs, value) => `<${bar}DSML${bar} parameter ${attrs}>${value}</${bar}DSML${bar} parameter>`
  const wrap = (command) => callsTag + invoke("bash", param('name="command" string="true"', command)) + closeCalls
  const webCall = callsTag + invoke("web_search",
    param('name="queries"', '["a","b"]') + param('name="numResults" string="false"', "10")) + closeCalls
  const D1 = wrap("first-input")
  const D2 = wrap("second-input")

  const check = async (text, expectedInputs, expectedText = "") => {
    for (let cut = 0; cut <= text.length; cut++) {
      const label = `split ${cut} of ${JSON.stringify(text.slice(0, 24))}`
      const { blocks, events } = await replyToChunks([text.slice(0, cut), text.slice(cut)], tools)
      const calls = blocks.filter((block) => block.type === "tool_use")
      assert.equal(calls.length, expectedInputs.length, label)
      assert.deepEqual(calls.map((call) => call.input), expectedInputs, label)
      assert.equal(new Set(calls.map((call) => call.id)).size, calls.length, label)
      for (const call of calls) assert.match(call.id, /^toolu_[0-9a-f]{24}$/, label)
      assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), expectedText, label)
      assert.equal(stopOf(events), expectedInputs.length ? "tool_use" : "end_turn", label)
    }
  }

  for (const sep of ["\n", "\n\n", " ", "  ", "\t", "\r\n", "\n  \n"]) {
    await check(D1 + sep + D2, [{ command: "first-input" }, { command: "second-input" }])
  }
  // Same tool and same arguments twice still produce two distinct calls.
  await check(D1 + "\n" + D1, [{ command: "first-input" }, { command: "first-input" }])
  // A different tool keeps its typed parameters and order.
  await check(D1 + "\n" + webCall, [
    { command: "first-input" },
    { queries: ["a", "b"], numResults: 10 },
  ])
  await check(D1 + "\n" + D2 + "\n" + webCall, [
    { command: "first-input" },
    { command: "second-input" },
    { queries: ["a", "b"], numResults: 10 },
  ])
  // More fragments than a binary split: char-by-char and fixed chunk sizes.
  for (const size of [1, 2, 3, 5, 7, 13]) {
    const text = D1 + "\n" + D2
    const chunks = []
    for (let i = 0; i < text.length; i += size) chunks.push(text.slice(i, i + size))
    const { blocks, events } = await replyToChunks(chunks, tools)
    const calls = blocks.filter((block) => block.type === "tool_use")
    assert.equal(calls.length, 2, `chunk size ${size}`)
    assert.deepEqual(calls.map((call) => call.input), [{ command: "first-input" }, { command: "second-input" }])
    assert.equal(new Set(calls.map((call) => call.id)).size, 2, `chunk size ${size}`)
    assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), "")
    assert.equal(stopOf(events), "tool_use")
  }
  // Text before the run is preserved; trailing prose invalidates the whole run.
  await check("Checking.\n\n" + D1 + "\n" + D2, [
    { command: "first-input" },
    { command: "second-input" },
  ], "Checking.")
  await check(D1 + "\n" + D2 + "\n说明", [], D1 + "\n" + D2 + "\n说明")
  // Markdown examples with more than one container still stay byte-for-byte text.
  for (const text of [
    "```\n" + D1 + "\n" + D2 + "\n```",
    "示例\n\n    " + D1 + "\n    " + D2,
  ]) {
    await check(text, [], text)
  }
})

test("closed malformed DSML blocks stay text and do not swallow later DSML containers", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const bar = "\uff5c"
  const callsTag = `<${bar}DSML${bar} calls>`
  const closeCalls = `</${bar}DSML${bar} calls>`
  const invoke = (name, body) => `<${bar}DSML${bar} invoke name="${name}">${body}</${bar}DSML${bar} invoke>`
  const param = (attrs, value) => `<${bar}DSML${bar} parameter ${attrs}>${value}</${bar}DSML${bar} parameter>`
  const D2 = callsTag + invoke("bash", param('name="command" string="true"', "second-input")) + closeCalls
  const malformed = [
    callsTag + "oops" + closeCalls,
    callsTag + invoke("unknown", param('name="command" string="true"', "x")) + closeCalls,
    callsTag + invoke("bash", "oops") + closeCalls,
  ]
  for (const block of malformed) {
    const text = block + "\n\n" + D2
    for (let cut = 0; cut <= text.length; cut++) {
      const label = `split ${cut} of ${JSON.stringify(block)}`
      const { blocks, events } = await replyToChunks([text.slice(0, cut), text.slice(cut)], tools)
      const calls = blocks.filter((entry) => entry.type === "tool_use")
      assert.equal(calls.length, 1, label)
      assert.deepEqual(calls[0].input, { command: "second-input" }, label)
      assert.match(calls[0].id, /^toolu_[0-9a-f]{24}$/, label)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), block, label)
      assert.equal(stopOf(events), "tool_use", label)
    }
  }
  // Trailing prose also keeps a later DSML container as text.
  const withProse = malformed[0] + "\n\n" + D2 + "\n说明"
  for (let cut = 0; cut <= withProse.length; cut++) {
    const { blocks, events } = await replyToChunks([withProse.slice(0, cut), withProse.slice(cut)], tools)
    assert.equal(blocks.filter((entry) => entry.type === "tool_use").length, 0)
    assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), withProse)
    assert.equal(stopOf(events), "end_turn")
  }
})

test("DSML candidate limit is 256 KiB of UTF-8 bytes at exact boundaries", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const bar = "\uff5c"
  const callsTag = `<${bar}DSML${bar} calls>`
  const closeCalls = `</${bar}DSML${bar} calls>`
  const invoke = (name, body) => `<${bar}DSML${bar} invoke name="${name}">${body}</${bar}DSML${bar} invoke>`
  const param = (attrs, value) => `<${bar}DSML${bar} parameter ${attrs}>${value}</${bar}DSML${bar} parameter>`
  const wrap = (command) => callsTag + invoke("bash", param('name="command" string="true"', command)) + closeCalls
  const overhead = Buffer.byteLength(wrap(""), "utf8")
  const make = (totalBytes, unit) => {
    let content = totalBytes - overhead
    let command
    if (unit === "ascii") {
      command = "a".repeat(content)
    } else {
      const han = Math.floor(content / 3)
      command = "汉".repeat(han) + "a".repeat(content - han * 3)
    }
    const text = wrap(command)
    assert.equal(Buffer.byteLength(text, "utf8"), totalBytes)
    return { text, command }
  }

  for (const totalBytes of [262143, 262144, 262145]) {
    for (const unit of ["ascii", "han"]) {
      const { text, command } = make(totalBytes, unit)
      const cuts = [...new Set(Array.from({ length: 9 }, (_, k) => Math.round((text.length * k) / 8)))]
      for (const cut of [...cuts, null]) {
        const chunks = cut === null ? [text] : [text.slice(0, cut), text.slice(cut)]
        const label = `${unit} ${totalBytes} bytes split ${cut}`
        const { blocks, events } = await replyToChunks(chunks, tools)
        const calls = blocks.filter((block) => block.type === "tool_use")
        if (totalBytes <= 262144) {
          assert.equal(calls.length, 1, label)
          assert.deepEqual(calls[0].input, { command }, label)
          assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), "", label)
          assert.equal(stopOf(events), "tool_use", label)
        } else {
          assert.equal(calls.length, 0, label)
          assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), text, label)
          assert.equal(stopOf(events), "end_turn", label)
        }
      }
    }
  }
  // 262144 UTF-16 code units of Chinese text are far above 256 KiB of bytes.
  const chinese = wrap("汉".repeat(262144))
  const chineseResult = await replyToChunks([chinese.slice(0, 1000), chinese.slice(1000)], tools)
  assert.equal(chineseResult.blocks.filter((block) => block.type === "tool_use").length, 0)
  assert.equal(chineseResult.blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), chinese)
  assert.equal(stopOf(chineseResult.events), "end_turn")

  // Oversized but unfinished candidates fall back byte-for-byte too.
  const openStart = callsTag + `<${bar}DSML${bar} invoke name="bash">` +
    `<${bar}DSML${bar} parameter name="command" string="true">` + "a".repeat(262145)
  for (const text of [
    openStart,
    openStart + `</${bar}DSML${bar} parameter></${bar}DSML${bar} invoke>`,
    openStart + `</${bar}DSML${bar} parameter>`,
  ]) {
    for (const chunks of [[text], [text.slice(0, 100), text.slice(100)], [text.slice(0, 131072), text.slice(131072)]]) {
      const { blocks, events } = await replyToChunks(chunks, tools)
      assert.equal(blocks.filter((block) => block.type === "tool_use").length, 0)
      assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), text)
      assert.equal(stopOf(events), "end_turn")
    }
  }
})

test("MCP dedup keeps its decision across every split and with container runs", async () => {
  const { _internal } = await import("../index.mjs")
  const bar = "\uff5c"
  const callsTag = `<${bar}DSML${bar} calls>`
  const closeCalls = `</${bar}DSML${bar} calls>`
  const wrap = (command) => callsTag +
    `<${bar}DSML${bar} invoke name="bash"><${bar}DSML${bar} parameter name="command" string="true">` +
    `${command}</${bar}DSML${bar} parameter></${bar}DSML${bar} invoke>` + closeCalls
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D = wrap("echo TEST")
  const replyWithMcp = async (chunks, mcp) => {
    const queue = chunks.map((text) => ({ type: "text", text }))
    queue.push({ type: "tool-call", call: { id: "mcp_test", name: mcp.name, args: mcp.args, clientSeen: false } })
    const session = {
      sessionId: "test-session",
      usage: { input: 0, output: 0, reasoning: 0, cacheRead: 0, credits: 0, contextUsed: 0, contextSize: 0 },
      history: [],
      async next() { return queue.shift() ?? null },
      cancel() {},
    }
    const turn = {
      streaming: false,
      finished: false,
      bridge: { finishTurn() {}, waitForTools() {}, pool: { release() {} }, retireTurn: async () => {} },
    }
    const body = {
      model: "codebuddy-cli/hy3", stream: true,
      messages: [{ role: "user", content: "hi" }],
    }
    const response = new Response(_internal.anthropicStream(session, turn, body, "msg_test", undefined, tools))
    const events = parseEvents(await response.text())
    return { events, blocks: blocksOf(events) }
  }
  const cases = [
    { text: D, mcp: { name: "bash", args: { command: "echo TEST" } }, textOut: "" },
    { text: "P\n\n" + D, mcp: { name: "bash", args: { command: "echo OTHER" } }, textOut: "P\n\n" + D },
    { text: "P\n\n" + D + "\n说明", mcp: { name: "bash", args: { command: "echo OTHER" } }, textOut: "P\n\n" + D + "\n说明" },
    { text: wrap("first") + "\n" + D, mcp: { name: "bash", args: { command: "echo TEST" } }, textOut: wrap("first") + "\n" + D },
  ]
  for (const item of cases) {
    for (let cut = 0; cut <= item.text.length; cut++) {
      const label = `split ${cut} of ${JSON.stringify(item.text.slice(0, 24))}`
      const { blocks, events } = await replyWithMcp([item.text.slice(0, cut), item.text.slice(cut)], item.mcp)
      const calls = blocks.filter((block) => block.type === "tool_use")
      assert.equal(calls.length, 1, label)
      assert.equal(calls[0].id, "mcp_test", label)
      assert.deepEqual(calls[0].input, item.mcp.args, label)
      assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), item.textOut, label)
      assert.equal(stopOf(events), "tool_use", label)
    }
  }
})

test("missing parameter close stays text and recovers a following container at every split", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D1 = dsmlWrapBash("first-input")
  const D2 = dsmlWrapBash("second-input")
  const D3 = dsmlWrapBash("third-input")
  const parameterClose = dsmlTagClose("parameter")
  const malformed = [
    D1.replace(parameterClose, ""),
    D1.replace(parameterClose, "</param>"),
    D1.replace(parameterClose, `</${DSML_BAR}DSML${DSML_BAR} param>`),
  ]
  const recoverText = malformed[0] + "\n\n" + D2
  assert.equal(recoverText.length + 1, 283)

  for (const block of malformed) {
    // A single malformed block has no later container to borrow from: text only.
    for (let cut = 0; cut <= block.length; cut++) {
      const label = `single split ${cut}`
      const { blocks, events } = await replyToChunks([block.slice(0, cut), block.slice(cut)], tools)
      assert.equal(blocks.filter((entry) => entry.type === "tool_use").length, 0, label)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), block, label)
      assert.equal(stopOf(events), "end_turn", label)
    }
    // With a following container the bad block keeps its text and the later
    // container is validated on its own instead of donating its close tag.
    const text = block + "\n\n" + D2
    for (let cut = 0; cut <= text.length; cut++) {
      const label = `recover split ${cut}`
      const { blocks, events } = await replyToChunks([text.slice(0, cut), text.slice(cut)], tools)
      const calls = blocks.filter((entry) => entry.type === "tool_use")
      assert.equal(calls.length, 1, label)
      assert.equal(calls[0].id.startsWith("toolu_"), true, label)
      assert.deepEqual(calls[0].input, { command: "second-input" }, label)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), block, label)
      assert.equal(stopOf(events), "tool_use", label)
    }
  }

  // Multi-fragment delivery of the missing-close combination stays identical.
  for (const size of [1, 2, 7, 19, 64]) {
    const text = recoverText
    const chunks = []
    for (let i = 0; i < text.length; i += size) chunks.push(text.slice(i, i + size))
    const { blocks, events } = await replyToChunks(chunks, tools)
    const calls = blocks.filter((entry) => entry.type === "tool_use")
    assert.equal(calls.length, 1, `chunk size ${size}`)
    assert.deepEqual(calls[0].input, { command: "second-input" }, `chunk size ${size}`)
    assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), malformed[0])
    assert.equal(stopOf(events), "tool_use")
  }

  // Trailing prose invalidates the following container too, preserving all text.
  const prose = malformed[0] + "\n\n" + D2 + "\n说明"
  for (let cut = 0; cut <= prose.length; cut++) {
    const { blocks, events } = await replyToChunks([prose.slice(0, cut), prose.slice(cut)], tools)
    assert.equal(blocks.filter((entry) => entry.type === "tool_use").length, 0)
    assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), prose)
    assert.equal(stopOf(events), "end_turn")
  }

  // Mixed runs of three containers: valid + bad, bad + valid + valid, and a
  // trailing bad block. Each keeps its own text/call boundary at every split.
  const mixed = [
    { text: D1 + "\n\n" + malformed[0] + "\n\n" + D3, inputs: ["third-input"], output: D1 + "\n\n" + malformed[0] },
    { text: malformed[0] + "\n\n" + D2 + "\n\n" + D3, inputs: ["second-input", "third-input"], output: malformed[0] },
    { text: malformed[1] + "\n\n" + D2 + "\n\n" + D3, inputs: ["second-input", "third-input"], output: malformed[1] },
    { text: D1 + "\n\n" + D2 + "\n\n" + malformed[0], inputs: [], output: D1 + "\n\n" + D2 + "\n\n" + malformed[0] },
  ]
  for (const item of mixed) {
    for (let cut = 0; cut <= item.text.length; cut++) {
      const label = `mixed split ${cut} of ${JSON.stringify(item.inputs)}`
      const { blocks, events } = await replyToChunks([item.text.slice(0, cut), item.text.slice(cut)], tools)
      const calls = blocks.filter((entry) => entry.type === "tool_use")
      assert.deepEqual(calls.map((entry) => entry.input.command), item.inputs, label)
      assert.equal(new Set(calls.map((entry) => entry.id)).size, calls.length, label)
      for (const call of calls) assert.match(call.id, /^toolu_[0-9a-f]{24}$/, label)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), item.output, label)
      assert.equal(stopOf(events), item.inputs.length ? "tool_use" : "end_turn", label)
    }
  }
  for (const size of [2, 11, 37]) {
    const text = malformed[0] + "\n\n" + D2 + "\n\n" + D3
    const chunks = []
    for (let i = 0; i < text.length; i += size) chunks.push(text.slice(i, i + size))
    const { blocks } = await replyToChunks(chunks, tools)
    assert.deepEqual(blocks.filter((entry) => entry.type === "tool_use").map((entry) => entry.input.command), ["second-input", "third-input"])
    assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), malformed[0])
  }
})

test("missing parameter close with prose between containers never borrows values", async () => {
  const tools = [
    { name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } },
    { name: "web_search", inputSchema: { type: "object", properties: { queries: { type: "array" } } } },
  ]
  const wrapBash = dsmlWrapBash
  const wrapWeb = (queries) =>
    dsmlTagOpen("calls") +
    dsmlTagOpen('invoke name="web_search"') +
    dsmlTagOpen('parameter name="queries"') + queries + dsmlTagClose("parameter") +
    dsmlTagClose("invoke") + dsmlTagClose("calls")
  const wrapKind = (kind, command) =>
    `<${DSML_BAR}DSML${DSML_BAR} ${kind}>` +
    dsmlTagOpen('invoke name="bash"') +
    dsmlTagOpen('parameter name="command" string="true"') + command + dsmlTagClose("parameter") +
    dsmlTagClose("invoke") + `</${DSML_BAR}DSML${DSML_BAR} ${kind}>`

  const D1 = wrapBash("first-input")
  const D2 = wrapBash("second-input")
  const parameterClose = dsmlTagClose("parameter")
  const missing = D1.replace(parameterClose, "")
  const wrongPlain = D1.replace(parameterClose, "</param>")
  const wrongPrefixed = D1.replace(parameterClose, `</${DSML_BAR}DSML${DSML_BAR} param>`)
  const noInvokeClose = missing.replace(dsmlTagClose("invoke"), "")
  const brokenNested = D1.replace(parameterClose,
    dsmlTagOpen('parameter name="other"') + "fourth-input" + parameterClose)
  const unknownCall = D2.replace('name="bash"', 'name="other"')
  const diffKindCall = wrapKind("tool_calls", "second-input")
  const webCall = wrapWeb('["q"]')

  assert.equal((missing + "\nx\n" + D2).length + 1, 284)
  assert.equal((missing + "\n说明\n" + D2).length + 1, 285)
  assert.equal((missing + "\nRetrying.\n\n" + D2).length + 1, 293)

  const check = async (raw, expectedCalls, expectedText, label) => {
    for (let cut = 0; cut <= raw.length; cut++) {
      const at = `${label} split ${cut}`
      const { blocks, events } = await replyToChunks([raw.slice(0, cut), raw.slice(cut)], tools)
      const calls = blocks.filter((entry) => entry.type === "tool_use")
      assert.equal(calls.length, expectedCalls.length, at)
      assert.deepEqual(calls.map((call) => [call.name, call.input]), expectedCalls, at)
      assert.equal(new Set(calls.map((call) => call.id)).size, calls.length, at)
      for (const call of calls) assert.match(call.id, /^toolu_[0-9a-f]{24}$/, at)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), expectedText, at)
      assert.equal(stopOf(events), expectedCalls.length ? "tool_use" : "end_turn", at)
    }
  }

  const prose = [
    "\n\n",
    "\nx\n",
    "\n说明\n",
    "\nRetrying.\n\n",
    "\nline one\nline two\n\n继续\n\n",
  ]
  for (const block of [missing, wrongPlain, wrongPrefixed, noInvokeClose]) {
    for (const sep of prose) {
      const trailing = sep.replace(/[ \t\r\n]+$/, "")
      await check(block + sep + D2, [["bash", { command: "second-input" }]], block + trailing,
        `${JSON.stringify(block.slice(-40))} ${JSON.stringify(sep)}`)
    }
  }
  // Different following containers and invalid/unknown following blocks.
  for (const sep of prose) {
    const trailing = sep.replace(/[ \t\r\n]+$/, "")
    await check(missing + sep + webCall, [["web_search", { queries: ["q"] }]], missing + trailing, `web ${JSON.stringify(sep)}`)
    await check(missing + sep + diffKindCall, [["bash", { command: "second-input" }]], missing + trailing, `kind ${JSON.stringify(sep)}`)
    await check(missing + sep + unknownCall, [], missing + sep + unknownCall, `unknown ${JSON.stringify(sep)}`)
  }
  // Multi-fragment delivery of the retry-prose case.
  const retry = missing + "\nRetrying.\n\n" + D2
  for (const size of [1, 2, 3, 5, 7, 11, 13, 17, 23, 31]) {
    const chunks = []
    for (let i = 0; i < retry.length; i += size) chunks.push(retry.slice(i, i + size))
    const { blocks, events } = await replyToChunks(chunks, tools)
    const calls = blocks.filter((entry) => entry.type === "tool_use")
    assert.equal(calls.length, 1, `chunk size ${size}`)
    assert.deepEqual(calls[0].input, { command: "second-input" }, `chunk size ${size}`)
    assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), missing + "\nRetrying.")
    assert.equal(stopOf(events), "tool_use")
  }
  // Same-container new parameter: ambiguous, so the entire container stays text.
  await check(brokenNested, [], brokenNested, "nested parameter")
  await check(brokenNested + "\n说明\n" + D2, [["bash", { command: "second-input" }]],
    brokenNested + "\n说明", "nested parameter followed")
  // A merged same-container input has no identifiable split: preserve all text.
  const merged = missing.replace(dsmlTagClose("calls"), "") + "\n" + D2.replace(dsmlTagOpen("calls"), "")
  await check(merged, [], merged, "merged same container")
  // Missing the outer calls close as well: preserve all text when no boundary is provable.
  const noOuterClose = D1.replace(dsmlTagClose("calls"), "") + "\n说明\n" + D2
  await check(noOuterClose, [], noOuterClose, "missing outer close")
  // Plain tags and the short reproduction from the review.
  const plainBad = '<tool_calls><invoke name="bash"><parameter name="command">a</invoke></tool_calls>'
  const plainGood = '<tool_calls><invoke name="bash"><parameter name="command">b</parameter></invoke></tool_calls>'
  const plainRaw = plainBad + "\nx\n" + plainGood
  assert.equal(plainRaw.length + 1, 178)
  await check(plainRaw, [["bash", { command: "b" }]], plainBad + "\nx", "plain tags")
})

test("tag-like literals in parameter values remain valid calls", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D2 = dsmlWrapBash("second-input")
  const literals = [
    "literal </calls><tool_calls> example",
    'literal </invoke><invoke name="bash"> example',
    "literal </calls><tool_calls></tool_calls> example",
    "literal <calls><tool_calls> example",
    `literal </${DSML_BAR}DSML${DSML_BAR} calls><${DSML_BAR}DSML${DSML_BAR} tool_calls> example`,
    "literal </calls> and </invoke> tag",
  ]
  const check = async (raw, expectedInputs, label) => {
    for (let cut = 0; cut <= raw.length; cut++) {
      const at = `${label} split ${cut}`
      const { blocks, events } = await replyToChunks([raw.slice(0, cut), raw.slice(cut)], tools)
      const calls = blocks.filter((entry) => entry.type === "tool_use")
      assert.equal(calls.length, expectedInputs.length, at)
      assert.deepEqual(calls.map((call) => call.input), expectedInputs, at)
      assert.equal(new Set(calls.map((call) => call.id)).size, calls.length, at)
      for (const call of calls) assert.match(call.id, /^toolu_[0-9a-f]{24}$/, at)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), "", at)
      assert.equal(stopOf(events), "tool_use", at)
    }
  }
  for (const literal of literals) {
    const single = dsmlWrapBash(literal)
    await check(single, [{ command: literal }], `single ${literal}`)
    await check(single + "\n\n" + D2, [{ command: literal }, { command: "second-input" }], `paired ${literal}`)
  }
})

test("fake ACP returns malformed block text and only the following call across prose", async (t) => {
  const tools = [{ name: "bash", description: "run bash", input_schema: { type: "object", properties: { command: { type: "string" } } } }]
  const D1 = dsmlWrapBash("first-input")
  const D2 = dsmlWrapBash("second-input")
  const bad = D1.replace(dsmlTagClose("parameter"), "")
  const raw = bad + "\nx\n" + D2
  const prompt = { text: [bad, "\nx\n", D2] }
  const { dir, launcher } = fakeLaunch({ prompts: [prompt, prompt] })
  process.env.CODEBUDDY_PATH = launcher
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  try {
    const body = {
      model: "codebuddy-cli/hy3", max_tokens: 100, stream: true, tools,
      messages: [{ role: "user", content: "malformed block then retry" }],
    }
    const streamed = await ask(hooks, body)
    assert.equal(streamed.status, 200)
    const streamedBlocks = blocksOf(streamed.events)
    const streamedCalls = streamedBlocks.filter((entry) => entry.type === "tool_use")
    assert.equal(streamedCalls.length, 1)
    assert.deepEqual(streamedCalls[0].input, { command: "second-input" })
    assert.equal(streamedBlocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), bad + "\nx")
    assert.equal(stopOf(streamed.events), "tool_use")

    const nonStreamed = await ask(hooks, { ...body, stream: false })
    assert.equal(nonStreamed.status, 200)
    const message = JSON.parse(nonStreamed.text)
    assert.equal(message.stop_reason, "tool_use")
    const nonStreamCalls = message.content.filter((entry) => entry.type === "tool_use")
    assert.equal(nonStreamCalls.length, 1)
    assert.deepEqual(nonStreamCalls[0].input, { command: "second-input" })
    assert.equal(message.content.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), bad + "\nx")
  } finally {
    await hooks.dispose?.()
    delete process.env.CODEBUDDY_PATH
    rmSync(dir, { recursive: true, force: true })
  }
})

test("consecutive containers after a newline keep Markdown indentation guards", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D1 = dsmlWrapBash("first-input")
  const D2 = dsmlWrapBash("second-input")
  const D3 = dsmlWrapBash("third-input")
  const guarded = [
    { text: D1 + "\n\n    " + D2, splits: 306 },
    { text: D1 + "\n\n\t" + D2, splits: 303 },
    { text: D1 + "\n\n  \t" + D2, splits: 305 },
    { text: D1 + "\n    " + D2, splits: 305 },
  ]
  for (const item of guarded) {
    assert.equal(item.text.length + 1, item.splits)
    for (let cut = 0; cut <= item.text.length; cut++) {
      const label = `indent split ${cut} of ${JSON.stringify(item.text.slice(D1.length, D1.length + 8))}`
      const { blocks, events } = await replyToChunks([item.text.slice(0, cut), item.text.slice(cut)], tools)
      assert.equal(blocks.filter((entry) => entry.type === "tool_use").length, 0, label)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), item.text, label)
      assert.equal(stopOf(events), "end_turn", label)
    }
  }
  // Multi-fragment delivery of the tab-indented case also stays text only.
  for (const size of [1, 2, 5, 13, 41]) {
    const text = D1 + "\n\n\t" + D2
    const chunks = []
    for (let i = 0; i < text.length; i += size) chunks.push(text.slice(i, i + size))
    const { blocks } = await replyToChunks(chunks, tools)
    assert.equal(blocks.filter((entry) => entry.type === "tool_use").length, 0, `chunk size ${size}`)
    assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), text)
  }
  // Three columns is not a four-column code block: adjacent containers still convert.
  const shallow = D1 + "\n\n   " + D2
  for (let cut = 0; cut <= shallow.length; cut++) {
    const { blocks } = await replyToChunks([shallow.slice(0, cut), shallow.slice(cut)], tools)
    const calls = blocks.filter((entry) => entry.type === "tool_use")
    assert.equal(calls.length, 2, `three-space split ${cut}`)
    assert.deepEqual(calls.map((entry) => entry.input), [{ command: "first-input" }, { command: "second-input" }])
    assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), "")
  }
  // An indented third container invalidates the whole preceding run as trailing text.
  const three = D1 + "\n\n" + D2 + "\n\n    " + D3
  for (let cut = 0; cut <= three.length; cut++) {
    const { blocks, events } = await replyToChunks([three.slice(0, cut), three.slice(cut)], tools)
    assert.equal(blocks.filter((entry) => entry.type === "tool_use").length, 0, `three-container split ${cut}`)
    assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), three)
    assert.equal(stopOf(events), "end_turn")
  }
})

test("literal closing tags with DSML prefix parse alone and before another container", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D2 = dsmlWrapBash("second-input")
  const literals = [
    "literal </calls> tag",
    "literal </invoke> tag",
    `literal </${DSML_BAR}DSML${DSML_BAR} calls> tag`,
    `literal </${DSML_BAR}DSML${DSML_BAR} invoke> tag`,
  ]
  for (const literal of literals) {
    const single = dsmlWrapBash(literal)
    for (let cut = 0; cut <= single.length; cut++) {
      const label = `single ${literal} split ${cut}`
      const { blocks, events } = await replyToChunks([single.slice(0, cut), single.slice(cut)], tools)
      const calls = blocks.filter((entry) => entry.type === "tool_use")
      assert.equal(calls.length, 1, label)
      assert.deepEqual(calls[0].input, { command: literal }, label)
      assert.match(calls[0].id, /^toolu_[0-9a-f]{24}$/, label)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), "", label)
      assert.equal(stopOf(events), "tool_use", label)
    }
    const both = single + "\n\n" + D2
    for (let cut = 0; cut <= both.length; cut++) {
      const label = `paired ${literal} split ${cut}`
      const { blocks, events } = await replyToChunks([both.slice(0, cut), both.slice(cut)], tools)
      const calls = blocks.filter((entry) => entry.type === "tool_use")
      assert.equal(calls.length, 2, label)
      assert.deepEqual(calls.map((entry) => entry.input), [{ command: literal }, { command: "second-input" }], label)
      assert.equal(new Set(calls.map((entry) => entry.id)).size, 2, label)
      for (const call of calls) assert.match(call.id, /^toolu_[0-9a-f]{24}$/, label)
      assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), "", label)
      assert.equal(stopOf(events), "tool_use", label)
    }
  }
})

test("literal closing tags and paired containers agree at UTF-8 byte boundaries", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const overhead = Buffer.byteLength(dsmlWrapBash(""), "utf8")
  const separator = "\n\n"
  const literalPrefix = "literal </calls> tag:"
  const secondPrefix = "second-input:"
  const fill = (bytes) => "汉".repeat(Math.floor(bytes / 3)) + "a".repeat(bytes % 3)

  for (const totalBytes of [262143, 262144, 262145]) {
    for (const unit of ["ascii", "mixed"]) {
      const makeContent = (bytes) => unit === "ascii" ? "a".repeat(bytes) : fill(bytes)
      const rest = totalBytes - overhead * 2 - Buffer.byteLength(separator) -
        Buffer.byteLength(literalPrefix) - Buffer.byteLength(secondPrefix)
      assert.ok(rest > 0)
      const firstExtra = Math.floor(rest / 2)
      const secondExtra = rest - firstExtra
      const firstCommand = literalPrefix + makeContent(firstExtra)
      const secondCommand = secondPrefix + makeContent(secondExtra)
      const text = dsmlWrapBash(firstCommand) + separator + dsmlWrapBash(secondCommand)
      assert.equal(Buffer.byteLength(text, "utf8"), totalBytes)
      const cuts = [...new Set(Array.from({ length: 11 }, (_, index) => Math.round((text.length * index) / 10)))]
      for (const cut of cuts) {
        const label = `${unit} ${totalBytes} bytes split ${cut}`
        const { blocks, events } = await replyToChunks([text.slice(0, cut), text.slice(cut)], tools)
        const calls = blocks.filter((entry) => entry.type === "tool_use")
        if (totalBytes <= 262144) {
          assert.equal(calls.length, 2, label)
          assert.deepEqual(calls.map((entry) => entry.input), [{ command: firstCommand }, { command: secondCommand }], label)
          assert.equal(new Set(calls.map((entry) => entry.id)).size, 2, label)
          assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), "", label)
          assert.equal(stopOf(events), "tool_use", label)
        } else {
          assert.equal(calls.length, 0, label)
          assert.equal(blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), text, label)
          assert.equal(stopOf(events), "end_turn", label)
        }
      }
    }
  }
  // A single over-limit container carrying a literal close tag also stays text.
  const literalOver = dsmlWrapBash(literalPrefix + "a".repeat(262145))
  const overResult = await replyToChunks([literalOver.slice(0, 127), literalOver.slice(127)], tools)
  assert.equal(overResult.blocks.filter((entry) => entry.type === "tool_use").length, 0)
  assert.equal(overResult.blocks.filter((entry) => entry.type === "text").map((entry) => entry.text).join(""), literalOver)
})

test("DSML attribute parsing rejects ambiguous names, duplicates and lossy params", async () => {
  const { parseDsmlToolCalls } = await import("../index.mjs")
  const tools = [{
    name: "bash",
    inputSchema: {
      type: "object",
      properties: { command: { type: "string" }, count: { type: "integer" } },
    },
  }]
  const wrap = (attrs, params) =>
    `<｜DSML｜ calls><｜DSML｜ invoke ${attrs}>${params}</｜DSML｜ invoke></｜DSML｜ calls>`
  const param = (attrs, value) =>
    `<｜DSML｜ parameter ${attrs}>${value}</｜DSML｜ parameter>`

  // Another attribute quoting name="bash" must not become the tool name.
  const decoy = wrap('note=\'example name="bash"\' name="unknown"', param('name="command" string="true"', "pwd"))
  assert.equal(parseDsmlToolCalls(decoy, tools), null)
  // Duplicate attributes and duplicate parameter names are ambiguous.
  assert.equal(parseDsmlToolCalls(wrap('name="bash" name="bash"', param('name="command" string="true"', "pwd")), tools), null)
  assert.equal(parseDsmlToolCalls(wrap('name="bash"', param('name="command" string="true"', "a") + param('name="command" string="true"', "b")), tools), null)
  assert.equal(parseDsmlToolCalls(wrap('name="bash" note="x"', param('name="command" string="true"', "pwd")), tools), null)
  // A string schema keeps a string even when the model says string="false".
  const str = parseDsmlToolCalls(wrap('name="bash"', param('name="command" string="false"', "123")), tools)
  assert.deepEqual(str[0].args, { command: "123" })
  // Lossy integer conversion and mismatched types fall back instead of calling.
  assert.equal(parseDsmlToolCalls(wrap('name="bash"', param('name="count" string="false"', "9007199254740993")), tools), null)
  assert.equal(parseDsmlToolCalls(wrap('name="bash"', param('name="count" string="false"', "1.5")), tools), null)
  assert.equal(parseDsmlToolCalls(wrap('name="bash"', param('name="count" string="false"', "abc")), tools), null)
  // End-to-end: a decoy block is emitted verbatim as text, never a tool call.
  const stored = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  for (const split of [[decoy], [decoy.slice(0, 37), decoy.slice(37)]]) {
    const { blocks } = await replyToChunks(split, stored)
    assert.equal(blocks.filter((block) => block.type === "tool_use").length, 0)
    assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), decoy)
  }
})

test("quoted, fenced, trailing or broken DSML stays byte-for-byte text at every split", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D = '<｜DSML｜ calls><｜DSML｜ invoke name="bash"><｜DSML｜ parameter name="command" string="true">echo TEST</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
  const examples = [
    "> " + D,
    "Example: " + D,
    "Example: `" + D + "`",
    "```\n" + D + "\n```",
    "P\n\n" + D + "\n说明",
    "P\n\n" + D.replace('name="bash"', 'name="unknown"'),
    "P\n\n" + D.slice(0, -5),
  ]
  for (const text of examples) {
    for (let cut = 0; cut <= text.length; cut++) {
      const { blocks, events } = await replyToChunks([text.slice(0, cut), text.slice(cut)], tools)
      const label = `split ${cut} of ${JSON.stringify(text)}`
      assert.equal(blocks.filter((block) => block.type === "tool_use").length, 0, label)
      assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), text, label)
      assert.equal(stopOf(events), "end_turn", label)
    }
  }
})

test("standalone DSML converts at every split to one tool_use", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D = '<｜DSML｜ calls><｜DSML｜ invoke name="bash"><｜DSML｜ parameter name="command" string="true">echo TEST</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
  for (let cut = 0; cut <= D.length; cut++) {
    const { blocks, events } = await replyToChunks([D.slice(0, cut), D.slice(cut)], tools)
    const label = `split ${cut}`
    const calls = blocks.filter((block) => block.type === "tool_use")
    assert.equal(calls.length, 1, label)
    assert.match(calls[0].id, /^toolu_[0-9a-f]{24}$/, label)
    assert.deepEqual(calls[0].input, { command: "echo TEST" }, label)
    assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), "", label)
    assert.equal(stopOf(events), "tool_use", label)
  }
})

test("split HTML before DSML and whitespace-only leading chunks still convert cleanly", async () => {
  const tools = [{ name: "bash", inputSchema: { type: "object", properties: { command: { type: "string" } } } }]
  const D = '<｜DSML｜ calls><｜DSML｜ invoke name="bash"><｜DSML｜ parameter name="command" string="true">pwd</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'

  const html = await replyToChunks(["<", "div>ok</div>\n\n" + D], tools)
  assert.equal(html.blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), "<div>ok</div>")
  assert.deepEqual(html.blocks.filter((block) => block.type === "tool_use").map((block) => block.input), [{ command: "pwd" }])

  const blank = await replyToChunks(["\n\n", "  " + D], tools)
  assert.deepEqual(blank.blocks.map((block) => block.type), ["tool_use"])
  assert.deepEqual(blank.blocks[0].input, { command: "pwd" })
})

test("DSML before a real MCP call is dropped only when it is the same call", async (t) => {
  const D = '<｜DSML｜ calls><｜DSML｜ invoke name="bash"><｜DSML｜ parameter name="command" string="true">echo TEST</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
  const tools = [{
    name: "bash", description: "run bash",
    input_schema: { type: "object", properties: { command: { type: "string" } } },
  }]
  const cases = [
    {
      name: "fallback prose survives a different MCP call",
      prompt: { text: ["P\n\n" + D + "\n说明"], mcpCalls: [{ name: "bash", arguments: { command: "echo OTHER" }, fold: false }] },
      text: "P\n\n" + D + "\n说明",
      input: { command: "echo OTHER" },
    },
    {
      name: "an identical DSML and MCP call appear once",
      prompt: { text: [D], mcpCalls: [{ name: "bash", arguments: { command: "echo TEST" }, fold: false }] },
      text: "",
      input: { command: "echo TEST" },
    },
    {
      name: "a different MCP call keeps the DSML as text",
      prompt: { text: ["P\n\n" + D], mcpCalls: [{ name: "bash", arguments: { command: "echo OTHER" }, fold: false }] },
      text: "P\n\n" + D,
      input: { command: "echo OTHER" },
    },
  ]
  for (const item of cases) {
    const { dir, launcher } = fakeLaunch({ prompts: [item.prompt] })
    process.env.CODEBUDDY_PATH = launcher
    const { CodeBuddyCliPlugin } = await import("../index.mjs")
    const hooks = await CodeBuddyCliPlugin()
    try {
      const { status, events } = await ask(hooks, {
        model: "codebuddy-cli/hy3", max_tokens: 100, stream: true, tools,
        messages: [{ role: "user", content: item.name }],
      })
      assert.equal(status, 200, item.name)
      const blocks = blocksOf(events)
      const calls = blocks.filter((block) => block.type === "tool_use")
      assert.equal(calls.length, 1, item.name)
      assert.deepEqual(calls[0].input, item.input, item.name)
      assert.equal(stopOf(events), "tool_use", item.name)
      assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), item.text, item.name)
    } finally {
      await hooks.dispose?.()
      delete process.env.CODEBUDDY_PATH
      rmSync(dir, { recursive: true, force: true })
    }
  }
})

test("without a thinking request the thought text is sent as the answer", async (t) => {
  // A gateway drops thinking blocks when the client did not ask for thinking, so
  // sending them would leave the client with nothing while the model works.
  const { dir, launcher } = fakeLaunch({ prompts: [{ thinking: ["pondering"], text: ["answer"] }] })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const { events } = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 100,
    stream: true,
    messages: [{ role: "user", content: "hi" }],
  })
  const blocks = blocksOf(events)
  assert.ok(!blocks.some((block) => block.type === "thinking"), "no thinking block without a request for one")
  const text = blocks.filter((block) => block.type === "text").map((block) => block.text).join("")
  assert.match(text, /pondering/)
  assert.match(text, /answer/)
})

test("thinking can be turned off for a request", async (t) => {
  const { dir, launcher } = fakeLaunch({ prompts: [{ thinking: ["secret"], text: ["answer"] }] })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const { events } = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 100,
    stream: true,
    thinking: { type: "disabled" },
    messages: [{ role: "user", content: "hi" }],
  })
  const blocks = blocksOf(events)
  assert.ok(!blocks.some((block) => block.type === "thinking"), "no thinking block should be sent")
  assert.equal(blocks.filter((block) => block.type === "text").map((block) => block.text).join(""), "answer")
})

test("a client tool becomes tool_use, and its result is delivered to the model", async (t) => {
  // The fake calls the bridge's MCP server inside the turn and holds the call
  // open, exactly as CodeBuddy does. What the fake cannot do is resume the same
  // prompt after the result (a real CLI does), so the result is checked at the
  // MCP boundary: the tool_use the client receives, and the answer the fake
  // records for that call.
  const { dir, launcher } = fakeLaunch({
    prompts: [{ thinking: ["checking"], text: ["let me check"], mcpCalls: [{ name: "get_weather", arguments: { city: "Paris" }, fold: false }] }],
  })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const tool = {
    name: "get_weather",
    description: "Get the weather for a city.",
    input_schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  }
  const messages = [{ role: "user", content: "weather in Paris?" }]

  const thinking = { type: "enabled", budget_tokens: 1024 }
  const first = await ask(hooks, { model: "codebuddy-cli/hy3", max_tokens: 200, stream: true, thinking, tools: [tool], messages })
  assert.equal(first.status, 200)
  assert.equal(stopOf(first.events), "tool_use", "a tool call must end the response")

  const toolUse = blocksOf(first.events).find((block) => block.type === "tool_use")
  assert.ok(toolUse, "a tool_use block must be sent")
  assert.equal(toolUse.name, "get_weather")
  assert.deepEqual(toolUse.input, { city: "Paris" })
  // Disposing another plugin instance must not reject or forget this live call.
  const unrelated = await CodeBuddyCliPlugin()
  await unrelated.dispose()

  // Handing the result back must be accepted for that call, not refused as
  // belonging to some other turn.
  const second = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 200,
    stream: true,
    thinking,
    tools: [tool],
    messages: [
      ...messages,
      { role: "assistant", content: blocksOf(first.events) },
      { role: "user", content: [{ type: "tool_result", tool_use_id: toolUse.id, content: "18C" }] },
    ],
  })
  assert.equal(second.status, 200, "the tool result must be accepted")
  assert.notEqual(second.status, 409)
  assert.equal(stopOf(second.events), "end_turn")
})

test("a tool result for a call this bridge never made is refused", async (t) => {
  const { dir, launcher } = fakeLaunch({ prompts: [{ text: ["ok"] }] })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const { status } = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 50,
    stream: true,
    messages: [
      { role: "user", content: "hi" },
      { role: "assistant", content: [{ type: "tool_use", id: "toolu_never_made", name: "x", input: {} }] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "toolu_never_made", content: "nope" }] },
    ],
  })
  // No live turn holds that id, so it starts a fresh session rather than
  // pretending to continue one.
  assert.equal(status, 200)
})

test("an authentication failure becomes a 401 the client can act on", async (t) => {
  const { dir, launcher } = fakeLaunch({ prompts: [{ stopReason: "refusal", authFailure: true }] })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const { status, text } = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 100,
    stream: true,
    messages: [{ role: "user", content: "hi" }],
  })
  assert.equal(status, 401)
  assert.match(text, /sign in/i)
})

test("a request with no messages is refused with a 400", async (t) => {
  const { dir, launcher } = fakeLaunch({})
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const { status, text } = await ask(hooks, { model: "codebuddy-cli/hy3", messages: [] })
  assert.equal(status, 400)
  assert.match(text, /messages/)
})

test("count_tokens is answered without starting a process", async (t) => {
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())
  const loader = await hooks.auth.loader()

  const response = await loader.fetch("codebuddy-cli://local/v1/messages/count_tokens", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages: [{ role: "user", content: "some text here" }] }),
  })
  assert.equal(response.status, 200)
  const body = await response.json()
  assert.ok(body.input_tokens > 0)
})

test("the model catalog comes from the CLI's own session", async (t) => {
  // The catalog is cached per module, so a scenario that lists its own models
  // must not be read through whatever an earlier test cached.
  const { dir, launcher } = fakeLaunch({
    models: [
      { modelId: "model-a", name: "Model A", _meta: { maxInputTokens: 5000, supportsReasoning: true, supportsImages: true, effortOptions: [{ value: "low" }, { value: "high" }] } },
      { modelId: "model-b", name: "Model B", _meta: { maxInputTokens: 9000 } },
    ],
  })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  // A fresh import per test: the module's catalog cache is module state.
  const indexUrl = new URL("../index.mjs", import.meta.url)
  indexUrl.search = `?catalog=${Date.now()}`
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import(indexUrl.href)
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  // The catalog is cached module-wide and the probe runs in the background, so
  // wait for the CLI's own list to replace the fallback one.
  let models = {}
  for (let attempt = 0; attempt < 60; attempt++) {
    models = await hooks.provider.models()
    if (models["model-a"]) break
    await new Promise((resolve) => setTimeout(resolve, 100))
  }
  assert.ok(models["model-a"], `the fake's models must be listed, got ${Object.keys(models).join(",")}`)
  assert.equal(models["model-a"].name, "Model A")
  assert.equal(models["model-a"].limit.context, 5000)
  assert.equal(models["model-a"].capabilities.reasoning, true)
  assert.equal(models["model-a"].capabilities.attachment, true)
  assert.deepEqual(Object.keys(models["model-a"].variants ?? {}), ["low", "high"])
  assert.equal(models["model-b"].capabilities.attachment, undefined)
})

test("the model catalog merges availableModels with the model config option", async () => {
  const { _internal } = await import("../index.mjs")
  const models = _internal.modelsFromSession({
    models: {
      availableModels: [
        { modelId: "model-a", name: "Model A", _meta: { maxInputTokens: 5000 } },
      ],
    },
    configOptions: [
      {
        id: "model",
        category: "model",
        options: [
          { value: "model-a", name: "Duplicate A" },
          { group: "More", options: [{ value: "model-b", name: "Model B" }] },
        ],
      },
      { id: "thought_level", category: "thought_level", options: [{ value: "high", name: "High" }] },
    ],
  })
  assert.deepEqual(models.map((model) => [model.id, model.name]), [
    ["model-a", "Model A"],
    ["model-b", "Model B"],
  ])
})

test("two turns reuse one process even after a CLI-discovery failure", async (t) => {
  const { dir, launcher, record } = fakeLaunch({
    // The second turn's prompt arrives on the SAME process, so the fake answers
    // it from `prompts[1]`. A fresh process would answer from `prompts[0]`, which
    // is exactly what this test must not see.
    prompts: [{ text: ["one"] }, { text: ["two"] }],
  })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const first = await ask(hooks, { model: "codebuddy-cli/hy3", max_tokens: 50, stream: true, messages: [{ role: "user", content: "first" }] })
  assert.equal(first.status, 200)

  process.env.CODEBUDDY_PATH = join(dir, "missing-codebuddy")
  const unavailable = await ask(hooks, { model: "codebuddy-cli/hy3", messages: [{ role: "user", content: "first" }] })
  assert.equal(unavailable.status, 503)
  process.env.CODEBUDDY_PATH = launcher

  const second = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 50,
    stream: true,
    messages: [
      { role: "user", content: "first" },
      { role: "assistant", content: [{ type: "text", text: "one" }] },
      { role: "user", content: "second" },
    ],
  })
  assert.equal(second.status, 200)
  const text = blocksOf(second.events).filter((block) => block.type === "text").map((block) => block.text).join("")
  assert.equal(text, "two")
  const prompts = readRecord(record).filter((row) => row.method === "session/prompt")
  assert.equal(prompts.length, 2)
  assert.equal(prompts[0].params.sessionId, prompts[1].params.sessionId, "failure must not strand the existing session busy")
})

test("a rewritten history starts a fresh process instead of guessing", async (t) => {
  const { dir, launcher, record } = fakeLaunch({ prompts: [{ text: ["first answer"] }, { text: ["second answer"] }] })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  await ask(hooks, { model: "codebuddy-cli/hy3", max_tokens: 50, stream: true, messages: [{ role: "user", content: "first" }] })

  // The client replaced the assistant turn it got with something else.
  const rewritten = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 50,
    stream: true,
    messages: [
      { role: "user", content: "first" },
      { role: "assistant", content: [{ type: "text", text: "SOMETHING ELSE" }] },
      { role: "user", content: "second" },
    ],
  })
  assert.equal(rewritten.status, 200)
  const text = blocksOf(rewritten.events).filter((block) => block.type === "text").map((block) => block.text).join("")
  assert.equal(text, "first answer", "a fresh process starts at its first prompt")
  const prompts = readRecord(record).filter((row) => row.method === "session/prompt")
  assert.equal(prompts.length, 2)
  assert.notEqual(prompts[0].params.sessionId, prompts[1].params.sessionId)
  assert.match(JSON.stringify(prompts[1].params.prompt), /SOMETHING ELSE/, "rewritten assistant history must be replayed")
})

test("concurrent requests on one conversation each get an answer", async (t) => {
  // An agent that retries, or two requests racing, sends several at once. A
  // CodeBuddy process runs one prompt at a time, so they must each get a process
  // of their own; sharing one made every stream but the first end with nothing.
  const { dir, launcher } = fakeLaunch({
    prompts: [
      { text: ["answer one"], delayMs: 200 },
      { text: ["answer two"], delayMs: 200 },
      { text: ["answer three"], delayMs: 200 },
    ],
  })
  cleanups.push(() => rmSync(dir, { recursive: true, force: true }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    cleanupAll()
  })

  const indexUrl = new URL("../index.mjs", import.meta.url)
  indexUrl.search = `?concurrent=${Date.now()}`
  const { CodeBuddyCliPlugin } = await import(indexUrl.href)
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const askOnce = async () => {
    const res = await ask(hooks, {
      model: "codebuddy-cli/hy3",
      max_tokens: 64,
      stream: true,
      messages: [{ role: "user", content: "same question" }],
    })
    assert.equal(res.status, 200, res.text)
    const error = res.events.find((event) => event.type === "error")
    const text = blocksOf(res.events).filter((block) => block.type === "text").map((block) => block.text).join("")
    return { error: error ? String(error.error?.message ?? "") : "", text }
  }
  const results = await Promise.all([askOnce(), askOnce(), askOnce()])
  for (const [index, result] of results.entries()) {
    assert.equal(result.error, "", `request ${index + 1} must not fail: ${result.error}`)
    assert.ok(result.text.trim(), `request ${index + 1} must produce text`)
  }
})

test("a missing CLI is reported as a 503 with what to install", async (t) => {
  process.env.CODEBUDDY_PATH = join(tmpdir(), "definitely-not-a-codebuddy-binary")
  t.after(() => delete process.env.CODEBUDDY_PATH)

  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const { status, text } = await ask(hooks, {
    model: "codebuddy-cli/hy3",
    max_tokens: 50,
    stream: true,
    messages: [{ role: "user", content: "hi" }],
  })
  assert.equal(status, 503)
  assert.match(text, /codebuddy/i)
})

test("each account gets its own process, so a route cannot answer as another", async (t) => {
  // The launcher records the token each process was started with, which is the
  // proof that a request ran under the account Magpie chose.
  const dir = mkdtempSync(join(tmpdir(), "cbc-isolation-"))
  const record = join(dir, "tokens.txt")
  writeFileSync(record, "")
  writeFileSync(join(dir, "scenario.json"), JSON.stringify({ prompts: [{ text: ["ok"] }] }))
  const launcher = join(dir, "codebuddy")
  writeFileSync(
    launcher,
    `#!/usr/bin/env node\n` +
      `const fs = await import("node:fs")\n` +
      `fs.appendFileSync(${JSON.stringify(record)}, (process.env.CODEBUDDY_AUTH_TOKEN ?? "none") + "\\n")\n` +
      `process.env.FAKE_ACP_SCENARIO_FILE = ${JSON.stringify(join(dir, "scenario.json"))}\n` +
      `await import(${JSON.stringify(new URL("./fake-acp.mjs", import.meta.url).href)})\n`,
  )
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    rmSync(dir, { recursive: true, force: true })
  })

  const indexUrl = new URL("../index.mjs", import.meta.url)
  indexUrl.search = `?isolation=${Date.now()}`
  const { CodeBuddyCliPlugin } = await import(indexUrl.href)
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const jwt = (sub) => {
    const enc = (v) => Buffer.from(JSON.stringify(v)).toString("base64url")
    return `${enc({ alg: "RS256" })}.${enc({ sub, exp: 1800000000 })}.sig`
  }
  const tokenA = jwt("account-a")
  const tokenB = jwt("account-b")

  const loaderA = await hooks.auth.loader(async () => ({ type: "oauth", access: tokenA }))
  const loaderB = await hooks.auth.loader(async () => ({ type: "oauth", access: tokenB }))

  const send = async (loader) => {
    const res = await loader.fetch("codebuddy-cli://local/v1/messages", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "codebuddy-cli/hy3", max_tokens: 50, stream: true, messages: [{ role: "user", content: "hello" }] }),
    })
    assert.equal(res.status, 200)
    await res.text()
  }

  await send(loaderA)
  await send(loaderB)
  await send(loaderA)

  const seen = readFileSync(record, "utf8").trim().split("\n").filter(Boolean)
  assert.ok(seen.includes(tokenA), "account A's process must run with its token")
  assert.ok(seen.includes(tokenB), "account B's process must run with its token")
  // Every process belongs to one of the two accounts; none ran unauthenticated.
  assert.ok(!seen.includes("none"), "no process may start without an account's token")
  // B never runs on A's process: its requests carry B's token.
  assert.ok(seen.filter((entry) => entry === tokenB).length >= 1, "account B must have a process of its own")
  // A's second request reused a process rather than always starting a new one.
  // A spare may also have been opened ahead of time, so the count is bounded
  // rather than exact.
  const aCount = seen.filter((entry) => entry === tokenA).length
  assert.ok(aCount <= 4, `account A must not start a process per request, saw ${aCount}`)
})

test("an account's token is what its CodeBuddy process runs under", async (t) => {
  // The launcher writes the token it saw to a file, so the test can check which
  // account a process was started for.
  const dir = mkdtempSync(join(tmpdir(), "cbc-token-"))
  const record = join(dir, "tokens.txt")
  const launcher = join(dir, "codebuddy")
  writeFileSync(
    launcher,
    `#!/usr/bin/env node\n` +
      `const fs = await import("node:fs")\n` +
      `fs.appendFileSync(${JSON.stringify(record)}, (process.env.CODEBUDDY_AUTH_TOKEN ?? "none") + "\\n")\n` +
      `process.env.FAKE_ACP_SCENARIO_FILE = ${JSON.stringify(join(dir, "scenario.json"))}\n` +
      `await import(${JSON.stringify(new URL("./fake-acp.mjs", import.meta.url).href)})\n`,
  )
  writeFileSync(join(dir, "scenario.json"), JSON.stringify({ prompts: [{ text: ["ok"] }] }))
  process.env.CODEBUDDY_PATH = launcher
  t.after(() => {
    delete process.env.CODEBUDDY_PATH
    rmSync(dir, { recursive: true, force: true })
  })

  const indexUrl = new URL("../index.mjs", import.meta.url)
  indexUrl.search = `?token=${Date.now()}`
  const { CodeBuddyCliPlugin } = await import(indexUrl.href)
  const hooks = await CodeBuddyCliPlugin()
  t.after(() => hooks.dispose?.())

  const token = "account-token-for-this-test"
  const loader = await hooks.auth.loader(async () => ({ type: "oauth", access: token }))
  const res = await loader.fetch("codebuddy-cli://local/v1/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: "codebuddy-cli/hy3", max_tokens: 50, stream: true, messages: [{ role: "user", content: "hi" }] }),
  })
  assert.equal(res.status, 200)
  await res.text()

  const seen = readFileSync(record, "utf8").trim().split("\n").filter(Boolean)
  assert.ok(seen.includes(token), `the CLI must run with the account's token, saw ${JSON.stringify(seen)}`)
  assert.ok(!seen.includes("none"), "no process may start without an account's token")
  const oldMachine = process.env.CODEBUDDY_AUTH_TOKEN
  process.env.CODEBUDDY_AUTH_TOKEN = "machine-token-must-not-be-used"
  try {
    for (const getAuth of [async () => undefined, async () => ({}), async () => { throw new Error("unreadable") }]) {
      const scoped = await hooks.auth.loader(getAuth)
      const failed = await scoped.fetch("codebuddy-cli://local/v1/messages", { method: "POST",
        body: JSON.stringify({ model: "codebuddy-cli/hy3", messages: [{ role: "user", content: "hi" }] }) })
      assert.equal(failed.status, 401)
      assert.equal(failed.headers.get("x-should-retry"), "false")
    }
    assert.deepEqual(readFileSync(record, "utf8").trim().split("\n").filter(Boolean), seen)
  } finally {
    if (oldMachine === undefined) delete process.env.CODEBUDDY_AUTH_TOKEN
    else process.env.CODEBUDDY_AUTH_TOKEN = oldMachine
  }
})

test("an abandoned tool turn, including a rejected result, expires and frees its process", async (t) => {
  const { dir, launcher, record } = fakeLaunch({ prompts: [{
    mcpCalls: [{ name: "lookup", arguments: {}, fold: false }],
  }] })
  const keys = ["CODEBUDDY_PATH", "CODEBUDDY_BRIDGE_TOOL_DEADLINE_MS", "CODEBUDDY_BRIDGE_TOOL_TIMEOUT_MS", "CODEBUDDY_BRIDGE_QUEUE_MS"]
  const old = Object.fromEntries(keys.map((key) => [key, process.env[key]]))
  Object.assign(process.env, { CODEBUDDY_PATH: launcher, CODEBUDDY_BRIDGE_TOOL_DEADLINE_MS: "40",
    CODEBUDDY_BRIDGE_TOOL_TIMEOUT_MS: "400", CODEBUDDY_BRIDGE_QUEUE_MS: "3000" })
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose()
    for (const key of keys) { if (old[key] === undefined) delete process.env[key]; else process.env[key] = old[key] }
    rmSync(dir, { recursive: true, force: true })
  })
  const body = { model: "codebuddy-cli/hy3", stream: true, tools: [{ name: "lookup", input_schema: { type: "object" } }],
    messages: [{ role: "user", content: "look up" }] }
  const first = await ask(hooks, body)
  assert.equal(stopOf(first.events), "tool_use")
  const wrong = await ask(hooks, { ...body, messages: [...body.messages,
    { role: "assistant", content: blocksOf(first.events) },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "wrong-id", content: "bad" }] }] })
  assert.equal(wrong.status, 409)
  const recovered = await ask(hooks, body)
  assert.equal(recovered.status, 200, recovered.text)
  assert.equal(stopOf(recovered.events), "tool_use")
  const prompts = readRecord(record).filter((row) => row.method === "session/prompt")
  assert.equal(prompts.length, 2)
  assert.notEqual(prompts[0].params.sessionId, prompts[1].params.sessionId)
})

test("a late tool result is answered after the placeholder prompt has already finished", async (t) => {
  const { dir, launcher, record } = fakeLaunch({ prompts: [
    { mcpCalls: [{ name: "lookup", arguments: {}, fold: false }] }, { text: ["real late result"], delayMs: 700 },
  ] })
  const oldDeadline = process.env.CODEBUDDY_BRIDGE_TOOL_DEADLINE_MS
  const oldToolTimeout = process.env.CODEBUDDY_BRIDGE_TOOL_TIMEOUT_MS
  process.env.CODEBUDDY_PATH = launcher
  process.env.CODEBUDDY_BRIDGE_TOOL_DEADLINE_MS = "40"
  process.env.CODEBUDDY_BRIDGE_TOOL_TIMEOUT_MS = "500"
  const { CodeBuddyCliPlugin } = await import("../index.mjs")
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose()
    delete process.env.CODEBUDDY_PATH
    if (oldDeadline === undefined) delete process.env.CODEBUDDY_BRIDGE_TOOL_DEADLINE_MS
    else process.env.CODEBUDDY_BRIDGE_TOOL_DEADLINE_MS = oldDeadline
    if (oldToolTimeout === undefined) delete process.env.CODEBUDDY_BRIDGE_TOOL_TIMEOUT_MS
    else process.env.CODEBUDDY_BRIDGE_TOOL_TIMEOUT_MS = oldToolTimeout
    rmSync(dir, { recursive: true, force: true })
  })
  const body = { model: "codebuddy-cli/hy3", stream: true, tools: [{ name: "lookup", input_schema: { type: "object" } }],
    messages: [{ role: "user", content: "look up" }] }
  const first = await ask(hooks, body)
  assert.equal(stopOf(first.events), "tool_use")
  await waitFor(() => readRecord(record).some((row) => row.type === "prompt-finished"))
  const call = blocksOf(first.events).find((block) => block.type === "tool_use")
  const resumed = await ask(hooks, { ...body, messages: [...body.messages,
    { role: "assistant", content: blocksOf(first.events) },
    { role: "user", content: [{ type: "tool_result", tool_use_id: call.id, content: "42" }] }] })
  assert.equal(resumed.status, 200, resumed.text)
  assert.match(blocksOf(resumed.events).filter((block) => block.type === "text").map((block) => block.text).join(""), /real late result/)
  assert.equal(stopOf(resumed.events), "end_turn")
  const prompts = readRecord(record).filter((row) => row.method === "session/prompt")
  assert.equal(prompts.length, 2)
  assert.equal(prompts[0].params.sessionId, prompts[1].params.sessionId)
})

test("parallel account catalog refreshes share the configured process cap", async (t) => {
  const { dir, launcher, record } = fakeLaunch({})
  const oldLimit = process.env.CODEBUDDY_BRIDGE_MAX_PROCS
  process.env.CODEBUDDY_PATH = launcher
  process.env.CODEBUDDY_BRIDGE_MAX_PROCS = "1"
  const { CodeBuddyCliPlugin } = await import(`../index.mjs?probe-cap=${Date.now()}`)
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => {
    await hooks.dispose()
    delete process.env.CODEBUDDY_PATH
    if (oldLimit === undefined) delete process.env.CODEBUDDY_BRIDGE_MAX_PROCS
    else process.env.CODEBUDDY_BRIDGE_MAX_PROCS = oldLimit
    rmSync(dir, { recursive: true, force: true })
  })
  const catalogs = await Promise.all(["catalog-account-a", "catalog-account-a", "catalog-account-b", "catalog-account-c"].map((access) =>
    hooks.provider.models(undefined, { auth: { access } })))
  for (const models of catalogs) {
    assert.deepEqual(Object.keys(models).sort(), ["deepseek-v4.1-flash", "hy3"],
      "every account gets the CLI catalog, not the placeholder list")
  }
  assert.equal(readRecord(record).filter((row) => row.type === "session-opened").length, 3,
    "distinct accounts queue for the one process slot instead of being refused")
})
