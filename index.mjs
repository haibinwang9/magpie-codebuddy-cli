// Magpie / OpenCode provider for the local Tencent CodeBuddy CLI.
//
// The plugin is an Anthropic Messages endpoint whose work is done by a real
// `codebuddy --acp` process. A request's messages become one ACP prompt, the
// CLI's stream becomes Anthropic SSE, and the client's tools reach the model
// through an MCP server this plugin runs for each process.
//
// Tool calls are the part that needs care. In Anthropic Messages a tool is
// executed by the client and its result arrives in the *next* request. Here the
// model asks for one through MCP, which is a synchronous call. So the bridge
// holds that MCP call open, ends the HTTP response with stop_reason "tool_use",
// and when the client posts the matching tool_result it resolves the held call —
// the CLI then continues the same turn with a native tool result, and the rest
// of the answer streams out of that same turn.

import { createHash, randomBytes } from "node:crypto"
import fs from "node:fs"

import {
  AcpCancelledError,
  AcpTurnError,
  openCodeBuddySession,
  promptSession,
} from "./acp.mjs"
import {
  codebuddyLaunchArgs,
  findCodebuddy,
} from "./platform.mjs"
import { CodeBuddySignIn, POLL_INTERVAL_S, SignInError, normalizeAuthOrigin, tokenIdentity, validToken } from "./accounts.mjs"
import { SessionPool } from "./session-pool.mjs"
import { creditUsage } from "./credits.mjs"
import {
  UnsupportedContent,
  STREAM_THINKING_LEAD,
  canonicalBody,
  conversationKey,
  estimateInputTokens,
  normalizeTools,
  historyExtends,
  renderHistory,
  splitRequest,
  systemText,
  thinkingSignature,
  turnParts,
  usageBlock,
  validateBody,
} from "./translate.mjs"

const PROVIDER_ID = "codebuddy-cli"
const { magpie: BRAND } = JSON.parse(fs.readFileSync(new URL("./package.json", import.meta.url), "utf8"))
const NPM_ANTHROPIC = "@ai-sdk/anthropic"

// The base URL the plugin pretends to serve. No request ever leaves the machine
// through it: the loader's fetch answers everything.
const VIRTUAL_BASE = "codebuddy-cli://local"

const DEFAULT_MODEL_CATALOG_TTL_MS = 5 * 60 * 1000
const CATALOG_WAIT_MS = 1200
const CATALOG_PROBE_TIMEOUT_MS = 45_000
const CATALOG_PROBE_QUEUE_MS = 30_000
const START_TIMEOUT_MS = 90_000
const TURN_IDLE_TIMEOUT_MS = 10 * 60 * 1000
const TOOL_RESULT_TIMEOUT_MS = 30 * 60 * 1000
// CodeBuddy's own MCP client gives up on a call after about three minutes.
// Answer before that and keep the real result for a later turn.
const TOOL_DEADLINE_MS = 150_000
const PING_INTERVAL_MS = 15_000

// Models served before the CLI has been asked. CodeBuddy decides the real list;
// these only keep the picker populated while the first probe runs.
const FALLBACK_MODELS = [
  { id: "hy3", name: "Hy3", context: 192000, reasoning: true, images: true },
  { id: "deepseek-v4.1-flash", name: "DeepSeek V4.1 Flash", context: 1000000, reasoning: true, images: true },
  { id: "glm-5.3", name: "GLM 5.3", context: 1000000, reasoning: true, images: true },
]

const log = (...args) => {
  try {
    console.log(`[${PROVIDER_ID}]`, ...args)
  } catch {}
}

const positive = (value, fallback) => {
  const number = Number(value)
  return Number.isFinite(number) && number > 0 ? Math.trunc(number) : fallback
}

const envNumber = (name, fallback) => positive(process.env[name], fallback)

// ---- the CLI on this machine ---------------------------------------------

let cachedLaunch
let cachedLaunchAt = 0
const LAUNCH_TTL_MS = 60_000

// `CODEBUDDY_PATH` / `CODEBUDDY_BIN` name the CLI explicitly, so a cached answer
// is only reused while that name stays the same. A test (or a user) pointing the
// plugin at another binary must take effect at once.
const launchKey = () => `${process.env.CODEBUDDY_PATH ?? ""}\u0000${process.env.CODEBUDDY_BIN ?? ""}`

async function launchOf() {
  const now = Date.now()
  const key = launchKey()
  if (cachedLaunch && cachedLaunchAt.key === key && now - cachedLaunchAt.at < LAUNCH_TTL_MS) {
    return cachedLaunch
  }
  cachedLaunch = await findCodebuddy()
  cachedLaunchAt = { at: now, key }
  return cachedLaunch
}

// The child's environment: the host's, minus the variables that would make the
// CLI treat this bridge as a job of some other session, plus the account token
// when the plugin is configured with one.
//
// The token is read at call time, not once at load, so a long-lived Magpie (its
// plugin host outlives any single request) picks up a renewed token without a
// restart. A file is supported because an environment variable only reaches a
// process started after it was set, which is not how a running desktop app
// behaves.
function readToken() {
  const inline = process.env.CODEBUDDY_AUTH_TOKEN
  if (typeof inline === "string" && inline.trim()) return inline.trim()
  const file = process.env.CODEBUDDY_AUTH_TOKEN_FILE
  if (typeof file === "string" && file.trim()) {
    try {
      const raw = fs.readFileSync(file.trim(), "utf8").trim()
      if (!raw) return undefined
      // Accept either the bare token or a JSON file with one in it, so a
      // credentials file can be pointed at directly.
      if (raw.startsWith("{")) {
        const parsed = JSON.parse(raw)
        const candidate =
          parsed?.accessToken ??
          parsed?.access_token ??
          parsed?.auth?.accessToken ??
          parsed?.auth?.access_token ??
          parsed?.credential?.accessToken
        return typeof candidate === "string" && candidate ? candidate : undefined
      }
      return raw
    } catch {
      return undefined
    }
  }
  return undefined
}

function childEnv(authToken = readToken()) {
  const env = { ...process.env }
  for (const key of Object.keys(env)) {
    if (key.toUpperCase() === "CODEBUDDY_JOB_ID") delete env[key]
  }
  // A token inherited from whatever started Magpie must never be used for the
  // CLI's calls unless the plugin was explicitly given one.
  delete env.CODEBUDDY_AUTH_TOKEN
  if (authToken) env.CODEBUDDY_AUTH_TOKEN = authToken
  // Several ACP processes share one installation; the CLI's own updater must not
  // race between them.
  if (env.CODEBUDDY_CLI_DISABLE_AUTO_UPDATE === undefined) env.CODEBUDDY_CLI_DISABLE_AUTO_UPDATE = "true"
  return env
}

// ---- the model catalog ----------------------------------------------------

let catalog = null
let catalogAt = 0
let catalogPromise = null
let catalogError = null

function fallbackCatalog() {
  return FALLBACK_MODELS.map((model) => ({ ...model }))
}

function catalogFresh() {
  return catalog !== null && Date.now() - catalogAt < envNumber("CODEBUDDY_BRIDGE_CATALOG_TTL_MS", DEFAULT_MODEL_CATALOG_TTL_MS)
}

// The models CodeBuddy offers this client. ACP reports them in session/new,
// with the account's own limits and capabilities. Some CLI versions also (or
// only) put the selectable list in the model config option, so merge both
// sources instead of treating availableModels as the whole catalog.
export function modelsFromSession(session) {
  const available = Array.isArray(session?.models?.availableModels) ? session.models.availableModels : []
  const configured = []
  const collectOptions = (options) => {
    if (!Array.isArray(options)) return
    for (const option of options) {
      if (!option || typeof option !== "object") continue
      if (Array.isArray(option.options)) collectOptions(option.options)
      else configured.push(option)
    }
  }
  for (const config of Array.isArray(session?.configOptions) ? session.configOptions : []) {
    if (config?.id === "model" || config?.category === "model") collectOptions(config.options)
  }

  const out = []
  const seen = new Set()
  for (const entry of [...available, ...configured]) {
    if (!entry || typeof entry !== "object") continue
    const id = [entry.modelId, entry.id, entry.value].find((value) => typeof value === "string" && value)
    if (!id || seen.has(id)) continue
    seen.add(id)
    const meta = entry._meta && typeof entry._meta === "object"
      ? entry._meta
      : entry.meta && typeof entry.meta === "object" ? entry.meta : {}
    const effortOptions = Array.isArray(meta.effortOptions) ? meta.effortOptions : entry.effortOptions
    const efforts = Array.isArray(effortOptions)
      ? effortOptions.map((option) => option?.value ?? option).filter((value) => typeof value === "string" && value)
      : []
    const context = positive(meta.maxInputTokens ?? entry.maxInputTokens, 0)
    const output = positive(meta.maxOutputTokens ?? entry.maxOutputTokens, 0)
    out.push({
      id,
      name: typeof entry.name === "string" && entry.name
        ? entry.name
        : typeof entry.label === "string" && entry.label ? entry.label : id,
      context: context || undefined,
      ...(output ? { output } : {}),
      reasoning: meta.supportsReasoning === true || entry.supportsReasoning === true || efforts.length > 0,
      images: meta.supportsImages === true || entry.supportsImages === true,
      efforts,
      credits: typeof meta.credits === "string" ? meta.credits : undefined,
    })
  }
  return out
}

/**
 * Ask the CLI which models it offers by opening a session and closing it again.
 *
 * A request may use the fallback list while this runs in the background, but
 * models() waits for the real catalog: answering it with placeholders made
 * the picker look permanently incomplete when the host cached that answer.
 */
function refreshCatalog(pool) {
  if (catalogPromise) return catalogPromise
  catalogPromise = (async () => {
    try {
      const launch = await launchOf()
      if (!launch) {
        catalogError = "the codebuddy CLI was not found; set CODEBUDDY_PATH"
        return null
      }
      const models = await pool.probe(() => openCodeBuddySession({
        launch,
        argv: codebuddyLaunchArgs({ sessionPersistence: false }),
        cwd: process.cwd(),
        env: childEnv(),
        startTimeoutMs: envNumber("CODEBUDDY_BRIDGE_START_TIMEOUT_MS", CATALOG_PROBE_TIMEOUT_MS),
      }), modelsFromSession, { waitMs: CATALOG_PROBE_QUEUE_MS })
      if (models.length) {
        catalog = models
        catalogAt = Date.now()
        catalogError = null
        log(`catalog: ${models.length} models from codebuddy`)
      }
      return models.length ? models : null
    } catch (error) {
      catalogError = String(error?.message ?? error)
      log(`catalog probe failed: ${catalogError}`)
      return null
    } finally {
      catalogPromise = null
    }
  })()
  return catalogPromise
}

async function currentCatalog({ wait = false, pool } = {}) {
  if (catalogFresh()) return catalog
  const promise = refreshCatalog(pool)
  if (wait) {
    const models = await promise
    if (models?.length) return models
  } else {
    // Give a warm probe a short head start, then answer with what we have.
    let timer
    try {
      await Promise.race([promise, new Promise((resolve) => {
        timer = setTimeout(resolve, CATALOG_WAIT_MS)
        timer.unref?.()
      })])
    } finally {
      clearTimeout(timer)
    }
  }
  return catalog ?? fallbackCatalog()
}

// Per-account catalogs. Magpie asks each account for its own list, and the
// accounts differ: a plan's models are the account's, not the plugin's.
const accountCatalogs = new Map()
const accountCatalogPending = new Map()
const ACCOUNT_CATALOG_LIMIT = 32

async function catalogFor(token, pool) {
  const key = accountKeyOf(token)
  const cached = accountCatalogs.get(key)
  if (cached && Date.now() - cached.at < envNumber("CODEBUDDY_BRIDGE_CATALOG_TTL_MS", DEFAULT_MODEL_CATALOG_TTL_MS)) {
    return cached.models
  }
  if (accountCatalogPending.has(key)) return accountCatalogPending.get(key)
  const pending = (async () => {
    try {
      const launch = await launchOf()
      if (!launch) return cached?.models ?? fallbackCatalog()
      const models = await pool.probe(() => openCodeBuddySession({
        launch,
        argv: codebuddyLaunchArgs({ sessionPersistence: false }),
        cwd: process.cwd(),
        env: childEnv(token),
        startTimeoutMs: envNumber("CODEBUDDY_BRIDGE_START_TIMEOUT_MS", CATALOG_PROBE_TIMEOUT_MS),
      }), modelsFromSession, { waitMs: CATALOG_PROBE_QUEUE_MS })
      if (!models.length) return cached?.models ?? fallbackCatalog()
      accountCatalogs.set(key, { at: Date.now(), models })
      while (accountCatalogs.size > ACCOUNT_CATALOG_LIMIT) {
        accountCatalogs.delete(accountCatalogs.keys().next().value)
      }
      return models
    } catch (error) {
      catalogError = String(error?.message ?? error)
      log(`catalog probe failed for an account: ${catalogError}`)
      return cached?.models ?? fallbackCatalog()
    } finally {
      accountCatalogPending.delete(key)
    }
  })()
  accountCatalogPending.set(key, pending)
  return pending
}

/** The catalog entry for a requested model id, matching loosely. */
export function resolveModel(models, requested) {
  const name = String(requested ?? "").trim()
  if (!name) return models[0] ?? null
  const bare = name.includes("/") ? name.split("/").pop() : name
  const lower = bare.toLowerCase()
  return (
    models.find((model) => model.id === bare) ??
    models.find((model) => model.id.toLowerCase() === lower) ??
    models.find((model) => model.name.toLowerCase() === lower) ??
    models.find((model) => model.id.toLowerCase().startsWith(lower)) ??
    null
  )
}

// ---- permission policy ---------------------------------------------------

// CodeBuddy reaches a client tool through its own `DeferExecuteTool`, naming the
// tool as `mcp__<server>__<tool>`. That grant is what lets the bridge work at
// all, so it is always allowed — for this bridge's own server only.
const BRIDGE_MCP_PREFIX = "mcp__client-tools__"

function toolNameOf(request) {
  const toolCall = request?.toolCall && typeof request.toolCall === "object" ? request.toolCall : {}
  const raw = toolCall.rawInput && typeof toolCall.rawInput === "object" ? toolCall.rawInput : {}
  const name = typeof raw.toolName === "string" ? raw.toolName : ""
  return name
}

/**
 * Answer one of CodeBuddy's permission requests.
 *
 * Two kinds arrive. A request for `DeferExecuteTool` naming a tool of this
 * bridge's MCP server is the client's own tool, and allowing it is the point of
 * the plugin. Other requests run in the plugin host's working directory and
 * follow the caller's allowNative policy (off by default; enable with
 * CODEBUDDY_BRIDGE_NATIVE_TOOLS=1).
 */
export function decidePermission({ options, toolCall }, { allowNative = false } = {}) {
  const list = Array.isArray(options) ? options : []
  // Prefer a one-shot grant; a permanent one would outlive this bridge.
  const allowOnce = list.find((option) => option?.kind === "allow_once") ?? list.find((option) => option?.kind === "allow")
  const reject = list.find((option) => option?.kind === "reject_once") ?? list.find((option) => option?.kind === "reject")

  const name = toolNameOf({ toolCall })
  const bridged = name.startsWith(BRIDGE_MCP_PREFIX)
  // A client tool is what this bridge exists for.
  if (bridged) return allowOnce?.optionId ?? null
  // Native tools follow the policy captured in this process's reuse signature.
  if (allowNative) return allowOnce?.optionId ?? null
  return reject?.optionId ?? null
}

// The token a request runs under is the account. A hash keeps it out of logs and
// out of the pool's keys, while still telling two accounts apart.
function accountKeyOf(token) {
  const raw = typeof token === "string" ? token : ""
  return raw ? createHash("sha256").update(raw).digest("hex").slice(0, 16) : "cli"
}

/** A token as the account it belongs to: who, and when it stops working. */
// The sign-in origin Magpie stored with this account's credential. It is bound
// to the account, never inferred from the current global configuration, and an
// invalid or conflicting value means the origin cannot be confirmed.
function credentialOrigin(auth) {
  const candidates = [
    auth?.origin,
    auth?.authOrigin,
    auth?.signInOrigin,
    auth?.metadata?.origin,
    auth?.metadata?.authOrigin,
    auth?.metadata?.signInOrigin,
  ]
  let found = ""
  for (const value of candidates) {
    if (value === undefined || value === null || value === "") continue
    const origin = normalizeAuthOrigin(value)
    if (!origin) return ""
    if (found && found !== origin) return ""
    found = origin
  }
  return found
}

export function accountOf(token) {
  const identity = tokenIdentity(token)
  return {
    key: accountKeyOf(token),
    ...(identity.uid ? { uid: identity.uid } : {}),
    ...(identity.name ? { name: identity.name } : {}),
    ...(identity.email ? { email: identity.email } : {}),
    ...(identity.expires ? { expires: identity.expires } : {}),
  }
}

// ---- reasoning effort ----------------------------------------------------

const EFFORT_LEVELS = ["minimal", "low", "medium", "high", "xhigh", "max"]

/**
 * The reasoning effort this request asks for.
 *
 * A picker selection reaches a provider as `reasoning_effort` (what an AI SDK
 * model variant sends) or `effort`; a client may also state it in the Anthropic
 * `thinking` budget, which is a token count rather than a level. CodeBuddy takes
 * a level, so the first two are used as they are and the budget is mapped.
 */
export function requestedEffort(body) {
  const direct = [body?.output_config?.effort, body?.reasoning_effort, body?.reasoning?.effort, body?.effort, body?.reasoningEffort]
    .map((value) => String(value ?? "").trim().toLowerCase())
    .find((value) => EFFORT_LEVELS.includes(value))
  if (direct) return direct

  const budget = Number(body?.thinking?.budget_tokens)
  if (body?.thinking?.type === "enabled" && Number.isFinite(budget) && budget > 0) {
    // Match Magpie's Anthropic budget conversion so the gateway and CLI agree.
    if (budget <= 4096) return "low"
    if (budget <= 12000) return "medium"
    if (budget <= 24000) return "high"
    return "xhigh"
  }
  return ""
}

// ---- the bridge ----------------------------------------------------------

// One held tool call: the MCP request CodeBuddy is waiting on, or the result it
// asked for after the call was answered with a "still running" placeholder.
//
// Keyed by the call id a client sends back. A call is removed once it has been
// settled and its result has been handed to the model, so a later request cannot
// match a call that belongs to an older turn.
const HELD_LIMIT = 256

function toolCallId() {
  return "toolu_" + randomBytes(12).toString("hex")
}

class Bridge {
  heldCalls = new Map()

  constructor() {
    this.pool = new SessionPool()
    this.sweeper = setInterval(() => {
      this.pool.sweep().catch(() => {})
    }, 60_000)
    this.sweeper.unref?.()
  }

  // A tool the model asked for. The turn that is streaming this call is waiting
  // for the client's result, so the MCP request stays open until it arrives.
  // `owner` is the session whose process made the call, set by createToolBridge.
  async #onToolCall(name, args, meta, owner) {
    const turn = owner?.turn
    if (!turn || turn.finished) throw new Error("no active CodeBuddy turn to run a tool for")
    const id = toolCallId()
    const call = {
      id,
      name,
      args,
      turn,
      session: owner,
      clientSeen: false,
      settled: false,
      resolve: null,
      reject: null,
      deadline: null,
    }
    const promise = new Promise((resolve, reject) => {
      call.resolve = resolve
      call.reject = reject
    })
    for (const [oldId, old] of this.heldCalls) {
      if (old.delivered) this.heldCalls.delete(oldId)
    }
    if (this.heldCalls.size >= HELD_LIMIT) throw new Error("too many pending CodeBuddy client tool results")
    this.heldCalls.set(id, call)
    // Hand the call to the streaming response, which turns it into a tool_use.
    owner.push({ type: "tool-call", call })
    // CodeBuddy's MCP client will not wait forever; answer before it gives up and
    // keep the real result for the follow-up prompt.
    call.deadline = setTimeout(() => {
      if (call.settled) return
      call.settled = true
      call.resolve(stillRunningText(call))
    }, envNumber("CODEBUDDY_BRIDGE_TOOL_DEADLINE_MS", TOOL_DEADLINE_MS))
    call.deadline.unref?.()
    return promise
  }

  /**
   * The MCP bridge for one session. The session is attached afterwards, so the
   * bridge holds a box the factory fills in as soon as the process is open.
   */
  toolBridgeFor() {
    const owner = { session: null }
    const bridge = this.pool.createToolBridge((name, args, meta) =>
      this.#onToolCall(name, args, meta, owner.session),
    )
    return { bridge, attach: (session) => { owner.session = session } }
  }

  finishTurn(turn) {
    clearTimeout(turn.toolTimer)
    turn.toolTimer = null
    turn.finished = true
    for (const [id, call] of this.heldCalls) {
      if (call.turn !== turn) continue
      clearTimeout(call.deadline)
      if (!call.settled) {
        call.settled = true
        call.reject(new Error("the CodeBuddy turn has ended"))
      }
      this.heldCalls.delete(id)
    }
  }

  retireTurn(turn) {
    if (turn.retiring) return turn.retiring
    this.finishTurn(turn)
    turn.session.busy = false
    turn.session.cancel()
    // Delete the mapping synchronously before reaping, so no new request can
    // claim this process while it is stopping. Its slot stays counted until exit.
    turn.retiring = this.pool.retire(turn.convKey, turn.session)
    return turn.retiring
  }

  waitForTools(turn) {
    clearTimeout(turn.toolTimer)
    if (turn.finished) return
    // This budget covers only time without a streaming reader, waiting for a
    // client's next tool result. It never limits a progressing model response.
    turn.toolTimer = setTimeout(() => {
      if (!turn.finished && !turn.streaming) void this.retireTurn(turn).catch(() => {})
    }, envNumber("CODEBUDDY_BRIDGE_TOOL_TIMEOUT_MS", TOOL_RESULT_TIMEOUT_MS))
    turn.toolTimer.unref?.()
  }

  resumeTurn(turn) {
    clearTimeout(turn.toolTimer)
    turn.toolTimer = null
  }

  async close() {
    clearInterval(this.sweeper)
    for (const turn of new Set([...this.heldCalls.values()].map((call) => call.turn))) this.finishTurn(turn)
    await this.pool.close()
  }
}

function stillRunningText(call) {
  return (
    `The tool ${call.name} is still running on the client. Its result will be sent in a follow-up message. ` +
    `Do not call it again; end this turn and wait for the result.`
  )
}

// ---- the response stream -------------------------------------------------

const STOP_REASON_MAP = {
  end_turn: "end_turn",
  max_tokens: "max_tokens",
  max_turn_requests: "end_turn",
  refusal: "end_turn",
}

function sseEvent(event, data) {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
}

// DeepSeek on CodeBuddy CLI often streams function calls as DSML markup in the
// text channel (e.g. `<｜｜DSML｜｜ calls>` / `<｜｜DSML｜｜ invoke name="Bash">`).
// If left as text, Magpie's gateway parses it into synthetic `call_text_%d`
// tool_use blocks whose counter resets to 1 whenever Magpie restarts. In Orca,
// Pi tool items are keyed by `tool:${toolCallId}`, so colliding `call_text_%d`
// IDs are dropped as already-settled items and disappear from the chat.
// Parse well-formed DSML blocks here and emit structured `tool_use` blocks with
// globally unique `toolu_*` IDs (dropping the blank line before DSML too).
const DSML_START = /^<\s*[|｜][|\s｜]*DSML/i
const DSML_TAG = /^<\s*(?:tool_calls?|function_calls?|invoke\b|parameter\b)/i
const DSML_WORDS = ["dsml", "tool_call", "tool_calls", "function_call", "function_calls", "invoke", "parameter"]
const DSML_OPEN_RE = /^<\s*(?:[|｜][|\s｜]*DSML[|\s｜]*(calls|function_calls|tool_calls)|(function_calls|tool_calls))\s*>/i
const DSML_ATTR_TEXT = String.raw`((?:[^>"']|"[^"]*"|'[^']*')*)`
// The DSML hold/parse limit is 256 KiB of UTF-8 text (262144 bytes), not
// 262144 UTF-16 code units. UTF-8 length is always at least the UTF-16 length
// and at most three times it, so most checks avoid encoding the whole string.
const DSML_MAX_BYTES = 256 * 1024

function dsmlSizeWithin(text, max = DSML_MAX_BYTES) {
  if (text.length > max) return false
  if (text.length * 3 <= max) return true
  return Buffer.byteLength(text, "utf8") <= max
}

function isDsmlStart(text) {
  return !text.startsWith("<") ? false : DSML_START.test(text) || DSML_TAG.test(text)
}

function couldBeDsmlPrefix(text) {
  if (!text.startsWith("<")) return false
  if (DSML_START.test(text) || DSML_TAG.test(text)) return "complete"
  // The bars may double up (`<｜｜DSML｜` or `<｜DSML｜`) and the tag may stream
  // in pieces.
  const word = text.slice(1).replace(/^[|｜\s]+/, "").replace(/[|｜\s]+$/, "").toLowerCase()
  if (!word) return "partial"
  if (!/^[a-z_]+$/.test(word)) return false
  return DSML_WORDS.some((t) => t.startsWith(word)) ? "partial" : false
}

const dsmlTagPatterns = new Map()

function dsmlTagPatternsFor(tag) {
  let cached = dsmlTagPatterns.get(tag)
  if (cached) return cached
  const safe = tag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
  const prefix = String.raw`[|｜][|\s｜]*DSML[|\s｜]*`
  cached = {
    open: new RegExp(String.raw`^<\s*(?:${prefix})?${safe}(?=\s)${DSML_ATTR_TEXT}>`, "i"),
    openSearch: new RegExp(String.raw`<\s*(?:${prefix})?${safe}(?=\s)${DSML_ATTR_TEXT}>`, "gi"),
    closeAt: new RegExp(String.raw`^<\/\s*(?:${prefix}${safe}|${safe})\s*>`, "i"),
    closeAny: new RegExp(String.raw`<\/\s*(?:${prefix}${safe}|${safe})\s*>`, "i"),
    closeSearch: new RegExp(String.raw`<\/\s*(?:${prefix}${safe}|${safe})\s*>`, "gi"),
  }
  dsmlTagPatterns.set(tag, cached)
  return cached
}

function skipDsmlWhitespace(source, pos) {
  while (pos < source.length && /\s/.test(source[pos])) pos++
  return pos
}

function matchDsmlOpenTagAt(source, pos, tag) {
  return dsmlTagPatternsFor(tag).open.exec(source.slice(pos))
}

function dsmlCloseTagLengthAt(source, pos, tag) {
  const match = dsmlTagPatternsFor(tag).closeAt.exec(source.slice(pos))
  return match ? match[0].length : 0
}

function findDsmlCloseTag(source, pos, tag) {
  const match = dsmlTagPatternsFor(tag).closeAny.exec(source.slice(pos))
  return match ? { index: match.index, end: match[0].length } : null
}

function findNextDsmlOpen(source, start, limit, tag) {
  const search = dsmlTagPatternsFor(tag).openSearch
  search.lastIndex = start
  const match = search.exec(source)
  search.lastIndex = 0
  return match && match.index < limit ? match.index : -1
}

function findNextDsmlClose(source, start, limit, tag) {
  const search = dsmlTagPatternsFor(tag).closeSearch
  search.lastIndex = start
  const match = search.exec(source)
  search.lastIndex = 0
  return match && match.index < limit ? match.index : -1
}

// Locate the close tag of an open parameter without letting it borrow a later
// structural open tag. Literal container/close tags stay text in the value,
// but a new invoke or parameter open before the candidate close means the
// candidate crossed into another call or container. The conflict boundary is
// the nearest enclosing close before that new structure, or the next enclosing
// close after it when the malformed parameter never closed its own container.
function findDsmlParamBoundary(source, start, openKind) {
  const closeParam = findDsmlCloseTag(source, start, "parameter")
  const limit = closeParam ? start + closeParam.index : source.length
  const paramOpen = findNextDsmlOpen(source, start, limit, "parameter")
  let nestedOpen = paramOpen
  if (nestedOpen < 0) {
    const invokeOpen = findNextDsmlOpen(source, start, limit, "invoke")
    // A lone tag-shaped literal such as `<invoke name="bash"> example` is not
    // a new call; require a completed invoke structure before treating it as
    // a structural boundary.
    if (invokeOpen >= 0 && findNextDsmlClose(source, invokeOpen, limit, "invoke") >= 0) {
      nestedOpen = invokeOpen
    }
  }
  const outer = dsmlTagPatternsFor(openKind).closeSearch
  if (nestedOpen < 0) {
    if (!closeParam) return null
    return { close: closeParam, conflict: false, conflictEnd: 0 }
  }
  outer.lastIndex = start
  let match
  let before = 0
  let after = 0
  while ((match = outer.exec(source))) {
    const outerEnd = match.index + match[0].length
    if (match.index < nestedOpen) {
      before = outerEnd
    } else {
      after = outerEnd
      break
    }
  }
  outer.lastIndex = 0
  return { close: closeParam, conflict: true, conflictEnd: before || after }
}

function trailingIndentColumns(separator) {
  const newline = Math.max(separator.lastIndexOf("\n"), separator.lastIndexOf("\r"))
  if (newline < 0) return 0
  let columns = 0
  for (let i = newline + 1; i < separator.length; i++) {
    const ch = separator[i]
    if (ch === " ") columns += 1
    else if (ch === "\t") columns += 4 - (columns % 4)
  }
  return columns
}

// Parse a tag's attributes one quoted value at a time. A regex looking for
// `name="..."` inside the whole tag text is fooled by another attribute whose
// value quotes a second attribute; consuming quotes avoids that ambiguity.
function parseDsmlAttributes(attrText) {
  const attrs = new Map()
  const len = attrText.length
  const isSpace = (ch) => ch === " " || ch === "\t" || ch === "\r" || ch === "\n"
  let i = 0
  while (i < len) {
    while (i < len && isSpace(attrText[i])) i++
    if (i >= len) break
    const nameStart = i
    if (!/[A-Za-z_]/.test(attrText[i])) return null
    i++
    while (i < len && /[A-Za-z0-9_.:-]/.test(attrText[i])) i++
    const name = attrText.slice(nameStart, i).toLowerCase()
    while (i < len && isSpace(attrText[i])) i++
    if (attrText[i] !== "=") return null
    i++
    while (i < len && isSpace(attrText[i])) i++
    const quote = attrText[i]
    if (quote !== '"' && quote !== "'") return null
    i++
    const valueStart = i
    while (i < len && attrText[i] !== quote) i++
    if (i >= len) return null
    const value = attrText.slice(valueStart, i)
    i++
    if (attrs.has(name)) return null
    attrs.set(name, value)
    if (i < len && !isSpace(attrText[i])) return null
  }
  return attrs
}

function resolveDeclaredTool(name, tools) {
  const exact = tools.find((tool) => tool?.name === name)
  if (exact) return exact
  const lower = name.toLowerCase()
  const matches = tools.filter((tool) => typeof tool?.name === "string" && tool.name.toLowerCase() === lower)
  return matches.length === 1 ? matches[0] : null
}

const DSML_NUMBER_RE = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/

function parseDsmlParamValue(raw, stringFlag, schemaProp) {
  if (stringFlag === "true") return { ok: true, value: raw }
  const schemaType = schemaProp?.type
  const trimmed = raw.trim()
  if (schemaType === "string") return { ok: true, value: raw }
  if (!trimmed) return { ok: true, value: raw }
  if (schemaType === "boolean") {
    if (trimmed === "true") return { ok: true, value: true }
    if (trimmed === "false") return { ok: true, value: false }
    return { ok: false }
  }
  if (schemaType === "number" || schemaType === "integer") {
    if (!DSML_NUMBER_RE.test(trimmed)) return { ok: false }
    const n = Number(trimmed)
    if (!Number.isFinite(n)) return { ok: false }
    if (schemaType === "integer" && !Number.isInteger(n)) return { ok: false }
    if (Number.isInteger(n) && Math.abs(n) > Number.MAX_SAFE_INTEGER) return { ok: false }
    return { ok: true, value: n }
  }
  if (schemaType === "array" || schemaType === "object") {
    try {
      const value = JSON.parse(trimmed)
      if (schemaType === "array" ? !Array.isArray(value) : value === null || typeof value !== "object" || Array.isArray(value)) {
        return { ok: false }
      }
      return { ok: true, value }
    } catch {
      return { ok: false }
    }
  }
  if (stringFlag === "false" || schemaType === undefined) {
    if (trimmed === "true") return { ok: true, value: true }
    if (trimmed === "false") return { ok: true, value: false }
    if (trimmed === "null") return { ok: true, value: null }
    if (DSML_NUMBER_RE.test(trimmed)) {
      const n = Number(trimmed)
      if (Number.isFinite(n) && (!Number.isInteger(n) || Math.abs(n) <= Number.MAX_SAFE_INTEGER)) {
        return { ok: true, value: n }
      }
    }
    if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
      try {
        return { ok: true, value: JSON.parse(trimmed) }
      } catch {
        return { ok: true, value: raw }
      }
    }
  }
  return { ok: true, value: raw }
}

function parseDsmlContainerAt(source, pos, tools) {
  const openMatch = DSML_OPEN_RE.exec(source.slice(pos))
  if (!openMatch) return null
  const openKind = (openMatch[1] ?? openMatch[2] ?? "").toLowerCase()
  if (!openKind) return null
  let cursor = pos + openMatch[0].length
  const calls = []
  for (;;) {
    cursor = skipDsmlWhitespace(source, cursor)
    if (cursor >= source.length) return null
    const closeLen = dsmlCloseTagLengthAt(source, cursor, openKind)
    if (closeLen) {
      cursor += closeLen
      return calls.length ? { calls, end: cursor } : null
    }
    const invokeMatch = matchDsmlOpenTagAt(source, cursor, "invoke")
    if (!invokeMatch) return null
    const invokeAttrs = parseDsmlAttributes(invokeMatch[1])
    if (!invokeAttrs || invokeAttrs.size !== 1 || !invokeAttrs.has("name")) return null
    const rawName = invokeAttrs.get("name")
    const tool = rawName ? resolveDeclaredTool(rawName, tools) : null
    if (!tool) return null
    cursor += invokeMatch[0].length

    const args = {}
    for (;;) {
      cursor = skipDsmlWhitespace(source, cursor)
      if (cursor >= source.length) return null
      const invokeClose = dsmlCloseTagLengthAt(source, cursor, "invoke")
      if (invokeClose) {
        cursor += invokeClose
        break
      }
      const paramMatch = matchDsmlOpenTagAt(source, cursor, "parameter")
      if (!paramMatch) return null
      const paramAttrs = parseDsmlAttributes(paramMatch[1])
      if (!paramAttrs) return null
      for (const key of paramAttrs.keys()) {
        if (key !== "name" && key !== "string") return null
      }
      const paramName = paramAttrs.get("name")
      if (!paramName || Object.hasOwn(args, paramName)) return null
      const stringFlag = paramAttrs.has("string") ? paramAttrs.get("string").toLowerCase() : null
      if (stringFlag !== null && stringFlag !== "true" && stringFlag !== "false") return null
      cursor += paramMatch[0].length
      const paramBoundary = findDsmlParamBoundary(source, cursor, openKind)
      if (!paramBoundary || paramBoundary.conflict) return null
      const closeParam = paramBoundary.close
      const rawValue = source.slice(cursor, cursor + closeParam.index)
      cursor += closeParam.index + closeParam.end
      const schemaProp = tool.inputSchema?.properties?.[paramName]
      const converted = parseDsmlParamValue(rawValue, stringFlag, schemaProp)
      if (!converted.ok) return null
      args[paramName] = converted.value
    }
    calls.push({ id: toolCallId(), name: tool.name, args })
  }
}

// Parse one or more whitespace-separated DSML containers. Every container
// must be complete and valid, and no non-whitespace text may follow; otherwise
// the whole candidate falls back to text.
export function parseDsmlToolCalls(text, tools) {
  if (typeof text !== "string" || !Array.isArray(tools) || !tools.length) return null
  const source = text.trim()
  if (!source) return null
  const calls = []
  let pos = 0
  while (pos < source.length) {
    const parsed = parseDsmlContainerAt(source, pos, tools)
    if (!parsed) return null
    calls.push(...parsed.calls)
    pos = skipDsmlWhitespace(source, parsed.end)
  }
  return calls.length ? calls : null
}

function dsmlRestInfo(rest) {
  if (!rest.startsWith("<")) return null
  const openMatch = DSML_OPEN_RE.exec(rest)
  if (openMatch) {
    return {
      kind: "container",
      openKind: (openMatch[1] ?? openMatch[2] ?? "").toLowerCase(),
      openLen: openMatch[0].length,
    }
  }
  if (isDsmlStart(rest)) return rest.includes(">") ? null : { kind: "partial" }
  if (couldBeDsmlPrefix(rest) === "partial") return { kind: "partial" }
  return null
}

function findClosedMalformedEnd(rest, pos, openKind) {
  const close = findDsmlCloseTag(rest, pos, openKind)
  if (!close) return null
  return { end: pos + close.index + close.end, valid: false }
}

// Find a container's own closing tag. A structurally valid container returns
// its strict end; a closed but malformed candidate still gets an explicit end
// so scanning can resume with the text after it. Only truly unfinished input
// returns null.
function findDsmlCloseEnd(rest, openKind, openLen) {
  let pos = openLen
  for (;;) {
    pos = skipDsmlWhitespace(rest, pos)
    if (pos >= rest.length) return null
    const closeLen = dsmlCloseTagLengthAt(rest, pos, openKind)
    if (closeLen) return { end: pos + closeLen, valid: true }
    const invokeMatch = matchDsmlOpenTagAt(rest, pos, "invoke")
    if (!invokeMatch) return findClosedMalformedEnd(rest, pos, openKind)
    pos += invokeMatch[0].length
    for (;;) {
      pos = skipDsmlWhitespace(rest, pos)
      if (pos >= rest.length) return null
      const invokeClose = dsmlCloseTagLengthAt(rest, pos, "invoke")
      if (invokeClose) {
        pos += invokeClose
        break
      }
      const paramMatch = matchDsmlOpenTagAt(rest, pos, "parameter")
      if (!paramMatch) return findClosedMalformedEnd(rest, pos, openKind)
      pos += paramMatch[0].length
      const paramBoundary = findDsmlParamBoundary(rest, pos, openKind)
      // A literal `</calls>` may still arrive inside the open parameter value,
      // so without its close tag we cannot call this candidate malformed yet.
      if (!paramBoundary) return null
      if (paramBoundary.conflict) {
        return paramBoundary.conflictEnd ? { end: paramBoundary.conflictEnd, valid: false } : null
      }
      pos += paramBoundary.close.index + paramBoundary.close.end
    }
  }
}

function readDsmlContainer(buffer, pos, tools) {
  const rest = buffer.slice(pos)
  const info = dsmlRestInfo(rest)
  if (!info) return { status: "none" }
  if (info.kind === "partial") return { status: "incomplete" }
  const closed = findDsmlCloseEnd(rest, info.openKind, info.openLen)
  if (!closed) return { status: "incomplete" }
  const end = pos + closed.end
  const candidate = rest.slice(0, closed.end)
  const calls = closed.valid && dsmlSizeWithin(candidate) ? parseDsmlToolCalls(candidate, tools) : null
  if (!calls || !calls.length) return { status: "invalid", end }
  return { status: "valid", calls, end }
}

function safeNormalizeTools(body) {
  try {
    return normalizeTools(body)
  } catch {
    return []
  }
}

/**
 * One Anthropic streaming response for one turn.
 *
 * The stream ends when the turn produced a tool call (stop_reason tool_use) or
 * when the prompt finished. A tool call does not finish the turn: the same
 * session keeps its prompt request open, and the next HTTP request continues it.
 */
function createTextState() {
  return { atLineStart: true, indentColumns: 0, fence: null, inlineTicks: 0, line: "" }
}

function cloneTextState(state) {
  return {
    atLineStart: state.atLineStart,
    indentColumns: state.indentColumns,
    fence: state.fence ? { ch: state.fence.ch, len: state.fence.len } : null,
    inlineTicks: state.inlineTicks,
    line: state.line,
  }
}

function finalizeTextLine(state) {
  const line = state.line.endsWith("\r") ? state.line.slice(0, -1) : state.line
  state.line = ""
  if (state.fence) {
    const match = /^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(line)
    if (match && match[1][0] === state.fence.ch && match[1].length >= state.fence.len) {
      state.fence = null
      state.inlineTicks = 0
    }
    return
  }
  const opening = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line)
  if (opening && (opening[1][0] === "~" || !opening[2].includes("`"))) {
    state.fence = { ch: opening[1][0], len: opening[1].length }
    state.inlineTicks = 0
    return
  }
  let ticks = state.inlineTicks
  for (const run of line.matchAll(/`+/g)) {
    const count = run[0].length
    if (ticks === 0) ticks = count
    else if (ticks === count) ticks = 0
  }
  state.inlineTicks = ticks
}

function advanceTextChar(state, ch) {
  if (ch === "\n" || ch === "\r") {
    finalizeTextLine(state)
    state.atLineStart = true
    state.indentColumns = 0
    return
  }
  if (ch === " " || ch === "\t") {
    if (state.atLineStart) {
      state.indentColumns += ch === "\t" ? 4 - (state.indentColumns % 4) : 1
    }
    state.line += ch
    return
  }
  state.line += ch
  state.atLineStart = false
}

function advanceTextState(state, text) {
  for (const ch of text) advanceTextChar(state, ch)
}

function sameToolValue(a, b) {
  if (a === b) return true
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false
    return a.every((value, index) => sameToolValue(value, b[index]))
  }
  if (a && b && typeof a === "object" && typeof b === "object") {
    const keysA = Object.keys(a)
    const keysB = Object.keys(b)
    if (keysA.length !== keysB.length) return false
    return keysA.every((key) => Object.hasOwn(b, key) && sameToolValue(a[key], b[key]))
  }
  return false
}

function sameToolCall(call, eventCall) {
  return Boolean(call && eventCall && call.name === eventCall.name && sameToolValue(call.args ?? {}, eventCall.args ?? {}))
}

function anthropicStream(session, turn, body, msgId, signal, tools = safeNormalizeTools(body)) {
  turn.streaming = true
  const encoder = new TextEncoder()
  const content = []
  let blockIndex = 0
  let open = null
  let finished = false
  let pingTimer = null
  let abortHandler = null
  let emittedOutput = 0
  let emittedThinking = 0
  let textState = createTextState()
  let textBuffer = ""
  let readyDsml = null
  let emittedVisibleText = false
  const model = body.model

  const usage = () =>
    usageBlock(
      session.usage,
      estimateInputTokens(body),
      { output: Math.max(emittedOutput, 1), thinking: emittedThinking },
    )

  return new ReadableStream({
    async start(controller) {
      const send = (event, data) => controller.enqueue(encoder.encode(sseEvent(event, data)))

      const closeBlock = () => {
        if (!open) return
        if (open.type === "text") {
          content.push({ type: "text", text: open.text })
        } else {
          const signature = thinkingSignature(session.sessionId, open.text)
          send("content_block_delta", {
            type: "content_block_delta",
            index: blockIndex,
            delta: { type: "signature_delta", signature },
          })
          content.push({ type: "thinking", thinking: open.text, signature })
        }
        send("content_block_stop", { type: "content_block_stop", index: blockIndex })
        blockIndex++
        open = null
      }

      const emitDelta = (type, value) => {
        if (!value) return
        if (open?.type !== type) {
          closeBlock()
          send("content_block_start", {
            type: "content_block_start",
            index: blockIndex,
            content_block:
              type === "text"
                ? { type: "text", text: "" }
                : { type: "thinking", thinking: "" },
          })
          open = { type, text: "" }
        }
        open.text += value
        if (type === "text") emittedOutput += value.length
        else emittedThinking += value.length
        send("content_block_delta", {
          type: "content_block_delta",
          index: blockIndex,
          delta:
            type === "text"
              ? { type: "text_delta", text: value }
              : { type: "thinking_delta", thinking: value },
        })
      }

      const emitText = (value) => {
        if (!value) return
        if (/[^ \t\r\n]/.test(value)) emittedVisibleText = true
        emitDelta("text", value)
        advanceTextState(textState, value)
      }

      const emitFallbackText = (value, dropLegacyLead = false) => {
        if (!value) return
        let out = value
        // Before this change, a DSML-looking block with no tools declared had
        // its leading blank transport line dropped. Keep that one legacy case;
        // all real fallback text is preserved byte for byte.
        if (dropLegacyLead && tools.length === 0 && !emittedVisibleText) {
          const first = out.search(/[^ \t\r\n]/)
          if (first > 0) {
            const at = out.indexOf("<", first)
            if (at >= 0 && /^[ \t\r\n]*$/.test(out.slice(0, at)) && isDsmlStart(out.slice(at))) {
              out = out.slice(at)
            }
          }
        }
        emitText(out)
      }

      const emitToolUse = (call) => {
        closeBlock()
        send("content_block_start", {
          type: "content_block_start",
          index: blockIndex,
          content_block: { type: "tool_use", id: call.id, name: call.name, input: {} },
        })
        send("content_block_delta", {
          type: "content_block_delta",
          index: blockIndex,
          delta: { type: "input_json_delta", partial_json: JSON.stringify(call.args ?? {}) },
        })
        send("content_block_stop", { type: "content_block_stop", index: blockIndex })
        blockIndex++
        content.push({ type: "tool_use", id: call.id, name: call.name, input: call.args ?? {} })
      }

      const flushPendingAsText = (dropWhitespaceOnly = true) => {
        if (!textBuffer) {
          readyDsml = null
          return
        }
        const value = textBuffer
        textBuffer = ""
        readyDsml = null
        if (dropWhitespaceOnly && !/[^ \t\r\n]/.test(value)) {
          if (content.length > 0 || open) emitFallbackText(value, true)
          return
        }
        emitFallbackText(value, true)
      }

      const resolveBeforeMcpToolCall = (call) => {
        if (!textBuffer) {
          readyDsml = null
          return
        }
        if (/^[ \t\r\n]*$/.test(textBuffer)) {
          textBuffer = ""
          readyDsml = null
          return
        }
        // Only a standalone DSML block that resolves to exactly this same call
        // is a duplicate representation: drop it. Anything else stays text, so
        // a different call never deletes prose or a candidate example.
        if (readyDsml?.calls?.length === 1 && sameToolCall(readyDsml.calls[0], call)) {
          textBuffer = ""
          readyDsml = null
          return
        }
        const value = textBuffer
        textBuffer = ""
        readyDsml = null
        emitFallbackText(value, true)
      }

      const scanText = (final) => {
        for (;;) {
          if (!textBuffer) {
            readyDsml = null
            return null
          }
          const st = cloneTextState(textState)
          let i = 0
          let held = null
          let restart = false
          while (i < textBuffer.length) {
            const ch = textBuffer[i]
            if (ch === "<" && st.atLineStart && st.indentColumns < 4 && !st.fence && st.inlineTicks === 0) {
              const rest = textBuffer.slice(i)
              const info = dsmlRestInfo(rest)
              if (info) {
                if (info.kind === "partial") {
                  if (!final && dsmlSizeWithin(rest)) {
                    held = i
                    readyDsml = null
                    break
                  }
                  emitFallbackText(textBuffer, true)
                  textBuffer = ""
                  readyDsml = null
                  return null
                }
                // Gather a run of whitespace-separated, fully closed containers.
                // A run is converted only if every container validates; a
                // malformed closed candidate is emitted as text by itself and
                // scanning resumes after it.
                let cursor = i
                let chainCalls = []
                let chainEnd = i
                let failedEnd = null
                let incomplete = false
                let validChain = true
                for (;;) {
                  const parsed = readDsmlContainer(textBuffer, cursor, tools)
                  if (parsed.status === "incomplete") {
                    incomplete = true
                    break
                  }
                  if (parsed.status !== "valid") {
                    failedEnd = parsed.end ?? chainEnd
                    validChain = false
                    break
                  }
                  if (!dsmlSizeWithin(textBuffer.slice(i, parsed.end))) {
                    failedEnd = parsed.end
                    validChain = false
                    break
                  }
                  chainCalls.push(...parsed.calls)
                  chainEnd = parsed.end
                  let next = parsed.end
                  while (next < textBuffer.length && /\s/.test(textBuffer[next])) next++
                  if (next >= textBuffer.length) break
                  const separator = textBuffer.slice(chainEnd, next)
                  if (/[\r\n]/.test(separator) && trailingIndentColumns(separator) >= 4) {
                    // A later container indented like a Markdown code block makes
                    // the whole run trailing text, never a tool call.
                    failedEnd = chainEnd
                    validChain = false
                    break
                  }
                  const nextInfo = dsmlRestInfo(textBuffer.slice(next))
                  if (nextInfo?.kind === "container") {
                    cursor = next
                    continue
                  }
                  if (nextInfo?.kind === "partial") {
                    incomplete = true
                    break
                  }
                  // Trailing prose or non-DSML markup invalidates the whole run.
                  failedEnd = chainEnd
                  validChain = false
                  break
                }
                if (incomplete) {
                  if (!final && dsmlSizeWithin(rest)) {
                    held = i
                    readyDsml = null
                    break
                  }
                  emitFallbackText(textBuffer, true)
                  textBuffer = ""
                  readyDsml = null
                  return null
                }
                if (!validChain) {
                  const cut = failedEnd
                  emitFallbackText(textBuffer.slice(0, cut), true)
                  textBuffer = textBuffer.slice(cut)
                  readyDsml = null
                  restart = true
                  break
                }
                if (!final) {
                  held = i
                  readyDsml = { calls: chainCalls }
                  break
                }
                const before = textBuffer.slice(0, i)
                if (/[^ \t\r\n]/.test(before)) emitFallbackText(before)
                textBuffer = ""
                readyDsml = null
                return chainCalls
              }
            }
            advanceTextChar(st, ch)
            i++
          }
          if (restart) continue
          if (held !== null) {
            const before = textBuffer.slice(0, held)
            const safe = before.replace(/[ \t\r\n]+$/, "")
            const leadWs = before.slice(safe.length)
            if (safe) emitText(safe)
            textBuffer = leadWs + textBuffer.slice(held)
            return null
          }
          if (/^[ \t\r\n]*$/.test(textBuffer)) {
            if (final) {
              if (emittedVisibleText && textBuffer) emitText(textBuffer)
              textBuffer = ""
            }
            readyDsml = null
            return null
          }
          const trailing = /[ \t\r\n]+$/.exec(textBuffer)
          if (trailing) {
            const safe = textBuffer.slice(0, trailing.index)
            if (safe) emitText(safe)
            textBuffer = trailing[0]
            readyDsml = null
            return null
          }
          emitText(textBuffer)
          textBuffer = ""
          readyDsml = null
          return null
        }
      }

      const stop = (stopReason, final) => {
        closeBlock()
        send("message_delta", {
          type: "message_delta",
          delta: { stop_reason: stopReason, stop_sequence: null },
          usage: usage(),
        })
        send("message_stop", { type: "message_stop" })
        session.history = [...session.history, { role: "assistant", content }]
        if (final) turn.bridge.finishTurn(turn)
        turn.bridge.pool.release(session)
      }

      const detach = () => {
        finished = true
        turn.streaming = false
        if (pingTimer) clearInterval(pingTimer)
        pingTimer = null
        if (abortHandler) signal?.removeEventListener("abort", abortHandler)
        abortHandler = null
      }

      const abort = () => {
        if (finished) return
        detach()
        void turn.bridge.retireTurn(turn).catch(() => {})
        try {
          controller.error(signal?.reason ?? new Error("request aborted"))
        } catch {}
      }
      abortHandler = abort
      signal?.addEventListener("abort", abort, { once: true })
      if (signal?.aborted) return abort()

      try {
        send("message_start", {
          type: "message_start",
          message: {
            id: msgId,
            type: "message",
            role: "assistant",
            model,
            content: [],
            stop_reason: null,
            stop_sequence: null,
            usage: { input_tokens: 0, output_tokens: 0 },
          },
        })
        pingTimer = setInterval(() => {
          try {
            send("ping", { type: "ping" })
          } catch {}
        }, PING_INTERVAL_MS)

        for (;;) {
          if (finished) return
          const event = await session.next(envNumber("CODEBUDDY_BRIDGE_TURN_IDLE_MS", TURN_IDLE_TIMEOUT_MS), signal)
          if (finished) return
          if (!event) {
            // No output for the whole idle budget: the CLI is wedged.
            session.cancel()
            throw new Error("CodeBuddy produced no output for too long")
          }
          if (event.type === "text") {
            // CodeBuddy emits a whitespace-only text chunk (usually "\n\n")
            // before a tool call: either before the DSML markup the model
            // streams as text, or before a tool-call event. Hold pure-whitespace
            // chunks until real text arrives; drop them when DSML, a tool call
            // or the end of the turn comes first. Whitespace followed by real
            // prose is flushed so paragraph breaks survive. When tools are
            // declared, parse a complete standalone DSML block at a logical
            // line start (outside HTML/code/quote context) and emit structured
            // tool_use blocks with globally unique toolu_* IDs instead of
            // letting the gateway assign resetting call_text_%d IDs.
            const chunk = event.text ?? ""
            if (!chunk) continue
            textBuffer += chunk
            scanText(false)
            continue
          }
          if (event.type === "thinking") {
            if (textBuffer) {
              if (/[^ \t\r\n]/.test(textBuffer) || content.length > 0 || open) {
                flushPendingAsText(true)
              } else {
                textBuffer = ""
                readyDsml = null
              }
            }
            // CodeBuddy's thought stream, which is what makes the wait visible.
            //
            // A gateway in front of this plugin drops thinking blocks unless the
            // *client's own* request asked for thinking (`thinking.type` present
            // and not "disabled"). When the client did not ask, sending thinking
            // would be discarded and the user would see nothing while the model
            // works — the silence this bridge is meant to remove. In that case the
            // thought text goes out as the answer instead.
            const thinkingType = body.thinking?.type
            if (thinkingType === "disabled") continue
            const askedForThinking = thinkingType === "enabled" || thinkingType === "adaptive"
            if (askedForThinking) {
              // Older Magpie held untrusted reasoning until ordinary content
              // began. Only after a real thought arrives, emit one whitespace
              // text block to release that hold. Empty text/pings do not
              // release it. That workaround leaves a leading space block in
              // every assistant message, so it is off unless explicitly asked
              // for with CODEBUDDY_BRIDGE_THINKING_LEAD=1. Keep nonstream
              // responses and already-started answers unchanged.
              if (event.text && !open && content.length === 0 && body.stream !== false &&
                  process.env.CODEBUDDY_BRIDGE_THINKING_LEAD === "1") {
                emitText(STREAM_THINKING_LEAD)
                emittedOutput -= STREAM_THINKING_LEAD.length // not model output
              }
              emitDelta("thinking", event.text)
            } else emitText(event.text)
            continue
          }
          if (event.type === "usage") continue
          if (event.type === "builtin-tool") continue
          if (event.type === "tool-call") {
            const call = event.call
            if (call.clientSeen) continue
            resolveBeforeMcpToolCall(call)
            call.clientSeen = true
            emitToolUse(call)
            // The response ends while the prompt waits for a tool result. The
            // unfinished turn keeps its process reserved until it is continued.
            stop("tool_use", false)
            detach()
            turn.bridge.waitForTools(turn)
            controller.close()
            return
          }
          if (event.type === "turn-end") {
            const calls = scanText(true)
            if (textBuffer) {
              const rest = textBuffer
              textBuffer = ""
              readyDsml = null
              if (/[^ \t\r\n]/.test(rest)) emitFallbackText(rest, true)
            }
            if (calls?.length) {
              for (const call of calls) emitToolUse(call)
              stop("tool_use", true)
              detach()
              controller.close()
              return
            }
            const stopReason = STOP_REASON_MAP[event.stopReason] ?? "end_turn"
            stop(stopReason, true)
            detach()
            controller.close()
            return
          }
          if (event.type === "turn-error") {
            textBuffer = ""
            readyDsml = null
            closeBlock()
            send("error", {
              type: "error",
              error: { type: "api_error", message: String(event.error?.message ?? event.error) },
            })
            void turn.bridge.retireTurn(turn).catch(() => {})
            detach()
            controller.close()
            return
          }
        }
      } catch (error) {
        if (finished) return
        void turn.bridge.retireTurn(turn).catch(() => {})
        detach()
        try {
          closeBlock()
          send("error", {
            type: "error",
            error: { type: "api_error", message: String(error?.message ?? error) },
          })
          controller.close()
        } catch {
          try {
            controller.error(error)
          } catch {}
        }
      }
    },
    cancel() {
      if (finished) return
      abortHandler?.()
    },
  })
}

// ---- one turn ------------------------------------------------------------

/**
 * Start a turn on a session: send the prompt and let it stream into the queue.
 *
 * The prompt request is not awaited here; promptSession resolves in the
 * background and pushes turn-end or turn-error when it does.
 */
function trackPrompt(turn, promise) {
  turn.prompt = promise
  void promise.then(({ stopReason, partial }) => {
    if (turn.finished || turn.prompt !== promise) return
    // Commit history only after the stream consumes this marker. A queued late
    // tool-result prompt supersedes this marker, but not the original output.
    turn.session.push({ type: "turn-end", stopReason, partial })
  }).catch((error) => {
    if (turn.finished || turn.prompt !== promise) return
    turn.session.push({ type: "turn-error", error })
    void turn.bridge.retireTurn(turn).catch(() => {})
  })
}

function startTurn(session, convKey, body, { history, turn: lastMessage }, bridge) {
  const turn = {
    convKey,
    session,
    bridge,
    finished: false,
    streaming: false,
    toolTimer: null,
  }
  // Whatever the previous turn left behind belongs to it, not this one: a
  // turn-end the old stream never read would otherwise end this turn at once,
  // and its text would be replayed as if it were the answer to this request.
  //
  // A turn that ended in a tool call is the exception: CodeBuddy is still holding
  // its prompt open, and the events it produces when the result arrives belong to
  // that turn, not to this one. Such a turn is never replaced while it is open.
  session.events.length = 0
  session.turn = turn
  session.busy = true
  // Usage is per turn: CodeBuddy reports each internal model call, and the
  // accumulated counts must not carry over from the previous turn.
  session.usage = { input: 0, output: 0, reasoning: 0, cacheRead: 0, credits: 0, contextUsed: 0, contextSize: 0 }

  // CodeBuddy keeps the conversation in its own session, so only the first turn
  // of a process carries the transcript. A later turn on the same process sends
  // just the new message.
  const parts = []
  const fresh = !session.seenInstructions
  if (fresh) {
    const rendered = renderHistory(history)
    if (rendered) {
      parts.push({
        type: "text",
        text: `The following is the conversation so far, for context. Continue it as the assistant.\n\n${rendered}\n\n---\n\n`,
      })
    }
    const instruction = systemText(canonicalBody(body))
    if (instruction) {
      parts.push({ type: "text", text: `Instructions from the client:\n\n${instruction}\n\n---\n\n` })
    }
    session.seenInstructions = true
  }
  parts.push(...turnParts(lastMessage))
  if (!parts.length) parts.push({ type: "text", text: "" })

  trackPrompt(turn, promptSession(session, parts))
  return turn
}

/**
 * Continue a turn whose tool results just arrived: resolve the held MCP calls so
 * CodeBuddy carries on inside the same prompt, and stream what it produces next.
 */
function continueTurn(session, turn, results) {
  if (results.some(({ call }) => !call || call.session !== session || call.turn !== turn)) return false
  turn.bridge.resumeTurn(turn)
  const late = []
  for (const { block, call } of results) {
    const value = toolResultValue(block)
    call.delivered = true
    clearTimeout(call.deadline)
    if (!call.settled) {
      call.settled = true
      call.resolve(value)
    } else {
      late.push(`[the result of the tool call ${call.name} you asked for earlier]\n${value}\n[end of tool result]`)
    }
  }
  if (late.length) {
    // The placeholder may have finished the old prompt while nobody was reading.
    // Wait for it before the follow-up; its stale end must not truncate the real
    // result's reply. Only the final prompt in this chain emits turn-end.
    session.events = session.events.filter((event) => event.type !== "turn-end")
    trackPrompt(turn, turn.prompt.then(() => promptSession(session, [{ type: "text", text: late.join("\n\n") }])))
  }
  return true
}

/** A tool_result block as the text the model sees. */
function toolResultValue(block) {
  const content = block?.content
  if (typeof content === "string") return content
  if (!Array.isArray(content)) return ""
  const parts = []
  for (const part of content) {
    if (typeof part === "string") {
      parts.push(part)
      continue
    }
    if (part?.type === "text") {
      parts.push(String(part.text ?? ""))
      continue
    }
    if (part?.type === "image") parts.push("[an image was returned by the tool]")
  }
  const text = parts.join("\n")
  return block?.is_error ? `[the tool reported an error]\n${text}` : text
}

/** The tool_result blocks of a request whose last message is a tool round. */
function toolResultsOf(body, bridge) {
  const { turn } = splitRequest(canonicalBody(body))
  if (!turn || turn.role !== "user" || !Array.isArray(turn.content)) return []
  const results = []
  for (const block of turn.content) {
    if (block?.type !== "tool_result") continue
    const id = String(block.tool_use_id ?? "")
    // A result whose call this bridge already answered is not a live round: the
    // model has seen it, so the request is an ordinary turn, not a continuation.
    const call = bridge.heldCalls.get(id) ?? null
    if (call && call.delivered) {
      bridge.heldCalls.delete(id)
      continue
    }
    results.push({ block, call })
  }
  return results
}

// ---- the HTTP surface ----------------------------------------------------

function jsonError(status, message, code, extra) {
  return new Response(
    JSON.stringify({
      type: "error",
      error: {
        type: status === 400 ? "invalid_request_error" : "api_error",
        ...(code ? { code } : {}),
        message: String(message || "unknown error"),
        ...(extra ?? {}),
      },
    }),
    {
      status,
      headers: {
        "Content-Type": "application/json",
        // SDKs that honour this stop retrying a request that cannot succeed.
        ...([400, 401, 409].includes(status) ? { "x-should-retry": "false" } : {}),
      },
    },
  )
}

async function handleCountTokens(body) {
  return new Response(JSON.stringify({ input_tokens: estimateInputTokens(body) }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  })
}

/**
 * Answer one Anthropic Messages request.
 *
 * Three shapes arrive here: a new turn (send a prompt), the continuation of a
 * turn whose tools just ran (resolve them, keep streaming), and a request whose
 * history no longer matches the live session (start a fresh one).
 */
async function handleMessages(body, signal, bridge, authToken) {
  validateBody(body)
  const canonical = canonicalBody(body)

  // The model list of the account this request runs under, so a route that
  // picked an account resolves the model against that account's own catalog.
  const models = authToken ? await catalogFor(authToken, bridge.pool) : await currentCatalog({ pool: bridge.pool })
  const requested = String(body.model ?? "")
  const model = resolveModel(models, requested)
  const modelId = model?.id ?? (requested.includes("/") ? requested.split("/").pop() : requested)

  // The effort the client's picker selected, passed to CodeBuddy as `--effort`.
  const wantedEffort = requestedEffort(body)
  const levels = (model?.efforts ?? []).filter((level) => EFFORT_LEVELS.includes(level))
  const rank = EFFORT_LEVELS.indexOf(wantedEffort)
  const effort = wantedEffort && levels.length
    ? [...levels].sort((a, b) => Math.abs(EFFORT_LEVELS.indexOf(a) - rank) - Math.abs(EFFORT_LEVELS.indexOf(b) - rank)
        || EFFORT_LEVELS.indexOf(b) - EFFORT_LEVELS.indexOf(a))[0]
    : wantedEffort

  // One conversation per account: Magpie routes a request to an account, and a
  // CodeBuddy process runs under exactly one account's token. Sharing a process
  // across accounts would answer as the wrong one, so the account is part of the
  // key that finds a live session.
  //
  // The effort is part of the key too: CodeBuddy takes it when the process starts
  // and keeps it for its whole life, so a turn asked for at another level needs
  // its own process rather than the one running at the previous level.
  const normalized = { ...canonical, model: modelId }
  const tools = normalizeTools(normalized)
  // Native tools run inside the plugin host's cwd (not the client's project)
  // and never reach the client as tool_use. Keep them off unless explicitly asked.
  const allowNative = process.env.CODEBUDDY_BRIDGE_NATIVE_TOOLS === "1"
  const skipPermissions = process.env.CODEBUDDY_BRIDGE_SKIP_PERMISSIONS === "1"
  const cwd = process.cwd()
  const configuration = createHash("sha256").update(JSON.stringify({
    tools, allowNative, skipPermissions, cwd, cli: launchKey(), system: systemText(normalized),
  })).digest("hex")
  const account = accountKeyOf(authToken)
  const runKey = [account, modelId, effort || "-"].join("\u0000")
  const spareKey = [runKey, configuration].join("\u0000")
  const convKey = spareKey + "\u0000" + conversationKey(canonical)
  const msgId = "msg_" + randomBytes(12).toString("hex")
  const { history, turn: lastMessage } = splitRequest(normalized)
  const sameHistory = (session) => Array.isArray(session.history)
    && session.history.length === history.length && historyExtends(history, session.history)

  const live = bridge.pool.peek(convKey)
  const results = toolResultsOf(normalized, bridge)
  const foreign = results.filter(({ call }) => call && call.session !== live)
  if (foreign.length) {
    const owner = foreign[0].call.session
    const ownerKey = owner?.turn?.convKey
    // A client may load more tools while a tool call is running (pi's deferred
    // tool search does this). The held call still belongs to this turn, but its
    // process was launched with the old tool schema and cannot adopt the new
    // one. Retire that process and replay the transcript, including this tool
    // result, on a session started for the new configuration. Only account,
    // model and effort must still match; anything else stays a conflict.
    const resumable = foreign.every(({ call }) => call.session === owner)
      && results.every(({ call }) => !call || call.session === owner)
      && owner?.alive && owner.turn && !owner.turn.finished && !owner.turn.streaming
      && typeof ownerKey === "string"
      && ownerKey.split("\u0000").slice(0, 3).join("\u0000") === runKey
      && bridge.pool.peek(ownerKey) === owner
    if (!resumable) {
      return jsonError(409, "this tool result belongs to a different account, model, or tool configuration")
    }
    await bridge.retireTurn(owner.turn).catch(() => {})
    results.length = 0
  }

  // A tool round for a turn that is still open on a live session.
  //
  // This is checked before the history test: the request that carries a tool
  // result also carries the assistant turn that asked for it, so its history is
  // necessarily longer than what the session was left with. The held call is the
  // authority on whether it belongs here, not the transcript.
  if (results.length && live?.turn && !live.turn.finished) {
    if (live.turn.streaming || !sameHistory(live)) {
      return jsonError(409, "this tool result does not match the completed response history")
    }
    const ok = continueTurn(live, live.turn, results)
    if (!ok) return jsonError(409, "this tool result does not match the active CodeBuddy turn")
    live.busy = true
    live.history = [...history, lastMessage]
    return new Response(anthropicStream(live, live.turn, normalized, msgId, signal, tools), {
      status: 200,
      headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" },
    })
  }
  // Resolve and validate everything that can fail before claiming a process.
  // A missing CLI or invalid tool schema must not leave an idle session busy.
  // A pinned CODEBUDDY_PATH that is unusable throws rather than falling back to
  // another install, so the message says what is wrong instead of "not found".
  let launch
  try {
    launch = await launchOf()
  } catch (error) {
    return jsonError(503, `the configured CodeBuddy CLI could not be used: ${error?.message ?? error}`)
  }
  if (!launch) {
    return jsonError(
      503,
      "the codebuddy CLI was not found on this machine. Install it with `npm install -g @tencent-ai/codebuddy-code`, or set CODEBUDDY_PATH to the CLI entry.",
    )
  }

  const factory = async () => {
    const { bridge: toolBridge, attach } = bridge.toolBridgeFor()
    toolBridge.setTools(tools)
    await toolBridge.start()
    let session
    try {
      session = await openCodeBuddySession({
        launch,
        argv: codebuddyLaunchArgs({
          model: modelId,
          // The effort the picker selected. CodeBuddy takes it per process, so a
          // session started at another level is not reused (see the effort check
          // below).
          effort,
          sessionPersistence: false,
          // `default` leaves each decision to this bridge (see decidePermission);
          // `dontAsk` would make the CLI refuse its own DeferExecuteTool before
          // the client's tool is ever reached.
          permissionMode: "default",
          skipPermissions,
          tools: allowNative ? 'default' : '',
        }),
        cwd,
        env: childEnv(authToken),
        mcpServers: toolBridge.port ? [toolBridge.serverEntry] : [],
        startTimeoutMs: envNumber("CODEBUDDY_BRIDGE_START_TIMEOUT_MS", START_TIMEOUT_MS),
      })
    } catch (error) {
      await toolBridge.close().catch(() => {})
      throw error
    }
    // From here on, a tool call from this process finds its own session.
    attach(session)
    session.toolBridge = toolBridge
    // Client tools run on the client through DeferExecuteTool. Native tools run
    // in the plugin host's working directory, which need not be the client's
    // project, so they stay off unless CODEBUDDY_BRIDGE_NATIVE_TOOLS=1.
    session.setPermissionDecider((request) => decidePermission(request, { allowNative }))
    const stop = session.stop.bind(session)
    session.stop = async () => {
      await toolBridge.close().catch(() => {})
      await stop()
    }
    return session
  }

  let session
  const deadline = Date.now() + envNumber("CODEBUDDY_BRIDGE_QUEUE_MS", 300_000)
  try {
    for (;;) {
      if (signal?.aborted) throw new AcpCancelledError()
      const existing = bridge.pool.peek(convKey)
      try {
        const acquired = await bridge.pool.acquire({
          convKey, history, factory, spareKey,
          forceNew: Boolean(existing) && !sameHistory(existing),
        })
        session = acquired.session
        break
      } catch (error) {
        const current = bridge.pool.peek(convKey)
        if (error?.statusCode !== 503) throw error
        const remaining = deadline - Date.now()
        if (remaining <= 0) throw error
        // A response can finish (or another waiter retire it) between acquire's
        // rejection and this handler. Retry the claim instead of reporting busy.
        if (!current) {
          if (error.code === "conversation_busy") continue
          throw error
        }
        if (!current.busy && (!current.turn || current.turn.finished)) continue
        const waited = await bridge.pool.awaitTurn(convKey, remaining, signal)
        if (signal?.aborted) {
          if (waited) bridge.pool.release(waited)
          throw new AcpCancelledError()
        }
        if (!waited) {
          if (Date.now() >= deadline) throw Object.assign(new Error("CodeBuddy is still answering an earlier request for this conversation; try again"), { statusCode: 503 })
          // Another queued request may have retired the old process to replay its
          // own history. Join acquisition again rather than treating that as timeout.
          continue
        }
        // The previous stream has now committed its assistant message. Compare
        // again: a retry with older history must replay on a fresh process.
        if (sameHistory(waited)) {
          session = waited
          break
        }
        bridge.pool.release(waited)
      }
    }
  } catch (error) {
    if (error instanceof AcpCancelledError) throw error
    return jsonError(error?.statusCode ?? 502, error?.message ?? "unable to start CodeBuddy")
  }

  // Keep the request transcript before starting: stop() below commits the exact
  // assistant content delivered by this stream, including tool-use responses.
  session.history = [...history, lastMessage]
  try {
    startTurn(session, convKey, normalized, { history, turn: lastMessage }, bridge)
  } catch (error) {
    await bridge.retireTurn(session.turn).catch(() => {})
    throw error
  }
  void bridge.pool.prewarm(factory, spareKey)

  // A turn that fails before producing anything (a refused account, say) must
  // answer with a real HTTP status, which a stream that has already started
  // cannot do. Give it a short window to report that failure, then stream.
  //
  // The window must stay short: while it runs the client has received nothing at
  // all, and an agent shows that as its own spinner with no progress. A refused
  // account answers at once, so a couple of seconds is enough to catch it.
  try {
    const first = await session.peekNext(envNumber("CODEBUDDY_BRIDGE_FIRST_EVENT_MS", 2500), signal)
    if (first?.type === "turn-error") {
      await bridge.retireTurn(session.turn).catch(() => {})
      const error = first.error
      const status = error?.status === 401 || error?.status === 403 ? 401 : error?.status || 502
      const message = status === 401
        ? "CodeBuddy rejected the account. Sign in to this account again in Magpie's Providers page."
        : String(error?.message ?? error ?? "CodeBuddy request failed")
      return jsonError(status, message)
    }
  } catch (error) {
    await bridge.retireTurn(session.turn).catch(() => {})
    if (signal?.aborted) throw new AcpCancelledError()
    throw error
  }

  return new Response(anthropicStream(session, session.turn, normalized, msgId, signal, tools), {
    status: 200,
    headers: { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" },
  })
}

/** A non-streaming request answered from the stream. */
async function collectJson(stream) {
  const reader = stream.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  const content = []
  const usage = { input_tokens: 0, output_tokens: 0 }
  let stopReason = null
  let model = ""
  let id = ""
  let index = -1
  const blocks = new Map()
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      for (;;) {
        const split = buffer.indexOf("\n\n")
        if (split < 0) break
        const raw = buffer.slice(0, split)
        buffer = buffer.slice(split + 2)
        const line = raw.split("\n").find((entry) => entry.startsWith("data: "))
        if (!line) continue
        let event
        try {
          event = JSON.parse(line.slice(6))
        } catch {
          continue
        }
        if (event.type === "message_start") {
          id = event.message?.id ?? id
          model = event.message?.model ?? model
        } else if (event.type === "content_block_start") {
          index = event.index
          blocks.set(index, { ...event.content_block })
        } else if (event.type === "content_block_delta") {
          const block = blocks.get(event.index)
          if (!block) continue
          const delta = event.delta ?? {}
          if (delta.type === "text_delta") block.text = (block.text ?? "") + delta.text
          else if (delta.type === "thinking_delta") block.thinking = (block.thinking ?? "") + delta.thinking
          else if (delta.type === "signature_delta") block.signature = delta.signature
          else if (delta.type === "input_json_delta") block.__json = (block.__json ?? "") + delta.partial_json
        } else if (event.type === "content_block_stop") {
          const block = blocks.get(index)
          if (block?.__json) {
            try {
              block.input = JSON.parse(block.__json)
            } catch {
              block.input = {}
            }
            delete block.__json
          }
        } else if (event.type === "message_delta") {
          stopReason = event.delta?.stop_reason ?? stopReason
          if (event.usage) Object.assign(usage, event.usage)
        } else if (event.type === "error") {
          throw new Error(event.error?.message ?? "CodeBuddy request failed")
        }
      }
    }
  } finally {
    reader.releaseLock()
  }
  for (const block of blocks.values()) {
    delete block.__json
    content.push(block)
  }
  return {
    id,
    type: "message",
    role: "assistant",
    model,
    content,
    stop_reason: stopReason ?? "end_turn",
    stop_sequence: null,
    usage,
  }
}

// ---- the plugin ----------------------------------------------------------

export const CodeBuddyCliPlugin = async () => {
  const bridge = new Bridge()
  const signIn = new CodeBuddySignIn()

  // The token each account's requests run under. Magpie scopes every call to one
  // account and hands the loader that account's credential; `getAuth()` reads it
  // again per call, so an account switched or renewed mid-conversation is picked
  // up without a restart.
  const tokenOf = async (getAuth) => {
    if (typeof getAuth === "function") {
      try {
        const auth = await getAuth()
        const stored = validToken(auth?.access ?? auth?.key)
        if (stored) return stored
      } catch {
        // A scoped account must never turn into the machine's default identity.
      }
      throw Object.assign(new Error("cannot read this CodeBuddy account's authorization; sign in to this account again"), { statusCode: 401 })
    }
    return readToken()
  }

  return {
    config: async (config) => {
      config.provider ??= {}
      config.provider[PROVIDER_ID] ??= {}
      Object.assign(config.provider[PROVIDER_ID], { name: BRAND.name, npm: NPM_ANTHROPIC, api: VIRTUAL_BASE })
    },
    auth: {
      provider: PROVIDER_ID,
      icon: BRAND.icon,
      // Several accounts, one per CodeBuddy sign-in: Magpie keeps each under its
      // own key and routes across them (smart, order, rotate, …). Not `single`.
      methods: [
        {
          type: "oauth",
          label: "Sign in with CodeBuddy",
          // The browser sign-in CodeBuddy's own CLI and desktop app use. Each
          // completed sign-in becomes another account.
          authorize: async () => {
            const started = await signIn.start().catch((error) => {
              throw error instanceof SignInError ? error : new SignInError(String(error?.message ?? error))
            })
            return {
              url: started.url,
              instructions:
                "Sign in to CodeBuddy in the browser that opens. This page keeps waiting; nothing needs to be pasted.",
              method: "auto",
              callback: async () => {
                // Magpie calls this once and waits; poll until CodeBuddy hands
                // over the account's token or the flow expires.
                const deadline = Date.now() + started.expiresIn * 1000
                for (;;) {
                  const got = await signIn.poll(started.state)
                  if (got) {
                    const { token, identity } = got
                    // Bind the verified origin this token was issued by to the
                    // stored credential. The account, not the current global
                    // settings, decides where its credential may be used.
                    const origin = normalizeAuthOrigin(got.origin ?? started.origin)
                    // Magpie stores this as the account's credential. The token
                    // is the account; the id and name are how Magpie tells two
                    // accounts apart and labels them.
                    return {
                      type: "success",
                      access: token,
                      refresh: "",
                      expires: identity.expires,
                      ...(identity.uid ? { uid: identity.uid } : {}),
                      ...(identity.name ? { accountId: identity.name } : {}),
                      ...(origin ? { origin } : {}),
                      ...(identity.email || origin
                        ? {
                            metadata: {
                              ...(identity.email ? { email: identity.email } : {}),
                              ...(origin ? { origin } : {}),
                            },
                          }
                        : {}),
                    }
                  }
                  if (Date.now() >= deadline) {
                    signIn.cancel(started.state)
                    return { type: "failed", error: "the CodeBuddy sign-in expired; start it again" }
                  }
                  await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_S * 1000))
                }
              },
            }
          },
        },
        {
          // A token copied from a CodeBuddy session, for an account the browser
          // flow cannot reach (an enterprise deployment, a headless machine).
          type: "api",
          label: "Paste an access token",
          placeholder: "eyJhbGciOi…",
          async authorize(inputs) {
            const token = validToken(inputs?.key ?? inputs?.token ?? inputs?.accessToken)
            if (!token) return { type: "failed", error: "that is not a CodeBuddy access token" }
            const identity = tokenIdentity(token)
            return {
              type: "success",
              key: token,
              ...(identity.uid || identity.name ? { metadata: { uid: identity.uid, name: identity.name, email: identity.email } } : {}),
            }
          },
        },
      ],
      // Magpie scopes this callback to the account being refreshed. Never fall
      // back to the machine's login when a configured account lacks credentials.
      async usage(getAuth) {
        try {
          if (typeof getAuth !== "function") return creditUsage(readToken(), {})
          const auth = await getAuth()
          const token = validToken(auth?.access ?? auth?.key)
          return creditUsage(token, {
            uid: auth?.uid ?? auth?.metadata?.uid,
            origin: credentialOrigin(auth),
          })
        } catch {
          return { error: "无法读取此 CodeBuddy 账号的授权，请重新授权。", signIn: "kept" }
        }
      },
      loader: async (getAuth) => ({
        baseURL: VIRTUAL_BASE,
        apiKey: "codebuddy-cli",
        fetch: async (input, init = {}) => {
          const url =
            typeof input === "string"
              ? input
              : input instanceof URL
                ? input.href
                : input?.url ?? String(input)
          const rawBody =
            typeof init.body === "string"
              ? init.body
              : init.body
                ? new TextDecoder().decode(init.body)
                : typeof input?.text === "function"
                  ? await input.text()
                  : ""
          let body
          try {
            body = rawBody ? JSON.parse(rawBody) : {}
          } catch {
            return jsonError(400, "the request body is not valid JSON")
          }
          if (/\/count[_-]tokens(?:$|[/?#])/i.test(url)) {
            if (!Array.isArray(body?.messages)) return jsonError(400, "invalid count_tokens request")
            return handleCountTokens(body)
          }
          // This request's account, read per call: the same loader serves every
          // account, and Magpie routes between them.
          try {
            const token = await tokenOf(getAuth)
            const response = await handleMessages(body, init.signal, bridge, token)
            if (body.stream === false && response.ok) {
              return new Response(JSON.stringify(await collectJson(response.body)), {
                status: 200,
                headers: { "Content-Type": "application/json" },
              })
            }
            return response
          } catch (error) {
            if (error instanceof UnsupportedContent) return jsonError(400, error.message)
            if (error instanceof AcpCancelledError) return jsonError(499, "the request was cancelled")
            if (error instanceof AcpTurnError) {
              const status = error.status === 401 || error.status === 403 ? 401 : error.status || 502
              const message =
                status === 401
                  ? "CodeBuddy rejected this account. Sign in to it again from Magpie's Providers page, or run `codebuddy` in a terminal and use /login."
                  : error.message
              return jsonError(status, message)
            }
            return jsonError(error?.statusCode ?? 502, error?.message ?? "CodeBuddy request failed")
          }
        },
      }),
    },
    provider: {
      id: PROVIDER_ID,
      npm: NPM_ANTHROPIC,
      // Magpie asks this once per account with that account's credential, so the
      // list is what the account can actually serve.
      models: async (_provider, context = {}) => {
        const token = validToken(context?.auth?.access ?? context?.auth?.key)
        if (context.auth != null && !token) throw new Error("this CodeBuddy account has no valid authorization")
        const models = token ? await catalogFor(token, bridge.pool) : await currentCatalog({ wait: true, pool: bridge.pool })
        const out = {}
        for (const model of models) {
          out[model.id] = {
            id: model.id,
            name: model.name,
            npm: NPM_ANTHROPIC,
            api: { id: model.id, url: VIRTUAL_BASE, npm: NPM_ANTHROPIC },
            limit: {
              context: model.context ?? 128000,
              // Anthropic clients share this allowance between thought and text.
              // 8192 clips DSH's high budget (16384) to 7168, which Magpie reads
              // as medium. ACP has no max_tokens knob; avoid inventing that cap.
              output: model.output ?? (model.reasoning ? 32768 : 8192),
            },
            capabilities: {
              ...(model.images ? { attachment: true, input: { text: true, image: true }, output: { text: true } } : {}),
              ...(model.reasoning ? { reasoning: true } : {}),
            },
            ...(model.reasoning && model.efforts?.length
              ? {
                  variants: Object.fromEntries(
                    // The variant carries the effort as `reasoningEffort`, which is
                    // how magpie tells the provider what the picker selected; an
                    // empty settings object would select nothing.
                    model.efforts.map((effort) => [effort, { reasoningEffort: effort }]),
                  ),
                }
              : {}),
          }
        }
        return out
      },
    },
    // Magpie's own hook; OpenCode ignores it.
    usage: async () => ({
      provider: PROVIDER_ID,
      ...(catalogError ? { error: catalogError } : {}),
    }),
    dispose: async () => {
      signIn.cancel()
      await bridge.close()
    },
  }
}

export default { id: PROVIDER_ID, server: CodeBuddyCliPlugin }

// Kept for the tests, which drive the same translation the plugin does.
export const _internal = {
  PROVIDER_ID,
  VIRTUAL_BASE,
  childEnv,
  modelsFromSession,
  resolveModel,
  handleMessages,
  anthropicStream,
  toolResultsOf,
  toolResultValue,
  startTurn,
  continueTurn,
  fallbackCatalog,
}
