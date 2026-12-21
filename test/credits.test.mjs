import { test } from 'node:test'
import assert from 'node:assert/strict'
import { creditUsage } from '../credits.mjs'
import { CodeBuddyCliPlugin } from '../index.mjs'

const now = Date.parse('2026-11-10T12:00:00Z')
const PUBLIC = 'https://www.codebuddy.cn'
const ENDPOINT = 'https://www.codebuddy.cn/v2/billing/meter/get-user-resource'
const token = name => `e30.${Buffer.from(JSON.stringify({ sub: name, nickname: name })).toString('base64url')}.sig`
const grant = (size, left, extra = {}) => ({ CycleCapacitySizePrecise: String(size), CycleCapacityRemainPrecise: String(left), CapacityUnit: 'credits', ...extra })
const response = (Accounts, TotalCount = Accounts.length) => new Response(JSON.stringify({ code: 0, data: { Response: { Data: { Accounts, TotalCount } } } }))

test('credit meter preserves precision, sums separate grants and ignores expired/future packages', async () => {
  let calls = 0
  const usage = await creditUsage(token('A'), { now, origin: PUBLIC, fetch: async (url, init) => {
    calls++
    assert.equal(url, 'https://www.codebuddy.cn/v2/billing/meter/get-user-resource')
    assert.equal(init.headers['X-User-Id'], 'A')
    assert.equal(init.headers.Authorization, `Bearer ${token('A')}`)
    assert.equal(init.redirect, 'error')
    const body = JSON.parse(init.body)
    assert.equal(body.PackageEndTimeRangeBegin, '2026-11-10 20:00:00')
    return response([
      grant(100, '30.74000131', { CapacityRemain: 30, ResourceId: 'one', PackageCode: 'same', DeductionEndTime: now + 86400000 }),
      grant(100, 100, { ResourceId: 'two', PackageCode: 'same' }),
      grant(50, 50, { DeductionEndTime: now - 1 }),
      grant(60, 60, { DeductionStartTime: now + 1 }),
    ])
  } })
  assert.equal(calls, 1)
  const w = usage.windows[0]
  assert.equal(w.limit, 200)
  assert.equal(w.amount, 69.25999869)
  assert.equal(w.display, '剩余 130.74 / 200 点')
  assert.equal(w.runsOutAt, '2026-11-11T12:00:00.000Z')
  assert.equal(usage.user, 'A')
})

test('all credit pages are read before publishing a balance', async () => {
  const pages = []
  const usage = await creditUsage(token('A'), { now, origin: PUBLIC, fetch: async (_, init) => {
    const page = JSON.parse(init.body).PageNumber
    pages.push(page)
    return response(page === 1 ? Array.from({length:100}, (_,i) => grant(10, 1, {ResourceId:`r${i}`})) : [grant(10, 2, {ResourceId:'last'})], 101)
  } })
  assert.deepEqual(pages, [1, 2])
  assert.equal(usage.windows[0].limit, 1010)
  assert.equal(usage.windows[0].amount, 908)
})

test('missing data and incomplete or repeated pages do not masquerade as zero balance', async () => {
  for (const fetch of [
    async () => response([]),
    async () => response([grant(10, 5)], 2),
    async () => response([grant(10, 11)]),
    async () => response([{CapacitySize:10}]),
    async () => response([grant(10, 1, { CapacityUnit:'tokens' })]),
    async () => response(Array.from({length:100}, (_,i)=>grant(10, 1, { ResourceId:`r${i}` })), 101),
  ]) {
    let calls = 0
    const usage = await creditUsage(token('A'), { now, origin: PUBLIC, fetch: async (...args) => {
      calls++
      return fetch(...args)
    } })
    assert.ok(usage.error)
    assert.notEqual(calls, 0, 'the simulated meter must actually be reached')
    assert.doesNotMatch(usage.error, /暂不支持积分查询/)
    assert.equal(usage.windows, undefined)
  }
  let emptyCalls = 0
  const empty = await creditUsage(token('A'), { now, origin: PUBLIC, fetch:async()=>{ emptyCalls++; return response([grant(100,0)]) } })
  assert.equal(emptyCalls, 1)
  assert.equal(empty.windows[0].used, 100, 'an explicit zero remainder is valid')
})

test('authentication and transport errors retain the account and do not expose upstream content', async () => {
  for (const fetch of [
    async () => new Response('SECRET', { status:401 }),
    async () => new Response('SECRET', { status:500 }),
    async () => { throw new Error('SECRET') },
    async () => new Response(JSON.stringify({code:123, message:'SECRET'})),
  ]) {
    let calls = 0
    const usage = await creditUsage(token('A'), { now, origin: PUBLIC, fetch: async (...args) => {
      calls++
      return fetch(...args)
    } })
    assert.equal(calls, 1, 'the simulated error must actually be reached')
    assert.ok(usage.error)
    assert.doesNotMatch(usage.error, /暂不支持积分查询/)
    assert.equal(usage.signIn, 'kept')
    assert.doesNotMatch(JSON.stringify(usage), /SECRET/)
    assert.equal(usage.windows, undefined)
  }
})

test('concurrent account refreshes use only their own scoped credentials', async t => {
  const original = globalThis.fetch
  const seen = []
  const targets = []
  globalThis.fetch = async (url, init) => {
    targets.push(String(url))
    seen.push(init.headers['X-User-Id'])
    const isA = init.headers.Authorization === `Bearer ${token('A')}`
    return response([grant(100, isA ? 25 : 75)])
  }
  const hooks = await CodeBuddyCliPlugin()
  t.after(async () => { globalThis.fetch = original; await hooks.dispose() })
  const [a,b] = await Promise.all([
    hooks.auth.usage(async()=>({type:'oauth',access:token('A'),metadata:{origin:PUBLIC}})),
    hooks.auth.usage(async()=>({type:'api',key:token('B'),origin:PUBLIC})),
  ])
  assert.equal(a.windows[0].amount,75)
  assert.equal(b.windows[0].amount,25)
  assert.deepEqual(new Set(seen),new Set(['A','B']))
  assert.deepEqual(new Set(targets),new Set([ENDPOINT]))
  const missing = await hooks.auth.usage(async()=>undefined)
  const failed = await hooks.auth.usage(async()=>{throw new Error('SECRET')})
  assert.ok(missing.error && failed.error)
  assert.equal(seen.length, 2, 'a broken scoped account must never fall back to machine credentials')
})


test('unverified and enterprise credentials never reach the public meter, and redirects are refused', async () => {
  let calls = 0
  for (const origin of [undefined, '', 'https://custom.invalid', 'http://www.codebuddy.cn', 'https://user@www.codebuddy.cn', 'https://www.codebuddy.cn.evil.invalid']) {
    const usage = await creditUsage(token('A'), { now, origin, fetch: async () => { calls++; return response([grant(10, 5)]) } })
    assert.match(usage.error, /暂不支持积分查询/, String(origin))
    assert.equal(usage.windows, undefined)
    assert.equal(usage.signIn, 'kept')
  }
  assert.equal(calls, 0, 'no request may use a credential without a confirmed public origin')

  let initSeen
  const redirected = await creditUsage(token('A'), {
    now, origin: PUBLIC,
    fetch: async (url, init) => {
      initSeen = init
      assert.equal(url, ENDPOINT)
      return { ok: true, status: 200, redirected: true, url: 'https://elsewhere.invalid/', body: null }
    },
  })
  assert.ok(redirected.error)
  assert.equal(redirected.windows, undefined)
  assert.equal(initSeen.redirect, 'error')
  assert.equal(initSeen.headers.Authorization, `Bearer ${token('A')}`)
  assert.equal(initSeen.headers['X-User-Id'], 'A')
})

test('sign-in origin stays bound to each account across switching and restart', async t => {
  const originalFetch = globalThis.fetch
  const oldOrigin = process.env.CODEBUDDY_AUTH_ORIGIN
  const oldPlatform = process.env.CODEBUDDY_AUTH_PLATFORM
  const tokenA = token('PublicA')
  const tokenB = token('EnterpriseB')
  const log = []
  const tokens = new Map([[PUBLIC, tokenA], ['https://custom.invalid', tokenB]])
  const json = (body) => new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
  globalThis.fetch = async (url, init = {}) => {
    const target = String(url)
    log.push({
      url: target,
      method: init.method ?? 'GET',
      authorization: init.headers?.Authorization,
      xUserId: init.headers?.['X-User-Id'],
      redirect: init.redirect,
    })
    const origin = new URL(target).origin
    if (target.includes('/v2/plugin/auth/state')) {
      return json({ code: 0, data: { state: 'state-test' } })
    }
    if (target.includes('/v2/plugin/auth/token')) {
      return json({ code: 0, data: { accessToken: tokens.get(origin) } })
    }
    if (target.includes('/v2/plugin/accounts')) {
      const enterprise = origin === 'https://custom.invalid'
      return json({ code: 0, data: { accounts: [{
        uid: enterprise ? 'B' : 'A', nickname: enterprise ? 'Enterprise B' : 'Public A',
        email: enterprise ? 'b@example.test' : 'a@example.test', lastLogin: true,
      }] } })
    }
    if (target === ENDPOINT) {
      const isA = init.headers?.Authorization === `Bearer ${tokenA}`
      if (!isA) return json({ code: 0, data: { Response: { Data: { Accounts: [grant(100, 75)], TotalCount: 1 } } } })
      return json({ code: 0, data: { Response: { Data: { Accounts: [grant(100, 25)], TotalCount: 1 } } } })
    }
    return new Response('{}', { status: 404 })
  }
  const signIn = async (origin) => {
    process.env.CODEBUDDY_AUTH_ORIGIN = origin
    process.env.CODEBUDDY_AUTH_PLATFORM = 'CLI'
    const { CodeBuddyCliPlugin } = await import('../index.mjs')
    const hooks = await CodeBuddyCliPlugin()
    try {
      const flow = await hooks.auth.methods[0].authorize()
      assert.ok(flow.url.startsWith(origin + '/login'))
      assert.match(flow.url, /platform=CLI/)
      const auth = await flow.callback()
      assert.equal(auth.type, 'success')
      assert.equal(auth.origin, origin)
      assert.equal(auth.metadata.origin, origin)
      return auth
    } finally {
      await hooks.dispose()
    }
  }
  t.after(() => {
    globalThis.fetch = originalFetch
    if (oldOrigin === undefined) delete process.env.CODEBUDDY_AUTH_ORIGIN
    else process.env.CODEBUDDY_AUTH_ORIGIN = oldOrigin
    if (oldPlatform === undefined) delete process.env.CODEBUDDY_AUTH_PLATFORM
    else process.env.CODEBUDDY_AUTH_PLATFORM = oldPlatform
  })

  try {
    const authA = await signIn(PUBLIC)
    const authB = await signIn('https://custom.invalid')
    assert.equal(authA.uid, 'A')
    assert.equal(authB.uid, 'B')
    const enterpriseSignIns = log.filter((entry) => entry.url.startsWith('https://custom.invalid/v2/plugin/'))
    assert.ok(enterpriseSignIns.length >= 3, 'enterprise sign-in calls stay on the enterprise origin')
    assert.ok(enterpriseSignIns.every((entry) => !entry.url.includes('codebuddy.cn')))

    // Restart with a different current global configuration: an existing
    // account's stored origin still decides where its credential can go.
    process.env.CODEBUDDY_AUTH_ORIGIN = 'https://custom.invalid'
    const restarted = await CodeBuddyCliPlugin()
    t.after(async () => { await restarted.dispose() })
    log.length = 0

    const a1 = await restarted.auth.usage(async () => authA)
    const b1 = await restarted.auth.usage(async () => authB)
    const a2 = await restarted.auth.usage(async () => authA)
    assert.equal(a1.windows[0].amount, 75)
    assert.equal(a2.windows[0].amount, 75)
    assert.match(b1.error, /暂不支持积分查询/)
    assert.equal(b1.windows, undefined)

    const billing = log.filter((entry) => entry.url === ENDPOINT)
    assert.equal(billing.length, 2, 'only the confirmed public account reached the public meter')
    assert.ok(log.every((entry) => !entry.url.includes('custom.invalid/v2/billing')), 'no billing call to the enterprise origin')
    for (const entry of billing) {
      assert.equal(entry.method, 'POST')
      assert.equal(entry.authorization, `Bearer ${tokenA}`)
      assert.equal(entry.xUserId, 'A')
      assert.equal(entry.redirect, 'error')
    }

    // Legacy credentials and conflicting/corrupt origin metadata are unconfirmed.
    const legacy = await restarted.auth.usage(async () => ({ type: 'oauth', access: token('Legacy'), uid: 'Legacy' }))
    assert.match(legacy.error, /暂不支持积分查询/)
    const conflict = await restarted.auth.usage(async () => ({
      type: 'oauth', access: token('C'), uid: 'C',
      origin: PUBLIC, metadata: { origin: 'https://custom.invalid' },
    }))
    assert.match(conflict.error, /暂不支持积分查询/)
    assert.equal(log.filter((entry) => entry.url === ENDPOINT).length, 2, 'unconfirmed credentials never reached the meter')
  } finally {
    globalThis.fetch = originalFetch
  }
})
