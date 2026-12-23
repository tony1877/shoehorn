import { executeToolFixture } from '@deepseek-ai/dsh-tool-testkit'
import { describe, expect, it, onTestFinished } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { AttachmentId } from '@deepseek-ai/dsh-attachment'
import { brandString } from '@deepseek-ai/dsh-brand'
import type { ToolCallId } from '@deepseek-ai/dsh-llm/types'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import type { ContextFormed } from '@deepseek-ai/dsh-llm'
import type { SessionId, SessionEvent } from '@deepseek-ai/dsh-session'
import { defineContentToolFixture } from '@deepseek-ai/dsh-tool-testkit'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { ToolExecutionResult } from '@deepseek-ai/dsh-tools'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import { mountAgentLoopTestDependencies } from '@deepseek-ai/dsh-agent-loop-testkit'
import * as RepeatToolGuard from '@deepseek-ai/dsh-repeat-tool-reminder'
import type { Config } from '@deepseek-ai/dsh-repeat-tool-reminder'
import { MockAdapter, textResponse, toolCallResponse } from '../../../core/agent-loop/tests/mock-adapter.ts'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'test': { kind: 'test' } & ContextFormed
  }
}

const testToolSignal = new AbortController().signal

it('reminds across changing investigation calls and resets on successful configured tools', async () => {
  const ctx = await harness({ thresholds: [99], investigationThresholds: [2], investigationResetTools: ['other'] })
  const adapter = new MockAdapter([
    toolCallResponse('c1', 'probe', { q: 'one' }),
    toolCallResponse('c2', 'probe', { q: 'two' }),
    toolCallResponse('c3', 'other', {}),
    toolCallResponse('c4', 'probe', { q: 'three' }),
    toolCallResponse('c5', 'probe', { q: 'four' }),
    textResponse('done'),
  ])
  ctx.llm.registerAdapter(['mock'], adapter)
  const agent = await ctx.agentLoop.create(brandString<SessionId>('investigation'), { provider: 'mock', model: 'mock' })
  agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
  await waitForIdle(ctx, agent)
  expect(reminders(agent).map(item => item.text)).toMatchInlineSnapshot(`
    [
      "You have made 2 tool calls without the task visibly advancing. Step back before the next call: list the approaches you have tried and why each failed, and name the standard, well-documented way this problem is normally solved. If you have not tried that way, switch to it now instead of going deeper into the current approach. Do not repeat an approach you have already ruled out. You have been at this for a long time: unless the next step is clearly the standard fix, stop, report what you tried and what is blocking you, and ask the user how to proceed.",
      "You have made 2 tool calls without the task visibly advancing. Step back before the next call: list the approaches you have tried and why each failed, and name the standard, well-documented way this problem is normally solved. If you have not tried that way, switch to it now instead of going deeper into the current approach. Do not repeat an approach you have already ruled out. You have been at this for a long time: unless the next step is clearly the standard fix, stop, report what you tried and what is blocking you, and ask the user how to proceed.",
    ]
  `)
})

it('blockAt replaces the result of an identical call that keeps returning the identical result', async () => {
  const ctx = await harness({ thresholds: [99], blockAt: 3 })
  const adapter = new MockAdapter([
    toolCallResponse('c1', 'probe', { q: 'same' }),
    toolCallResponse('c2', 'probe', { q: 'same' }),
    toolCallResponse('c3', 'probe', { q: 'same' }),
    textResponse('done'),
  ])
  ctx.llm.registerAdapter(['mock'], adapter)
  const agent = await ctx.agentLoop.create(brandString<SessionId>('block'), { provider: 'mock', model: 'mock' })
  agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
  await waitForIdle(ctx, agent)
  const results = agent.session.snapshotEvents()
    .filter((e): e is SessionEvent<'tool/result'> => e.type === 'tool/result')
    .map(e => e.data.message.content.map(block => block.type === 'text' ? block.text : '').join(''))
  expect(results.slice(0, 2)).toEqual(['ok', 'ok'])
  expect(results[2]).toMatch(/^Blocked: this probe call is identical to the previous 2/)
  // The block concludes the turn, so the scripted follow-up reply is never requested.
  expect(adapter.requests).toHaveLength(3)
})

it('blockAt catches identical call+result filler repeated across interleaved tools', async () => {
  const ctx = await harness({ thresholds: [99], blockAt: 4 })
  const adapter = new MockAdapter([
    toolCallResponse('c1', 'probe', { q: 'same' }),
    toolCallResponse('c2', 'other', {}),
    toolCallResponse('c3', 'probe', { q: 'same' }),
    toolCallResponse('c4', 'other', {}),
    toolCallResponse('c5', 'probe', { q: 'same' }),
    toolCallResponse('c6', 'other', {}),
    toolCallResponse('c7', 'probe', { q: 'same' }), // 4th probe within the window → block
    textResponse('done'),
  ])
  ctx.llm.registerAdapter(['mock'], adapter)
  const agent = await ctx.agentLoop.create(brandString<SessionId>('interleaved-block'), { provider: 'mock', model: 'mock' })
  agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
  await waitForIdle(ctx, agent)
  const results = agent.session.snapshotEvents()
    .filter((e): e is SessionEvent<'tool/result'> => e.type === 'tool/result')
    .map(e => e.data.message.content.map(block => block.type === 'text' ? block.text : '').join(''))
  expect(results).toHaveLength(7)
  expect(results.slice(0, 6)).toEqual(['ok', 'ok', 'ok', 'ok', 'ok', 'ok'])
  expect(results[6]).toMatch(/^Blocked: this probe call is identical to the previous 3/)
  expect(adapter.requests).toHaveLength(7)
})

it('does not block repeated calls whose result keeps changing (legitimate polling)', async () => {
  const ctx = await harness({ thresholds: [99], blockAt: 3 })
  let n = 0
  ctx.tools.register(defineContentToolFixture({
    name: 'poll',
    description: 'p',
    parameters: {},
    async execute() { return [{ type: 'text', text: `state ${++n}` }] },
  }))
  const adapter = new MockAdapter([
    ...Array.from({ length: 4 }, (_, i) => toolCallResponse(`c${i}`, 'poll', {})),
    textResponse('done'),
  ])
  ctx.llm.registerAdapter(['mock'], adapter)
  const agent = await ctx.agentLoop.create(brandString<SessionId>('changing-results'), { provider: 'mock', model: 'mock' })
  agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
  await waitForIdle(ctx, agent)
  const results = agent.session.snapshotEvents()
    .filter((e): e is SessionEvent<'tool/result'> => e.type === 'tool/result')
    .map(e => e.data.message.content.map(block => block.type === 'text' ? block.text : '').join(''))
  expect(results).toEqual(['state 1', 'state 2', 'state 3', 'state 4'])
  expect(adapter.requests).toHaveLength(5)
})

it('ignores identical call+result pairs outside the window and resets on a user prompt', async () => {
  const ctx = await harness({ thresholds: [99], blockAt: 4, resultWindow: 6 })
  const adapter = new MockAdapter([
    toolCallResponse('c1', 'probe', { q: 'same' }),
    toolCallResponse('c2', 'probe', { q: 'same' }),
    toolCallResponse('c3', 'probe', { q: 'same' }),
    ...Array.from({ length: 5 }, (_, i) => toolCallResponse(`o${i}`, 'other', { n: i })),
    toolCallResponse('c4', 'probe', { q: 'same' }), // 4th overall, but the window has forgotten the first 3
    textResponse('turn one done'),
    toolCallResponse('c5', 'probe', { q: 'same' }),
    textResponse('turn two done'),
  ])
  ctx.llm.registerAdapter(['mock'], adapter)
  const agent = await ctx.agentLoop.create(brandString<SessionId>('window-reset'), { provider: 'mock', model: 'mock' })
  agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
  await waitForIdle(ctx, agent)
  agent.followup(createUserMessage({ content: [{ type: 'text', text: 'again' }], source: { kind: 'user' } }))
  await waitForIdle(ctx, agent)
  const results = agent.session.snapshotEvents()
    .filter((e): e is SessionEvent<'tool/result'> => e.type === 'tool/result')
    .map(e => e.data.message.content.map(block => block.type === 'text' ? block.text : '').join(''))
  expect(results).toHaveLength(10)
  expect(results.every(text => text === 'ok')).toBe(true)
})

it('blockAt rejects 1 and negative values', async () => {
  await expect(harness({ blockAt: 1 })).rejects.toThrow(/invalid blockAt 1/)
})

/**
 * Behavior suite for the repeat-tool-call guard: chain semantics (identical /
 * different-tracked / untracked-transparent / restart-count patterns / per-agent / resets), threshold
 * escalation incl. the `thresholds[0]` gentle-text rule, canonicalization,
 * fold-onto-downstream-decision, and fail-loud config validation — all driven
 * through a real agent loop against a scripted mock adapter (no network).
 */

/** Boot the core spine + the guard; the caller registers adapters and extra listeners. */
async function harness(config: Config = {}): Promise<Context> {
  const ctx = new Context()
  await mountAgentLoopTestDependencies(ctx)
  await ctx.plugin(AgentLoop, {})
  await ctx.plugin(RepeatToolGuard, config)
  ctx.tools.register(defineContentToolFixture({ name: 'probe', description: 'p', parameters: {}, async execute() { return [{ type: 'text', text: 'ok' }] } }))
  ctx.tools.register(defineContentToolFixture({ name: 'other', description: 'o', parameters: {}, async execute() { return [{ type: 'text', text: 'ok' }] } }))
  return ctx
}

function waitForIdle(ctx: Context, agent: Agent): Promise<void> {
  return new Promise((resolve) => { const d = ctx.on('agent/status', ({ agent: s, status: st }) => { if (s === agent && st === 'idle') { d(); resolve() } }) })
}

/** Every injected-context user message in the agent's log, flattened to joined text + source for terse assertions. */
function reminders(agent: Agent): { text: string; source: unknown }[] {
  return agent.session.snapshotEvents()
    .filter((e): e is SessionEvent<'user/message'> => e.type === 'user/message' && e.data.source.kind !== 'user')
    .map(e => ({
      text: e.data.content.map(block => block.type === 'text' ? block.text : '').join('|'),
      source: e.data.source,
    }))
}

// The reminder is a `notice`-form context; its summary names the repeated
// call so a reader sees it without expanding the row.
const guardSource = (tool: string, count: number) => ({
  kind: 'repeat-tool-reminder',
  form: 'notice',
  summary: `${tool} × ${count}`,
})

describe('threshold escalation', () => {
  it('reminds gently at the first default threshold (3) and in detail at the second (5)', async () => {
    const ctx = await harness()
    const adapter = new MockAdapter([
      ...Array.from({ length: 5 }, (_, i) => toolCallResponse(`c${i}`, 'probe', { q: 'same' })),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found).toHaveLength(2)
    expect(found[0]!.text).toContain('repeating the exact same tool call')
    expect(found[0]!.source).toEqual(guardSource('probe', 3))
    expect(found[1]!.text).toContain('consecutive_calls: 5')
    expect(found[1]!.text).toContain('- tool: probe')
    expect(found[1]!.text).toContain('{"q":"same"}')
    expect(found[1]!.source).toEqual(guardSource('probe', 5))
  })

  it('keys the gentle text to thresholds[0], not the literal 3', async () => {
    const ctx = await harness({ thresholds: [4, 2] }) // unsorted on purpose: normalized ascending
    const adapter = new MockAdapter([
      ...Array.from({ length: 4 }, (_, i) => toolCallResponse(`c${i}`, 'probe', {})),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found).toHaveLength(2)
    expect(found[0]!.text).toContain('repeating the exact same tool call') // gentle at 2
    expect(found[1]!.text).toContain('consecutive_calls: 4') // detailed at 4
  })
})

describe('chain semantics', () => {
  it.each(['composite', 'other'])('nested %s calls neither count nor reset the model-direct chain', async (nestedName) => {
    const ctx = await harness()
    onTestFinished(async () => { await ctx.fiber.dispose() })
    const downstreamContext = createUserMessage({
      content: [{ type: 'text', text: 'nested policy context' }],
      source: { kind: 'test' },
    })
    let nestedCalls = 0
    const nestedResults: ToolExecutionResult[] = []
    ctx.on('tools/post-execute', async (exec, _result, next) => {
      const decision = await next()
      if (exec.parent === undefined) return decision
      nestedCalls += 1
      return { ...decision, additionalContexts: [downstreamContext] }
    })
    ctx.tools.register(defineContentToolFixture({
      name: 'composite',
      description: 'Run nested calls.',
      parameters: {},
      async execute(_args, exec) {
        if (exec.parent === undefined) {
          for (let index = 0; index < 5; index += 1) {
            const result = await executeToolFixture(ctx, {
              callId: brandString<ToolCallId>(`${exec.callId}:nested:${index}`),
              name: nestedName,
              arguments: {},
              ...exec.agent === undefined ? {} : { agent: exec.agent },
              parent: { token: exec.token, host: exec.host },
              signal: exec.signal,
            })
            nestedResults.push(result)
          }
        }
        return [{ type: 'text', text: 'ok' }]
      },
    }))
    const adapter = new MockAdapter([
      ...Array.from({ length: 5 }, (_, index) => toolCallResponse(`c${index}`, 'composite', {})),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('nested'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(nestedCalls).toBe(25)
    expect(nestedResults.every(result => !result.isError)).toBe(true)
    expect(nestedResults.map(result => result.additionalContexts)).toEqual(
      Array.from({ length: 25 }, () => [downstreamContext]),
    )
    expect(reminders(agent).map(message => message.source)).toEqual([
      guardSource('composite', 3),
      guardSource('composite', 5),
    ])
    expect(adapter.requests.map(request => request.messages
      .filter(message => message.role === 'user' && message.source?.kind === 'repeat-tool-reminder')
      .map(message => message.source))).toEqual([
      [], [], [],
      [guardSource('composite', 3)],
      [guardSource('composite', 3)],
      [guardSource('composite', 3), guardSource('composite', 5)],
    ])
  })

  it('caps the detailed reminder arguments at argumentsPreviewChars (detection still keys on the full string)', async () => {
    const ctx = await harness({ thresholds: [2, 3], argumentsPreviewChars: 24 })
    const bigPayload = 'x'.repeat(400)
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'probe', { body: bigPayload }),
      toolCallResponse('c2', 'probe', { body: bigPayload }),
      toolCallResponse('c3', 'probe', { body: bigPayload }),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found).toHaveLength(2) // gentle at 2, detailed at 3 — full-key matching survived the cap
    const detailed = found[1]!.text
    expect(detailed).toContain('- arguments: {"body":"xxxxxxxxxxxxxx') // 24-char head
    expect(detailed).toContain('… (+387 more chars)')
    expect(detailed).not.toContain(bigPayload)
  })

  it('a different tracked call resets the chain', async () => {
    const ctx = await harness()
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'probe', { q: 1 }),
      toolCallResponse('c2', 'probe', { q: 1 }),
      toolCallResponse('c3', 'other', {}), // tracked, different → reset
      toolCallResponse('c4', 'probe', { q: 1 }),
      toolCallResponse('c5', 'probe', { q: 1 }),
      toolCallResponse('c6', 'probe', { q: 1 }), // 3rd consecutive AFTER the reset
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent)).toHaveLength(1)
  })

  it('excluded calls are transparent: they neither count nor reset', async () => {
    const ctx = await harness({ exclude: ['other'] })
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'probe', { q: 1 }),
      toolCallResponse('c2', 'other', {}), // excluded → invisible to the chain
      toolCallResponse('c3', 'probe', { q: 1 }),
      toolCallResponse('c4', 'other', {}),
      toolCallResponse('c5', 'probe', { q: 1 }), // 3rd consecutive probe
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found).toHaveLength(1)
    expect(found[0]!.text).toContain('repeating the exact same tool call')
  })

  it('restartCountAfter calls end the chain without counting, even when include or exclude skips them', async () => {
    const ctx = await harness({ include: ['probe'], exclude: ['other'], restartCountAfter: ['oth*'] })
    const adapter = new MockAdapter([
      ...Array.from({ length: 5 }, (_, i) => toolCallResponse(`w${i}`, 'other', {})), // repeated waits never count
      toolCallResponse('c1', 'probe', {}),
      toolCallResponse('c2', 'probe', {}),
      toolCallResponse('c3', 'other', {}), // restarts the count
      toolCallResponse('c4', 'probe', {}),
      toolCallResponse('c5', 'probe', {}),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent)).toEqual([])
  })

  it('failed restartCountAfter calls count like any other call', async () => {
    const ctx = await harness({ restartCountAfter: ['failing'] })
    ctx.tools.register(defineContentToolFixture({ name: 'failing', description: 'f', parameters: {}, async execute() { throw new Error('unknown job') } }))
    const adapter = new MockAdapter([
      ...Array.from({ length: 3 }, (_, i) => toolCallResponse(`c${i}`, 'failing', {})),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent).map(message => message.source)).toEqual([guardSource('failing', 3)])
  })

  it('include patterns track only matching tools (wildcard star)', async () => {
    const ctx = await harness({ include: ['pro*'] })
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'other', {}),
      toolCallResponse('c2', 'other', {}),
      toolCallResponse('c3', 'other', {}), // 3 identical, but untracked
      toolCallResponse('c4', 'probe', {}),
      toolCallResponse('c5', 'probe', {}),
      toolCallResponse('c6', 'probe', {}), // 3 identical, tracked
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found).toHaveLength(1)
    expect(found[0]!.text).toContain('repeating the exact same tool call')
  })

  it('escapes regex metacharacters in patterns (a dot matches only a literal dot)', async () => {
    const ctx = await harness({ exclude: ['pr.be'] }) // would match 'probe' as a regex; must not as a wildcard
    const adapter = new MockAdapter([
      ...Array.from({ length: 3 }, (_, i) => toolCallResponse(`c${i}`, 'probe', {})),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent)).toHaveLength(1) // probe was NOT excluded
  })

  it('canonicalization ignores property order, deeply', async () => {
    const ctx = await harness()
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'probe', { a: 1, nested: { x: [1, 2], y: null } }),
      toolCallResponse('c2', 'probe', { nested: { y: null, x: [1, 2] }, a: 1 }),
      toolCallResponse('c3', 'probe', { a: 1, nested: { x: [1, 2], y: null } }),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent)).toHaveLength(1) // all three canonicalize identically
  })

  it('keys chains per agent: one agent repeating never trips another', async () => {
    const ctx = await harness()
    ctx.llm.registerAdapter(['mock-a'], new MockAdapter([
      toolCallResponse('a1', 'probe', { q: 1 }),
      toolCallResponse('a2', 'probe', { q: 1 }),
      textResponse('done'),
    ]))
    ctx.llm.registerAdapter(['mock-b'], new MockAdapter([
      toolCallResponse('b1', 'probe', { q: 1 }),
      toolCallResponse('b2', 'probe', { q: 1 }),
      toolCallResponse('b3', 'probe', { q: 1 }),
      textResponse('done'),
    ]))
    const agentA = await ctx.agentLoop.create(brandString<SessionId>('a'), { provider: 'mock-a', model: 'model-a' })
    const agentB = await ctx.agentLoop.create(brandString<SessionId>('b'), { provider: 'mock-b', model: 'model-b' })
    agentA.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    agentB.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await Promise.all([waitForIdle(ctx, agentA), waitForIdle(ctx, agentB)])

    expect(reminders(agentA)).toHaveLength(0) // 2 repeats < 3, despite B's 3 in the same registry
    expect(reminders(agentB)).toHaveLength(1)
  })

  it('a new user prompt resets the chain', async () => {
    const ctx = await harness()
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'probe', { q: 1 }),
      toolCallResponse('c2', 'probe', { q: 1 }),
      textResponse('turn one done'),
      toolCallResponse('c3', 'probe', { q: 1 }), // without the reset this would be the 3rd
      textResponse('turn two done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'again' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent)).toHaveLength(0)
  })

  it('drops an agent chain on disposal', async () => {
    const ctx = await harness({ thresholds: [2] })
    ctx.llm.registerAdapter(['mock'], new MockAdapter([
      toolCallResponse('c1', 'probe', { q: 1 }),
      textResponse('done'),
      toolCallResponse('c2', 'probe', { q: 1 }), // same id, fresh agent: count 1, not 2
      textResponse('done'),
    ]))
    // Loop agents are torn down by disposing the scope that created them
    // (the loop.spec pattern): a child plugin fiber owns `first`.
    let first!: Agent
    const fiber = await ctx.plugin(Object.assign(async (inner: Context) => {
      first = await inner.agentLoop.create(brandString<SessionId>('reused'), { provider: 'mock', model: 'mock' })
    }, { inject: ['agentLoop'] }))
    first.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, first)
    await fiber.dispose()
    await first.whenIdle()

    const second = await ctx.agentLoop.create(brandString<SessionId>('reused'), { provider: 'mock', model: 'mock' })
    second.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, second)

    expect(reminders(second)).toHaveLength(0)
  })

  it('counts denied calls: hammering a denied tool still draws the reminder', async () => {
    const ctx = await harness({ thresholds: [2] })
    ctx.on('tools/pre-execute', async () => ({ kind: 'deny' as const, reason: 'sealed' }))
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'probe', { q: 1 }),
      toolCallResponse('c2', 'probe', { q: 1 }),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent)).toHaveLength(1)
  })

  it('ignores direct executes with no agent (they neither crash nor advance any chain)', async () => {
    const ctx = await harness({ thresholds: [2] })
    const direct = await executeToolFixture(ctx, { signal: testToolSignal, callId: brandString<ToolCallId>('d1'), name: 'probe', arguments: { q: 1 } })
    expect(direct.isError).toBe(false)

    ctx.llm.registerAdapter(['mock'], new MockAdapter([
      toolCallResponse('c1', 'probe', { q: 1 }), // if the direct call had counted, this would be #2
      textResponse('done'),
    ]))
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent)).toHaveLength(0)
  })
})

describe('fold onto the downstream decision', () => {
  it('folds the reminder onto a downstream block and keeps its feedback', async () => {
    const ctx = await harness({ thresholds: [2] })
    ctx.on('tools/post-execute', async () => ({
      kind: 'block' as const,
      feedback: [{ type: 'text' as const, text: 'nope' }],
      info: { name: 'DownstreamPolicyError', code: 'DOWNSTREAM_BLOCKED' },
      additionalContexts: [createUserMessage({
        content: [{ type: 'text' as const, text: 'downstream-ctx' }], source: { kind: 'test' as const },
      })],
    }))
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'probe', { q: 1 }),
      toolCallResponse('c2', 'probe', { q: 1 }),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found).toHaveLength(3)
    // Only the repeated call adds guard context; downstream source fields survive.
    expect(found[0]!.text).toBe('downstream-ctx')
    expect(found[0]!.source).toEqual({ kind: 'test' })
    expect(found[1]!.text).toContain('repeating the exact same tool call')
    expect(found[1]!.source).toEqual(guardSource('probe', 2))
    expect(found[2]).toEqual({ text: 'downstream-ctx', source: { kind: 'test' } })
    // The block's feedback reached the tool result unchanged.
    const results = agent.session.snapshotEvents().filter((e): e is SessionEvent<'tool/result'> => e.type === 'tool/result')
    expect(results.every(r => r.data.message.isError)).toBe(true)
    expect(results[1]!.data.message.content).toEqual([{ type: 'text', text: 'nope' }])
    // The block's structured error identity survives the reminder fold.
    expect(results.map(r => r.data.error)).toEqual([0, 1].map(() => ({ name: 'DownstreamPolicyError', code: 'DOWNSTREAM_BLOCKED' })))
  })

  it('preserves a downstream canonical value replacement while folding', async () => {
    const ctx = await harness({ thresholds: [2] })
    ctx.on('tools/post-execute', async () => ({
      kind: 'accept' as const,
      value: [{ type: 'text' as const, text: 'replaced' }],
    }))
    const adapter = new MockAdapter([
      toolCallResponse('c1', 'probe', { q: 1 }),
      toolCallResponse('c2', 'probe', { q: 1 }),
      textResponse('done'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found).toHaveLength(1)
    expect(found[0]!.text).toContain('repeating the exact same tool call')
    const results = agent.session.snapshotEvents().filter((e): e is SessionEvent<'tool/result'> => e.type === 'tool/result')
    expect(results[1]!.data.message.content).toEqual([{ type: 'text', text: 'replaced' }])
  })
})

describe('same-result detection', () => {
  /** The core harness plus `run`, a tool whose output is its `out` argument (the `file` argument only varies the call). */
  async function resultHarness(config: Config): Promise<Context> {
    const ctx = await harness(config)
    ctx.tools.register(defineContentToolFixture({
      name: 'run',
      description: 'r',
      parameters: { file: { type: 'string' }, out: { type: 'string' } },
      async execute(args) { return [{ type: 'text', text: args.out ?? '' }] },
    }))
    return ctx
  }

  /** Run one turn of scripted `run` calls, one per output, each with a fresh `file` argument; then finish. */
  async function runTurn(ctx: Context, outputs: string[]): Promise<Agent> {
    ctx.llm.registerAdapter(['mock'], new MockAdapter([
      ...outputs.map((out, i) => toolCallResponse(`c${i}`, 'run', { file: `rtest${i}.py`, out })),
      textResponse('done'),
    ]))
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)
    return agent
  }

  it('is off by default: varied calls returning one result draw no reminder', async () => {
    const ctx = await resultHarness({})
    expect(reminders(await runTurn(ctx, Array.from({ length: 8 }, () => '10000')))).toHaveLength(0)
  })

  it('reminds gently at resultThresholds[0] and in detail at the next, though every call differs', async () => {
    const ctx = await resultHarness({ resultThresholds: [3, 5] })
    const found = reminders(await runTurn(ctx, ['10000', '10000', 'other', '10000', '10000', '10000']))
    expect(found).toHaveLength(2)
    expect(found[0]!.text).toContain('keep returning the same result')
    expect(found[0]!.source).toEqual({ kind: 'repeat-tool-reminder', form: 'notice', summary: 'run same result × 3' })
    expect(found[1]!.text).toContain('- tool: run')
    expect(found[1]!.text).toContain('- same_result_count: 5 of the last 6 calls')
    expect(found[1]!.text).toContain('- result: 10000')
  })

  it('counts only results inside the window', async () => {
    const ctx = await resultHarness({ resultThresholds: [3], resultWindow: 3 })
    // the same result 4 times, but never 3 times within any 3 consecutive calls
    expect(reminders(await runTurn(ctx, ['10000', 'a', '10000', 'b', '10000', 'c', '10000']))).toHaveLength(0)
  })

  it('reminds once per threshold when the window slides away and back', async () => {
    const ctx = await resultHarness({ resultThresholds: [3], resultWindow: 4 })
    // count reaches 3 at call 3, drops to 2 when call 1 leaves the window, and reaches 3 again at call 5
    expect(reminders(await runTurn(ctx, ['10000', '10000', '10000', 'x', '10000']))).toHaveLength(1)
  })

  it('compares only tools matching resultInclude', async () => {
    const ctx = await resultHarness({ resultThresholds: [2], resultInclude: ['pwsh', 'bash'] })
    expect(reminders(await runTurn(ctx, ['10000', '10000', '10000']))).toHaveLength(0)
  })

  it('delivers the exact-repeat reminder alone when both detectors fire on one call', async () => {
    const ctx = await harness({ thresholds: [3], resultThresholds: [3] })
    ctx.llm.registerAdapter(['mock'], new MockAdapter([
      ...Array.from({ length: 3 }, (_, i) => toolCallResponse(`c${i}`, 'probe', { q: 'same' })),
      textResponse('done'),
    ]))
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found).toHaveLength(1)
    expect(found[0]!.text).toContain('repeating the exact same tool call')
  })

  it('a new user prompt clears the result history', async () => {
    const ctx = await resultHarness({ resultThresholds: [3] })
    ctx.llm.registerAdapter(['mock'], new MockAdapter([
      toolCallResponse('c1', 'run', { file: 'a.py', out: '10000' }),
      toolCallResponse('c2', 'run', { file: 'b.py', out: '10000' }),
      textResponse('turn one done'),
      toolCallResponse('c3', 'run', { file: 'c.py', out: '10000' }), // without the reset this would be the 3rd
      textResponse('turn two done'),
    ]))
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'again' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    expect(reminders(agent)).toHaveLength(0)
  })

  it('appends reminderSuffix to every reminder', async () => {
    const ctx = await resultHarness({ thresholds: [2], resultThresholds: [2], reminderSuffix: '<|think_xhigh|>' })
    const found = reminders(await runTurn(ctx, ['10000', '10000']))
    expect(found).toHaveLength(1)
    expect(found[0]!.text.endsWith('\n\n<|think_xhigh|>')).toBe(true)
  })

  it('compares whole blocks: equal images repeat, different images do not, and the quote names the block type', async () => {
    const ctx = await harness({ resultThresholds: [2, 3] })
    ctx.tools.register(defineContentToolFixture({
      name: 'shot',
      description: 's',
      parameters: { data: { type: 'string' } },
      async execute(args) { return [{ type: 'image', attachment: {
        attachmentId: AttachmentId(args.data ?? ''), mediaType: 'image/png', bytes: 1, width: 1, height: 1,
      } }] },
    }))
    ctx.llm.registerAdapter(['mock'], new MockAdapter([
      toolCallResponse('c1', 'shot', { data: 'AQ==' }),
      toolCallResponse('c2', 'shot', { data: 'Ag==' }), // a different image: no repeat
      toolCallResponse('c3', 'shot', { data: 'AQ==' }), // 2nd equal → gentle
      toolCallResponse('c4', 'shot', { data: 'AQ==' }), // 3rd equal → detailed
      textResponse('done'),
    ]))
    const agent = await ctx.agentLoop.create(brandString<SessionId>('a1'), { provider: 'mock', model: 'mock' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await waitForIdle(ctx, agent)

    const found = reminders(agent)
    expect(found.map(r => r.source)).toEqual([
      { kind: 'repeat-tool-reminder', form: 'notice', summary: 'shot same result × 2' },
      { kind: 'repeat-tool-reminder', form: 'notice', summary: 'shot same result × 3' },
    ])
    expect(found[1]!.text).toContain('- result: [image content]')
  })

  it('caps the quoted result at resultPreviewChars', async () => {
    const ctx = await resultHarness({ resultThresholds: [2, 3], resultPreviewChars: 10 })
    const big = 'y'.repeat(100)
    const found = reminders(await runTurn(ctx, [big, big, big]))
    expect(found[1]!.text).toContain('- result: yyyyyyyyyy… (+90 more chars)')
    expect(found[1]!.text).not.toContain(big)
  })
})

describe('config validation fails loud', () => {
  async function spine(): Promise<Context> {
    const ctx = new Context()
    await mountAgentLoopTestDependencies(ctx)
    await ctx.plugin(AgentLoop, {})
    return ctx
  }

  it('rejects an empty thresholds list', async () => {
    const ctx = await spine()
    await expect(ctx.plugin(RepeatToolGuard, { thresholds: [] })).rejects.toThrow(/must not be empty/)
  })

  it('rejects a threshold below 2', async () => {
    const ctx = await spine()
    await expect(ctx.plugin(RepeatToolGuard, { thresholds: [1, 3] })).rejects.toThrow(/integer >= 2/)
  })

  it('rejects a non-integer threshold', async () => {
    const ctx = await spine()
    await expect(ctx.plugin(RepeatToolGuard, { thresholds: [2.5] })).rejects.toThrow(/integer >= 2/)
  })

  it('rejects duplicate thresholds', async () => {
    const ctx = await spine()
    await expect(ctx.plugin(RepeatToolGuard, { thresholds: [3, 3] })).rejects.toThrow(/duplicates/)
  })

  it('rejects a non-positive or fractional argumentsPreviewChars', async () => {
    const ctx = await spine()
    await expect(ctx.plugin(RepeatToolGuard, { argumentsPreviewChars: 0 })).rejects.toThrow(/argumentsPreviewChars/)
    const ctx2 = await spine()
    await expect(ctx2.plugin(RepeatToolGuard, { argumentsPreviewChars: 12.5 })).rejects.toThrow(/argumentsPreviewChars/)
  })

  it('rejects resultThresholds entries below 2 or duplicated, and accepts an empty list', async () => {
    await expect((await spine()).plugin(RepeatToolGuard, { resultThresholds: [1] })).rejects.toThrow(/resultThresholds entry 1/)
    await expect((await spine()).plugin(RepeatToolGuard, { resultThresholds: [3, 3] }))
      .rejects.toThrow(/`resultThresholds` must not contain duplicates/)
    await expect((await spine()).plugin(RepeatToolGuard, { resultThresholds: [] })).resolves.toBeDefined()
  })

  it('rejects a resultWindow smaller than the highest resultThresholds entry', async () => {
    await expect((await spine()).plugin(RepeatToolGuard, { resultThresholds: [3, 8], resultWindow: 5 }))
      .rejects.toThrow(/could never be reached/)
  })

  it('rejects a non-positive resultWindow or resultPreviewChars', async () => {
    await expect((await spine()).plugin(RepeatToolGuard, { resultWindow: 0 })).rejects.toThrow(/resultWindow/)
    await expect((await spine()).plugin(RepeatToolGuard, { resultPreviewChars: 1.5 })).rejects.toThrow(/resultPreviewChars/)
  })
})
