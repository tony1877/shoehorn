import { describe, expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm'
import { brandString } from '@deepseek-ai/dsh-brand'
import type { SessionId } from '@deepseek-ai/dsh-session'
import PersistedSessionDataService from '@deepseek-ai/dsh-session-data-persisted'
import SessionStore from '@deepseek-ai/dsh-session-store'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import AgentRegistry, { type Agent } from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import { announcesAction } from '../src/agent.ts'
import { MockAdapter, textResponse } from './mock-adapter.ts'

describe('announcesAction (auto-continue)', () => {
  it('flags a reply that stops right before the action it announced', () => {
    expect(announcesAction('The tests pass. Now I\'ll update the README:')).toBe(true)
    expect(announcesAction('Done with the parser.\n\nLet me run the tests next.')).toBe(true)
    expect(announcesAction('Next, I will add the migration.')).toBe(true)
    expect(announcesAction('I’m going to rebuild the project')).toBe(true)
  })

  it('leaves finished answers, questions and labelled summaries alone', () => {
    expect(announcesAction('')).toBe(false)
    expect(announcesAction('All 12 tests pass and the bug is fixed.')).toBe(false)
    expect(announcesAction('Should I also update the docs?')).toBe(false)
    expect(announcesAction('Everything is in place.\n\n**Summary:**')).toBe(false)
    expect(announcesAction('Files:')).toBe(false)
  })

  it('does not treat a deferred future-tense report as an immediate action', () => {
    expect(announcesAction('I will report the test results when it lands.')).toBe(false)
    expect(announcesAction('I will relay the output once it reports.')).toBe(false)
    expect(announcesAction('I will confirm the result as soon as it finishes.')).toBe(false)
  })

  it('does not treat waiting on background work as an immediate action', () => {
    expect(announcesAction("I'll wait for the job to finish.")).toBe(false)
    expect(announcesAction('I will watch the build until it completes.')).toBe(false)
    expect(announcesAction("I'm going to wait for the subagent's result.")).toBe(false)
    expect(announcesAction('I will report back while the tests run.')).toBe(false)
  })
})

describe('auto-continue while background work runs', () => {
  const PARENT = brandString<SessionId>('waiting-parent')

  /** Run one turn whose first reply announces a step, and return how many model requests it took. */
  async function requestsFor(setup: (ctx: Context) => void): Promise<{ requests: number; notices: string[] }> {
    const ctx = new Context()
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(SessionStore)
    await ctx.plugin(PersistedSessionDataService)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SystemPrompt, { personaPrefix: 'Test.' })
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(NativeToolRegistry)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(AgentLoop, {})
    const adapter = new MockAdapter([
      textResponse('Round 1 is running.\n\nNext, I\'ll read its report and decide round 2.'),
      textResponse('Done.'),
    ])
    ctx.llm.registerAdapter(['mock'], adapter)
    const agent = await ctx.agentLoop.create(PARENT, { provider: 'mock', model: 'mock' })
    setup(ctx)
    const idle = new Promise<void>((resolve) => {
      ctx.on('agent/status', ({ agent: subject, status }) => { if (subject === agent && status === 'idle') resolve() })
    })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }], source: { kind: 'user' } }))
    await idle
    const notices = adapter.requests.flatMap(request => request.messages)
      .filter(message => message.role === 'user' && message.source?.kind === 'auto-continue')
      .flatMap(message => message.content.map(block => block.type === 'text' ? block.text : ''))
    return { requests: adapter.requests.length, notices }
  }

  const child = (status: string, parentSession = PARENT, origin: string | undefined = 'subagent') =>
    ({ id: brandString<SessionId>('child'), status, session: { header: { parentSession, origin } } }) as unknown as Agent

  it('nudges an announced step when nothing runs, as a harness notice rather than the user', async () => {
    const { requests, notices } = await requestsFor(() => {})
    expect(requests).toBe(2)
    expect(notices).toHaveLength(1)
    expect(notices[0]).toMatch(/^<system-reminder>\nAutomatic notice from the harness, not a message from the user/)
  })

  it('does not nudge while a subagent of this agent is running', async () => {
    const { requests } = await requestsFor((ctx) => { vi.spyOn(ctx.agents, 'list').mockReturnValue([child('running')]) })
    expect(requests).toBe(1)
  })

  it('still nudges when the only children are idle, forks, or someone else\'s', async () => {
    const { requests } = await requestsFor((ctx) => {
      vi.spyOn(ctx.agents, 'list').mockReturnValue([
        child('idle'), child('running', PARENT, 'fork'), child('running', brandString<SessionId>('other-parent')),
      ])
    })
    expect(requests).toBe(2)
  })

  it.each([['running', PARENT, 1], ['completed', PARENT, 2], ['running', undefined, 2]] as const)(
    'with a %s job owned by %s takes %i request(s)', async (status, owner, expected) => {
      const { requests } = await requestsFor((ctx) => {
        ctx.provide('jobs' as never, { list: () => [{ status, owner }] } as never)
      })
      expect(requests).toBe(expected)
    })
})
