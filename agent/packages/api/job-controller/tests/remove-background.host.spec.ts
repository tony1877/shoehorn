import { describe, expect, it, vi } from 'vitest'
import { remoteErrorOf } from '@deepseek-ai/dsh-typert-protocol'
import TypertRegistry from '@deepseek-ai/dsh-typert-registry'
import { JobController } from '../src/index.ts'
import { collect, harness, next, registerAgent, startJob } from './host-harness.ts'

function failureCode(run: () => unknown): string | undefined {
  try {
    run()
  } catch (error) {
    return remoteErrorOf(error)?.code
  }
  throw new Error('expected a failure')
}

async function setup() {
  const ctx = await harness()
  await ctx.plugin(TypertRegistry)
  await ctx.plugin(JobController, { observeFlushMs: 1 })
  const agent = await registerAgent(ctx, 'owner')
  const other = await registerAgent(ctx, 'other')
  return { ctx, agent, other, controller: ctx.jobController }
}

describe('JobController.deleteFinished', () => {
  it('deletes a finished job and refuses a running, foreign, or unknown one', async () => {
    const { ctx, agent, other, controller } = await setup()
    const job = startJob(ctx, { owner: agent.id })
    expect(failureCode(() => controller.deleteFinished({ sessionId: agent.id, jobId: job.id }))).toBe('job/still-running')
    expect(ctx.jobs.get(job.id, agent.id).status).toBe('running')
    await job.settle({ status: 'completed' })
    expect(failureCode(() => controller.deleteFinished({ sessionId: other.id, jobId: job.id }))).toBe('job/not-found')
    expect(controller.deleteFinished({ sessionId: agent.id, jobId: job.id })).toEqual({ removed: true })
    expect(ctx.jobs.list(agent.id)).toEqual([])
    expect(failureCode(() => controller.deleteFinished({ sessionId: agent.id, jobId: job.id }))).toBe('job/not-found')
  })

  it('refuses a job that is still stopping', async () => {
    const { ctx, agent, controller } = await setup()
    const job = startJob(ctx, { owner: agent.id, slowStop: true })
    ctx.jobs.kill(job.id, agent.id)
    expect(failureCode(() => controller.deleteFinished({ sessionId: agent.id, jobId: job.id }))).toBe('job/still-running')
    await job.settle({ status: 'killed' })
  })
})

describe('JobController.background', () => {
  it('moves a waiting call once, only for its own session', async () => {
    const { ctx, agent, other, controller } = await setup()
    const moveToBackground = vi.fn()
    const withdraw = ctx.jobs.foreground.offer({ owner: agent.id, callId: 'call-1', kind: 'bash', label: 'make', moveToBackground })
    expect(controller.background({ sessionId: other.id, callId: 'call-1' })).toEqual({ outcome: 'not-waiting' })
    expect(moveToBackground).not.toHaveBeenCalled()
    expect(controller.background({ sessionId: agent.id, callId: 'call-1' })).toEqual({ outcome: 'moved' })
    expect(controller.background({ sessionId: agent.id, callId: 'call-1' })).toEqual({ outcome: 'not-waiting' })
    expect(moveToBackground).toHaveBeenCalledTimes(1)
    withdraw()
  })

  it('leaves the command waiting at the job limit unless it already has a job', async () => {
    const { ctx, agent, controller } = await setup()
    const jobs = Array.from({ length: 10 }, () => startJob(ctx, { owner: agent.id }))
    const moveToBackground = vi.fn()
    const spec = { owner: agent.id, kind: 'bash', label: 'make', moveToBackground }
    ctx.jobs.foreground.offer({ ...spec, callId: 'new-job' })
    ctx.jobs.foreground.offer({ ...spec, callId: 'has-job', jobId: jobs[0]!.id })
    expect(failureCode(() => controller.background({ sessionId: agent.id, callId: 'new-job' }))).toBe('job/limit-reached')
    expect(moveToBackground).not.toHaveBeenCalled()
    expect(ctx.jobs.foreground.list(agent.id)).toHaveLength(2)
    expect(controller.background({ sessionId: agent.id, callId: 'has-job' })).toEqual({ outcome: 'moved' })
  })

  it('streams the waiting calls with the roster, and only to their session', async () => {
    const { ctx, agent, other, controller } = await setup()
    const abort = new AbortController()
    const frames = controller.list({ sessionId: agent.id }, abort.signal)[Symbol.asyncIterator]()
    expect(await next(frames)).toEqual({ type: 'rows', jobs: [] })
    ctx.jobs.foreground.offer({ owner: other.id, callId: 'foreign', kind: 'bash', label: 'x', moveToBackground() {} })
    const withdraw = ctx.jobs.foreground.offer({ owner: agent.id, callId: 'call-1', kind: 'bash', label: 'make', moveToBackground() {} })
    expect(await next(frames)).toMatchObject({ jobs: [], foreground: [{ callId: 'call-1', label: 'make' }] })
    withdraw()
    expect(await next(frames)).toEqual({ type: 'rows', jobs: [] })
    abort.abort()
    await frames.next().catch(() => undefined)
    const second = new AbortController()
    expect((await collect(controller.list({ sessionId: other.id }, second.signal), 1, second))[0])
      .toMatchObject({ foreground: [{ callId: 'foreign' }] })
  })
})
