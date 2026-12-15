// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { makeTranslate } from '@deepseek-ai/dsh-client-test-runtime'
import type { ForegroundCallView, JobsSnapshot, JobView } from '@deepseek-ai/dsh-api-job-controller/client'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { TodoItem } from '@deepseek-ai/dsh-tool-todo/client'
import { ForegroundDock, type ForegroundDockProps } from '../src/client/ForegroundDock.tsx'
import { TasksBody, type TasksBodyProps } from '../src/client/TasksBody.tsx'
import { en } from '../src/client/locales.ts'

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

const SESSION = 'session' as SessionId
const t = makeTranslate(en) as TasksBodyProps['t']
const NOW = 1_700_000_000_000

const job = (id: string, over: Partial<JobView> = {}): JobView => ({
  id: id as JobView['id'], kind: 'bash', label: `run ${id}`, status: 'running', startedAt: NOW, output: { total: 5, earliest: 0 }, ...over,
})
const waiting = (over: Partial<ForegroundCallView> = {}): ForegroundCallView => ({
  callId: 'call-1', kind: 'bash', label: 'make all', startedAt: NOW, ...over,
})

interface Scene { jobs?: JobView[]; calls?: ForegroundCallView[]; todos?: TodoItem[]; visible?: boolean }

function base({ jobs = [], calls = [], todos, visible = true }: Scene) {
  const state: JobsSnapshot = { rows: { [SESSION]: jobs }, foreground: { [SESSION]: calls }, observed: {} }
  return {
    sessionId: SESSION,
    useJobs: <T,>(select: (value: JobsSnapshot) => T) => select(state),
    useTabInfo: () => ({ tab: { visible } }),
    useProjection: () => todos,
    watchRows: vi.fn(() => () => {}),
    observe: vi.fn(() => () => {}),
    killJob: vi.fn(async () => true),
    removeJob: vi.fn(async () => true),
    move: vi.fn(async () => 'ok' as const),
    renderSlot: () => null,
    t,
  }
}
const body = (value: object) => <TasksBody {...value as TasksBodyProps} />
const dock = (value: object) => <ForegroundDock {...value as ForegroundDockProps} />

describe('TasksBody', () => {
  it('shows the to-do list, the waiting command, running and finished jobs', () => {
    render(body(base({
      jobs: [job('a'), job('b', { status: 'completed', finishedAt: NOW + 1 })],
      calls: [waiting()],
      todos: [{ content: 'write tests', status: 'in_progress' }, { content: 'ship', status: 'pending' }, { content: 'plan', status: 'completed' }],
    })))
    expect(within(screen.getByRole('region', { name: en['section.todo'] })).getByText('write tests')).toBeDefined()
    expect(within(screen.getByRole('region', { name: en['section.foreground'] })).getByText('make all')).toBeDefined()
    expect(within(screen.getByRole('region', { name: en['section.background'] })).getByText('run a')).toBeDefined()
    expect(within(screen.getByRole('region', { name: 'Finished 1' })).getByText('run b')).toBeDefined()
  })

  it('lists a command that already has a job once, as the waiting command', () => {
    render(body(base({ jobs: [job('a', { label: 'make all' })], calls: [waiting({ jobId: 'a' as JobView['id'] })] })))
    expect(screen.getAllByText('make all')).toHaveLength(1)
    expect(screen.queryByRole('region', { name: en['section.background'] })).toBeNull()
  })

  it('stops a running job on the second press and offers no delete for it', () => {
    const value = base({ jobs: [job('a')] })
    render(body(value))
    expect(screen.queryByRole('button', { name: 'Delete task run a' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Stop task run a' }))
    expect(value.killJob).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: en['kill.confirm'] }))
    expect(value.killJob).toHaveBeenCalledWith(SESSION, 'a')
  })

  it('deletes one finished job, or all of them, and reports a refusal', async () => {
    const done = { status: 'completed', finishedAt: NOW + 1 } as const
    const value = base({ jobs: [job('a', done), job('b', { ...done, finishedAt: NOW + 2 })] })
    render(body(value))
    fireEvent.click(screen.getByRole('button', { name: 'Delete task run a' }))
    expect(value.removeJob.mock.calls).toEqual([[SESSION, 'a']])
    value.removeJob.mockResolvedValue(false)
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: en['section.clear'] })) })
    expect(value.removeJob).toHaveBeenCalledTimes(3)
    expect(screen.getByRole('alert').textContent).toBe(en['section.deleteFailed'])
  })

  it('follows output only while the expanded row is on screen', () => {
    const stop = vi.fn()
    const value = { ...base({ jobs: [job('a')] }), observe: vi.fn(() => stop) }
    const { rerender } = render(body(value))
    expect(value.observe).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Show live output of run a' }))
    expect(value.observe).toHaveBeenCalledWith(SESSION, 'a')
    rerender(body({ ...value, useTabInfo: () => ({ tab: { visible: false } }) }))
    expect(stop).toHaveBeenCalledTimes(1)
    rerender(body(value))
    fireEvent.click(screen.getByRole('button', { name: 'Hide live output of run a' }))
    expect(stop).toHaveBeenCalledTimes(2)
  })

  it('watches nothing while hidden', () => {
    const value = base({ visible: false })
    render(body(value))
    expect(value.watchRows).not.toHaveBeenCalled()
  })
})

describe('ForegroundDock', () => {
  it('stays away for quick commands and appears once the agent has waited', () => {
    vi.useFakeTimers({ now: NOW })
    render(dock(base({ calls: [waiting()] })))
    expect(screen.queryByText('make all')).toBeNull()
    act(() => { vi.advanceTimersByTime(2_000) })
    expect(screen.getByText('make all')).toBeDefined()
    expect(screen.getByText('2s')).toBeDefined()
  })

  it('moves the command once and keeps the button pending until the row leaves', async () => {
    const value = base({ calls: [waiting({ startedAt: 0 })] })
    const { rerender } = render(dock(value))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: en['move.action'] })) })
    expect(value.move.mock.calls).toEqual([[SESSION, 'call-1']])
    expect(screen.getByRole<HTMLButtonElement>('button', { name: en['move.pending'] }).disabled).toBe(true)
    rerender(dock(base({})))
    expect(screen.queryByRole('button')).toBeNull()
  })

  it.each([['limit', 'move.limit'], ['failed', 'move.failed']] as const)('explains a %s refusal and allows a retry', async (result, label) => {
    const value = { ...base({ calls: [waiting({ startedAt: 0 })] }), move: vi.fn(async () => result) }
    render(dock(value))
    await act(async () => { fireEvent.click(screen.getByRole('button')) })
    const button = screen.getByRole<HTMLButtonElement>('button', { name: en[label] })
    expect(button.disabled).toBe(false)
    await act(async () => { fireEvent.click(button) })
    expect(value.move).toHaveBeenCalledTimes(2)
  })
})
