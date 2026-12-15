// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { makeTranslate } from '@deepseek-ai/dsh-client-test-runtime'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import { SubagentTasks, type SubagentTasksProps } from '../src/client/SubagentTasks.tsx'
import { en } from '../src/client/locales.ts'

afterEach(cleanup)

const PARENT = 'parent' as SessionId

function props(catalog: { id: string; mode: string; label?: string }[] | undefined, running: string[] = []) {
  const state = {
    projectionsBySession: { [PARENT]: { values: { subagentCatalog: catalog } } },
    byId: { search: { title: 'Find the parser' } },
  }
  const statuses = new Map(running.map(id => [id, { running: true }]))
  return {
    sessionId: PARENT,
    useSessions: <T,>(select: (value: typeof state) => T) => select(state),
    useSessionStatus: <T,>(select: (value: typeof statuses) => T) => select(statuses),
    openChildAside: vi.fn(),
    stopChild: vi.fn(async () => true),
    t: makeTranslate(en),
  }
}
const view = (value: object) => <SubagentTasks {...value as SubagentTasksProps} />

describe('SubagentTasks', () => {
  it('renders nothing without subagents', () => {
    const { container, rerender } = render(view(props(undefined)))
    expect(container.innerHTML).toBe('')
    rerender(view(props([])))
    expect(container.innerHTML).toBe('')
  })

  it('lists running subagents first and opens one beside the chat', () => {
    const value = props([{ id: 'old', mode: 'one-shot' }, { id: 'search', mode: 'continuable', label: 'searcher' }], ['search'])
    render(view(value))
    const rows = screen.getAllByRole('listitem')
    expect(rows[0]?.textContent).toContain('searcherFind the parser')
    expect(rows[1]?.textContent).toContain(`old${en['activity.inactive']}`)
    fireEvent.click(screen.getByRole('button', { name: en['open.sidebar.aria'].replace('{label}', 'searcher') }))
    expect(value.openChildAside).toHaveBeenCalledWith({ parentSessionId: PARENT, childSessionId: 'search', mode: 'continuable' })
  })

  it('stops only a running continuable subagent and reports a refusal', async () => {
    const value = props([
      { id: 'a', mode: 'continuable' }, { id: 'b', mode: 'one-shot' }, { id: 'c', mode: 'external' }, { id: 'd', mode: 'continuable' },
    ], ['a', 'b', 'c'])
    value.stopChild.mockResolvedValue(false)
    render(view(value))
    const stops = screen.getAllByRole('button', { name: /^Stop / })
    expect(stops).toHaveLength(1)
    await act(async () => { fireEvent.click(stops[0]!) })
    expect(value.stopChild).toHaveBeenCalledWith('a', PARENT)
    expect(screen.getByText(en['tasks.stopFailed'])).toBeDefined()
  })
})
