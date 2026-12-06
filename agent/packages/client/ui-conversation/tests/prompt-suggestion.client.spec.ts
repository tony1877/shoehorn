/** Next-prompt suggestion sources fetch when a turn ends and clear when a turn starts or the suggestion is taken. */
import { expect, it, vi } from 'vitest'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import { PromptSuggestions, type SuggestionSessionWatch } from '../src/client/input/suggestion.ts'

const SESSION = 'session-1' as SessionId

function watchable(): SuggestionSessionWatch & { setRunning(value: boolean): void } {
  let running = false
  const listeners = new Set<() => void>()
  return {
    running: () => running,
    subscribe: (listener) => {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    setRunning: (value) => {
      running = value
      for (const listener of listeners) listener()
    },
  }
}

it('offers the Host suggestion once a turn ends and drops it when the next turn starts', async () => {
  const session = watchable()
  const fetch = vi.fn(async () => 'run the tests')
  const source = new PromptSuggestions(fetch, () => session).sourceFor(SESSION)
  expect(source.getSnapshot()).toBeNull()
  session.setRunning(true)
  session.setRunning(false)
  await vi.waitFor(() => { expect(source.getSnapshot()).toBe('run the tests') })
  expect(fetch).toHaveBeenCalledTimes(1)
  session.setRunning(true)
  expect(source.getSnapshot()).toBeNull()
})

it('ignores an answer that arrives after the suggestion was cleared', async () => {
  const session = watchable()
  let resolve: (value: string) => void = () => {}
  const suggestions = new PromptSuggestions(() => new Promise((done) => { resolve = done }), () => session)
  const source = suggestions.sourceFor(SESSION)
  session.setRunning(true)
  session.setRunning(false)
  suggestions.clear(SESSION)
  resolve('stale')
  await Promise.resolve()
  expect(source.getSnapshot()).toBeNull()
})

it('shows nothing when the Host request fails', async () => {
  const session = watchable()
  const fetch = vi.fn(async () => { throw new Error('gateway/not-found') })
  const source = new PromptSuggestions(fetch, () => session).sourceFor(SESSION)
  session.setRunning(true)
  session.setRunning(false)
  await vi.waitFor(() => { expect(fetch).toHaveBeenCalled() })
  expect(source.getSnapshot()).toBeNull()
})

it('returns the absent source for a Session with no binding', () => {
  const source = new PromptSuggestions(async () => null, () => undefined).sourceFor(SESSION)
  expect(source.getSnapshot()).toBeNull()
  expect(source.subscribe(() => {})).toBeTypeOf('function')
})
