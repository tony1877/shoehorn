/**
 * Per-Session next-prompt suggestions: each time a Session's turn ends, one
 * Remote request asks the Host for the user's likely next message. A new turn,
 * an accepted suggestion, or a newer request clears or supersedes it.
 */

import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { ObservableSnapshot } from '@deepseek-ai/dsh-client-store'

/** The running state of one Session as the suggestion source watches it. */
export interface SuggestionSessionWatch {
  /** Whether the Session's agent is currently running a turn. */
  running(): boolean
  /**
   * @param listener - called after any Session snapshot change.
   * @returns the unsubscribe function.
   */
  subscribe(listener: () => void): () => void
}

/**
 * Host request for one suggestion.
 * @param sessionId - the Session whose conversation is the context.
 * @param signal - aborted when the suggestion is superseded or cleared.
 * @returns the suggestion, or null when the Host offers none or is unavailable.
 */
export type FetchSuggestion = (sessionId: SessionId, signal: AbortSignal) => Promise<string | null>

/** Live suggestion state of one Session. */
class SessionSuggestion implements ObservableSnapshot<string | null> {
  private value: string | null = null
  private readonly listeners = new Set<() => void>()
  private request: AbortController | undefined
  private wasRunning: boolean
  private readonly unwatch: () => void

  constructor(
    private readonly sessionId: SessionId,
    private readonly fetch: FetchSuggestion,
    watch: SuggestionSessionWatch,
  ) {
    this.wasRunning = watch.running()
    this.unwatch = watch.subscribe(() => {
      const running = watch.running()
      if (running === this.wasRunning) return
      this.wasRunning = running
      if (running) this.clear()
      else this.refresh()
    })
  }

  getSnapshot = (): string | null => this.value

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }

  /** Drop the current suggestion and abort any request in flight. */
  clear(): void {
    this.request?.abort()
    this.request = undefined
    this.publish(null)
  }

  dispose(): void {
    this.unwatch()
    this.request?.abort()
    this.listeners.clear()
  }

  /** Replace the suggestion with a fresh Host answer; a failed request leaves none. */
  private refresh(): void {
    this.clear()
    const request = new AbortController()
    this.request = request
    this.fetch(this.sessionId, request.signal).then((value) => {
      if (this.request === request) this.publish(value)
    }, (error: unknown) => {
      // A suggestion is optional UI: an aborted, failed, or unavailable request shows nothing.
      void error
    })
  }

  private publish(value: string | null): void {
    if (value === this.value) return
    this.value = value
    for (const listener of [...this.listeners]) listener()
  }
}

/** Absent source for no Session or no watchable Session. */
export const ABSENT_SUGGESTION: ObservableSnapshot<string | null> = {
  getSnapshot: () => null,
  subscribe: () => () => {},
}

/** Suggestion sources keyed by Session, created on first use. */
export class PromptSuggestions {
  private readonly sessions = new Map<SessionId, SessionSuggestion>()

  /**
   * @param fetch - Host request for one suggestion.
   * @param watch - running-state access for one Session, or undefined when it has no binding.
   */
  constructor(
    private readonly fetch: FetchSuggestion,
    private readonly watch: (sessionId: SessionId) => SuggestionSessionWatch | undefined,
  ) {}

  /**
   * @param sessionId - the Session to read.
   * @returns the Session's stable suggestion source.
   */
  sourceFor(sessionId: SessionId): ObservableSnapshot<string | null> {
    const existing = this.sessions.get(sessionId)
    if (existing !== undefined) return existing
    const watch = this.watch(sessionId)
    if (watch === undefined) return ABSENT_SUGGESTION
    const created = new SessionSuggestion(sessionId, this.fetch, watch)
    this.sessions.set(sessionId, created)
    return created
  }

  /** @param sessionId - the Session whose suggestion is dropped. */
  clear(sessionId: SessionId): void {
    this.sessions.get(sessionId)?.clear()
  }

  dispose(): void {
    for (const session of this.sessions.values()) session.dispose()
    this.sessions.clear()
  }
}
