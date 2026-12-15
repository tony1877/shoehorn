/**
 * Foreground commands a tool call is still waiting on and can stop waiting
 * for. A shell tool offers its call while it waits; a human may then move the
 * command to the background before the tool's own deadline does. The table
 * holds no process: moving only asks the offering tool to stop waiting, and
 * that tool keeps every ownership and registration rule it already has.
 * @module @deepseek-ai/dsh-jobs/foreground
 */

import type { SessionId } from '@deepseek-ai/dsh-session'
import type { JobId } from './brand.ts'
import type { ForegroundCallView } from './view.ts'

/** One waiting tool call, as its tool offers it. */
export interface ForegroundCallSpec {
  /** Session whose agent runs the call; only that session sees or moves it. */
  readonly owner: SessionId
  /** The tool call that is waiting. */
  readonly callId: string
  /** Job kind the command has, or will have once moved. */
  readonly kind: string
  /** The command text. */
  readonly label: string
  /** The command's job when the tool registered one at its start. */
  readonly jobId?: JobId
  /** Make the tool stop waiting and leave the command running as a job. */
  moveToBackground(): void
}

interface Entry {
  readonly spec: ForegroundCallSpec
  readonly startedAt: number
}

/** The commands currently held in the foreground, across every session. */
export class ForegroundCalls {
  private readonly entries = new Set<Entry>()
  private readonly listeners = new Set<(owner: SessionId) => void>()

  /**
   * @param refusal - why one more background job cannot start for an owner, or undefined when it can.
   */
  constructor(private readonly refusal: (owner: SessionId) => string | undefined) {}

  /**
   * Offer one waiting call until the returned function runs.
   * @param spec - the call, its command, and how to stop waiting for it.
   * @returns withdraws the offer; idempotent.
   */
  offer(spec: ForegroundCallSpec): () => void {
    const entry: Entry = { spec, startedAt: Date.now() }
    this.entries.add(entry)
    this.notify(spec.owner)
    return () => { this.withdraw(entry) }
  }

  /**
   * List one session's waiting calls in start order.
   * @param owner - reading session.
   * @returns fresh projections.
   */
  list(owner: SessionId): ForegroundCallView[] {
    return [...this.entries]
      .filter(entry => entry.spec.owner === owner)
      .map(({ spec, startedAt }) => ({
        callId: spec.callId,
        kind: spec.kind,
        label: spec.label,
        startedAt,
        ...spec.jobId !== undefined ? { jobId: spec.jobId } : {},
      }))
  }

  /**
   * Move one waiting call to the background. The offer is withdrawn first, so
   * a second request cannot reach the tool. A call that still has to register
   * its job is refused while the owner is at its job limit: the tool would
   * otherwise have to stop the command.
   * @param callId - the waiting tool call.
   * @param owner - requesting session.
   * @returns `moved`, or `not-waiting` when the session holds no such call.
   */
  move(callId: string, owner: SessionId): 'moved' | 'not-waiting' {
    const entry = [...this.entries].find(({ spec }) => spec.owner === owner && spec.callId === callId)
    if (entry === undefined) return 'not-waiting'
    if (entry.spec.jobId === undefined) {
      const refusal = this.refusal(owner)
      if (refusal !== undefined) throw new Error(refusal)
    }
    this.withdraw(entry)
    entry.spec.moveToBackground()
    return 'moved'
  }

  /**
   * Hear about every change to a session's waiting calls.
   * @param listener - receives the session whose list changed.
   * @returns unsubscribes the listener.
   */
  subscribe(listener: (owner: SessionId) => void): () => void {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }

  private withdraw(entry: Entry): void {
    if (this.entries.delete(entry)) this.notify(entry.spec.owner)
  }

  private notify(owner: SessionId): void {
    for (const listener of this.listeners) listener(owner)
  }
}
