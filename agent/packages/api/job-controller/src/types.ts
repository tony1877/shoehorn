/**
 * Wire types of the generated `job` Remote namespace: the per-session roster
 * stream, the per-job observation stream, and the human kill, removal, and
 * move to the background. Client-safe: no
 * Host imports.
 * @module @deepseek-ai/dsh-api-job-controller/types
 */

import type { JobId } from '@deepseek-ai/dsh-jobs/types'
import type { ForegroundCallView, JobChunk, JobView } from '@deepseek-ai/dsh-jobs/view'
import type { SessionId } from '@deepseek-ai/dsh-session/types'

export type { ForegroundCallView, JobChunk, JobView } from '@deepseek-ai/dsh-jobs/view'

/** Target of one `job.list` stream: the session whose visible jobs the stream mirrors. */
export interface JobListRequest {
  readonly sessionId: SessionId
}

/**
 * One `job.list` frame: the complete set the session can see — its own jobs
 * plus every unowned job — after a lifecycle change. Whole-set replacement,
 * so a reconnect's first frame is already the truth.
 */
export interface JobListFrame {
  readonly type: 'rows'
  readonly jobs: readonly JobView[]
  /** Commands the session's agent is waiting on; absent when there are none. */
  readonly foreground?: readonly ForegroundCallView[]
}

/** Human-initiated cancellation of one background job visible to a session. */
export interface JobKillRequest {
  /** Session whose job list carries the job; the fenced lookup reads as it. */
  readonly sessionId: SessionId
  readonly jobId: JobId
}

/** Receipt after the registry accepted the human kill request. */
export interface JobKillValue {
  readonly outcome: 'requested' | 'already-finished'
}

/** Deletion of one finished job from a session's job list. */
export interface JobRemoveRequest {
  readonly sessionId: SessionId
  readonly jobId: JobId
}

/** Receipt after the registry dropped the job's record and output. */
export interface JobRemoveValue {
  readonly removed: true
}

/** Move of one command the agent is waiting on to the background. */
export interface JobBackgroundRequest {
  readonly sessionId: SessionId
  /** The waiting tool call, from the frame's `foreground` list. */
  readonly callId: string
}

/** Receipt: the call was told to stop waiting, or was no longer waiting. */
export interface JobBackgroundValue {
  readonly outcome: 'moved' | 'not-waiting'
}

declare module '@deepseek-ai/dsh-typert-protocol' {
  interface RemoteErrorDetailsMap {
    /** The session's job list no longer carries a killable row under that id. */
    'job/not-found': { readonly sessionId: SessionId; readonly jobId: JobId }
    /** Only a finished job can be deleted. */
    'job/still-running': { readonly sessionId: SessionId; readonly jobId: JobId }
    /** The session has no room for one more background job; the command stays in the foreground. */
    'job/limit-reached': { readonly sessionId: SessionId; readonly callId: string }
  }
}

/** Target of one `job.follow` stream: the job, its owning session, and an optional resume offset. */
export interface JobFollowRequest {
  /**
   * Owning session for the fenced read. Omitted for an unowned job, which any
   * caller may observe.
   */
  readonly sessionId?: SessionId
  readonly jobId: JobId
  /**
   * Absolute byte offset to resume from (a prior frame's `next`). Omitted, the
   * stream starts at the oldest retained byte.
   */
  readonly from?: number
}

/**
 * Job observation stream frames: one `opened` anchor carrying the job's
 * projection (its `output.earliest` and `output.total` at open time) and the
 * offset the first `output` frame continues from, then coalesced `output`
 * batches, then — once the job has settled and its ring is drained — one
 * terminal `status` carrying the settled projection, after which the stream
 * closes normally. Status rides the same stream as output so settlement can
 * never race a still-open output channel.
 */
export type JobFollowFrame =
  | {
    readonly type: 'opened'
    readonly job: JobView
    /** Offset the first `output` frame continues from. */
    readonly from: number
  }
  | {
    readonly type: 'output'
    readonly chunks: readonly JobChunk[]
    /** Offset to resume from after this frame. */
    readonly next: number
    /** Bytes between the requested offset and `chunks` were already evicted. */
    readonly lossy?: true
  }
  | {
    readonly type: 'status'
    readonly job: JobView
  }
