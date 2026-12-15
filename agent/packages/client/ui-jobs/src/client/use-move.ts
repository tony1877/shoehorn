/** Move-to-background control shared by the composer strip and the Tasks tab. */
import { useState } from 'react'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { JobKey } from './locales.ts'

/** How a move ended: accepted (or the command had already finished), refused at the job limit, or failed. */
export type MoveResult = 'ok' | 'limit' | 'failed'

/** Button copy and availability for one waiting command. */
export interface MoveControl {
  readonly label: JobKey
  readonly disabled: boolean
  readonly onPress: () => void
}

/** Button copy per request state. */
const LABELS: Record<MoveResult, JobKey> = { ok: 'move.pending', limit: 'move.limit', failed: 'move.failed' }

/**
 * Track the move requested for a waiting command. An accepted move stays
 * pending until the roster stream drops the command's row.
 * @param sessionId - session whose agent waits.
 * @param move - requests the move.
 * @returns the control for one waiting tool call.
 */
export function useMove(
  sessionId: SessionId,
  move: (sessionId: SessionId, callId: string) => Promise<MoveResult>,
): (callId: string) => MoveControl {
  const [phase, setPhase] = useState<{ callId: string; result: MoveResult } | undefined>(undefined)
  return (callId) => {
    const result = phase?.callId === callId ? phase.result : undefined
    return {
      label: result === undefined ? 'move.action' : LABELS[result],
      disabled: result === 'ok',
      onPress: () => {
        setPhase({ callId, result: 'ok' })
        void move(sessionId, callId).then((next) => {
          setPhase(current => current?.callId === callId ? { callId, result: next } : current)
        })
      },
    }
  }
}
