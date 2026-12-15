/** Two-press stop control shared by the header list and the Tasks tab. */
import { useEffect, useState } from 'react'
import type { JobView } from '@deepseek-ai/dsh-api-job-controller/client'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { KillState } from './JobItem.tsx'

/** How long an armed kill waits for its confirming press before disarming. */
const KILL_ARM_MS = 3_000

/** How long a failed kill keeps its hint before the button resets. */
const KILL_FAILED_MS = 4_000

/**
 * Track the one stop control that is armed, pending, or showing its failure.
 * @param sessionId - session whose jobs are listed.
 * @param rows - current roster rows.
 * @param killJob - requests the kill and reports its admission.
 * @returns the control for one row; undefined while that row cannot be stopped.
 */
export function useKill(
  sessionId: SessionId,
  rows: readonly JobView[],
  killJob: (sessionId: SessionId, jobId: string) => Promise<boolean>,
): (job: JobView) => { state: KillState; onPress: () => void } | undefined {
  // One kill affordance advances at a time: arming a row disarms any other.
  const [killPhase, setKillPhase] = useState<{ key: string; state: Exclude<KillState, 'idle'> } | undefined>(undefined)

  // An armed kill disarms on a timer, and a failed one clears its hint; the
  // pending phase instead waits for the RPC (or the row's own status flip).
  // The cleanup clears the timer on every phase change, so a firing timer
  // always describes the current phase and may reset unconditionally.
  useEffect(() => {
    if (killPhase === undefined || killPhase.state === 'pending') return
    const timer = setTimeout(
      () => { setKillPhase(undefined) },
      killPhase.state === 'armed' ? KILL_ARM_MS : KILL_FAILED_MS,
    )
    return () => { clearTimeout(timer) }
  }, [killPhase])

  // A phase whose row stopped being killable (settled, stopping, removed)
  // has no button to describe any more.
  useEffect(() => {
    if (killPhase !== undefined
      && !rows.some(job => String(job.id) === killPhase.key && job.status === 'running')) {
      setKillPhase(undefined)
    }
  }, [rows, killPhase])

  const pressKill = (job: JobView): void => {
    const key = String(job.id)
    if (killPhase?.key !== key || killPhase.state !== 'armed') {
      setKillPhase({ key, state: 'armed' })
      return
    }
    setKillPhase({ key, state: 'pending' })
    void killJob(sessionId, key).then((ok) => {
      // An admitted kill stays pending: the unary response (HTTP) and the jobs
      // frames (control stream) have no cross-carrier ordering, so re-enabling
      // here could offer a duplicate kill while the row still reads `running`.
      // The authoritative jobs frame flips the row to `stopping`, which removes
      // the button and clears the phase through the killable-set effect above.
      setKillPhase(current => current?.key === key && !ok
        ? { key, state: 'failed' }
        : current)
    })
  }

  return job => job.status === 'running'
    ? {
      state: killPhase?.key === String(job.id) ? killPhase.state : 'idle',
      onPress: () => { pressKill(job) },
    }
    : undefined
}
