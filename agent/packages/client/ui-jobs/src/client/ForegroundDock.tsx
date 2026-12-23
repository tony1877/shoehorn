/** Strip above the composer for a command the agent is waiting on. */
import { useEffect } from 'react'
import type { ForegroundCallView, JobsSnapshot } from '@deepseek-ai/dsh-api-job-controller/client'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { InjectFace, PropsLocale, PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots/client'
import type {} from '@deepseek-ai/dsh-client-ui-conversation/client'
import type { NS } from './locales.ts'
import { useClock } from './use-clock.ts'
import { useMove, type MoveResult } from './use-move.ts'
import { WaitingCommand } from './WaitingCommand.tsx'
import css from './TasksBody.module.css'

/** Registration-side face of the strip. */
export interface ForegroundDockInjected {
  hooks: {
    /** Client jobs snapshot bound by the renderer as useJobs. */
    jobs: {
      getSnapshot(): JobsSnapshot
      subscribe(listener: () => void): () => void
    }
  }
  /** Keep one session's roster current while the strip is mounted. */
  watchRows: (sessionId: SessionId) => () => void
  /** Move one waiting command to the background. */
  move: (sessionId: SessionId, callId: string) => Promise<MoveResult>
}

/** Full props of the strip. */
export type ForegroundDockProps =
  PropsRuntime<'conversation.input.dock'> & PropsLocale<typeof NS> & InjectFace<ForegroundDockInjected>

/** Stable empty list so a session that waits for nothing keeps one array identity. */
const NONE: readonly ForegroundCallView[] = []

/** Commands shorter than this never show the strip, so quick calls do not make the composer jump. */
const SHOW_AFTER_MS = 2_000

/**
 * Show each command the agent has been waiting on for a moment, with the
 * control that moves it to the background.
 * @param props - session identity, the jobs snapshot hook, and the move request.
 * @returns the strip, or null while there is nothing to move.
 */
export function ForegroundDock({ sessionId, useJobs, watchRows, move, t }: ForegroundDockProps) {
  const calls = useJobs(state => state.foreground[sessionId]) ?? NONE
  const now = useClock(calls.length > 0)
  const moveOf = useMove(sessionId, move)
  useEffect(() => watchRows(sessionId), [sessionId, watchRows])

  const shown = calls.filter(call => now - call.startedAt >= SHOW_AFTER_MS)
  if (shown.length === 0) return null
  return (
    <section className={css.dock} aria-label={t('section.foreground')}>
      {shown.map(call => <WaitingCommand key={call.callId} call={call} now={now} control={moveOf(call.callId)} t={t} />)}
    </section>
  )
}
