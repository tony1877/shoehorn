/** One command the agent is waiting on, with the control that moves it to the background. */
import type { ForegroundCallView } from '@deepseek-ai/dsh-api-job-controller/client'
import { StateDot } from '@deepseek-ai/dsh-client-ui-primitives/client'
import type { TranslateNS } from '@deepseek-ai/dsh-client-ui-slots/client'
import { formatDuration } from './JobItem.tsx'
import type { NS } from './locales.ts'
import type { MoveControl } from './use-move.ts'
import css from './TasksBody.module.css'

/**
 * Draw one waiting command.
 * @param props - the command, the clock sample, and its move control.
 * @returns the row.
 */
export function WaitingCommand({ call, now, control, t }: {
  call: ForegroundCallView
  now: number
  control: MoveControl
  t: TranslateNS<typeof NS>
}) {
  return (
    <div className={css.waiting}>
      <StateDot state="ongoing" />
      <span className={css.command} title={call.label}>{call.label}</span>
      <span className={css.time}>{formatDuration(now - call.startedAt, t)}</span>
      <button type="button" className={css.action} disabled={control.disabled} onClick={control.onPress}>
        {t(control.label)}
      </button>
    </div>
  )
}
