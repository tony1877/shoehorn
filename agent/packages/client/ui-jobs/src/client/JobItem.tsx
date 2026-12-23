/** The job row and its formatting, shared by the header list and the Tasks tab. */
import { useMemo } from 'react'
import type { JobView, ObservedJob } from '@deepseek-ai/dsh-api-job-controller/client'
import {
  IconChevronDownOutlineRegular, IconStopFillRegular, IconTrashOutlineRegular, StateDot, TerminalBlock,
  type StateDotState, type TerminalBlockLabels,
} from '@deepseek-ai/dsh-client-ui-primitives/client'
import type { TranslateNS } from '@deepseek-ai/dsh-client-ui-slots/client'
import type { NS } from './locales.ts'
import css from './JobListAction.module.css'

/**
 * Whether a job still runs or is stopping.
 * @param job - roster row.
 * @returns true until the job settles.
 */
export function isLive(job: JobView): boolean {
  return job.status === 'running' || job.status === 'stopping'
}

/**
 * Whether the row offers an output panel: every live job (its output may
 * still arrive) and a settled one that left retained output behind.
 * @param job - roster row.
 * @returns true when the row can expand.
 */
export function isObservable(job: JobView): boolean {
  return isLive(job) || job.output.total > 0
}

/** The one-line qualifier beside the status: live progress while running, the terminal reason once settled. */
function jobDetail(job: JobView): string | undefined {
  return job.progress ?? job.detail
}

/** Closed-union exhaustiveness fence for the wire status set. */
/* v8 ignore next 3 -- closed-union backstop; only reached if a status is forged */
function assertNever(value: never): never {
  throw new Error(`unhandled job status: ${JSON.stringify(value)}`)
}

/**
 * Status marker semantics. `stopping` and `killed` share the attention color:
 * both mean the work ended (or is ending) on request rather than on its own.
 */
function dotState(status: JobView['status']): StateDotState {
  switch (status) {
    case 'running': return 'ongoing'
    case 'stopping': return 'warning'
    case 'completed': return 'done'
    case 'killed': return 'warning'
    case 'failed': return 'error'
    /* v8 ignore next -- closed wire status union */
    default: return assertNever(status)
  }
}

function statusLabel(status: JobView['status'], t: TranslateNS<typeof NS>): string {
  switch (status) {
    case 'running': return t('status.running')
    case 'stopping': return t('status.stopping')
    case 'completed': return t('status.completed')
    case 'killed': return t('status.killed')
    case 'failed': return t('status.failed')
    /* v8 ignore next -- closed wire status union */
    default: return assertNever(status)
  }
}

/**
 * Elapsed time in at most two adjacent units. A job that outlives an hour is
 * already exceptional, so hours is the widest unit — beyond that the figure
 * stays in hours rather than growing a day/month vocabulary no producer
 * currently reaches.
 * @param elapsedMs - elapsed milliseconds; negative reads as zero.
 * @param t - the job dictionary.
 * @returns localized duration.
 */
export function formatDuration(elapsedMs: number, t: TranslateNS<typeof NS>): string {
  const total = Math.max(0, Math.floor(elapsedMs / 1_000))
  const seconds = total % 60
  const minutes = Math.floor(total / 60) % 60
  const hours = Math.floor(total / 3_600)
  if (hours > 0) return t('duration.hours', { hours, minutes })
  if (minutes > 0) return t('duration.minutes', { minutes, seconds })
  return t('duration.seconds', { seconds })
}

/** Localized display copy for the embedded terminal panel. */
function terminalLabels(t: TranslateNS<typeof NS>): TerminalBlockLabels {
  return {
    commandLine: line => t('terminal.commandLine', { n: line }),
    // The labels contract requires exit-fact formatters, but this panel never
    // passes exit facts, so TerminalBlock never invokes them.
    /* v8 ignore next */
    signal: signal => t('terminal.signal', { signal }),
    /* v8 ignore next */
    exitCode: code => t('terminal.exitCode', { code }),
    noExitCode: t('terminal.noExitCode'),
    running: t('terminal.running'),
    failed: t('terminal.failed'),
    done: t('terminal.done'),
    copy: t('terminal.copy'),
    copied: t('terminal.copied'),
    noOutput: t('terminal.noOutput'),
    collapseAria: t('terminal.collapseAria'),
    collapse: t('terminal.collapse'),
    // The panel never caps lines (it scrolls), so the fold controls that
    // would invoke these stay unrendered.
    /* v8 ignore next */
    expandAria: hidden => t('terminal.expandAria', { n: hidden }),
    /* v8 ignore next */
    expand: hidden => t('terminal.expand', { n: hidden }),
  }
}

/**
 * Live rows first in start order, then settled rows newest-first. Two rows
 * that settled in the same millisecond fall back to start order, so the sort
 * never depends on the host's map iteration.
 * @param jobs - roster rows.
 * @returns a sorted copy.
 */
export function ordered(jobs: readonly JobView[]): JobView[] {
  return [...jobs].sort((left, right) => {
    const liveLeft = isLive(left)
    if (liveLeft !== isLive(right)) return liveLeft ? -1 : 1
    if (liveLeft) return left.startedAt - right.startedAt
    const finished = (right.finishedAt ?? right.startedAt) - (left.finishedAt ?? left.startedAt)
    return finished !== 0 ? finished : left.startedAt - right.startedAt
  })
}

/**
 * Two-press kill affordance state: `armed` waits for the confirming second
 * press (and disarms on a timer), `pending` covers the in-flight RPC until the
 * row's own status flip removes the button, `failed` shows briefly after a
 * rejected kill.
 */
export type KillState = 'idle' | 'armed' | 'pending' | 'failed'

/**
 * One job row plus, when observable and expanded, its live output panel.
 * @param props - the row, its observation, and the controls it offers.
 * @returns the list item.
 */
export function JobItem({ job, view, expanded, now, onToggle, kill, remove, t }: {
  job: JobView
  view: ObservedJob | undefined
  expanded: boolean
  /** Clock sample live rows derive their running duration from. */
  now: number
  onToggle: () => void
  /** Present on running rows: the human-kill button state and press handler. */
  kill?: { state: KillState; onPress: () => void }
  /** Present where finished rows can be deleted one at a time. */
  remove?: () => void
  t: TranslateNS<typeof NS>
}) {
  const live = isLive(job)
  const status = statusLabel(job.status, t)
  const detail = jobDetail(job)
  const observable = isObservable(job)
  const labels = useMemo(() => terminalLabels(t), [t])
  const elapsed = live ? now - job.startedAt : (job.finishedAt ?? job.startedAt) - job.startedAt
  const duration = formatDuration(elapsed, t)
  const durationCell = (
    <span
      className={css.duration}
      title={t(live ? 'duration.title.live' : 'duration.title.done', { duration })}
    >
      {duration}
    </span>
  )
  const body = live
    ? (
      <>
        <StateDot state={dotState(job.status)} className={css.rowDot} />
        <span className={css.main}>
          <span className={css.primary}>
            <span className={css.label} title={job.label}>{job.label}</span>
          </span>
          <span className={css.secondary} title={detail ?? status}>
            <span className={css.kind}>{job.kind}</span>
            {detail !== undefined ? <span className={css.status}>{detail}</span> : null}
            {durationCell}
          </span>
        </span>
        {/* A live row is always observable: its output may still arrive. */}
        <span className={css.chevronBox}>
          <IconChevronDownOutlineRegular size={12} className={expanded ? `${css.chevron} ${css.chevronOpen}` : css.chevron} />
        </span>
      </>
    )
    : (
      <>
        <StateDot state={dotState(job.status)} className={css.rowDot} />
        <span className={css.kind}>{job.kind}</span>
        <span className={css.label} title={job.label}>{job.label}</span>
        <span className={css.status} title={detail ?? status}>{detail ?? status}</span>
        {durationCell}
        {observable
          ? (
            <span className={css.chevronBox}>
              <IconChevronDownOutlineRegular size={12} className={expanded ? `${css.chevron} ${css.chevronOpen}` : css.chevron} />
            </span>
          )
          : null}
      </>
    )
  const killTitle = kill === undefined
    ? undefined
    : kill.state === 'armed'
      ? t('kill.confirm')
      : kill.state === 'failed' ? t('kill.failed') : t('kill.stop', { label: job.label })
  return (
    <li className={css.item}>
      <div className={live ? `${css.rowLine} ${css.rowLineLive}` : css.rowLine}>
        {observable
          ? (
            <button
              type="button"
              className={live ? css.row : `${css.row} ${css.rowSettled}`}
              aria-expanded={expanded}
              aria-label={t(expanded ? 'row.collapseAria' : 'row.expandAria', { label: job.label })}
              onClick={onToggle}
            >
              {body}
            </button>
          )
          : (
            <span className={`${css.row} ${css.rowSettled} ${css.rowStatic}`}>
              {body}
            </span>
          )}
        {kill !== undefined
          ? (
            <button
              type="button"
              className={
                kill.state === 'armed'
                  ? `${css.stop} ${css.stopArmed}`
                  : kill.state === 'failed' ? `${css.stop} ${css.stopFailed}` : css.stop
              }
              data-kill-state={kill.state}
              disabled={kill.state === 'pending'}
              aria-label={killTitle}
              title={killTitle}
              onClick={kill.onPress}
            >
              <IconStopFillRegular size={10} />
              {/* The armed press must be legible without hover: the button
                  widens into a labeled confirm pill instead of a tint only. */}
              {kill.state === 'armed' ? <span className={css.stopLabel}>{t('kill.confirmAction')}</span> : null}
            </button>
          )
          : null}
        {remove !== undefined
          ? (
            <button
              type="button"
              className={css.stop}
              aria-label={t('row.delete', { label: job.label })}
              title={t('row.delete', { label: job.label })}
              onClick={remove}
            >
              <IconTrashOutlineRegular size={12} />
            </button>
          )
          : null}
      </div>
      {expanded && view !== undefined
        ? (
          <div className={css.panel}>
            {view.gapBefore ? <div className={css.notice}>{t('output.gap')}</div> : null}
            {view.error !== undefined
              ? <div className={`${css.notice} ${css.noticeError}`}>{t('output.error', { error: view.error })}</div>
              : null}
            <TerminalBlock
              command={job.label}
              output={view.text}
              running={live}
              copyText={job.label}
              // The row above the panel already carries the state dot.
              runStateDot={false}
              // The panel scrolls its output (a stylesheet height cap) instead
              // of collapsing the middle.
              maxLines={Number.POSITIVE_INFINITY}
              labels={labels}
            />
          </div>
        )
        : null}
    </li>
  )
}
