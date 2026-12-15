import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import type { JobsSnapshot, JobView } from '@deepseek-ai/dsh-api-job-controller/client'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import {
  IconChevronDownOutlineRegular, MenuSurface, StateDot, useAnchoredPosition, useDismissOnOutsidePointer,
} from '@deepseek-ai/dsh-client-ui-primitives'
import type { InjectFace, PropsLocale, PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots'
import { isLive, isObservable, JobItem, ordered } from './JobItem.tsx'
import type { NS } from './locales.ts'
import { useKill } from './use-kill.ts'
import type {} from '@deepseek-ai/dsh-client-ui-conversation/client'
import css from './JobListAction.module.css'

/** Registration-side business face for the job list. */
export interface JobListInjected {
  hooks: {
    /** Client jobs snapshot (rosters and observations) bound by the renderer as useJobs. */
    jobs: {
      getSnapshot(): JobsSnapshot
      subscribe(listener: () => void): () => void
    }
  }
  /**
   * Keep one session's roster current while the list is mounted; returns the
   * stop function. Reference-counted by the client service.
   */
  watchRows: (sessionId: SessionId) => () => void
  /**
   * Start observing one job's live output; returns the stop function.
   * Reference-counted by the client service, so panels can overlap safely.
   */
  observe: (sessionId: SessionId | undefined, id: JobView['id']) => () => void
  /**
   * Kill one background job on the human's behalf. Resolves `true` when the
   * registry admitted the request (`requested` or `already-finished`); row
   * state itself converges through the jobs control frames.
   */
  killJob: (sessionId: SessionId, jobId: string) => Promise<boolean>
  /** Delete one finished job; resolves whether the registry dropped it. */
  removeJob: (sessionId: SessionId, jobId: string) => Promise<boolean>
  /** Open the Tasks tab in the right Sidebar. */
  openTasks: () => void
}

/** Full props for the session-header job-list action. */
export type JobListActionProps =
  PropsRuntime<'conversation.session.header.actions'>
  & PropsLocale<typeof NS>
  & InjectFace<JobListInjected>

/** Stable empty list so a session with no jobs keeps one array identity. */
const NO_JOBS: readonly JobView[] = []

/** Minimum gap kept between the popover and the viewport edges (the Menu primitive's portal margin). */
const VIEWPORT_MARGIN = 12

/** Distance between the trigger's bottom edge and the popover. */
const MENU_GAP = 5

/** Unplaced list: hidden but laid out so the first placement measures real dimensions. */
const MEASURE_STYLE: CSSProperties = { visibility: 'hidden', left: 0, top: 0 }

/** Keyboard-reachable controls inside the list, in document order. */
const FOCUSABLE = 'button:not(:disabled), a[href], [tabindex]:not([tabindex="-1"])'

/**
 * Session-header entry point for this session's background jobs. Mounting it
 * keeps the session's roster stream open; it renders nothing at all until the
 * session can see at least one job. Expanding an observable row (a live job,
 * or a settled one with retained output) starts its observation stream, and
 * collapsing (or closing the popover) stops it — output only flows while
 * someone is watching. A running row carries a two-press stop button that
 * requests a human kill through the job controller.
 * @param props - runtime slot currency, the jobs snapshot hook, the roster,
 *   observation, and kill controls, and the namespace translator.
 * @returns the trigger and its popover list, or null when there is nothing to show.
 */
export function JobListAction({ sessionId, useJobs, watchRows, observe, killJob, removeJob, openTasks, t }: JobListActionProps) {
  const jobs = useJobs(state => state.rows[sessionId]) ?? NO_JOBS
  const observedViews = useJobs(state => state.observed)
  const [open, setOpen] = useState(false)
  const [expandedKey, setExpandedKey] = useState<string | undefined>(undefined)
  const [now, setNow] = useState(() => Date.now())
  // Settled-section fold: an explicit user toggle wins; before one, the tail
  // folds only while live work exists (a settled-only list opens expanded).
  const [settledOpen, setSettledOpen] = useState<boolean | undefined>(undefined)
  const rootRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const menuRef = useRef<HTMLDivElement>(null)

  const rows = useMemo(() => ordered(jobs), [jobs])
  const liveRows = useMemo(() => rows.filter(isLive), [rows])
  const settledRows = useMemo(
    () => rows.filter(job => !isLive(job)),
    [rows],
  )
  const settledExpanded = settledOpen ?? liveRows.length === 0
  const visibleCount = liveRows.length + settledRows.length

  // The popover portals to the document body: the session header sits in a
  // clipping column that the right sidebar borders or overlaps, so an in-place
  // popover is cut off or covered there.
  const menuPosition = useAnchoredPosition({
    open, anchorRef: rootRef, panelRef: menuRef, gap: MENU_GAP, margin: VIEWPORT_MARGIN,
  })
  useDismissOnOutsidePointer(rootRef, open, setOpen, menuRef)

  // The roster follows the mounted session: one stream while this control
  // lives, released with it.
  useEffect(() => watchRows(sessionId), [sessionId, watchRows])

  // The clock only runs while an open list is showing something that moves.
  useEffect(() => {
    if (!open || liveRows.length === 0) return
    setNow(Date.now())
    const timer = setInterval(() => { setNow(Date.now()) }, 1_000)
    return () => { clearInterval(timer) }
  }, [open, liveRows.length])

  // Observation follows visibility: the stream opens when an observable panel
  // expands and closes when it collapses, unmounts, or the popover closes.
  const expandedRow = open && expandedKey !== undefined
    ? rows.find(job => String(job.id) === expandedKey)
    : undefined
  const activeJob = expandedRow !== undefined && isObservable(expandedRow) ? expandedRow.id : undefined
  useEffect(() => {
    if (activeJob === undefined) return
    return observe(sessionId, activeJob)
  }, [sessionId, activeJob, observe])

  // The last visible job disappearing removes this control; close first so
  // focus does not vanish from an unmounting node.
  useEffect(() => {
    if (visibleCount === 0 && open) setOpen(false)
  }, [visibleCount, open])

  // An expanded row that left the list (owner disposal) folds its panel.
  useEffect(() => {
    if (expandedKey !== undefined && !rows.some(job => String(job.id) === expandedKey)) {
      setExpandedKey(undefined)
    }
  }, [rows, expandedKey])

  const killOf = useKill(sessionId, rows, killJob)

  if (visibleCount === 0) return null

  const countKey = liveRows.length > 0
    ? (liveRows.length === 1 ? 'count.live.one' : 'count.live.other')
    : (visibleCount === 1 ? 'count.idle.one' : 'count.idle.other')
  const countLabel = t(countKey, { count: liveRows.length > 0 ? liveRows.length : visibleCount })

  const clearSettled = (): void => {
    for (const job of settledRows) void removeJob(sessionId, String(job.id))
  }

  // The portaled list sits at the end of the document, so Tab is bridged to
  // keep the in-place order: the trigger leads into the list, and leaving
  // either end of the list returns to the trigger's position in the page.
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (!open) return
    const trigger = triggerRef.current
    if (event.key === 'Escape') {
      event.preventDefault()
      setOpen(false)
      trigger?.focus()
      return
    }
    const menu = menuRef.current
    /* v8 ignore next -- both refs are attached while the open list renders. */
    if (event.key !== 'Tab' || trigger === null || menu === null) return
    const focusable = [...menu.querySelectorAll<HTMLElement>(FOCUSABLE)]
    if (event.target === trigger) {
      // Every list carries a control: a live row's toggle or the settled section's buttons.
      if (event.shiftKey) return
      event.preventDefault()
      focusable[0]?.focus()
    } else if (event.shiftKey ? event.target === focusable[0] : event.target === focusable.at(-1)) {
      // Shift+Tab lands on the trigger itself; Tab continues from it to the
      // control that follows the trigger.
      if (event.shiftKey) event.preventDefault()
      trigger.focus()
    }
  }

  const item = (job: JobView) => {
    const kill = killOf(job)
    return (
      <JobItem
        key={String(job.id)}
        job={job}
        view={isObservable(job) ? observedViews[String(job.id)] : undefined}
        expanded={expandedKey === String(job.id)}
        now={now}
        onToggle={() => {
          setExpandedKey(current => current === String(job.id) ? undefined : String(job.id))
        }}
        {...kill === undefined ? {} : { kill }}
        t={t}
      />
    )
  }

  return (
    <div ref={rootRef} onKeyDown={onKeyDown}>
      <button
        ref={triggerRef}
        type="button"
        className={css.trigger}
        aria-expanded={open}
        aria-label={countLabel}
        onClick={() => {
          // Sample the clock in the same commit that opens the list: the
          // mount-time value predates every job, so the first painted frame
          // would otherwise clamp a long-running row to zero until the
          // open effect corrects it a frame later.
          setNow(Date.now())
          setOpen(current => !current)
        }}
      >
        {liveRows.length > 0 ? <StateDot state="ongoing" className={css.triggerDot} /> : null}
        <span className={css.count}>{countLabel}</span>
        <IconChevronDownOutlineRegular size={12} className={open ? css.triggerOpen : undefined} />
      </button>
      {open
        ? createPortal(
          <MenuSurface ref={menuRef} className={css.menu} style={menuPosition ?? MEASURE_STYLE}>
            <ul className={css.menuBody} aria-label={t('list.aria')}>
              {liveRows.length > 0
                ? <li className={css.sectionHeader} aria-hidden="true">{t('section.live')}</li>
                : null}
              {liveRows.map(item)}
              {settledRows.length > 0
                ? (
                  <li className={css.sectionHeader}>
                    <button
                      type="button"
                      className={css.sectionToggle}
                      aria-expanded={settledExpanded}
                      onClick={() => { setSettledOpen(!settledExpanded) }}
                    >
                      <IconChevronDownOutlineRegular size={12} className={settledExpanded ? `${css.sectionChevron} ${css.sectionChevronOpen}` : css.sectionChevron} />
                      {t('section.settledCount', { count: settledRows.length })}
                    </button>
                    <button type="button" className={css.sectionClear} onClick={clearSettled}>
                      {t('section.clear')}
                    </button>
                  </li>
                )
                : null}
              {settledExpanded ? settledRows.map(item) : null}
            </ul>
            <button
              type="button"
              className={css.openTasks}
              onClick={() => {
                setOpen(false)
                openTasks()
              }}
            >
              {t('tasks.open')}
            </button>
          </MenuSurface>,
          document.body,
        )
        : null}
    </div>
  )
}
