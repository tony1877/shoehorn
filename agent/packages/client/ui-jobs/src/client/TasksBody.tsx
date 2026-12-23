/** The Tasks tab: what this chat's agent plans, waits for, runs, and has finished. */
import { useEffect, useMemo, useState } from 'react'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { ForegroundCallView, JobView } from '@deepseek-ai/dsh-api-job-controller/client'
import type { TodoItem } from '@deepseek-ai/dsh-tool-todo/client'
import { StateDot, type StateDotState } from '@deepseek-ai/dsh-client-ui-primitives/client'
import type { InjectFace, PropsLocale, PropsRenderSlots, PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots/client'
import type {} from '@deepseek-ai/dsh-client-ui-sidebar-right/client'
import type { ForegroundDockInjected } from './ForegroundDock.tsx'
import { isLive, isObservable, JobItem, ordered } from './JobItem.tsx'
import type { JobKey, NS } from './locales.ts'
import { useClock } from './use-clock.ts'
import { useKill } from './use-kill.ts'
import { useMove } from './use-move.ts'
import { WaitingCommand } from './WaitingCommand.tsx'
import css from './TasksBody.module.css'

declare module '@deepseek-ai/dsh-client-ui-slots/client' {
  interface SlotMap {
    /** Further sections of the Tasks tab, between the waiting commands and the background jobs. */
    'sidebar.right.tab.tasks.section': { kind: 'list'; scope: 'session' }
  }
}

/** Registration-side face of the Tasks tab: the strip's, plus observing, stopping, and deleting jobs. */
export interface TasksInjected extends ForegroundDockInjected {
  /** Start observing one job's live output; returns the reference-counted stop function. */
  observe: (sessionId: SessionId | undefined, id: JobView['id']) => () => void
  /** Kill one background job on the human's behalf; resolves whether the registry admitted the request. */
  killJob: (sessionId: SessionId, jobId: string) => Promise<boolean>
  /** Delete one finished job; resolves whether the registry dropped it. */
  removeJob: (sessionId: SessionId, jobId: string) => Promise<boolean>
}

/** Full props of the Tasks tab body. */
export type TasksBodyProps =
  PropsRuntime<'sidebar.right.pane.tab'>
  & PropsRenderSlots<'sidebar.right.tab.tasks.section'>
  & PropsLocale<typeof NS>
  & InjectFace<TasksInjected>

/** Stable empty lists so an idle session keeps its array identities. */
const NO_JOBS: readonly JobView[] = []
const NO_CALLS: readonly ForegroundCallView[] = []

/** To-do status markers and their spoken names. */
const TODO: Record<TodoItem['status'], { dot: StateDotState; label: JobKey }> = {
  completed: { dot: 'done', label: 'todo.done' },
  in_progress: { dot: 'ongoing', label: 'todo.active' },
  pending: { dot: 'idle', label: 'todo.pending' },
}

/**
 * Show one session's to-do list, the commands its agent waits for, further
 * registered sections, and its background jobs with stop and delete controls.
 * @param props - session facts, the jobs snapshot hook, and the job requests.
 * @returns the tab body.
 */
export function TasksBody({
  sessionId, useJobs, useTabInfo, useProjection, watchRows, observe, killJob, removeJob, move, renderSlot, t,
}: TasksBodyProps) {
  const { visible } = useTabInfo().tab
  const jobs = useJobs(state => state.rows[sessionId]) ?? NO_JOBS
  const calls = useJobs(state => state.foreground[sessionId]) ?? NO_CALLS
  const observed = useJobs(state => state.observed)
  const todos = useProjection('todos') ?? []
  const [expandedKey, setExpandedKey] = useState<string | undefined>(undefined)
  const [deleteFailed, setDeleteFailed] = useState(false)

  // A command whose tool registered a job at its start is one task: it shows
  // as the waiting command until the agent stops waiting for it.
  const rows = useMemo(() => {
    const waiting = new Set(calls.map(call => call.jobId))
    return ordered(jobs.filter(job => !waiting.has(job.id)))
  }, [jobs, calls])
  const live = rows.filter(isLive)
  const finished = rows.filter(job => !isLive(job))
  const now = useClock(visible && (live.length > 0 || calls.length > 0))
  const killOf = useKill(sessionId, rows, killJob)
  const moveOf = useMove(sessionId, move)

  useEffect(() => visible ? watchRows(sessionId) : undefined, [visible, sessionId, watchRows])

  // Output flows only while the panel showing it is on screen.
  const expanded = rows.find(job => String(job.id) === expandedKey)
  const followed = visible && expanded !== undefined && isObservable(expanded) ? expanded.id : undefined
  useEffect(
    () => followed === undefined ? undefined : observe(sessionId, followed),
    [sessionId, followed, observe],
  )

  const remove = (targets: readonly JobView[]): void => {
    setDeleteFailed(false)
    void Promise.all(targets.map(job => removeJob(sessionId, String(job.id)))).then((results) => {
      if (results.includes(false)) setDeleteFailed(true)
    })
  }

  const item = (job: JobView) => {
    const key = String(job.id)
    const kill = killOf(job)
    return (
      <JobItem
        key={key}
        job={job}
        view={isObservable(job) ? observed[key] : undefined}
        expanded={expandedKey === key}
        now={now}
        onToggle={() => { setExpandedKey(current => current === key ? undefined : key) }}
        {...kill === undefined ? {} : { kill }}
        {...isLive(job) ? {} : { remove: () => { remove([job]) } }}
        t={t}
      />
    )
  }

  return (
    <div className={css.root}>
      {todos.length > 0
        ? (
          <section className={css.section} aria-label={t('section.todo')}>
            <h3 className={css.heading}>{t('section.todo')}</h3>
            <ul className={css.list}>
              {todos.map(todo => (
                <li key={todo.content} className={css.todo} data-status={todo.status}>
                  <span role="img" aria-label={t(TODO[todo.status].label)}><StateDot state={TODO[todo.status].dot} /></span>
                  <span>{todo.content}</span>
                </li>
              ))}
            </ul>
          </section>
        )
        : null}
      {calls.length > 0
        ? (
          <section className={css.section} aria-label={t('section.foreground')}>
            <h3 className={css.heading}>{t('section.foreground')}</h3>
            {calls.map(call => <WaitingCommand key={call.callId} call={call} now={now} control={moveOf(call.callId)} t={t} />)}
          </section>
        )
        : null}
      {renderSlot('sidebar.right.tab.tasks.section', {})}
      {live.length > 0
        ? (
          <section className={css.section} aria-label={t('section.background')}>
            <h3 className={css.heading}>{t('section.background')}</h3>
            <ul className={css.list}>{live.map(item)}</ul>
          </section>
        )
        : null}
      {finished.length > 0
        ? (
          <section className={css.section} aria-label={t('section.settledCount', { count: finished.length })}>
            <h3 className={css.heading}>
              {t('section.settledCount', { count: finished.length })}
              <button type="button" className={css.action} onClick={() => { remove(finished) }}>{t('section.clear')}</button>
            </h3>
            {deleteFailed ? <p className={css.error} role="alert">{t('section.deleteFailed')}</p> : null}
            <ul className={css.list}>{finished.map(item)}</ul>
          </section>
        )
        : null}
      <p className={css.empty}>{t('tasks.empty')}</p>
    </div>
  )
}
