/** The Tasks tab's subagent section: this chat's direct subagents, with open and stop. */
import { useState } from 'react'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import type { SubagentAddress } from '@deepseek-ai/dsh-subagent/client'
import { IconStopFillRegular, StateDot } from '@deepseek-ai/dsh-client-ui-primitives'
import type { PropsLocale, PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots'
import type {} from '@deepseek-ai/dsh-client-ui-jobs/client'
import type { NS } from './locales.ts'
import css from './SubagentTasks.module.css'

/** Business actions supplied by the section's registration. */
export interface SubagentTasksInjected {
  /** Show one subagent's conversation beside the chat. */
  openChildAside: (address: SubagentAddress) => void
  /** Stop one subagent's current turn; resolves whether the Host accepted it. */
  stopChild: (childSessionId: SessionId, parentSessionId: SessionId) => Promise<boolean>
}

/** Full props of the subagent section. */
export type SubagentTasksProps =
  PropsRuntime<'sidebar.right.tab.tasks.section'> & SubagentTasksInjected & PropsLocale<typeof NS>

/**
 * List the session's direct subagents, running ones first.
 * @param props - session facts, navigation, and the stop request.
 * @returns the section, or null without subagents.
 */
export function SubagentTasks({
  sessionId, useSessions, useSessionStatus, openChildAside, stopChild, t,
}: SubagentTasksProps) {
  const catalog = useSessions(state => state.projectionsBySession[sessionId]?.values.subagentCatalog)
  const summaries = useSessions(state => state.byId)
  const statuses = useSessionStatus(value => value)
  const [failed, setFailed] = useState<SessionId | undefined>(undefined)
  if (catalog === undefined || catalog.length === 0) return null

  const entries = catalog.map(entry => ({
    entry,
    label: entry.label ?? entry.id,
    running: (statuses.get(entry.id)?.running ?? summaries[entry.id]?.running) === true,
  })).sort((left, right) => Number(right.running) - Number(left.running))

  return (
    <section className={css.section} aria-label={t('tasks.section')}>
      <h3 className={css.heading}>{t('tasks.section')}</h3>
      <ul className={css.list}>
        {entries.map(({ entry, label, running }) => {
          const { id, mode } = entry
          const title = summaries[id]?.title
          const text = (
            <>
              <StateDot state={running ? 'ongoing' : 'idle'} />
              <span className={css.label}>{label}</span>
              <span className={css.detail}>
                {failed === id ? t('tasks.stopFailed') : title ?? t(running ? 'activity.running' : 'activity.inactive')}
              </span>
            </>
          )
          return (
            <li key={id} className={css.row}>
              {mode === 'external'
                ? <span className={css.open}>{text}</span>
                : (
                  <button
                    type="button"
                    className={css.open}
                    aria-label={t('open.sidebar.aria', { label })}
                    onClick={() => { openChildAside({ parentSessionId: sessionId, childSessionId: id, mode }) }}
                  >
                    {text}
                  </button>
                )}
              {/* Only a continuable child accepts an interrupt from its parent's address. */}
              {running && mode === 'continuable'
                ? (
                  <button
                    type="button"
                    className={css.stop}
                    aria-label={t('tasks.stop', { label })}
                    title={t('tasks.stop', { label })}
                    onClick={() => {
                      setFailed(undefined)
                      void stopChild(id, sessionId).then((ok) => { if (!ok) setFailed(id) })
                    }}
                  >
                    <IconStopFillRegular size={10} />
                  </button>
                )
                : null}
            </li>
          )
        })}
      </ul>
    </section>
  )
}
