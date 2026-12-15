/**
 * Background-job plugin, browser half: contributes the session-header job
 * list, the strip that moves a waiting command to the background, and the
 * Tasks tab of the right Sidebar. Job rows, per-row observation streams,
 * and the human kill all go through the `jobs` client service; this plugin
 * holds no transport state of its own.
 */
import type { Context as ClientContext } from '@deepseek-ai/cordis'
import type { JobId } from '@deepseek-ai/dsh-jobs/brand'
import type { SessionId } from '@deepseek-ai/dsh-session/types'
import { IconChecklistOutlineRegular } from '@deepseek-ai/dsh-client-ui-primitives'
import { ForegroundDock, type ForegroundDockInjected } from './ForegroundDock.tsx'
import { JobListAction } from './JobListAction.tsx'
import type { JobListInjected } from './JobListAction.tsx'
import { TasksBody, type TasksInjected } from './TasksBody.tsx'
import { TasksTitle } from './TasksTitle.tsx'
import type {} from '@deepseek-ai/dsh-api-job-controller/client'
import type {} from '@deepseek-ai/dsh-client-ui-sidebar-right/client'
import type {} from '@deepseek-ai/dsh-client-locale/client'
import type {} from '@deepseek-ai/dsh-client-ui-renderer/client'
import type {} from '@deepseek-ai/dsh-client-ui-session/client'
import { en, ja, es, fr, de, ru, pt, NS, zh, type JobKey } from './locales.ts'

declare module '@deepseek-ai/dsh-client-ui-slots' {
  interface LocaleNamespaceMap {
    /** Background-job list copy. */
    'job': JobKey
  }
}

export type { JobListActionProps, JobListInjected } from './JobListAction.tsx'
export type { ForegroundDockInjected, ForegroundDockProps } from './ForegroundDock.tsx'
// The tab body's module also declares the section slot other plugins register into.
export type { TasksBodyProps, TasksInjected } from './TasksBody.tsx'

/** Required services: the jobs rosters, observations, and requests, the slot registry, and dictionaries. */
export const inject = ['jobs', 'slots', 'locale']

/** The Tasks tab's kind, and its identity among tab types. */
const TASKS_KIND = 'tasks'
const TASKS_ID = '@deepseek-ai/dsh-client-ui-jobs'

/**
 * Client plugin body: register the dictionaries, the header action, the
 * composer strip, and, where a right Sidebar exists, the Tasks tab.
 * @param ctx - client root context.
 */
export function apply(ctx: ClientContext): void {
  ctx.effect(() => ctx.locale.register(NS, { zh, en, ja, es, fr, de, ru, pt }), 'ui-jobs: dictionaries')
  const t = ctx.locale.bind(NS)
  let openTasks = (): void => {}
  const dock: ForegroundDockInjected = {
    hooks: { jobs: ctx.jobs.state },
    watchRows: sessionId => ctx.jobs.watchRows(sessionId),
    move: async (sessionId, callId) => {
      const result = await ctx.jobs.moveToBackground(sessionId, callId)
      if (result.ok) return 'ok'
      return result.error.code === 'job/limit-reached' ? 'limit' : 'failed'
    },
  }
  // The brand is nominal typing only; the row key is the registry id the
  // roster stream delivered, so the wire boundary stamps it back here.
  const tasks: TasksInjected = {
    ...dock,
    observe: (sessionId, id) => ctx.jobs.observe(sessionId, id),
    killJob: async (sessionId: SessionId, jobId: string) => (await ctx.jobs.kill(sessionId, jobId as JobId)).ok,
    removeJob: async (sessionId: SessionId, jobId: string) => (await ctx.jobs.remove(sessionId, jobId as JobId)).ok,
  }
  ctx.slots.inject(
    'conversation.session.header.actions',
    () => ctx.slots.register({
      name: 'conversation.session.header.actions',
      id: 'job-list',
      // Background work follows the preset label in the header actions band.
      order: 20,
      locale: NS,
      inject: (): JobListInjected => ({ ...tasks, openTasks: () => { openTasks() } }),
    }, JobListAction),
  )
  ctx.slots.inject('conversation.input.dock', () => ctx.slots.register({
    // After the to-do strip, so the waiting command sits closest to the composer.
    name: 'conversation.input.dock', id: 'foreground-command', order: 50, locale: NS, inject: () => dock,
  }, ForegroundDock))
  ctx.inject(['sidebarRight', 'sidebarRightTabs'], (scope) => {
    scope.effect(() => {
      openTasks = () => { scope.sidebarRight.openTab(TASKS_KIND) }
      return () => { openTasks = () => {} }
    }, 'ui-jobs: open tasks')
    scope.effect(() => scope.sidebarRightTabs.register({
      id: TASKS_ID,
      kind: TASKS_KIND,
      priority: 'builtin',
      title: () => t('tasks.title'),
      guide: [{
        id: 'tasks', order: 5, title: () => t('tasks.title'), description: () => t('tasks.description'),
        icon: IconChecklistOutlineRegular,
      }],
    }), 'ui-jobs: tasks type')
    scope.effect(() => scope.slots.inject('sidebar.right.pane.tab', () => scope.slots.register({
      name: 'sidebar.right.pane.tab',
      key: TASKS_ID,
      locale: NS,
      children: { 'sidebar.right.tab.tasks.section': { kind: 'list', scope: 'session' } },
      inject: () => tasks,
    }, TasksBody)), 'ui-jobs: tasks body')
    scope.effect(() => scope.slots.inject('sidebar.right.pane.tab.title', () => scope.slots.register(
      { name: 'sidebar.right.pane.tab.title', key: TASKS_ID }, TasksTitle,
    )), 'ui-jobs: tasks title')
  })
}
