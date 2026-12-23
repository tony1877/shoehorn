/** The Tasks tab's chip title. */
import { IconChecklistOutlineRegular } from '@deepseek-ai/dsh-client-ui-primitives/client'
import type { PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots/client'
import type {} from '@deepseek-ai/dsh-client-ui-sidebar-right/client'

/**
 * Draw the checklist glyph before the tab's name.
 * @param props - the tab information hook.
 * @returns the glyph and title.
 */
export function TasksTitle({ useTabInfo }: PropsRuntime<'sidebar.right.pane.tab.title'>) {
  const { tab } = useTabInfo()
  return <><IconChecklistOutlineRegular size={14} />{tab.title}</>
}
