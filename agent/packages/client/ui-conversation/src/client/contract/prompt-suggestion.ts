/** Next-prompt suggestion provider contract between the composer and an optional supplier plugin. */
import type { SessionId } from '@deepseek-ai/dsh-session/types'

/**
 * Supplies the user's likely next message for one Session after a turn ends.
 * @param sessionId - the Session whose conversation is the context.
 * @param signal - aborted when the suggestion is superseded or cleared.
 * @returns the suggestion, or null when there is none.
 */
export type PromptSuggestionProvider = (sessionId: SessionId, signal: AbortSignal) => Promise<string | null>
