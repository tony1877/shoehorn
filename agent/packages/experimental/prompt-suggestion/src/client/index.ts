/** Browser half: mounts the suggestion Remote and supplies it to the Web composer. */
import type { Context } from '@deepseek-ai/cordis'
import remote from '@deepseek-ai/dsh-experimental-prompt-suggestion/remote'
import type {} from '@deepseek-ai/dsh-api-remotes/client'
import type {} from '@deepseek-ai/dsh-client-ui-conversation/client'

/** Services the browser half waits for. */
export const inject = ['remote', 'uiConversation']

/**
 * Mount the generated Remote, then install the composer's suggestion provider.
 * @param ctx - browser plugin context.
 * @returns disposer that removes the provider before the Remote.
 */
export async function apply(ctx: Context): Promise<() => Promise<void>> {
  const unmountRemote = await ctx.remote.$mount(remote)
  const provider = ctx.inject(['remote.promptSuggestion', 'uiConversation'], (child) => {
    child.effect(() => child.uiConversation.registerPromptSuggestionProvider(async (sessionId, signal) => {
      const result = await child.remote.promptSuggestion.suggest(sessionId, signal)
      return result.ok ? result.value : null
    }), 'prompt-suggestion: composer provider')
  })
  try {
    await provider
  } catch (error) {
    await provider.dispose()
    await unmountRemote()
    throw error
  }
  return async () => {
    await provider.dispose()
    await unmountRemote()
  }
}
