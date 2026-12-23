/**
 * Next-prompt suggestions: after a turn ends, a short auxiliary model call
 * predicts the user's likely next message so the Web composer can offer it.
 * @module @deepseek-ai/dsh-experimental-prompt-suggestion
 */

import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { BlockAssembler, createUserMessage } from '@deepseek-ai/dsh-llm'
import type { ContextFormed, GenerateOptions, LlmResolvedModelInfo, Message, ReasoningEffortId } from '@deepseek-ai/dsh-llm'
import { appendPluginRecord } from '@deepseek-ai/dsh-session-store'
import { deadline, MAX_TIMER_DELAY_MS } from '@deepseek-ai/dsh-timeout'
import { Remote, TypertRemoteService } from '@deepseek-ai/dsh-typert-protocol'
import { deepFreeze } from '@deepseek-ai/dsh-util-values'

declare module '@deepseek-ai/dsh-llm/types' {
  interface LlmRequestPurposeMap {
    'prompt-suggestion': true
  }
}

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'dsh-prompt-suggestion': { kind: 'dsh-prompt-suggestion' } & ContextFormed
  }
}

/** Exact auxiliary request recorded before one suggestion dispatch. */
export interface PromptSuggestionRequestRecord {
  /** Provider and model the request went to. */
  readonly route: { readonly provider: string; readonly model: string }
  /** Exact system prompt. */
  readonly system: string
  /** Exact user input, the framed conversation tail. */
  readonly input: string
  /** Output-token cap. */
  readonly maxTokens: number
}

declare module '@deepseek-ai/dsh-session/types' {
  interface PluginRecordMap {
    /** One auxiliary next-prompt suggestion request; never model-visible to the conversation. */
    'plugin:prompt-suggestion/request': PromptSuggestionRequestRecord
  }
}

declare module '@deepseek-ai/cordis' {
  interface Context {
    promptSuggestion: PromptSuggestion
  }
}

/** Capability-owned timeout reason code for suggestion requests. */
export const PROMPT_SUGGESTION_TIMEOUT_CODE = 'PROMPT_SUGGESTION_TIMEOUT'

/** Route, size, and time limits for suggestion requests. All fields but `routes` are required. */
export interface Config {
  /** Provider route of the auxiliary model. */
  readonly provider: string
  /** Model id on that provider. */
  readonly model: string
  /**
   * Chat provider to suggestion route: a conversation on a listed provider asks that route instead of
   * `provider` / `model`. On a server that holds one model at a time, a fixed route would swap the chat's model out
   * after every turn. The default is no mapping.
   */
  readonly routes?: Readonly<Record<string, { readonly provider: string; readonly model: string }>>
  /** Maximum characters of conversation tail sent as context. */
  readonly maxContextChars: number
  /** Maximum conversation messages (human and assistant text) sent as context. */
  readonly maxMessages: number
  /** Output-token cap of one suggestion request. */
  readonly maxOutputTokens: number
  /** Longest accepted suggestion, in words; a longer answer is discarded. */
  readonly maxWords: number
  /** End-to-end request deadline in milliseconds. */
  readonly timeoutMs: number
}

/** Loader schema; only `routes` may be left out. */
export const Config: z<Config> = z.object({
  provider: z.string().required(),
  model: z.string().required(),
  routes: z.dict(z.object({
    provider: z.string().min(1).required(),
    model: z.string().min(1).required(),
  })).default(undefined as unknown as Record<string, { provider: string; model: string }>),
  maxContextChars: z.number().step(1).min(1).required(),
  maxMessages: z.number().step(1).min(1).required(),
  maxOutputTokens: z.number().step(1).min(1).required(),
  maxWords: z.number().step(1).min(1).required(),
  timeoutMs: z.number().step(1).min(1).max(MAX_TIMER_DELAY_MS).required(),
})

const SYSTEM_PROMPT = [
  'You predict what the user will type next in a chat with an AI coding agent.',
  'You get the end of the conversation as JSON. Reply with only the user\'s most likely next message, written as the user would type it: short, plain text, one line, no quotes, no prefix, no explanation.',
  'Prefer a concrete follow-up the user would plausibly send now, such as approving a proposed next step, asking for the obvious next action, or asking about something the agent left open.',
  'Use the language the user writes in.',
  'If there is no clear next message, reply with exactly NONE.',
].join('\n')

/** One conversation turn as the suggestion model sees it. */
interface TailMessage {
  readonly role: 'user' | 'assistant'
  readonly text: string
}

/**
 * Collect the visible text of human and assistant messages, newest last,
 * within the message and character limits. Tool traffic, reasoning, and
 * non-human user messages are left out.
 * @param messages - the Session's derived history.
 * @param config - validated limits.
 * @returns the conversation tail, oldest first.
 */
export function conversationTail(messages: readonly Message[], config: Pick<Config, 'maxContextChars' | 'maxMessages'>): TailMessage[] {
  const tail: TailMessage[] = []
  let chars = 0
  for (let index = messages.length - 1; index >= 0 && tail.length < config.maxMessages; index -= 1) {
    const message = messages[index]
    if (message === undefined) continue
    if (message.role !== 'user' && message.role !== 'assistant') continue
    if (message.role === 'user' && message.source.kind !== 'user') continue
    const text = message.content
      .flatMap(block => block.type === 'text' ? [block.text] : [])
      .join('\n')
      .trim()
    if (text === '') continue
    const room = config.maxContextChars - chars
    if (room <= 0) break
    // The newest message keeps its end, where the open question usually is.
    const kept = text.length <= room ? text : text.slice(text.length - room)
    tail.push({ role: message.role, text: kept })
    chars += kept.length
  }
  return tail.reverse()
}

/**
 * Turn raw model text into one suggestion, or null when the model declined
 * or the text is not a usable one-line message.
 * @param text - assembled output text.
 * @param maxWords - longest accepted suggestion in words.
 * @returns the suggestion, or null.
 */
export function suggestionFromOutput(text: string, maxWords: number): string | null {
  const line = text.split(/\r?\n/u).map(item => item.trim()).find(item => item !== '') ?? ''
  const unquoted = line.replace(/^["'“”‘’`]+|["'“”‘’`]+$/gu, '').trim()
  if (unquoted === '' || /^none\.?$/iu.test(unquoted)) return null
  if (unquoted.split(/\s+/u).length > maxWords) return null
  return unquoted
}

/**
 * Pick the suggestion route for a conversation.
 * @param config - the default route and the per-provider routes.
 * @param chatProvider - provider of the conversation's latest request, when it has one.
 * @returns the mapped route, else the default one.
 */
export function suggestionRoute(
  config: Pick<Config, 'provider' | 'model' | 'routes'>,
  chatProvider: string | undefined,
): { provider: string; model: string } {
  const mapped = chatProvider === undefined ? undefined : config.routes?.[chatProvider]
  return { provider: mapped?.provider ?? config.provider, model: mapped?.model ?? config.model }
}

/** Select the route's least supported reasoning effort; suggestions need none. */
const leastEffort = (model: Readonly<LlmResolvedModelInfo>): ReasoningEffortId | undefined =>
  model.reasoning?.efforts[0]?.id

/** Next-prompt suggestion service; `suggest` is the Remote face the Web composer calls. */
export class PromptSuggestion extends TypertRemoteService {
  static inject = ['llm']
  static Config = Config
  private readonly config: Readonly<Config>

  constructor(ctx: Context, config: Config) {
    super(ctx, 'promptSuggestion')
    this.config = deepFreeze({ ...config })
  }

  /**
   * Predict the user's next message for one Session.
   * @param agent - the Session's agent; its derived history is the context.
   * @param signal - caller cancellation; a newer request or typing aborts it.
   * @returns the suggested message, or null when the conversation offers none.
   */
  @Remote
  async suggest(agent: Agent, signal: AbortSignal): Promise<string | null> {
    signal.throwIfAborted()
    const tail = conversationTail(agent.session.deriveMessages(), this.config)
    if (tail.at(-1)?.role !== 'assistant') return null
    const input = `Conversation tail as JSON, oldest first:\n${JSON.stringify(tail)}`
    using callDeadline = deadline(signal, this.config.timeoutMs, PROMPT_SUGGESTION_TIMEOUT_CODE)
    const route = suggestionRoute(this.config, agent.session.requestHeader()?.config.provider)
    const maxTokens = this.config.maxOutputTokens
    const call = await this.ctx.llm.prepareCall({ ...route, maxTokens }, callDeadline.signal, (controls, model) => {
      const effort = leastEffort(model)
      return { ...controls, ...effort === undefined ? {} : { reasoningEffort: effort } }
    })
    const messages = [createUserMessage({
      content: [{ type: 'text', text: input }],
      source: { kind: 'dsh-prompt-suggestion' },
    })]
    const options: GenerateOptions = deepFreeze({
      ...call.config,
      messages,
      system: SYSTEM_PROMPT,
      sessionId: agent.session.id,
      purpose: 'prompt-suggestion',
      signal: callDeadline.signal,
    })
    appendPluginRecord(agent.session, 'plugin:prompt-suggestion/request', { route, system: SYSTEM_PROMPT, input, maxTokens })
    const assembler = new BlockAssembler()
    for await (const chunk of call.stream(options)) {
      callDeadline.signal.throwIfAborted()
      assembler.push(chunk)
    }
    if (assembler.finish.kind !== 'stop') return null
    const text = assembler.blocks()
      .flatMap(block => block.type === 'text' ? [block.text] : [])
      .join('')
    return suggestionFromOutput(text, this.config.maxWords)
  }
}

export default PromptSuggestion
