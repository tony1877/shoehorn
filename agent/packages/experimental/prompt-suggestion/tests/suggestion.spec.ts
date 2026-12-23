/** Conversation-tail selection and output parsing for next-prompt suggestions. */
import { expect, it } from 'vitest'
import type { Message } from '@deepseek-ai/dsh-llm'
import { conversationTail, suggestionFromOutput, suggestionRoute } from '../src/index.ts'

function message(role: 'user' | 'assistant' | 'tool', text: string, sourceKind = role === 'user' ? 'user' : 'model'): Message {
  return { role, content: [{ type: 'text', text }], source: { kind: sourceKind } } as unknown as Message
}

it('keeps human and assistant text, newest last, within the message limit', () => {
  const tail = conversationTail([
    message('user', 'first'),
    message('assistant', 'answer one'),
    message('tool', 'tool output'),
    message('user', 'injected reminder', 'system-reminder'),
    message('user', 'second'),
    message('assistant', 'answer two'),
  ], { maxContextChars: 1000, maxMessages: 3 })
  expect(tail).toEqual([
    { role: 'assistant', text: 'answer one' },
    { role: 'user', text: 'second' },
    { role: 'assistant', text: 'answer two' },
  ])
})

it('keeps the end of the newest message when the character budget runs out', () => {
  const tail = conversationTail([message('user', 'old'), message('assistant', 'abcdefghij')], { maxContextChars: 4, maxMessages: 5 })
  expect(tail).toEqual([{ role: 'assistant', text: 'ghij' }])
})

it('asks the route mapped to the chat provider, else the default', () => {
  const config = { provider: 'a', model: 'm-a', routes: { b: { provider: 'b-side', model: 'm-b' } } }
  expect(suggestionRoute(config, 'b')).toEqual({ provider: 'b-side', model: 'm-b' })
  expect(suggestionRoute(config, 'other')).toEqual({ provider: 'a', model: 'm-a' })
  expect(suggestionRoute(config, undefined)).toEqual({ provider: 'a', model: 'm-a' })
  expect(suggestionRoute({ provider: 'a', model: 'm-a' }, 'b')).toEqual({ provider: 'a', model: 'm-a' })
})

it('takes the first line without quotes and declines NONE or overlong answers', () => {
  expect(suggestionFromOutput('"Run the tests"\nbecause...', 12)).toBe('Run the tests')
  expect(suggestionFromOutput('NONE', 12)).toBeNull()
  expect(suggestionFromOutput('  ', 12)).toBeNull()
  expect(suggestionFromOutput('one two three four', 3)).toBeNull()
})
