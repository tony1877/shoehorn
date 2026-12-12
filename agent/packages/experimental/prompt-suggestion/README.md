# @deepseek-ai/dsh-experimental-prompt-suggestion

## Summary

After each finished turn, this plugin predicts the message the user is likely to send next, with one short auxiliary model call, and the Web composer shows it in place of the placeholder. Tab in the empty composer takes the suggestion into the draft; typing, a new turn, or taking it clears it. The plugin is experimental and off unless a profile mounts it.

## Use this package

Mount the plugin in a profile patch with its required route and limits:

```yaml
- id: prompt-suggestion
  name: '@deepseek-ai/dsh-experimental-prompt-suggestion'
  config:
    provider: local-27b-shoehorn-summarizer
    model: qwen3.8-27b-uncensored-shoehorn
    maxContextChars: 12000
    maxMessages: 6
    maxOutputTokens: 64
    maxWords: 20
    timeoutMs: 30000
```

| Field | Meaning |
|---|---|
| `provider`, `model` | Route of the auxiliary model; a fast route with reasoning off suits it. |
| `routes` | Optional: chat provider to `{ provider, model }`. A conversation on a listed provider asks that route, so a server that holds one model at a time keeps the chat's model loaded. |
| `maxContextChars` | Characters of conversation tail sent as context; the newest message keeps its end. |
| `maxMessages` | Human and assistant text messages sent as context; tool traffic, reasoning, and injected user messages are left out. |
| `maxOutputTokens` | Output cap of one request; a request that hits it yields no suggestion. |
| `maxWords` | Longest accepted suggestion; a longer answer is discarded. |
| `timeoutMs` | End-to-end request deadline. |

The Web composer calls the `promptSuggestion.suggest` Remote method with the Session id when the Session's agent stops running. A suggestion is requested only when the conversation ends with an assistant message. Without this plugin the call fails and the composer shows its normal placeholder.

Each request is recorded in the Session log as an ignorable `plugin:prompt-suggestion/request` record with its exact route, system prompt, input, and output cap. The suggestion itself never enters the conversation unless the user sends it.

## Model Experience

The suggestion model receives a fixed system prompt and the conversation tail as JSON, and answers with one line or `NONE`. The conversation's own agent never sees the request, the record, or an unsent suggestion.

## Known Limitations and Deferred Work

- The suggestion is fetched once per finished turn; it is not refreshed while the user edits the draft.
- Only the Web composer consumes it.
- The README has no Chinese counterpart yet.
