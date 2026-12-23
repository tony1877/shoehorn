/**
 * Transport factory: creates the appropriate MCP transport based on the
 * plugin's resolved config. Stdio spawns a child process (with credential
 * scrubbing); Streamable HTTP connects to a URL.
 *
 * @module
 */

import type { AuthProvider, FetchLike, Transport } from '@modelcontextprotocol/client'
import { StdioClientTransport } from '@modelcontextprotocol/client/stdio'
import { SSEClientTransport, StreamableHTTPClientTransport } from '@modelcontextprotocol/client'
import { scrubbedParentEnv } from '@deepseek-ai/dsh-subprocess'
import type { Config } from './index.ts'
import { appendMcpLog, mcpAuthProviders } from './management.ts'

/**
 * The subprocess seam's scrubbed parent env (credential-shaped and stale
 * `DSH_*` names dropped), plus the spec's explicit env. The MCP SDK owns the
 * actual spawn, so this transport shares the scrub definition rather than the
 * spawn path.
 */
function buildChildEnv(extra: Record<string, string>): Record<string, string> {
  return { ...scrubbedParentEnv(), ...extra }
}

/**
 * Create an MCP transport from the resolved plugin config.
 *
 * @param config - Resolved plugin config discriminated on `transport`.
 * @param fetch - optional OAuth request wrapper that binds each request to the active grant.
 * @param authProvider - optional passive OAuth token and refresh callbacks.
 * @returns an unstarted MCP transport (stdio or Streamable HTTP).
 */
export function createTransport(config: Config, fetch?: FetchLike, authProvider?: AuthProvider): Transport {
  switch (config.transport) {
    case 'stdio': {
      const transport = new StdioClientTransport({
        command: config.command,
        args: config.args,
        env: buildChildEnv(config.env),
        cwd: config.cwd,
        // Piped, not inherited: the management state keeps the tail (and must read it, or the child blocks).
        stderr: 'pipe',
      })
      transport.stderr?.on('data', (chunk: Buffer | string) => { appendMcpLog(config.serverName, String(chunk)) })
      return transport
    }
    case 'streamable-http': {
      // A management plugin may own this server's sign-in instead of the entry's own `oauth`.
      const installed = authProvider === undefined ? mcpAuthProviders.get(config.serverName) : undefined
      return new StreamableHTTPClientTransport(
        new URL(config.url),
        { requestInit: { headers: config.headers }, ...fetch === undefined ? {} : { fetch },
          ...authProvider === undefined ? {} : { authProvider, onInsufficientScope: 'throw' },
          ...installed === undefined ? {} : { authProvider: installed },
        },
      )
    }
    case 'sse': {
      const installed = mcpAuthProviders.get(config.serverName)
      return new SSEClientTransport(
        new URL(config.url),
        {
          requestInit: { headers: config.headers },
          eventSourceInit: { fetch: (url, init) => (fetch ?? globalThis.fetch)(url, { ...init, headers: { ...init?.headers as Record<string, string>, ...config.headers } }) },
          ...installed === undefined ? {} : { authProvider: installed },
        },
      ) as Transport
    }
  }
}
