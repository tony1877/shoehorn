# dsh upgrade: v0.2.2-rc.1 → v0.3.0-rc.5 (2026-12-23)

Same method as `docs/DSH-UPGRADE-0.2.2.md`: branch `dsh-upgrade-0.3.0`, worktree `C:\src\shoehorn-upgrade`, tree-level
3-way merge of `agent/` (81 conflicts). v0.4.0-alpha.1 was skipped: cloud titles and web analytics are on by default,
and the workflow tools are gone.

## Choices

- **Subagents and malformed tool calls:** upstream's code. Ours kept: the separate capacity pool for
  `externalProviders`, and `childRoutes` (small slot).
- **Files:** upstream moved the operations to `util/file-operations`; replayed there: keeping a UTF-8 BOM, naming
  UTF-16 and legacy encodings, closest lines for a failed edit.
- **Compaction:** our `detailed` template, condensed tool output and context notices, on upstream's route handling.
- **MCP:** upstream's client. Our settings-page state (deferred tools, allowlist, SSE, stderr tail) is in
  `mcp-client/src/management.ts` and mirrors upstream's status.
- **Jobs UI:** upstream's session panel, plus our Tasks tab and "move to background" strip. Our header job list and the
  subagent section of the Tasks tab are dropped.
- Removed 56 compiled `.js`/`.d.ts` files committed beside their sources in `fc1c5bb2ff7`: they shadowed the new code.

## Results

- `pnpm run build`: 11 of 11 gates.
- Tests of the patched packages pass, except Windows symlink EPERM, `gen-tool-catalog` (our extra tools) and one
  `ui-theme` colour check that trips on the `C:/src/` path. The real-PTY PowerShell auto-background test can fail on a
  loaded machine; it passes alone.
- Live on port 3090 (clean home): shell, edit, and a subagent reporting back, on Cyber-Frost 35B.
- Not tried live: compaction, stopping a subagent, pasted images, moving a command to the background.

## Switching a machine over

1. Node 24.22.3 or newer (`C:\Tools\bin\start-dsh.ps1` uses `C:\Tools\node24`).
2. Back up `~/.dsh`, without `node_modules`.
3. In `~/.dsh/profiles/web/cordis.patch.yml`, remove `agents: []` from the `agent-loop` row (now rejected) and the
   `tool-str-replace-editor` and `tool-ralph` rows (no longer in the base bundle).
4. Update the checkout, then `pnpm install` and `pnpm run build` in `agent/`, and restart dsh.
