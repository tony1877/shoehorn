# shoehorn handoff (2026-12-09)

## Where things are
- **Repo:** `C:\src\shoehorn` on this PC, branch `main`, pushed up to `39e7130a830`.
  - `cleanup-c.ps1` and `rig-wifi-usb/` are deliberately left uncommitted.
- **Engine:** a C++/CUDA inference server built on a vendored ggml/llama.cpp (`third_party/llama.cpp`, with our patches in `patches/`).
  - Model code: `src/model/qwen35.cpp`.
  - Server: `src/server/server.cpp`, an OpenAI-compatible API plus a dashboard.
  - CLI tools: `src/cli/` (`ppl` for PPL/KLD, `multitest`, …).
- **Agent harness:** dsh, in `agent/` in the repo. Runs on this PC at http://127.0.0.1:3080. Start it detached and headless with `C:\Tools\bin\start-dsh.ps1`.
  - Agent profile patch: `~/.dsh/profiles/web/cordis.patch.yml`. Not in the repo; backups sit next to it as `*.bak-*`.

## Rig (the GPU box)
- `ssh aless@192.168.68.54`. Key auth; `sudo -n` works.
- 48.9 GB GPU, 30 GB RAM. `/data` is NVMe (~700 GB free). `/tmp` is tmpfs (RAM): don't put big files there.
- **Source copy:** `~/shoehorn`, synced by scp, not git. **Build:** `cd ~/shoehorn/build && cmake --build . -j`.
  - Edit on this PC, scp the changed files over, build on the rig, restart the server.
  - Engine changes are built and tested on the rig only.
- **Server:** systemd user unit `~/.config/systemd/user/shoehorn.service`, port **8090**. API key in `~/.shoehorn/api-key.txt`: never print it.
  - `systemctl --user restart shoehorn`
  - `journalctl --user -u shoehorn -f`
  - Health check: `curl localhost:8090/health`
- **Models:** `~/models/orca27b.base.gguf` + `orca27b.res.gguf` (Qwen3.8 27B orca, Q4_K residual). Vision encoder: `~/models/vision/mmproj-*.gguf`.
- **Test scratch:** `/data/kvtest` (stall, speed and tiny-slot test scripts + logs). The DFlash2 drafter experiment is kept in `/data/dflash2`; the port is deferred.

## Current serving config (on the rig)
- `--kv q8_0 --kv-v q5_1`. q5_1 V: mean KLD 0.00023 vs f16 (q8_0 is 0.00013), 2.1 GB less VRAM, +17% decode at 168K context.
- `--slots 3 --dense-slots 3 --slot-ctx 409600,116736,8192`. **`--slots`/`--dense-slots` must equal the number of `--slot-ctx` entries**, otherwise the KV silently falls back to system RAM.
  - **Slot 0 (400K): main agent.** A new prompt over 4K tokens always takes it.
  - **Slot 1 (117K): subagent.** dsh sends `"small_slot": 1` through the `local-27b-shoehorn-subagent` provider and `childRoutes`.
  - **Slot 2 (8K): side requests only** (new prompts of 3K tokens or less: titles, suggestions, short image questions), so they never evict the main agent's or a subagent's state.
- `--res-gpu-gb 15`. About 3.8 GB of VRAM stays free so the image encoder loads on the GPU: 0.2–0.3 s per image instead of 12 s on the CPU. Check with `journalctl ... | grep "vision encoder loaded (GPU"`.
- Service file backups: `shoehorn.service.bak-2026120*`.

## Known behaviour / open items
- A subagent's first request reads about 20K tokens (system prompt + tools), which takes about 12 s. A slimmer subagent prompt would cut that.
- Two long prompts arriving together are read one after the other on the GPU: that is queueing, not a stall.
- The model calls itself "DeepSeek" because of dsh's harness prompt; a profile line could fix that.
- DFlash2 drafter (z-lab): about 4.1 tokens per check vs our MTP's 3.3, projected +11–17% decode; port estimated at 3–4 days, deferred.

## Downloads and next project (2026-12-12)
- Downloading on the rig, detached (`/data/dl.sh REPO DIR`, logs `DIR.download.log`; check with `ps -eo args | grep "[h]f download"`):
  - `/data/cyber-frost-35b`: Blackfrost-AI/Cyber-Frost-35B, BF16, 114.5 GB, plus its DFlash2 drafter. **The target.**
  - `/data/qwen4-35b-a3b-abliterated`: orcarouter BF16, 113.7 GB (gated; access accepted).
  - `/data/qwen4-35b-a3b-abliterated-gguf`: orcarouter GGUF Mix-31G and Mix-33G, 64 GB. Use it to test the loader first.
  - `/data/qwen4-35b-a3b-basalt`: deleted 2026-12-12 (5 GB partial; the download had stopped).
- The plan for Qwen4-35B-A3B in shoehorn is in `docs/QWEN4-35B-PLAN.md`:
  - tier B: Q6_K experts, Q8_0 for the rest, the n-gram table on NVMe;
  - a new switchable entry with slots 1M / 256K / 8K;
  - DFlash2 next.
- Converter environment: `/data/dflash2/venv`.
- Stop rig processes by PID: `pkill -f` matches its own ssh command and kills the session.

## Working rules
- Tests use synthetic data or new dsh sessions only. Never read old sessions, logs from real use, memories or projects.
- Never print API keys or dsh tokens. Ask before deleting. Commit and push only when asked; no attribution lines in commits.
- Remote commands: put them in a `.sh`/`.ps1` script, scp it over and run it, rather than heavy quoting over ssh.
- Use the GPU for tests (stopping the server for them is fine), not CPU/RAM.
- Never attach debuggers or Frida to anti-cheat games.
