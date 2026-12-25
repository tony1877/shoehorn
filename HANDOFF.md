# shoehorn handoff (2026-12-12, NemoChonk and dsh 0.3.0 added 2026-12-24)

Pickup point for a new machine or session. The previous Claude Code session could not be resumed
(API 422 `unknown variant tool_definition, expected tool_reference`); the work is on disk and in git.

## Pick up here

1. Check the two downloads still running on the rig (commands under "Downloads"). Cyber-Frost is complete.
2. Read `docs/QWEN4-35B-PLAN.md` and start at **Step 1**: diff Cyber-Frost's architecture against `qwen4exp` / Flash-Next.
3. Build and test engine changes on the rig only. This PC is for editing, dsh, SearXNG, the bridge and tools.

## Where things are

- **Repo:** `C:\src\shoehorn`, branch `main`, pushed to `origin/main` (see `git log` for HEAD).
  - Pushed on 2026-12-12 (`80e7484cda1`): the Cyber-Frost work and the reasoning changes (see `docs/QWEN4-35B-PLAN.md`).
  - Then, same day: DFlash2 and fused kernels on the 27B; Cyber-Frost checkpoints, images, sparse attention, merges.
  - Untracked on purpose: `cleanup-c.ps1`, `rig-wifi-usb/`.
  - `third_party/llama.cpp` shows modified/untracked files: these are the applied patch sources. The same changes are committed under `patches/`, and the submodule pointer is unchanged.
- **Engine:** C++/CUDA inference server on a vendored ggml/llama.cpp (`third_party/llama.cpp`, patches in `patches/`).
  - Model code: `src/model/qwen35.cpp` (27B) and `src/model/qwen4exp.cpp` (Flash-Next; the Qwen4-35B work extends this one).
  - Server: `src/server/server.cpp` (OpenAI-compatible API plus dashboard).
  - CLI: `src/cli/` (`ppl` for PPL/KLD, `multitest`, ...).
- **Agent harness:** dsh in `agent/` (same repo). Runs on this PC at http://127.0.0.1:3080; start it detached and headless with `C:\Tools\bin\start-dsh.ps1`.
  - Agent profile patch `~/.dsh/profiles/web/cordis.patch.yml` is not in the repo; backups sit next to it as `*.bak-*`.

## Rig (the GPU box)

- `ssh aless@192.168.68.54`; key auth; `sudo -n` works.
- 48.9 GB GPU, 30 GB RAM. `/data` is a 916 GB NVMe (546 GB free as of 2026-12-12 10:30 UTC). `/tmp` is tmpfs (RAM): don't put big files there.
- **Source copy:** `~/shoehorn`, synced by scp, not git. **Build:** `cd ~/shoehorn/build && cmake --build . -j`.
  - Edit on this PC, scp the changed files over, build on the rig, restart the server.
  - **Engine changes are built and tested on the rig only.**
- **Server:** systemd user unit `~/.config/systemd/user/shoehorn.service`, port **8090**. API key in `~/.shoehorn/api-key.txt`: **never print it**.
  - `systemctl --user restart shoehorn`
  - `journalctl --user -u shoehorn -f`
  - `curl localhost:8090/health`
- **Models:** `~/models/orca27b.base.gguf` + `orca27b.res.gguf` (Qwen3.8 27B orca, Q4_K residual). Vision encoder: `~/models/vision/mmproj-*.gguf`.
- **Test scratch:** `/data/kvtest` (stall, speed and tiny-slot test scripts + logs). The DFlash2 experiment and the conversion venv live in `/data/dflash2`.

## Current serving config (27B, still live)

- `--kv q8_0 --kv-v q5_1`. q5_1 V: mean KLD 0.00023 vs f16 (q8_0 is 0.00013), 2.1 GB less VRAM, +17% decode at 168K context.
- `--slots 3 --dense-slots 3 --slot-ctx 409600,116736,8192`. **`--slots`/`--dense-slots` must equal the number of `--slot-ctx` entries**, otherwise the KV silently falls back to system RAM.
  - **Slot 0 (400K): main agent.** A new prompt over 4K tokens always takes it.
  - **Slot 1 (117K): subagent.** dsh sends `"small_slot": 1` through the `local-27b-shoehorn-subagent` provider and `childRoutes`.
  - **Slot 2 (8K): side requests only** (new prompts of 3K tokens or less: titles, suggestions, short image questions), so they never evict the main agent's or a subagent's state.
- `--res-gpu-gb 15`. About 3.8 GB of VRAM stays free so the image encoder loads on the GPU: 0.2-0.3 s per image instead of 12 s on the CPU. Check with `journalctl ... | grep "vision encoder loaded (GPU"`.
- Service file backups: `shoehorn.service.bak-2026120*`.

## NemoChonk Nano 95B (2026-12-24, live, native)

Mistral 5 Nano, uncensored (95B total, 7B active, vision). **shoehorn runs it itself** (`src/model/nemochonk.cpp`); until
that day llama.cpp served it behind shoehorn.

- **Serving:** `nemochonk-nano-95b-uncensored` in `~/.shoehorn/models.json`: one chat, **1M context**, all weights in VRAM
  (48.0 of 48.9 GB used), K q8_0 / V q5_1, vision on the GPU (below).
- **Images:** the encoder does not fit next to the model, so `NemoChonk::lend` frees 3.4 GB of expert weights (copy in pinned RAM,
  made at the first image), `encode_lent` in server.cpp loads the encoder there, encodes all new images of the request and frees it,
  and `reclaim` puts the experts back. 0.4 s for a 1540x1540 image, all included; ~1.9 s for the first after a load (plus ~1.5 s
  to load the CPU copy, which splits images into tokens and is the fallback). `SHOEHORN_ENCODER=cpu` turns it off.
- **1M context:** the index keys of all positions and the K/V rows of the first ~382K tokens are in VRAM, later rows in pinned RAM
  (2.5 GB). Each token's 2,048 selected rows are gathered from both before the attention (`k_qsa_gather`). `alloc_kv` picks the
  border at load from the free VRAM, after reserving the compute buffers of a full context (`E8_NEMO_VRAM_CTX=N` sets it by hand).
  The MTP block sees the last 65,536 tokens only (a ring); it only drafts, so the output does not depend on it.
  Measured on the kernels alone at 1M: +0.28 ms for 4 tokens, +14% on prompt batches, bit-identical output. Whole model,
  border at 9K of 20K tokens: logits bit-identical to everything in VRAM (batches of 1024 and 4). Live at 429K tokens: 7 of 7
  hidden codes (4 past the border), read at 2,109 tok/s (203 s), answers at 217-231 tok/s. Reading a full 1M: about 7 minutes
  (estimate; nothing above 429K has been run).
- **Habit of the model:** asked for an exact word count it numbers the words in its thinking and can loop there (greedy, 429K chat:
  8,000 tokens without an answer; short chat: 3,400 tokens, then a good one). Not the RAM part: the logits are identical.
- **Speed (tok/s, greedy):** code 217, prose 177, 179 at 60K, 204 at 340K; without drafts 166 short and 139 at 60K. llama.cpp:
  136-149 short, 52 at 394K. Reading (2026-12-25): 131K in 28.8 s (4,560 tok/s; was 51.7 s), 429K in 124 s (3,470; was 203 s). Loading or swapping: 24-26 s.
- **Correctness:** `shoehorn logits` against llama.cpp `bbc3aab` over 3,000 tokens: KLD 0.012, same top token 96%, which is
  what llama.cpp gives against itself at another batch size. Checked for batches of 1, 4 and 512, dense and sparse.
- **Drafts:** its own MTP block, up to 3 tokens a cycle in the server, stopping below 60% confidence (`E8_NEMO_DRAFT_CUT`),
  from the first 65,536 tokens of the vocabulary only (`E8_NEMO_DRAFT_VOCAB`). The block comes from
  `<model>.mtp.gguf` (experts in Q3_K, made by `tools/nemochonk_mtp.cpp`): same hit rate, 330 MB less.
- **Kernels:** `GGML_FUSED_NC_*` and the weighted, Q8_0-key form of `GGML_FUSED_QSA` in `patches/ggml-fused-ops.patch`.
  `E8_FUSED=0` takes the plain ggml path. Cyber-Frost's logits are byte-identical before and after that change.
- **Prompt batches** (1024 tokens, 378 -> ~200 ms): compact expert tiles (`ggml-mmid-compact-tiles.patch`); the merged kernels run
  at every batch size (`fuse_max_`); the delta net solves 8 tokens (24 steps) at a time (`k_nc_gdn_tab`, `k_nc_gdn_long`: 57 -> 21 ms).
  Lesson: a loop of global reads into shared memory waits for each one; issue them all first (`gdn_keys`). What is left is
  matrix work: experts 78, dense 55, and the index search, which grows with the chat (29 ms at 125K tokens) and is why reading slows
  down with length. Batches of 2048 / 4096: only +5 / +10%, for 0.5 / 1.4 GB of VRAM. Old vs new: KLD 0.0008, less than batch 4 vs
  1024 (0.0015); Cyber-Frost bit-identical. Program before it: `~/shoehorn-backups/shoehorn-20261225-preprefill`.
- **Tokenizer:** `patches/ggml-tekken-num3-vocab.patch`; `vocab.gguf` next to the model (made by
  `tools/make_vocab_gguf.py`), because the pinned llama.cpp does not know the architecture. Same ids as llama.cpp on 1.15M tokens.
- **File:** `/data/nemochonk-gguf/nano95b-unc-compact20.gguf` (47.8 GB): the experts of 20 middle layers in Q3_K, the
  others the original MXFP4, dense parts Q6_K. Against the full version on code and docs: KLD 0.071, same top token 92.8%.
- **Rebuild:** `convert_hf_to_gguf.py --mistral-format --outtype q8_0` (`/data/venv-nemo`) gives
  `nano95b-unc-Q8_0-MXFP4.gguf` (55.2 GB, kept). Then `llama-quantize --allow-requantize --token-embedding-type q8_0
  --output-tensor-type q8_0 --tensor-type "blk\.(8|9|10|12|13|14|15|17|18|19|20|22|23|24|25|27|28|29|30|32)\.ffn_(up|down|gate)_exps=q3_k"
  --tensor-type "ffn_(up|down|gate)_exps=mxfp4" IN OUT Q6_K`.
- **dsh:** `local-nemochonk-shoehorn` and `-summarizer` in `~/.dsh/profiles/web/cordis.patch.yml`; no subagent route.
  `onlyChildProviders` on the subagent tools refuses its local subagents; the paid hosted providers still start.
- **Back to llama.cpp:** `llama-router.service` (127.0.0.1:8091, `/data/llama-nemo`, `~/.shoehorn/llama-router.ini`) is
  disabled, not deleted. Take the model out of `models.json`, restore `~/shoehorn-backups/shoehorn.service-20261224` (it has
  `--unload-router`), enable the router. The program before the port: `~/shoehorn-backups/shoehorn-20261224-prenemo`.
- **Start:** shoehorn loads no model at start (`--idle-unload` 604800 in `~/.shoehorn/settings.json`; 0, the dashboard's
  "stay loaded", loads the first model).

The bundled dsh is v0.3.0-rc.5 since 2026-12-23: `docs/DSH-UPGRADE-0.3.0.md`.

## Downloads and Qwen4-35B-A3B project

Snapshot **2026-12-12 10:29 UTC** (verify before relying on it):

| Rig folder | Repo / contents | Total | State |
|---|---|---|---|
| `/data/cyber-frost-35b` | `Blackfrost-AI/Cyber-Frost-35B`, BF16 + DFlash2 drafter | 114.47 GB | **complete**: 92/92 files, `Downloaded` at 10:11 UTC (114,474,077,242 bytes) |
| `/data/qwen4-35b-a3b-abliterated` | `orcarouter/Qwen4-35B-A3B-abliterated`, BF16 | - | **deleted 2026-12-23** (unused); its `tokenizer-compat/` (chat template) is kept in `/data/qwen4-conv/orcarouter-tokenizer` |
| `/data/qwen4-35b-a3b-abliterated-gguf` | same, GGUF Mix-31G and Mix-33G | - | **deleted 2026-12-23** (unused) |
| `/data/nemochonk-nano-95b-uncensored` | `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`, MXFP4 experts | 63.3 GB | **complete**, checksums verified 2026-12-23; the source of the GGUFs in `/data/nemochonk-gguf` |
| `/data/qwen4-35b-a3b-basalt` | Basalt NVFP4/MXFP8 | - | **deleted** 2026-12-12 (was a 5 GB partial) |

- **Download mechanics:** started detached with `/data/dl.sh REPO DIR`; log is `DIR.download.log`.
  - Check: `ps -eo pid,etime,args | grep "[h]f download"` and `tail -c 500 /data/<dir>.download.log | tr '\r' '\n' | tail`.
  - **Stop by PID** (`kill <pid>`). `pkill -f` matches its own ssh command and kills the session.
  - Link is Starlink over WiFi; observed aggregate rates swing from ~8 to ~29 MB/s. At the snapshot the two remaining repos shared ~27 MB/s; roughly 1.5-2 h more, but verify.
- **Plan:** `docs/QWEN4-35B-PLAN.md` (committed). Decisions so far:
  - Target: **Cyber-Frost only**; Basalt dropped and deleted.
  - Quality tier **B**: Q6_K routed experts, Q8_0 attention/GDN/QSA/shared expert/head, source precision for router and norms, n-gram table Q8_0 on NVMe (mmap).
  - Reference: **our own Q8_0 conversion of Cyber-Frost, measured on the GPU** (`ppl --save-kld`, then tier B with `--kld-base`). The BF16 HF run and the repos' Python are not used (BF16 does not fit the rig).
  - Serving: a new switchable entry with slots **1M / 256K / 8K**; dsh gets a provider plus a subagent provider (`small_slot: 1`, 256K).
  - **DFlash2 and fused kernels are in** (2026-12-12): 247 tok/s over 8 prompts, was 141. Served from `~/models/cyber-frost-35b/` (fast SSD). Details: docs/QWEN4-35B-PLAN.md, "Result: cheaper checks and DFlash2 in the engine".
- **The abliterated files are optional.** The ready GGUF is an early loader test; the BF16 copy is a config/tensor-name cross-check. The Cyber-Frost implementation does not depend on them.
- **Converter environment:** `/data/dflash2/venv` with transformers 4.57.6, sentencepiece, protobuf, safetensors, tiktoken and the vendored gguf-py (editable); PyTorch 2.14.1+cu130 is kept.
- **Next action:** Step 1, the architecture diff (Cyber-Frost `config.json` + `model.safetensors.index.json` vs a Flash-Next GGUF's metadata and tensor list; read `processing_qwen4.py` / `encoding_qwen4.py` as reference text only, don't run them). Output: differences marked "config only" or "new op".

## Working tree

- Reasoning changes from another session: reviewed and settled and committed on 2026-12-12.
  - Kept: `--think-budget` 65536; `low` / `medium` / `high`-`xhigh` cap at 4K / 32K / 64K. New: the cap leaves room for an answer within `max_tokens`.
  - Dropped: `--keep-reasoning-turns` (it changed an old message every step, so the prompt was read again). Instead earlier reasoning stays in the prompt (`--drop-reasoning` now defaults to 0).
- `cleanup-c.ps1` and `rig-wifi-usb/`: deliberately untracked.
- `third_party/llama.cpp` dirt: applied patch sources; nothing to commit (the patch files are tracked, the submodule pointer is unchanged).

## Known behaviour / open items

- A subagent's first request reads about 20K tokens (system prompt + tools), which takes about 12 s. A slimmer subagent prompt would cut that.
- Two long prompts arriving together are read one after the other on the GPU: that is queueing, not a stall.
- The model calls itself "DeepSeek" because of dsh's harness prompt; a profile line could fix that.
- **Prompt reading on the 27B** (2026-12-13): ~2,100 tok/s up to the last 4,096 tokens, which are read with the residual (`--fast-prefill`).
  Only the last 512 (`E8_EXACT_TAIL`) now also attend to the whole context exactly; it was all 4,096, at 1,400 ms per 1024-token
  batch instead of ~780 in a 137K context. A 2.7K follow-up there: 601 -> ~1,020 tok/s. Facts in a 123K context: 24 of 24.
- DFlash2 on the **27B**: in (2026-12-12). `~/models/orca27b-DFlash2-Q4_K_M.gguf` beside the base (made with `tools/dflash2_to_gguf.py` and
  llama-quantize; Q8_0 drafts no better and pushed the image encoder to the CPU). 12 prompts, greedy / temperature 1:
  82 / 79 tok/s before, 89 / 90 with the fused DeltaNet kernels alone, 100 / 96 with both (Q4_K_M: 103 / 96). It drafts blocks for the base's checks in
  place of the MTP chain (3.9 vs 3.3 tokens per check); cycles draft at least 10 tokens instead of 16. `E8_DFLASH=0` turns it off.

## Working rules

- Tests use synthetic data or new dsh sessions only. Never read old sessions, logs from real use, memories or projects.
- Never print API keys or dsh tokens. Ask before deleting. Commit and push only when asked; no attribution lines in commits.
- Remote commands: put them in a `.sh`/`.ps1` script, scp it over and run it, rather than heavy quoting over ssh.
- Use the GPU for tests (stopping the server for them is fine), not CPU/RAM.
- Never attach debuggers or Frida to anti-cheat games.
