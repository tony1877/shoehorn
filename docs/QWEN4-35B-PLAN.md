# Plan: Qwen4-35B-A3B in shoehorn (Cyber-Frost-35B, with the orcarouter abliterated build as the loader test)

> 2026-12-23 cleanup: deleted from the rig: both orcarouter downloads, `Cyber-Frost-35B-tierB.gguf`, `-tierB-chat.gguf` and the BF16 GGUF in
> `/data/qwen4-conv/out` (rebuild it from `/data/cyber-frost-35b`). Kept: the original, the Q8_0 reference, and the orcarouter
> `tokenizer-compat/` in `/data/qwen4-conv/orcarouter-tokenizer`. Served file: `~/models/cyber-frost-35b/Cyber-Frost-35B-tierB-chat2.gguf`.

Written 2026-12-12. Step 1 is done (results below); the converter change is `patches/convert-qwen4-moe.patch`.

## What the downloads are

| | Cyber-Frost-35B | orcarouter abliterated | Basalt (dropped) |
|---|---|---|---|
| Rig path | `/data/cyber-frost-35b` | `/data/qwen4-35b-a3b-abliterated` (BF16) and `/data/qwen4-35b-a3b-abliterated-gguf` (GGUF) | `/data/qwen4-35b-a3b-basalt` |
| Base model | Qwen4-35B-A3B (fine-tune; also ships a DFlash2 drafter) | Qwen4-35B-A3B abliterated fine-tune | Qwen4-35B-A3B stock (Qwen's BF16 checkpoint) |
| Format | HF safetensors, BF16, 114.5 GB | HF safetensors, BF16, 113.7 GB (gated; access accepted); GGUF Mix-31G and Mix-33G, 64 GB | one `.basalt` file each: NVFP4 (34.4 GB) and MXFP8 (61.9 GB) |
| Status | **the target**; downloading | downloading; the GGUF is tried first to test the loader | deleted 2026-12-12 (5 GB partial; the download had stopped) |
| HF class | `Qwen4MoeForConditionalGeneration`, `model_type: qwen4_moe` | same pipeline | n/a (Basalt's own container) |

**It's one architecture.** Everything downloaded is Qwen4-35B-A3B, and its config uses the same building blocks as Flash-Next, which shoehorn already serves as `qwen4exp` (`src/model/qwen4exp.cpp`):
- hyper-connections: `hc_count 4`, `hc_lowrank 256`;
- Gated DeltaNet in 3 of every 4 layers;
- gated full attention with the QSA indexer: `indexer_budget 2048`, compress ratio 4;
- MoE: 256 experts, top 8, plus a shared expert;
- PLE n-gram embeddings: `ngram_size 3`, `ple_layer_ids [2]`;
- one MTP layer, interleaved mrope with sections [11, 11, 10], and a vision tower.

Sizes: 40 layers, `hidden_size 2048`, 16 query heads / 2 KV heads, `head_dim 256`, expert FFN 512, vocab 248320.

So step 1 is to find what actually differs between `qwen4_moe` and `qwen4exp`. If it's mostly the class name and sizes, the engine work is small.

## Step 1: diff the architecture (about 2–4 h)
1. Compare Cyber-Frost's `config.json` and `model.safetensors.index.json` (tensor names and shapes) with a Flash-Next GGUF's metadata and tensor list.
2. Read the repo's own model code that came with the download, `processing_qwen4.py` and `encoding_qwen4.py`, as reference text only. Don't run it. Note any op that `qwen4exp` doesn't have, e.g. new norms, a different router, a different HC mixer, PLE details or MTP layout.
3. Output: a short list of differences, each marked "config only" or "new op".

### Step 1 results (2026-12-12)
From tensor headers, metadata and code; all 50 of Cyber-Frost's SHA-256 checksums pass. **No new model ops.**

| Area | Difference from Flash-Next | Verdict |
|---|---|---|
| Sizes, DeltaNet, attention, QSA, MoE, hyper-connections | sizes only; same tensor set | config only |
| N-gram table | same hash multipliers, 160,003,584 rows x 128, read in layer 1 (0-based) | config only |
| MTP | same layout; the engine wants it as a separate `*MTP*.gguf` next to the model | config only |
| Vocabulary | all 248,044 base tokens and 33 named special tokens equal; same split regex | config only |
| Class name, tokenizer files | unregistered class; only `tiktoken.model` + custom Python | converter change |
| Chat format | `tool` role, tight `<think>` tags, efforts xhigh / high / low / off; the repo ships no Jinja template | needs a template |

- Qwen's Jinja template comes in `tokenizer-compat/` of the abliterated BF16 download, so that download is needed
  (or we write the template ourselves from `encoding_qwen4.py`).
- BPE merges derived from the tiktoken ranks: 247,556, against 247,587 in Flash-Next's GGUF (same order, 31 missing, all
  for rare tokens). Take them from `tokenizer-compat/` for the final build.

Serving gaps in `qwen4exp` (the 27B engine has these, this one does not):
1. (fixed, see below) All experts in VRAM (`experts_gpu`) is only reachable from `ppl` (`E8_EXPERTS_GPU`); the server has no flag.
2. (fixed, see below) One sequence: `--slot-ctx` and VRAM slots are 27B only; conversations take turns through host RAM.
3. (fixed, see below) `--kv-v` is ignored: K and V both use the `--kv` type.
4. (fixed, see below) The QSA index cache is F32: 6.4 KB per token on top of 9.3 KB of KV.
5. N-gram rows are read one by one from the mapping (16 per token), and attention batches shrink to 32 tokens near 1M.

VRAM for 1M + 256K + 8K (1,318,912 tokens): KV 12.2 GB + index 8.4 GB + MTP KV 1.2 GB = 21.9 GB, against ~13 GB free in
tier B. With an F16 index that keeps raw keys only for the current block: ~14.3 GB, so the main slot has to shrink to
about 850-900K or the MTP KV needs a window.

## Step 2: convert Cyber-Frost to GGUF (about half a day)
1. Extend `third_party/llama.cpp/conversion/qwen4exp.py`: register `Qwen4MoeForConditionalGeneration` / `Qwen4MoeForCausalLM`, and map any renamed tensors or hparams found in step 1.
2. Run the converter on the rig: BF16 safetensors → BF16 GGUF (about 70 GB; `/data` has room).
3. Quantize to **tier B** (decided 2026-12-12): routed experts Q6_K; attention, GDN, QSA indexer, shared expert, router-adjacent dense, embeddings and output head Q8_0; router and GDN alpha/beta, norms in their source precision; MTP layer Q8_0; the n-gram table Q8_0 in its own file on NVMe (mmap, not in VRAM). Expected backbone ~29 GB.
4. Check it with `shoehorn ppl` (synthetic text) and a few greedy answers against a reference.
   - Reference: our own **Q8_0 conversion (tier A)** of Cyber-Frost, measured on the GPU (`ppl --save-kld`, then tier B with `--kld-base`). A BF16 HF run is impossible on the rig (114 GB vs 30 GB RAM / 48.9 GB VRAM), so the repos' Python code is never run.
   - Converter environment (installed 2026-12-12): `/data/dflash2/venv` with transformers 4.57.6, sentencepiece, protobuf, safetensors, tiktoken and the vendored gguf-py (editable); its PyTorch 2.14.1+cu130 is kept.

### Step 2 progress (2026-12-12): the Q8_0 reference runs
- `/data/cyber-frost-35b-gguf/Cyber-Frost-35B-Q8_0.gguf` (59.1 GB: 36.8 GB backbone in VRAM, the rest n-gram table and
  embeddings) and `Cyber-Frost-35B-MTP-Q8_0.gguf` (2.0 GB, not run yet). Neither has a chat template.
  Converter copy and test files: `/data/qwen4-conv`.
- Unmodified engine, experts in VRAM: synthetic text PPL 3.12 (255 tokens scored); greedy arithmetic, code and
  short-reasoning answers are right. llama.cpp tokenizes the test text exactly as tiktoken does.
- Against llama.cpp on the same GGUF (last 256 of 676 tokens): mean KLD 0.014-0.016, 94-96% same top-1. That is the noise
  floor: llama.cpp against itself at batch 1 / 31 / 512 gives 0.014-0.015, shoehorn against itself 0.010-0.018.
  Past the 2048-token QSA budget (4,738 tokens, repetitive text): 0.00017, 99.2%.
- **So "mean KLD well under 0.01" cannot be the bar for tier B**: changing only the batch size already gives ~0.015
  (small rounding differences flip expert routing). Compare tier B at the same batch size and judge it against that floor,
  plus PPL on a longer text.
- The rig's `llama_logits` was older than its source and ignored `--batch`; rebuilt 2026-12-12.

### Tier B and serving (2026-12-12): works with one conversation
Files in `/data/cyber-frost-35b-gguf`: `Cyber-Frost-35B-tierB.gguf` (51.3 GB, 29.0 GB in VRAM) and `-tierB-chat.gguf`, the
same with `tools/templates/qwen4-chat.jinja` embedded (written from `encoding_qwen4.py`; it reproduces Qwen's README token
example). `--chat-template-file` applies to every model of a server, so use the embedded one beside the 27B.
Made with `llama-quantize` from a BF16 GGUF (`/data/qwen4-conv/out`, 113 GB), rules in `/data/qwen4-conv/tierb.txt`:
alpha / beta stay BF16, the indexer projections too.

Engine changes (`qwen4exp`): all experts go to VRAM by themselves when they fit and `--expert-cache-gb` is auto;
`--kv-v` is honoured; the QSA index keeps raw keys in a small ring and pooled keys in F16 (6.4 -> 0.64 KB per token); n-gram
pages are requested together; prompts run as whole-graph batches when experts are in VRAM; the sparse mask of a batch is
built on the GPU.

| Check | Result |
|---|---|
| Tier B vs Q8_0, 8 x 1024 tokens | KLD 0.024 (Q8_0 vs itself at another batch size: 0.020); PPL 1.477 vs 1.470 |
| Tier B vs Q8_0, 4608 tokens | KLD 0.034-0.036 (Q8_0 vs itself: 0.030) |
| KV q8_0 / q5_1 vs f16 (repetitive text) | KLD 0.0003 |
| Decode without drafts | 115-119 tok/s short, 87 at 128K |
| Decode with MTP (greedy) | 102 prose, 172 code, 179 JSON, 206 a tool call; 154 at 60K, 65 at 257K, 49 at 454K |
| Prompt reading | 2,200 tok/s over 128K. Before the GPU mask: 1,007 over 257K and 625 over 454K |
| VRAM, `--ctx 1048576`, MTP on | 42.9 GB |
| Needle at 60K / 257K / 454K, tool call and result | right |

The test texts are synthetic, mostly written by the model itself, so the PPL values only compare runs with each other.

Still missing: vision; DFlash2; the
31 extra BPE merges. Very long prompts stay slow because attention still runs masked over the whole KV: gathering only the
2048 selected tokens is the real fix. MTP cycles spend ~15 ms on verify although only ~2.5 GB of weights are read, so
the graph itself has room. With one 1M slot using 42.9 GB, 1M + 256K + 8K would need about 45.8 GB before any extra buffers.

### VRAM slots and the Models page (2026-12-12)
- `qwen4exp` has VRAM slots like the 27B (`model::Slotted` in `causal_lm.h`): each slot has its own KV, index, recurrent
  state, checkpoint and MTP rows; a switch swaps pointers. They need every expert in VRAM; when the slots do not fit the
  model loads with one, and a model too big for VRAM (Flash-Next) keeps taking turns through RAM as before.
- 1M + 256K + 8K with MTP: 43.0 GB loaded, 44.0 GB after use (nvidia-smi, GiB). Not tried with the 1M slot nearly full.
- Three conversations in parallel (29K, 9.5K and 49 tokens), twice: each answer is identical to the same request run
  alone, and follow-ups reuse their prompts. A chat that outgrew the 8K slot moved to the 1M slot in 2 ms.
- The live server lists it as `cyber-frost-35b-shoehorn` (Models page; 14 s to load). Its entry in
  `~/.shoehorn/models.json` uses two new per-model keys: `"slot_ctx": [1048576, 262144, 8192]` and `"chat_template": "model"`
  (the GGUF's own instead of `--chat-template-file`). Backup: `models.json.bak-20261212`.
- dsh (2026-12-12): providers `local-cyberfrost-shoehorn`, `-subagent` (`small_slot`, 256K) and `-summarizer` in the web
  profile; efforts low / high / xhigh go to the template. Backup: `cordis.patch.yml.bak-20261212-cyberfrost`. The
  prompt-suggestion plugin has a `routes` map, because its fixed 27B route would swap the chat's model out after every turn.
  Checked with a headless run (tools and a subagent, one slot each); the web UI needs a dsh restart.
- Reasoning cap: the plain decode path (Cyber-Frost, Flash-Next, ...) now closes reasoning at the same limits as the 27B, and
  at max_tokens minus a reserve for the answer (a quarter, at most 8192). `"pass_effort": true` in `models.json` gives the
  template the request's real effort (top-level or in `chat_template_kwargs`); other models still get "medium".
- Reasoning in the prompt, measured 2026-12-12 (7-step tool loop, 20K system prompt, one run each; old reasoning cut to 100
  characters so the cut really applied). Keeping only the latest turn whole: Cyber-Frost read the whole prompt again at
  each step from the 4th (158K tokens in total), the 27B 3-10K. Cutting every turn: 29K, but the 27B got 3 of 7 steps right.
  Keeping everything: 28K (27B 30K), 7 of 7 on both, so that is the default now.
- Slot choice (both models): `small_slot` requests (dsh's subagents) take the small slot; the 8K slot only takes short prompts
  (up to 3072 tokens) that also ask for at most 1024 tokens (titles, the suggested next message); every other new
  conversation takes the biggest slot, replacing an idle one there. Made for one main chat and one subagent at a time.
- Left: the system prompt cache (27B with its KV in RAM only). Recurrent checkpoints: done, see below.

## Step 3: engine changes, only if step 1 found new ops (½–2 days)
- Add the ops to `qwen4exp.cpp`, switched on by GGUF metadata so Flash-Next keeps working.
- MTP: reuse Flash-Next's MTP and echo drafting path.
- Vision: Flash-Next takes no images today (STATUS.md). The Qwen4 tower is reportedly the Qwen3-VL ViT, which shoehorn already supports for the 27B through mtmd. Wiring images into `qwen4exp` is about half a day and can wait.

## Step 3b: DFlash2 drafter (3–4 days; the big speed step)
Reports from 5090-class cards (2026-12): plain GGUF ~170 tok/s, with MTP 205–250, with NVFP4 + DFlash2 350–500 on prose
and 500–1,000 on code, math and JSON (DFlash2 drafts a block of 7–8 tokens; acceptance depends on the text). Cyber-Frost
ships its own DFlash2 drafter (`dflash2/`, 0.8 GB BF16); RadixArk publishes one for stock Qwen4-35B-A3B.
- Port the drafter (same design evaluated for the 27B: block drafting, sliding-window layers, target-layer features,
  candidate selector) into the spec runtime next to MTP; pick DFlash2 or MTP per request, or by measured acceptance.
- Measure acceptance and tok/s on synthetic prose, code and JSON against MTP.

### DFlash2 prototype (2026-12-12)
PyTorch replay on Cyber-Frost's own greedy answers (8 prompts, 1,093 tokens each, thinking off): `/data/qwen4-conv/test/dfproto.py`
(acceptance) and `dfsim.py` (speed projection); features from `shoehorn logits --feat 19,23,27,31,35 --feat-out FILE`.
- **Feature of a layer = its wide residual through the NEXT layer's attention hyper-connection mix** (`hc_attn_*` of il + 1), so
  2048 values per layer. On three texts: 3.48 tokens per check; plain mean of the streams 2.47, final mixer 2.40, single
  streams 1.4-1.7, the layer's own mixers 2.0-2.2.
- The rest is as in the 27B prototype and llama.cpp's `models/dflash.cpp`: block 8 = anchor + 7 masks (id 248077, the target's
  embedding and head), 5 layers, window 2048, not causal, conv kernel 2 / group 16, selector rank 256 / top 16.
- 8 prompts: 3.27 tokens per check with 7 drafts. MTP in the server on the same prompts: 2.52 with 3 drafts (134 tok/s),
  2.85 with 4 (141, best), 3.02 with 6 (116).
- Cost of a check: eval 8.7 / 13.7 / 18.0 ms for 1 / 4 / 8 tokens; the server sees 16 ms for 4. One graph launches **3,708
  kernels** (ADD 708, MUL_MAT 645, MUL 462, SCALE 393, SIGMOID 272, RMS_NORM 204, ...), ~2 us each, so it is bound by launches,
  not by memory. N-gram rows cost 0.3 ms per token even when cached.

| projection (drafts cut where the drafter is unsure) | tok/s over the 8 prompts |
|---|---|
| DFlash2 with today's checks | ~160 |
| + checks without snapshot / sampling / table waits | ~210 |
| + model graph 30% cheaper (fused hyper-connection and expert-sum kernels) | ~270 |

Order: make the checks cheaper first (it speeds up plain decoding and MTP as well), then port the drafter.

### Result: cheaper checks and DFlash2 in the engine (2026-12-12)
**Fused kernels** (`patches/ggml-fused-ops.patch`, `Qwen4Exp::fuse`): batches of up to 16 tokens, every expert in VRAM.

| tokens in a check | before | after |
|---|---|---|
| 1 | 7.1 ms | 5.4 |
| 4 | 10.8 | 7.8 |
| 5 | 12.4 | 8.4 |
| 8 | 14.0 | 10.9 |

- What made the difference: int8 dot products (a first version converted weights to float and was no faster), weights read once
  for 4 tokens, matrices repacked to 16-byte loads (a second copy, ~0.4 GB; prompts keep the plain one, which is faster from
  ~64 tokens).
- Quality: PPL 1.0887 / 1.0887 (long.txt), 1.2706 / 1.2686 (24K tokens, sparse); varied.txt 1.648 / 1.659, a gap made by a few
  knife-edge tokens that also flip when only the batch size changes: without the ~150 tokens that move by more than 0.5 nats the
  mean difference over 4,095 tokens is -0.0001 +- 0.0016 (batch 5) and +0.0016 +- 0.0016 (batch 4).
- Also: state snapshots queued on the GPU stream, n-gram rows read while drafting, stock router product replaced.

**DFlash2** (`src/model/dflash.cpp`, shared with the 27B, drafter `Cyber-Frost-35B-DFlash2-Q8_0.gguf` beside the model, llama.cpp's
`dflash` format from the stock converter with `--target-model-dir`): the features are values the trunk graph already has, so
every graph also writes the drafter's keys / values into a ring of the last positions; a draft is one pass over 8 rows
(1.3 ms). The draft ends where the chance of reaching a token falls below 0.3 (`E8_DFLASH_CUT`). Against the PyTorch
prototype on the same positions: 2.91 / 2.88, 5.63 / 5.53, 6.80 / 6.83 tokens per check. Ahead of MTP on all 8 prompts, so MTP
only drafts the first ~16 tokens of a context. `E8_DFLASH=0` does not load it, `E8_FLASH_DRAFTER=mtp` ignores it.

| 8 prompts, greedy, thinking off | tok/s |
|---|---|
| start of the day, MTP (3 / 4 drafts) | 134 / 141 |
| cheaper checks, MTP | 216 |
| + DFlash2 | 247 |

Three-slot setup: code at temperature 0.7 / 1.0 337 / 286, tool call 338, 58K context 168-229, 260K context 84-127 (was 65).
Passed: facts found at 7K / 58K / 260K, thinking, tool call, parallel = solo text, 8K slot outgrown mid-conversation.
VRAM 43.7 GB after loading, up to 46.2 GB in use.

**SSD:** the n-gram table is read at random, 16 rows per token. 128 rows: 3.4 ms on /data (Kingston NV2), 0.5 ms on / (Samsung
980 PRO), so the served files were copied to `~/models/cyber-frost-35b/` and models.json points there (backup
`models.json.bak-20261212-ssd`). The originals are still in `/data/cyber-frost-35b-gguf`.

### Checkpoints, images, long contexts (2026-12-12, later)
- **Prompt checkpoints:** `model::Rewindable` (`causal_lm.h`), as the 27B has: every 8192 prompt tokens the recurrent state goes
  to RAM, and a prompt that changed in the middle is read again from the last one before the change. 29K-token prompt changed
  at 80%: 13K tokens read again (3.4 s instead of 6.7).
- **Images:** `mmproj-Cyber-Frost-35B-f16.gguf` beside the model (stock Qwen3-VL tower; `convert_hf_to_gguf.py --mmproj`). An image's
  rows have M-RoPE positions (`rope_`, kept per sequence), the n-gram table sees the image token, and a pooled index key takes
  the position of its block's first member (as llama.cpp). 196-token image: 0.05 s to encode on the GPU. Checked alone, with a
  follow-up, and between 33K and 13K tokens of text. Flash-Next still takes none (its experts are not all in VRAM).
- **MTP block not loaded when DFlash2 is** (1.9 GB less; speed unchanged). `E8_FLASH_DRAFTER=mtp` loads it instead.
- **Sparse attention that reads only what it selects** (`GGML_FUSED_QSA`): scores the blocks, finds the 512th best by a radix search
  and attends to those rows, instead of masking the whole KV. Batches up to 16 tokens, contexts from 24K (`E8_QSA_MIN`;
  `E8_QSA_FUSED=0` turns it off). 8 tokens at 131K: 20.8 -> 13.9 ms. Server, 247K context: 84-127 -> 170-237 tok/s.
  Quality, NLL difference to the masked path without the few knife-edge tokens: +0.0001 +- 0.0010 (varied text, 6,000 tokens),
  -0.0012 +- 0.0004 (131K context, 4,000 tokens); changing only the batch size moves it by -0.0003 to +0.0014.
  It does not help prompt batches (131K tokens: 58 s either way).
- **31 missing merges:** tokens one half of which ranks after the token itself (rare Russian, Arabic, Indonesian and Chinese words).
  The converter now finds them; its list equals `tokenizer-compat/merges.txt`. Served file: `Cyber-Frost-35B-tierB-chat2.gguf` (only
  the merges differ, every tensor compared), models.json backup `models.json.bak-20261212-merges`.
- VRAM: 45.4 GB after a 247K prompt with the image encoder loaded, 3.1 GB free.

### Prompt reading at a steady speed (2026-12-13)
A batch of 1024 took 200 ms at the start of a context and grew with it, because attention ran masked over the whole KV, and past
94K tokens the batches were cut to keep those masks small. The selective attention (`GGML_FUSED_QSA`) now also serves prompt
batches (from 8K, `E8_QSA_MIN_BATCH`): scoring, keys x queries and probabilities x values run as FP16 products on the tensor
cores, 256 tokens at a time (that bounds the scratch), and without masks every batch is 1024 tokens (`prompt_batch()`).

| prompt | before | after |
|---|---|---|
| 14K tokens | 4871 tok/s | 4808 |
| 138K | 2288 (60 s) | 4649 (30 s) |
| 247K | 1528 (161 s) | 4497 (55 s) |
| 2.8K follow-up at 247K | 829 | 3999 |

One batch: 211 ms at the start, 228 at 131K. A check of 8 tokens at 131K: 11.6 ms (13.9 before, 20.8 masked). Quality, KLD to the
masked path over 9,000 tokens: 0.014; changing only the batch size gives 0.018-0.019. Facts hidden in a 123K context: 36 of 36.

## Step 3c: native FP4 expert matmul (not needed for tier B)
Only if a tier-C build is made later. If experts are NVFP4: confirm the MoE expert matmul uses the Blackwell FP4 tensor-core path in our ggml build (bench-mm
already lists nvfp4), not a dequantize-then-f16 path. Fix or patch if not.

## Step 4: (dropped) the Basalt file
Decided 2026-12-12: the target is Cyber-Frost only. The Basalt `.basalt` file is not converted. Its useful idea is kept:
calibrate the NVFP4 expert scales against each expert's input statistics when quantizing Cyber-Frost (Basalt's recipe;
their `calibrate_nvfp4_input_scales.py` approach), and keep it only if KLD beats plain rounding.
`/data/qwen4-35b-a3b-basalt` was deleted on 2026-12-12 (it held 5 GB of a stopped download).

## Step 5: serving (2-4 days: see the serving gaps under Step 1 results)
- Add the model to the models list. Pick slots: the 35B-A3B has only 10 attention layers with 2 KV heads, so its KV cache is very small: 10 layers × 2 heads × 256 × (K q8_0 1.06 B + V q5_1 0.75 B) ≈ 9.3 KB per token, so 400K ≈ 3.7 GB and the full 1M ≈ 9.3 GB (plus the small GDN state and QSA indexer cache).
- New switchable models-list entry (tier B): `--kv q8_0 --kv-v q5_1 --slots 3 --dense-slots 3 --slot-ctx 1048576,262144,8192`, the n-gram table mmapped from `/data`; dsh gets a provider for it plus a subagent provider (`small_slot: 1`, contextWindow 262144) and a profile note that its subagents have 256K. Check after load that the image encoder still lands on the GPU and ~1 GB stays free.
- Run dsh smoke tests with synthetic sessions: tool calls, a subagent, and later an image.

## Order and estimate
1. Step 1, the diff. That decides everything else.
2. Steps 2 and 5: Cyber-Frost running as text-only, with MTP if the layout matches. About 1 day if step 1 shows only config differences, 2–3 days if there are new ops.
3. Step 3b DFlash2.
4. Vision later. A tier-C (NVFP4) build only if more speed is wanted (steps 3c and 4).

## What fits on the card (48.9 GB)
Model: ~35B backbone (experts are most of it, ~3B active per token) + a ~20.5B-parameter n-gram table. The table is a
row lookup: keep it on NVMe (mmap; the rig has only 30 GB RAM), it costs no VRAM and almost no speed.

Fixed costs besides the backbone: image encoder ~2.4 GB, MTP + DFlash2 drafters ~1.3 GB, compute buffers ~2.5 GB,
safety reserve ~0.5 GB, so ~6.7 GB. KV ≈ 9.3 KB per token (K q8_0 / V q5_1); the model's maximum is 1,048,576 tokens.

| tier | experts | dense / attention | backbone in VRAM | left for KV | max context | suggested slots | quality | decode bytes/token |
|---|---|---|---|---|---|---|---|---|
| A: near-lossless | Q8_0 | Q8_0 | ~37 GB | ~5 GB | ~550K | main 400K + subagent 117K | ≈ BF16 | ~3.2 GB (slowest) |
| B: high | Q6_K | Q8_0 | ~29 GB | ~13 GB | 1M (full) | main 1M + subagent 256K + side 8K | very close to BF16 | ~2.5 GB |
| C: fast | NVFP4 (calibrated) or IQ4_XS | Q8_0 | ~20 GB | ~22 GB | 1M (full) | main 1M + subagent 1M + side 8K | small loss (Basalt's NVFP4: KLD 0.026 vs BF16) | ~1.7 GB (fastest) |

(Sizes are estimates from the parameter count; check against the converted GGUF.) Any tier leaves no room for the 27B
beside it (the 27B setup takes ~43 GB), so it is one model at a time: replace the 27B or switch between them.
Decode speed scales with bytes read per token, so A is roughly half the speed of C before drafting.
Chosen: **B** (2026-12-12): near-BF16 quality, full 1M main context plus a 256K subagent. Validate with KLD against a
BF16/Q8_0 reference of the same model (target: mean KLD well under 0.01) before switching dsh over.


## Decisions for you
- Target: **Cyber-Frost only** (decided 2026-12-12).
- Reference for quality checks: our Q8_0 conversion (decided 2026-12-12; BF16 does not fit the rig).
- Role: **a new switchable entry** next to the 27B (decided 2026-12-12; side by side does not fit).
- Quality tier: **B** (decided 2026-12-12).
- Note: the orcarouter abliterated build (BF16 + ready GGUF, downloading too) uses the same pipeline; its GGUF can be tried first to test the loader.
