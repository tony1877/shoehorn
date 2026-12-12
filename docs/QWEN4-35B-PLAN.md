# Plan: Qwen4-35B-A3B in shoehorn (Cyber-Frost-35B, with the orcarouter abliterated build as the loader test)

Written 2026-12-12. No code changed yet.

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

## Step 2: convert Cyber-Frost to GGUF (about half a day)
1. Extend `third_party/llama.cpp/conversion/qwen4exp.py`: register `Qwen4MoeForConditionalGeneration` / `Qwen4MoeForCausalLM`, and map any renamed tensors or hparams found in step 1.
2. Run the converter on the rig: BF16 safetensors → BF16 GGUF (about 70 GB; `/data` has room).
3. Quantize to **tier B** (decided 2026-12-12): routed experts Q6_K; attention, GDN, QSA indexer, shared expert, router-adjacent dense, embeddings and output head Q8_0; router and GDN alpha/beta, norms in their source precision; MTP layer Q8_0; the n-gram table Q8_0 in its own file on NVMe (mmap, not in VRAM). Expected backbone ~29 GB.
4. Check it with `shoehorn ppl` (synthetic text) and a few greedy answers against a reference.
   - Reference: our own **Q8_0 conversion (tier A)** of Cyber-Frost, measured on the GPU (`ppl --save-kld`, then tier B with `--kld-base`). A BF16 HF run is impossible on the rig (114 GB vs 30 GB RAM / 48.9 GB VRAM), so the repos' Python code is never run.
   - Converter environment (installed 2026-12-12): `/data/dflash2/venv` with transformers 4.57.6, sentencepiece, protobuf, safetensors, tiktoken and the vendored gguf-py (editable); its PyTorch 2.14.1+cu130 is kept.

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

## Step 3c: native FP4 expert matmul (not needed for tier B)
Only if a tier-C build is made later. If experts are NVFP4: confirm the MoE expert matmul uses the Blackwell FP4 tensor-core path in our ggml build (bench-mm
already lists nvfp4), not a dequantize-then-f16 path. Fix or patch if not.

## Step 4: (dropped) the Basalt file
Decided 2026-12-12: the target is Cyber-Frost only. The Basalt `.basalt` file is not converted. Its useful idea is kept:
calibrate the NVFP4 expert scales against each expert's input statistics when quantizing Cyber-Frost (Basalt's recipe;
their `calibrate_nvfp4_input_scales.py` approach), and keep it only if KLD beats plain rounding.
`/data/qwen4-35b-a3b-basalt` was deleted on 2026-12-12 (it held 5 GB of a stopped download).

## Step 5: serving (about 2 h)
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
