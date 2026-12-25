# ggml patches

shoehorn builds against an unmodified llama.cpp/ggml pinned as the `third_party/llama.cpp` submodule, then applies
these patches to it at build time (`scripts/build.sh`, step 3; applied once, skipped when already applied).

| Patch | Touches | What it does |
|---|---|---|
| `ggml-zero-copy.patch` | `ggml/src/ggml-cuda/ggml-cuda.cu` | CUDA buffers backed by mapped pinned host RAM (zero-copy), freed with `cudaFreeHost` |
| `ggml-weight-prefetch.patch` | `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu` | Stages the next split's host-resident weights into two VRAM slots on a second stream while the current split computes (off with `E8_NO_PREFETCH`) |
| `ggml-q8-1-quantized-sums.patch` | `ggml/src/ggml-cuda/quantize.cu` | The int8 activation blocks carry the sum of their quantized values, not the exact float sum, so K-quant minimums are applied to what the dot product saw (upstream fix; the exact sum biased every Q2_K..Q5_K GPU matmul by a constant offset) |
| `ggml-fattn-gqa-tiles.patch` | `ggml/src/ggml-cuda/fattn.cu` | Prompt batches with a GQA ratio 4 does not divide (Qwen3.5/3.8: 6) use 2-high head tiles instead of padding to 8 (78 vs 59 TFLOPS on an RTX PRO 5000 at 262K KV); `E8_FA_NCOLS2` forces the height for `shoehorn bench-attn` |
| `ggml-nvfp4-scale-search.patch` | `ggml/src/ggml-quants.c` | NVFP4 quantization searches six UE4M3 scale codes per 16 weights for the least squared error, weighted by the imatrix when one is given (upstream takes amax/6 and ignores the imatrix); `E8_NVFP4_REF=1` restores the reference |
| `ggml-fused-ops.patch` | `ggml/include/ggml-fused.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/ggml-cuda.cu`, new `ggml/src/ggml-cuda/fused.cu/.cuh` | Kernels for qwen4exp models that are wholly in VRAM, each doing the work of 4 to 20 ggml ops (hyper-connections, gated delta net gates/conv/output, expert routing and sums), plus DFlash2's block convolution and a top-16, and the sparse attention (QSA) over the selected rows only. The 27B uses the gated delta net ones and DFlash2's. They are `GGML_OP_CUSTOM` nodes only CUDA runs. NemoChonk has its own (`GGML_FUSED_NC_*`: residual streams, three-step delta net, routing, expert sums) and uses the sparse attention with weighted index heads. A graph goes from 3,708 to about 1,250 launches; 5 tokens: 12.4 -> 8.4 ms. Used for batches of up to 16 tokens (`E8_FUSED_MAX`), `E8_FUSED=0` turns them off |
| `ggml-mmid-compact-tiles.patch` | `ggml/src/ggml-cuda/mmq.cu`, `mmq.cuh` | Prompt batches through MoE experts: tiles sized for the tokens an expert gets (NemoChonk: ~20 of 1024) instead of 128, and a grid of only the tiles that hold tokens. Bit-identical results. NemoChonk's experts 130 -> 78 ms per 1024 tokens, Cyber-Frost's prompts +6%. `E8_MMID_COMPACT=0` turns it off, `E8_MMID_COLS` sets the width |
| `ggml-tekken-num3-vocab.patch` | `src/unicode.cpp`, `src/llama-vocab.cpp`, `src/llama-vocab.h` | The `tekken-num3` pre-tokenizer (NemoChonk): tekken words, numbers in groups of 3 digits from the right. Split by a function of its own, so very long runs cannot overflow the regex engine's stack |
| `ggml-skinny-mmq.patch` | `ggml/src/ggml-cuda/ggml-cuda.cu`, new `ggml/src/ggml-cuda/skinny.cu/.cuh` | IQ4_XS matmul for 5-8 token batches (draft checks; up to 32 on the 248K-row vocabulary matrix): each warp decodes 16-row weight tiles once into int8 tensor-core fragments for all columns, where MMVQ redoes the decode per column (RTX PRO 5000, 17408x5120 at 8 tokens: 959 vs 593 GB/s). Same q8_1 activations and integer dots as MMVQ (results differ only in float summation order); `E8_SKINNY=0` turns it off, `E8_SKINNY_CHECK=1` (with `GGML_CUDA_DISABLE_GRAPHS=1`) compares each shape once against MMVQ/MMQ |
| `ggml-alloc-failed-reserve.patch` | `ggml/src/ggml-alloc.c` | When growing a compute buffer fails, every buffer id that shared the freed buffer is cleared and the next graph reserves again; before, the others kept a dangling pointer and the next graph after an out-of-VRAM prompt step crashed (`ggml_gallocr_alloc_graph`). Makes the prefill retry-smaller fallback survive a real out-of-memory |

One patch is for converting models, not for building, so the build scripts (which apply `ggml-*.patch`) skip it. Apply
it by hand with `git -C third_party/llama.cpp apply ../../patches/convert-qwen4-moe.patch`:

| Patch | Touches | What it does |
|---|---|---|
| `convert-qwen4-moe.patch` | `conversion/__init__.py`, `conversion/qwen4exp.py` | `convert_hf_to_gguf.py` takes Qwen4-35B-A3B checkpoints (`Qwen4MoeForConditionalGeneration`) as `qwen4exp`, with the vocabulary built from `tiktoken.model` so none of the model repo's Python runs |

## The submodule shows as modified — that is expected

After any build, `git status` in the shoehorn repo reports `m third_party/llama.cpp` (`-dirty`), and inside the
submodule these files differ from upstream:

- `ggml/src/ggml-alloc.c`
- `ggml/src/ggml-backend.cpp`
- `ggml/src/ggml-cuda/ggml-cuda.cu`
- `ggml/src/ggml-cuda/fattn.cu`
- `ggml/src/ggml-cuda/quantize.cu`
- `ggml/src/ggml-quants.c`
- `ggml/src/ggml-cuda/skinny.cu`, `ggml/src/ggml-cuda/skinny.cuh` (new, untracked)
- `conversion/__init__.py`, `conversion/qwen4exp.py` (only where the conversion patch is applied)

Those edits are the patches above, not stray local changes. Don't commit them inside the submodule and don't
discard them (a rebuild would just reapply them). The source of truth is this directory: to change a patch, edit the
submodule, then regenerate it, e.g. `git -C third_party/llama.cpp diff > patches/<name>.patch` (split per patch).

To confirm the dirty state is only the patches:

```bash
cd third_party/llama.cpp && for p in ../../patches/*.patch; do git apply --reverse --check "$p" && echo "applied: $p"; done
```
