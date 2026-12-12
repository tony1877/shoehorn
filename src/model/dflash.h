#pragma once
// DFlash2 block drafter, shared by qwen4exp and qwen35: its own *DFlash*.gguf beside the model (llama.cpp's `dflash`
// architecture) proposes up to block_size - 1 tokens in one pass. CUDA only (fused kernels, ggml-fused.h).
//
// It attends to keys and values made from the trunk's own features at a few layers, projected to one vector per position.
// Those values are part of every trunk graph, so encode() adds them to a ring of the last positions as the tokens go by;
// only the block itself runs per draft. The ring is written for every evaluated token, so rejected drafts leave rows that
// the next evaluation overwrites.

#include "model/gguf_set.h"

#include "ggml-backend.h"
#include "ggml-fused.h"
#include "ggml.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace e8::model {

class Dflash {
public:
    // per drafter layer: `ring` positions, then the block's own rows; and the positions [lo, hi) it holds
    struct Ring {
        std::vector<ggml_tensor *> k, v;
        int                        lo = 0, hi = 0;
    };
    // a graph's inputs: ring rows and positions
    struct In {
        ggml_tensor * row = nullptr, * pos = nullptr;
    };
    // what draft() needs from the model it drafts for
    struct Target {
        ggml_backend_sched_t                                         sched = nullptr;
        std::vector<uint8_t> *                                       meta  = nullptr;  // memory for the graph
        std::function<ggml_tensor *(ggml_context *, ggml_tensor *)>  head;             // normed rows -> logits
        std::function<bool(const int32_t *, int, std::vector<float> &)> embed;
    };
    // chooses a slot's token from its candidates (best first, scores on the logit scale); -1 ends the draft
    using Pick = std::function<int32_t(const float * scores, const int32_t * ids, int n)>;

    ~Dflash();
    // the drafter beside model_path, into VRAM, with n_rings rings
    bool load(const std::string & model_path, int64_t n_embd, int64_t n_vocab, int64_t n_layer, int n_ubatch, ggml_backend_t gpu,
              int n_rings, std::string & err);
    bool on() const { return on_; }
    int  block() const { return block_; }
    Ring &       ring(int i) { return rings_[(size_t) i]; }
    const Ring & ring(int i) const { return rings_[(size_t) i]; }
    uint64_t     bytes() const { return buf_ ? ggml_backend_buffer_get_size(buf_) : 0; }

    // ---- inside a trunk graph: begin(), then tap() with each layer's input feature; the last one adds the ring writes
    void begin() { feat_.clear(); }
    void tap(int64_t il, ggml_tensor * cur, ggml_context * ctx, ggml_cgraph * gf, int n, const Ring & r, In & in);
    void set_inputs(const In & in, int p, int n) const;  // the n rows are positions p ..
    void wrote(Ring & r, int p, int n) const;             // they have been computed

    // rows for the positions right before the next token, and enough of them to draft from
    bool ready(const Ring & r, int n_past, int n_ctx) const {
        return on_ && r.hi >= n_past && n_past - r.lo >= 16 && n_past + block_ + 1 < n_ctx;
    }
    // up to k tokens after `next`, which goes to position n_past
    bool draft(const Target & t, const Ring & r, int32_t next, int n_past, int k, const Pick & pick, std::vector<int32_t> & drafts,
               std::string & err);

private:
    struct Layer {
        ggml_tensor * an = nullptr, * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr, * qn = nullptr, * kn = nullptr;
        ggml_tensor * acb = nullptr, * acp = nullptr, * fn = nullptr, * gate = nullptr, * up = nullptr, * down = nullptr;
        ggml_tensor * fcb = nullptr, * fcp = nullptr;  // conv base kernels and their per-token projections
    };
    ggml_tensor * rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * norm, ggml_tensor * pos) const;

    bool                  on_ = false, causal_ = false;
    GgufSet               file_;
    ggml_context *        ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    int                   block_ = 0, window_ = 0, ring_ = 0, top_k_ = 0, group_ = 0;
    int64_t               n_embd_ = 0, n_vocab_ = 0, n_head_ = 0, n_kv_head_ = 0, head_dim_ = 0, rank_ = 0;
    float                 eps_ = 1e-6f, rope_base_ = 1e7f;
    int32_t               mask_id_ = -1;
    std::vector<int64_t>  taps_;  // layers whose input is a feature
    std::vector<Layer>    layers_;
    std::vector<Ring>     rings_;
    ggml_tensor *         fc_ = nullptr, * enorm_ = nullptr, * norm_ = nullptr, * sel_h_ = nullptr;
    std::vector<uint8_t>  pred_, succ_;  // the selector's tables, on the host
    ggml_type             sel_type_ = GGML_TYPE_F32;
    ggml_fused_desc       conv_desc_[2] = {}, top_desc_ = {};
    std::vector<ggml_tensor *> feat_;  // the graph being built: its features so far
};

} // namespace e8::model
