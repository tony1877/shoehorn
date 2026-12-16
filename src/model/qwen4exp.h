#pragma once

// Qwen3.8-Flash-Next ("qwen4exp" in GGUF), single sequence, base weights only (DESIGN.md M4). Mirrors llama.cpp's
// src/models/qwen4exp.cpp at the pinned commit and transformers' modeling_qwen4_exp.py:
//   - hyper-connections: the residual is hc parallel streams [n_embd, hc, T]; each block reads a gated mix of them
//     and writes back with per-stream injection weights; the final mixer replaces the output norm
//   - Gated DeltaNet in 3 of 4 layers (sigmoid output gate), gated full attention in the 4th with QSA sparse
//     attention: each token attends to the top budget/r blocks of r tokens, scored by a small indexer on pooled keys,
//     plus its own incomplete block (dense while the context fits the budget)
//   - MoE FFN (softmax router, top-k renormalized) plus a sigmoid-gated shared expert
//   - PLE: hashed n-gram embeddings (computed on the host from the token history) injected in one layer through a
//     gated value and a dilated causal depthwise conv
// Weights come from a memory-mapped (possibly split) GGUF. Tensors placed on the CPU are used in place from the
// mapping (no RAM copy), so the expert weights and the n-gram table can be far larger than RAM.

#include "model/causal_lm.h"
#include "model/dflash.h"
#include "model/gguf_set.h"
#include "kernels/moe_cpu.h"
#include "model/qwen35.h"  // LoadOptions

#include "ggml-backend.h"
#include "ggml-fused.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace e8::model {

struct Qwen4ExpHparams {
    int64_t n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_vocab = 0, n_ctx_train = 0, n_rot = 0;
    int     rope_sections[4] = { 0, 0, 0, 0 };
    float   rope_freq_base = 1e7f, rms_eps = 1e-6f, expert_weights_scale = 0.0f;
    // DeltaNet
    int64_t ssm_d_conv = 0, ssm_d_inner = 0, ssm_d_state = 0, ssm_n_v = 0, ssm_n_k = 0;
    // MoE
    int64_t n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    // hyper-connections
    int64_t hc = 0, hc_lr = 0;
    // QSA indexer
    int64_t idx_n_head = 0, idx_dim = 0, idx_budget = 0;
    std::vector<int64_t> compress;  // per layer, 0 = dense attention
    // PLE
    std::vector<bool>     ple_layer;
    int64_t               ple_ngram = 0, ple_per_gram = 0, ple_conv_kernel = 0, ple_eos = 0, ple_image = 0, ple_head_dim = 0;
    std::vector<uint64_t> ple_mult, ple_offset, ple_vocab;
    std::vector<bool>     recurrent;
    bool                  add_bos = false;
    int64_t               bos     = -1;

    int64_t conv_channels() const { return ssm_d_inner + 2 * ssm_n_k * ssm_d_state; }
    int64_t ple_n_heads() const { return (ple_ngram - 1) * ple_per_gram; }

    bool load(const GgufSet & f, std::string & err);
};

struct Qwen4ExpLayer {
    // hyper-connection mixers (before the token mixer, before the FFN)
    ggml_tensor * hca_norm = nullptr, * hca_down = nullptr, * hca_up = nullptr, * hca_inject = nullptr;
    ggml_tensor * hcf_norm = nullptr, * hcf_down = nullptr, * hcf_up = nullptr, * hcf_inject = nullptr;
    // attention + QSA indexer
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr, * q_norm = nullptr, * k_norm = nullptr;
    ggml_tensor * idx_q = nullptr, * idx_k = nullptr, * idx_q_norm = nullptr, * idx_k_norm = nullptr;
    // gated delta net
    ggml_tensor * wqkv = nullptr, * wz = nullptr, * conv1d = nullptr, * dt_bias = nullptr, * a = nullptr;
    ggml_tensor * w_beta = nullptr, * w_alpha = nullptr, * ssm_norm = nullptr, * ssm_out = nullptr;
    // PLE
    ggml_tensor * ple_key = nullptr, * ple_value = nullptr, * ple_norm_key = nullptr, * ple_norm_query = nullptr;
    ggml_tensor * ple_norm_conv = nullptr, * ple_conv1d = nullptr;
    // MoE
    ggml_tensor * gate_inp = nullptr, * up_exps = nullptr, * gate_exps = nullptr, * down_exps = nullptr;
    ggml_tensor * gate_up_exps = nullptr;
    ggml_tensor * gate_inp_shexp = nullptr, * gate_shexp = nullptr, * up_shexp = nullptr, * down_shexp = nullptr;
    bool          on_gpu = false;
};

class Qwen4Exp : public CausalLM, public Speculative, public Slotted, public Rewindable, public ImageInput {
public:
    Qwen4Exp();
    ~Qwen4Exp() override;

    bool load(const std::string & path, const LoadOptions & opt, std::string & err);

    bool eval(const int32_t * tokens, int n, float * logits, std::string & err) override;
    void reset() override;
    bool prefill(const int32_t * tokens, int n, float * logits, std::string & err) override;
    bool eval_last(const int32_t * tokens, int n, float * logits, std::string & err) override;
    void checkpoint_save() override;
    void checkpoint_restore() override;
    // ImageInput
    int64_t embd_size() const override { return hp_.n_embd; }
    int     next_rope_pos() const override { return rope_at(n_past_, 0); }
    bool    eval_image(const float * embd, const int32_t * pos, int n, std::string & err) override;
    // Rewindable: the DeltaNet and n-gram states and the sparse index's unfinished block
    size_t rec_bytes() const override;
    bool   save_rec(RecSnap & s, std::string & err) override;
    bool   rewind(const RecSnap & s, std::string & err) override;
    bool save_seq(std::vector<uint8_t> & out) override;
    bool load_seq(const std::vector<uint8_t> & in) override;

    int64_t  n_vocab() const override { return hp_.n_vocab; }
    int      n_past() const override { return n_past_; }
    int      n_ctx() const override { return n_ctx_; }
    int64_t  n_layer() const override { return hp_.n_layer; }
    bool     add_bos() const override { return hp_.add_bos; }
    int64_t  bos_token() const override { return hp_.bos; }
    uint64_t gpu_weight_bytes() const override { return gpu_bytes_; }
    uint64_t cpu_weight_bytes() const override { return cpu_bytes_; }
    // VRAM slots (LoadOptions::n_slots / slot_ctx, when every expert is in VRAM too): each slot has its own KV, index,
    // recurrent state, checkpoint and MTP rows in VRAM; a switch swaps pointers and copies nothing
    int      n_slots() const override { return std::max<int>(1, (int) vs_ctx_.size()); }
    bool     vram_slots() const override { return vs_ctx_.size() > 1; }
    int      slot_ctx(int s) const override { return vs_ctx_.empty() ? n_ctx_ : vs_ctx_[(size_t) s]; }
    int      max_ctx() const override { return vs_ctx_.empty() ? n_ctx_ : *std::max_element(vs_ctx_.begin(), vs_ctx_.end()); }
    bool     select_slot(int s, std::string & err) override;
    bool     move_active(int s, std::string & err) override;
    int      slot_n_past(int s) const override { return s == cur_slot_ ? n_past_ : vs_[(size_t) s].n_past; }
    uint64_t slot_epoch(int s) const override { return vs_.empty() ? 0 : vs_[(size_t) s].epoch; }
    uint64_t expert_cache_bytes() const { return ec_.bytes; }  // VRAM slots holding hot experts
    int      cur_slot() const { return cur_slot_; }
    // the dashboard's memory view: every tensor of the file, and the two read on the host from the mapping
    const GgufSet &     gguf() const { return file_; }
    const ggml_tensor * host_tok_embd() const { return tok_embd_; }
    const ggml_tensor * host_ple_table() const { return ple_table_; }
    const Qwen4ExpHparams & hp() const { return hp_; }
    // expert cache statistics (hit rate, slots, swaps)
    std::string cache_report() const;

    // Drafter development (`shoehorn logits --feat`): with LoadOptions::feature_layers set, every whole-graph eval calls
    // the sink with the wide residual [hc * n_embd, n] after each of those layers, in order.
    std::function<void(const std::vector<std::vector<float>> & layers, int n)> feature_sink;

    // ---- MTP speculation (the model's own next-token block, from a separate *MTP*.gguf next to the model) -------
    // The MTP block reads a token and the trunk's final hyper-connection residual of the position before it, and
    // predicts the token after it; chained on its own residual it drafts several. Its KV holds one row per position
    // (filled from the trunk's residuals as the prompt and the accepted tokens go by).
    bool has_mtp() const override { return spec_; }  // drafts can be checked: by the MTP block, the block drafter, or copies
    // up to k greedy drafts following `next` (sampled, not evaluated yet)
    bool mtp_draft(int32_t next, int k, std::vector<int32_t> & drafts, std::string & err) override;
    // evaluates n tokens (next + drafts) with the logits of every row and the DeltaNet inputs recorded;
    // commit(keep) then keeps the first `keep` of them (the recurrent state is replayed over just those)
    bool verify(const int32_t * tokens, int n, float * logits, std::string & err) override;
    bool commit(int keep, std::string & err) override;
    int  mtp_max_batch() const override { return kRecMax; }
    // ---- DFlash2 (a *DFlash*.gguf next to the model; see dflash.h) ---------------------------------------
    bool dflash_ready() const override;
    bool dflash_draft(int32_t next, int k, float cut, std::vector<int32_t> & drafts, std::string & err) override;

private:
    struct Inputs {
        ggml_tensor * embd = nullptr, * pos = nullptr, * mask = nullptr, * ple = nullptr, * res = nullptr;
        // QSA (sparse batches only)
        ggml_tensor * bvis = nullptr, * own = nullptr, * pool_pos = nullptr;
        // rows written by this eval, and the blocks re-pooled (always the blocks touched by this batch, so a
        // single-token graph has the same shape every step and CUDA graphs replay)
        ggml_tensor * kvidx = nullptr, * pool_rows = nullptr, * pool_blk = nullptr;
        ggml_tensor * rawidx = nullptr;  // kvidx in the ring of raw index keys
        ggml_tensor * qsa = nullptr;  // fused sparse attention: finished blocks and position per token
        Dflash::In    df;  // DFlash ring rows and positions
    };
    ggml_cgraph * build_graph(ggml_context * ctx, int n, int n_kv, bool sparse, Inputs & in, ggml_tensor *& out);
    void new_inputs(ggml_context * ctx, int n, int n_kv, bool sparse, Inputs & in);
    bool set_inputs(const Inputs & in, const int32_t * tokens, int n, int n_kv, std::string & err);
    bool sparse_at(int n) const;
    bool experts_fit(int64_t n_ctx) const;  // every expert, the state and the compute buffers fit in the free VRAM
    // Layer-major prompt processing: one sub-layer (0 = mixer, 1 = MoE, 2 = output head) for n tokens at n_past_,
    // reading and writing the wide residual rows `r` ([hc * n_embd] per token; head: logits of the last row).
    bool run_part(int part, int64_t il, const int32_t * tokens, int n, float * r, float * logits, std::string & err);
    ggml_tensor * hc_mix(ggml_context * ctx, ggml_tensor * x, ggml_tensor * wn, ggml_tensor * wd, ggml_tensor * wu,
                         ggml_tensor * wi, ggml_tensor ** inject);
    ggml_tensor * hc_combine(ggml_context * ctx, ggml_tensor * res, ggml_tensor * out, ggml_tensor * inject);
    ggml_tensor * gdn(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * cur, int n);
    ggml_tensor * attn(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * cur, int n, int n_kv, bool sparse,
                       Inputs & in);
    ggml_tensor * moe(ggml_context * ctx, int64_t il, ggml_tensor * cur, int n);
    ggml_tensor * experts(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * gate_up,
                          ggml_tensor * down, ggml_tensor * x3, ggml_tensor * ids, ggml_tensor * w, int n);
    bool          init_expert_cache(std::string & err);
    void          update_expert_cache(int n);
    ggml_tensor * ple(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * res, ggml_tensor * emb, int n);
    // n-gram table rows for `n` tokens at the current position, gathered and dequantized: [n_embd per token]
    void          ple_rows(const int32_t * tokens, int n, std::vector<float> & out) const;
    // table rows of each (token, head), -1 for none; with `start`, their pages' reads are started
    void          ple_want(const int32_t * tokens, int n, std::vector<int64_t> & want, bool start) const;
    // DeltaNet recurrence over qkv [C, n] (conv + gated delta rule): updates the layer's state, returns [S, Hv, n, 1]
    ggml_tensor * gdn_core(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * qkv, ggml_tensor * g,
                           ggml_tensor * beta, int n);
    bool          load_mtp(const std::string & model_path, std::string & err);
    // the MTP block over n rows at positions pos0..: tokens, residual rows h [hc*n_embd each]; outputs the greedy
    // next token and the residual of the last row (either may be null)
    bool          mtp_run(const int32_t * tokens, const float * h, int n, int pos0, int32_t * argmax, float * h_out,
                          std::string & err);
    // MTP rows for every position whose token and previous residual are known (positions < n_past_)
    bool          mtp_fill(int upto, std::string & err);  // rows for positions < upto
    void          mtp_keep_h(int upto);                    // drop residual rows at positions >= upto
    void          mtp_push_h(const float * rows, int pos0, int n);  // trunk residual rows of positions pos0..
    bool          embed_rows(const int32_t * tokens, int n, std::vector<float> & out) const;

    Qwen4ExpHparams         hp_;
    GgufSet                 file_;
    ggml_backend_t          gpu_ = nullptr, cpu_ = nullptr;
    ggml_backend_sched_t    sched_ = nullptr;
    bool oom_ = false;  // the last run_part() failed to allocate its graph (nothing computed)
    ggml_context *          wctx_[2] = { nullptr, nullptr };  // 0 = GPU copies, 1 = CPU tensors over the mapping
    ggml_backend_buffer_t   wbuf_gpu_ = nullptr;
    std::vector<ggml_backend_buffer_t> map_bufs_;  // one CPU buffer per mapped file
    ggml_context *          sctx_[2] = { nullptr, nullptr };
    ggml_backend_buffer_t   sbuf_[2] = { nullptr, nullptr };

    const ggml_tensor *     tok_embd_ = nullptr, * ple_table_ = nullptr;  // looked up on the host from the mapping
    ggml_tensor *           output_ = nullptr, * out_hc_norm_ = nullptr, * out_hc_down_ = nullptr, * out_hc_up_ = nullptr;
    std::vector<Qwen4ExpLayer> layers_;
    // state per layer: KV + indexer key caches (attention), conv/ssm state (DeltaNet), PLE conv history
    std::vector<ggml_tensor *> k_cache_, v_cache_, idx_raw_, idx_pool_, conv_state_, ssm_state_, ple_state_;
    std::vector<int32_t>    history_;  // every evaluated token, for the n-gram hash
    std::vector<int32_t>    rope_;     // 3 rotary positions per token, once the sequence has an image (empty: the position)
    const float *           embd_in_ = nullptr;  // eval_image: this batch's embeddings
    int32_t                 rope_at(int p, int c) const;  // position p's, section c; past the end text goes on
    void                    cut_history(int n);
    // idx_raw_ is a ring of raw_ring_ rows: only the blocks a batch touches are pooled from it. A checkpoint keeps the
    // rows of its incomplete block (raw_ck_), which later tokens overwrite.
    int raw_ring_ = 0;
    std::vector<ggml_tensor *> conv_ck_, ssm_ck_, ple_ck_, raw_ck_;
    int ck_n_past_ = 0;
    bool last_only_ = false;

    // MTP
    static constexpr int kRecMax = 8;  // largest verify batch
    bool                 spec_ = false;  // verify() / commit() have their buffers
    bool                 mtp_ = false;
    GgufSet              mtp_file_;
    ggml_context *       mtp_ctx_ = nullptr;      // MTP weights, KV and the speculation buffers (GPU)
    ggml_backend_buffer_t mtp_buf_ = nullptr;
    ggml_tensor *        mtp_eh_ = nullptr, * mtp_enorm_ = nullptr, * mtp_hnorm_ = nullptr;
    ggml_tensor *        mtp_head_norm_ = nullptr, * mtp_head_down_ = nullptr, * mtp_head_up_ = nullptr;
    int64_t              mtp_il_ = -1;            // its index in layers_ / k_cache_ (after the trunk)
    Qwen4ExpLayer        mtp_layer_;
    ggml_tensor *        mtp_k_ = nullptr, * mtp_v_ = nullptr;
    std::vector<float>   mtp_h_;                  // trunk residual rows for positions mtp_h0_ ..
    int                  mtp_h0_ = 0, mtp_n_ = 1; // MTP KV rows are valid for positions 1 .. mtp_n_-1
    bool                 no_ple_rows_ = false;    // MTP graphs: skip the n-gram lookups
    std::vector<ggml_tensor *> feat_;             // this graph's feature_layers residuals
    ggml_tensor *        h_all_ = nullptr;        // this graph's final residual, every row
    Dflash               df_;       // DFlash2, and the active sequence's ring of its keys / values
    Dflash::Ring         df_ring_;
    // verify: recorded DeltaNet / PLE inputs and a snapshot of the recurrent state before it
    bool                 record_ = false;
    int                  rec_n_ = 0, sp_n_past_ = 0;
    std::vector<ggml_tensor *> rec_qkv_, rec_g_, rec_beta_, rec_ple_, sp_conv_, sp_ssm_, sp_ple_;
    ggml_context *       rec_ctx_[2] = { nullptr, nullptr };
    ggml_backend_buffer_t rec_buf_[2] = { nullptr, nullptr };

    // a sequence's state: the active one lives in the members of the same names, vs_[cur_slot_] holds its epoch only
    struct SlotState {
        ggml_context *             ctx = nullptr;  // slots 1..: their tensors (slot 0's are sctx_ / mtp_ctx_)
        ggml_backend_buffer_t      buf[2] = { nullptr, nullptr };
        int                        n_ctx = 0, raw_ring = 0, n_past = 0, ck_n_past = 0, mtp_h0 = 0, mtp_n = 1;
        uint64_t                   epoch = 0;
        std::vector<ggml_tensor *> k, v, raw, pool, conv, ssm, ple, conv_ck, ssm_ck, ple_ck, raw_ck;
        Dflash::Ring               df;
        std::vector<int32_t>       history, rope;
        std::vector<float>         mtp_h;
    };
    template <class F> void for_rec(int n, F f) const;  // rewind state after n positions: f(tensor, offset, bytes)
    void                   swap_state(SlotState & s);
    bool                   alloc_slot(SlotState & s, int n_ctx, std::string & err);
    std::vector<SlotState> vs_;
    std::vector<int>       vs_ctx_;  // each slot's context (fixed after load: other threads read it)
    int                    cur_slot_ = 0;

    // every layer on the GPU with its experts: graphs of up to fuse_max_ tokens use the fused kernels (ggml-fused.h), which
    // save launches; larger ones are faster as plain matrix products. E8_FUSED=0 turns them off, E8_FUSED_MAX moves the limit.
    bool                 fused_ = false, mtp_fused_ = false;
    bool                 fuse_now_ = false;  // the graph being built
    int                  fuse_max_ = 16;
    ggml_fused_desc      qsa_desc_ = {};     // sparse attention over the selected rows only (E8_QSA_FUSED=0: masked over the whole KV)
    int                  qsa_min_  = 24576;  // shorter contexts: the masked attention is as fast (8K: 12.0 vs 13.3 ms, 131K: 20.8 vs 13.9)
    int                  qsa_min_batch_ = 8192;  // the same for prompt batches
    bool                 qsa_at(int n, int n_kv) const;
    int                  prompt_batch(int left) const;  // tokens of the next prompt batch
    int                  qsa_max_  = 0;      // largest batch that uses it (0: off)
    std::unordered_map<const ggml_tensor *, ggml_tensor *> packed_;  // Q8_0 hyper-connection matrices -> their repacked copy
    bool                 can_fuse(int n_gpu_layers) const;
    void                 state_copy(ggml_tensor * src, ggml_tensor * dst);
    void                 add_packed(ggml_context * ctx, std::initializer_list<ggml_tensor *> ts);
    void                 upload(ggml_tensor * t, const void * data) const;       // and the repacked copy, if it has one
    ggml_fused_desc      fdesc_[GGML_FUSED_COUNT] = {};
    ggml_tensor *        fuse(ggml_context * ctx, ggml_fused_kind kind, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2,
                              std::initializer_list<ggml_tensor *> src);

    LoadOptions          opt_;
    int                  n_ctx_ = 0, n_past_ = 0, kpool_ = 0;
    uint64_t             gpu_bytes_ = 0, cpu_bytes_ = 0;
    std::vector<uint8_t> graph_meta_;

    // GPU expert cache (DESIGN.md section 5): per GPU layer, C slots of expert weights in VRAM plus a zero dummy
    // slot. Every MoE layer runs both halves: cached experts from the slots on the GPU, the rest from the mapping
    // on the CPU; lookup tables (expert -> slot / -> expert or a dummy) and a mask route each selection to
    // exactly one side. Between evals the selected ids are read back, heat is updated and hot experts are
    // swapped into the slots.
    struct ExpertCache {
        int                                  C = 0;
        uint64_t                             bytes = 0;
        std::vector<ggml_tensor *>           gate, up, gate_up, down, gmap, cmap, gmask;
        ggml_tensor *                        jidx = nullptr;  // [k]: C, C+1, ..., C+k-1 (per-position zero slots)
        std::vector<std::vector<int>>        slot_of, expert_in;
        std::vector<std::vector<float>>      heat;
        std::vector<int>                     dummy;
        int64_t                              uses = 0, hits = 0, swaps = 0, uses_recent = 0, hits_recent = 0;
        ggml_context *                       ctx = nullptr;
        ggml_backend_buffer_t                buf = nullptr;
    } ec_;
    std::vector<ggml_tensor *> sel_out_;  // per layer: this eval's selected expert ids [k, n]
    std::vector<kernels::PrefetchHint> hints_;  // per layer: the next layer's tensors and cache map
    // per-phase time of single-token evals (decode), seconds
    double t_build_ = 0, t_alloc_ = 0, t_inputs_ = 0, t_compute_ = 0, t_update_ = 0;
    int64_t n_timed_ = 0;
    ggml_tensor *        dbg_mask_ = nullptr, * dbg_scores_ = nullptr;
};

} // namespace e8::model
