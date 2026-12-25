#pragma once

// NemoChonk ("nemochonk" in GGUF; Mistral 5 Nano), single sequence, wholly on one backend (the GPU when there is one).
// Checked against llama.cpp's src/models/nemochonk.cpp:
//   - the residual is 3 parallel streams; every block reads a weighted sum of them and writes back through a 3x3 mix
//   - gated delta net with three Householder steps per token in 3 to 4 of 4 to 5 layers: the state decays on the first
//     step and is read after the last
//   - multi-query attention without positions in the others; past top_k tokens each token attends to the top_k rows a
//     small indexer (4 heads of 128) scores highest
//   - MoE in a 768-wide latent space (sigmoid router with a balancing bias, 10 of 512 experts, squared ReLU behind a
//     tanh limiter) next to a shared expert
//   - one MTP block: attention + MoE over [embedding of the next token | the trunk's output]

#include "model/causal_lm.h"
#include "model/gguf_set.h"
#include "model/qwen35.h"  // LoadOptions

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-fused.h"
#include "ggml.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace e8::model {

struct NemoChonkHparams {
    int64_t n_layer = 0, n_mtp = 0, n_embd = 0, n_head = 0, head_dim = 0, n_vocab = 0;
    float   rms_eps = 1e-5f, ln_eps = 1e-6f;
    int64_t idx_n_head = 0, idx_dim = 0, idx_top_k = 0;
    int64_t d_conv = 0, d_inner = 0, d_state = 0, n_group = 0, steps = 3, hc = 0;  // delta net; residual streams
    float   decay_min = 0.0f;
    int64_t n_expert = 0, n_expert_used = 0, latent = 0;
    float   expert_scale = 0.0f, relu_limit = 16.0f;
    bool    expert_norm = false, bias_on_logits = false;
    std::vector<bool> recurrent;
    bool    add_bos = false;
    int64_t bos     = -1;

    int64_t v_dim() const { return d_inner / n_group; }
    int64_t channels() const { return n_group * (d_state + steps * (d_state + v_dim())); }
    bool    load(const GgufSet & f, std::string & err);
};

struct NemoChonkLayer {
    ggml_tensor * attn_norm = nullptr, * hca_read = nullptr, * hca_write = nullptr, * hca_mix = nullptr;
    ggml_tensor * hcf_read = nullptr, * hcf_write = nullptr, * hcf_mix = nullptr, * hcm_read = nullptr;
    // matrices that read the same input, as one: delta net [q | k | v | gate | alpha | beta], attention [q | k | v | index key | index weights]
    ggml_tensor * wx = nullptr, * wo = nullptr;
    // delta net
    ggml_tensor * conv1d = nullptr, * a = nullptr, * dt_b = nullptr, * ssm_norm = nullptr;
    // indexer
    ggml_tensor * iq_norm = nullptr, * iq_norm_b = nullptr, * ik_norm = nullptr, * ik_norm_b = nullptr, * iq = nullptr;
    // FFN / MoE
    ggml_tensor * ffn_norm = nullptr, * up = nullptr, * down = nullptr;
    ggml_tensor * pre_exp_norm = nullptr, * gate_inp = nullptr, * probs_b = nullptr, * lat_down = nullptr, * lat_up = nullptr, * routed_norm = nullptr;
    ggml_tensor * up_exps = nullptr, * down_exps = nullptr, * up_sh = nullptr, * down_sh = nullptr;
};

class NemoChonk : public CausalLM, public Speculative, public Rewindable, public ImageInput, public VramLender {
public:
    ~NemoChonk() override;
    bool load(const std::string & path, const LoadOptions & opt, std::string & err);

    bool eval(const int32_t * tokens, int n, float * logits, std::string & err) override;
    bool eval_last(const int32_t * tokens, int n, float * logits, std::string & err) override;
    bool prefill(const int32_t * tokens, int n, float * logits, std::string & err) override;
    void reset() override;
    void checkpoint_save() override;
    void checkpoint_restore() override;
    bool save_seq(std::vector<uint8_t> & out) override;
    bool load_seq(const std::vector<uint8_t> & in) override;

    // images are rows of embeddings; the model has no positions
    int64_t embd_size() const override { return hp_.n_embd; }
    int     next_rope_pos() const override { return n_past_; }
    bool    eval_image(const float * embd, const int32_t * pos, int n, std::string & err) override;

    bool lend(size_t bytes, std::string & err) override;
    bool reclaim(std::string & err) override;

    int64_t  n_vocab() const override { return hp_.n_vocab; }
    int      n_past() const override { return n_past_; }
    int      n_ctx() const override { return n_ctx_; }
    int64_t  n_layer() const override { return hp_.n_layer; }
    bool     add_bos() const override { return hp_.add_bos; }
    int64_t  bos_token() const override { return hp_.bos; }
    uint64_t gpu_weight_bytes() const override { return gpu_ ? w_bytes_ : 0; }
    uint64_t cpu_weight_bytes() const override { return gpu_ ? 0 : w_bytes_; }

    bool has_mtp() const override { return mtp_; }
    int  mtp_max_batch() const override { return kRecMax; }
    bool mtp_draft(int32_t next, int k, std::vector<int32_t> & drafts, std::string & err) override;
    bool verify(const int32_t * tokens, int n, float * logits, std::string & err) override;
    bool commit(int keep, std::string & err) override;

    size_t rec_bytes() const override;
    bool   save_rec(RecSnap & s, std::string & err) override;
    bool   rewind(const RecSnap & s, std::string & err) override;

private:
    static constexpr int kRecMax = 8;
    struct Graph {
        ggml_context * ctx = nullptr;
        ggml_cgraph *  gf  = nullptr;
        ggml_tensor *  embd = nullptr, * mask = nullptr, * tri = nullptr, * rows = nullptr, * h = nullptr, * qsa = nullptr;
        ggml_tensor *  hrows = nullptr, * mrows = nullptr;  // the batch's rows in the host part; in the MTP block's ring
        ggml_tensor *  logits = nullptr, * am = nullptr, * pm = nullptr, * h_out = nullptr;
    };
    enum class Attn { dense, gather, masked, fused };
    // far: some rows are in host memory; wrap: the MTP block's rows go round its ring
    struct Shape { int n = 0, n_kv = 0; Attn attn = Attn::dense; bool far = false, wrap = false; };
    Shape         shape(int n, bool mtp = false) const;
    bool          alloc_kv(std::string & err);
    void          new_inputs(Graph & g, const Shape & s);
    void          set_inputs(const Graph & g, const Shape & s);
    bool          run(Graph & g, std::string & err);  // allocates; the caller sets the inputs and computes
    ggml_tensor * rms(ggml_context * c, ggml_tensor * x, ggml_tensor * w) { return ggml_mul(c, ggml_rms_norm(c, x, hp_.rms_eps), w); }
    ggml_tensor * act(ggml_context * c, ggml_tensor * x);
    ggml_tensor * attn(Graph & g, const Shape & s, int64_t il, ggml_tensor * x, bool fill_only);
    ggml_tensor * gdn(Graph & g, int64_t il, ggml_tensor * x, int n);
    ggml_tensor * gdn_core(Graph & g, int64_t il, ggml_tensor * m, int n);  // m: wx's products
    // the shared expert's output (*latent: the experts' part, to be added)
    ggml_tensor * moe(Graph & g, int64_t il, ggml_tensor * x, ggml_tensor * routed, int n, ggml_tensor ** experts);
    ggml_tensor * fuse(ggml_context * c, ggml_fused_kind kind, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, std::initializer_list<ggml_tensor *> src);
    ggml_tensor * mtp_in(Graph & g, ggml_tensor * e, ggml_tensor * h);
    bool          forward(const int32_t * tokens, int n, float * logits, bool last, std::string & err);
    bool          embed(const int32_t * tokens, int n, std::vector<float> & out) const;
    bool          mtp_step(int32_t token, int pos, const float * h, int32_t & next, float & p, float * h_out, std::string & err);
    void          copy(ggml_tensor * a, ggml_tensor * b);
    template <class F> void for_state(int n, F f) const;

    NemoChonkHparams      hp_;
    LoadOptions           opt_;
    GgufSet               file_, mtp_file_;  // mtp_file_: "<model>.mtp.gguf", a smaller MTP block, when there is one
    ggml_backend_t        gpu_ = nullptr, cpu_ = nullptr, be_ = nullptr;
    ggml_gallocr_t        alloc_ = nullptr;
    ggml_context *        wctx_ = nullptr, * sctx_ = nullptr;
    ggml_backend_buffer_t wbuf_ = nullptr, sbuf_ = nullptr;
    // experts of a few layers, in a buffer of their own that lend() frees; lhost_: their copy in RAM, made on first use
    ggml_context *        lctx_ = nullptr;
    ggml_backend_buffer_t lbuf_ = nullptr, lhost_ = nullptr;
    bool                  lent_ = false;
    const ggml_tensor *   tok_embd_ = nullptr;  // read on the host from the mapping
    ggml_tensor *         output_ = nullptr, * out_norm_ = nullptr, * head_read_ = nullptr;
    ggml_tensor *         eh_ = nullptr, * enorm_ = nullptr, * hnorm_ = nullptr, * head_norm_ = nullptr;
    std::vector<NemoChonkLayer> layers_;  // trunk, then the MTP block
    std::vector<ggml_tensor *> k_, v_, ik_, conv_, ssm_, conv_ck_, ssm_ck_, conv_sp_, ssm_sp_, rec_;
    // K and V rows from split_ on are in pinned host memory (0: all on the device); both sides have pad_ rows more around the
    // border, so a batch across it is written whole to each. The index keys are all on the device
    std::vector<ggml_tensor *> hk_, hv_;
    ggml_context *        kctx_ = nullptr, * hctx_ = nullptr;
    ggml_backend_buffer_t kbuf_ = nullptr, hbuf_ = nullptr;
    int                   split_ = 0, pad_ = 0, ring_ = 0;  // ring_: rows of the MTP block's cache (it sees the latest ones only)
    bool                  plan_ = false;                    // forward() only reserves the graph's memory
    ggml_tensor *         h_last_ = nullptr, * h_ck_ = nullptr, * h_rec_ = nullptr;  // the trunk's output at n_past - 1
    // merged kernels (ggml-fused.h) for graphs of up to fuse_max_ tokens; E8_FUSED=0 turns them off, E8_FUSED_MAX moves the limit
    ggml_fused_desc       fdesc_[GGML_FUSED_COUNT] = {};
    bool                  fused_ = false, fuse_now_ = false;
    int                   fuse_max_ = 1 << 20;
    int64_t               draft_vocab_ = 65536;  // drafts come from the first (most common) tokens: E8_NEMO_DRAFT_VOCAB
    float                 draft_cut_   = 0.6f;   // drafting stops at a token less sure than this: E8_NEMO_DRAFT_CUT
    bool                  mtp_ = false, record_ = false;
    int                   n_ctx_ = 0, n_past_ = 0, ck_n_ = 0, rec_n_ = 0, sp_n_ = 0;
    uint64_t              w_bytes_ = 0;
    // graph memory per kind of graph: the CUDA backend knows a recorded graph by its first node's address
    const float *         embd_in_ = nullptr;  // eval_image: this batch's embeddings
    std::map<int, std::vector<uint8_t>> meta_;
    ggml_context *        graph_ctx(int kind);
};

} // namespace e8::model
