#pragma once

// Qwen3.5/3.6/3.8 dense ("qwen35" in GGUF): Gated DeltaNet linear attention in 3 of every 4 layers, gated full
// attention with partial interleaved M-RoPE in the 4th, a SwiGLU FFN in every layer. Mirrors llama.cpp's
// src/models/qwen35.cpp at the pinned commit, single sequence only.
//
// MTP drafting (LoadOptions::mtp): the GGUF's MTP block (blk.<n_layer>.*, one gated full-attention layer with nextn
// projections) is loaded on the GPU. Every eval keeps the trunk's final (normed) hidden states and writes the MTP
// layer's K/V for the positions whose next token is known; mtp_step() then proposes tokens from a hidden state and
// the token after it, chaining on its own output (as vLLM's Qwen3-Next MTP). Its KV is a ring of recent positions.
//
// Split precision (DESIGN.md section 3/4): with LoadOptions::residual_path set, every big matrix W of the base GGUF
// gets a residual R from `shoehorn pack`, kept in pinned host memory. eval() with EvalOpts::residual computes
// x*W^T + x*R^T for those matrices (R on the CPU for small batches; ggml's scheduler streams R to the GPU for big
// ones). Without it the base alone runs (the draft model).
//
// Speculation support: save_state()/restore_state() snapshot the recurrent state (KV needs no snapshot: entries past
// n_past are masked and get overwritten). An eval with EvalOpts::record keeps the DeltaNet inputs of that batch, so
// rollback(keep) can restore the snapshot and replay only the first `keep` tokens through the recurrence.

#include "model/causal_lm.h"
#include "model/dflash.h"
#include "model/traffic.h"
#include "model/gguf_file.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <cstdlib>
#include <vector>

namespace e8::model {

struct Qwen35Hparams {
    int64_t n_layer        = 0;  // trunk layers (block_count minus MTP layers)
    int64_t n_layer_nextn  = 0;  // MTP layers stored after the trunk
    int64_t n_embd         = 0;
    int64_t n_ff           = 0;
    int64_t n_head         = 0;
    int64_t n_head_kv      = 0;
    int64_t head_dim       = 0;  // key_length == value_length
    int64_t n_vocab        = 0;
    int64_t n_ctx_train    = 0;
    int64_t n_rot          = 0;  // rope.dimension_count (partial rotary)
    int     rope_sections[4] = { 0, 0, 0, 0 };
    float   rope_freq_base = 10000.0f;
    // YaRN context extension: freq_scale = 1 / factor, ext_factor 1 = on. Taken from the GGUF's rope.scaling.* keys,
    // or turned on at load when the requested context exceeds n_ctx_train (factor = n_ctx / n_ctx_train).
    float   rope_freq_scale = 1.0f;
    float   rope_ext_factor = 0.0f;
    int64_t n_ctx_orig      = 0;  // context the rope was trained for (rope.scaling.original_context_length)
    float   rms_eps        = 1e-6f;
    int64_t full_attn_interval = 4;
    // Gated DeltaNet
    int64_t ssm_d_conv  = 0;  // conv kernel
    int64_t ssm_d_inner = 0;  // value dim = head_v_dim * n_v_heads
    int64_t ssm_d_state = 0;  // head dim of k and v
    int64_t ssm_n_v     = 0;  // time_step_rank: value heads
    int64_t ssm_n_k     = 0;  // group_count: key heads
    int64_t bos = -1, eos = -1;
    bool    add_bos = false;

    std::vector<bool> recurrent;  // attention.recurrent_layers when the GGUF has it (newer converters)

    bool is_recurrent(int64_t il) const {
        return il < (int64_t) recurrent.size() ? recurrent[(size_t) il] : (il + 1) % full_attn_interval != 0;
    }
    int64_t conv_channels() const { return ssm_d_inner + 2 * ssm_n_k * ssm_d_state; }

    // Fills from a GGUF with general.architecture == "qwen35". Returns false with err set.
    bool load(const GgufFile & f, std::string & err);
};

struct Qwen35Layer {
    ggml_tensor * attn_norm = nullptr, * post_norm = nullptr;
    // full attention
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr, * q_norm = nullptr, * k_norm = nullptr;
    // gated delta net
    ggml_tensor * wqkv = nullptr, * wz = nullptr, * conv1d = nullptr, * dt_bias = nullptr, * a = nullptr;
    ggml_tensor * w_beta = nullptr, * w_alpha = nullptr, * ssm_norm = nullptr, * ssm_out = nullptr;
    // ffn
    ggml_tensor * ffn_gate = nullptr, * ffn_up = nullptr, * ffn_down = nullptr;
    bool on_gpu = false;
};

struct EvalOpts {
    bool residual  = true;   // add the residual (when loaded)
    bool record    = false;  // keep DeltaNet inputs so rollback() can replay a prefix of this batch
    bool dry       = false;  // with record: leave the recurrent state and n_past as they were; commit(keep) then
                             // advances them by the first `keep` tokens (no snapshot needed)
    bool last_only = false;  // logits for the last token only (prefill)
    bool argmax    = false;  // return argmax token ids instead of logits
    int  topk      = 0;      // > 0 (not argmax): only each row's top-k logits, best first: `logits` gets n*topk values,
                             // `ids` n*topk token ids (sampling with top_k <= topk needs nothing else)
    bool window_ok = false;  // attention may see only the VRAM window of recent tokens (speculative drafts)
    // > 1 (tree verify): the n tokens are n_seqs sequences of n / n_seqs, each continuing the committed state on its
    // own (dry + record only; KV within the VRAM ring). commit(keep, err, seq) then keeps one of them.
    int  n_seqs    = 1;
    // Images (vision): `embd` (n * n_embd floats) replaces the token embeddings (tokens may then be null), and `pos`
    // (4 * n: sections t, y, x, 0, as llama.cpp's M-RoPE batches) the rotary positions. Plain decode only.
    const float *   embd = nullptr;
    const int32_t * pos  = nullptr;
    // Approximate attention allowed (prefill() sets it for batches well before the prompt's end): with the KV in
    // VRAM and a long context, each query attends exactly to the last E8_SPARSE_WINDOW tokens and to the first page
    // plus the E8_SPARSE_PAGES most relevant 64-token pages before them (see Qwen35::build_graph, "VRAM sparse").
    bool approx_attn = false;
};

// one sequence of a joint verify (Qwen35::eval_multi): `n` tokens continuing slot `slot`'s committed state
struct MultiSeq {
    int             slot   = 0;
    const int32_t * tokens = nullptr;
    int             n      = 0;
};

struct LoadOptions {
    int       n_gpu_layers = 0;     // trunk layers on the GPU, counted from the last layer (as llama.cpp does)
    bool      output_gpu   = true;  // output norm + LM head on the GPU (when a GPU exists)
    int       n_ctx        = 4096;  // KV capacity, rounded up to a multiple of 256
    ggml_type kv_type      = GGML_TYPE_F16;
    ggml_type kv_type_v    = GGML_TYPE_COUNT;  // V cache type; GGML_TYPE_COUNT = kv_type
    bool      kv_lock      = false; // lock the RAM KV's pages in physical memory as they are taken (never paged out)
    std::vector<int> slot_ctx;      // VRAM slots: each slot's context (empty = n_ctx each; n_ctx = the biggest)
    int       n_slots      = 1;     // sequence slots (see Qwen35::select_slot); in VRAM when all fit (vram_slots), else the KV in RAM
    bool      side_seq     = false; // one slot, KV in RAM: a second, parked sequence (see Qwen35::swap_side)
    double    kv_pool_gb   = 0;     // most RAM KV memory taken by all slots together; 0 = n_ctx tokens' worth
    int       draft_batch  = 1;     // slots: requests drafted at once (VRAM for draft_batch - 1 more recurrent states)
    int       n_threads    = 0;     // CPU threads; 0 = physical cores
    int       n_ubatch     = 1024;  // most tokens per eval() call (prefill batches; one pass over the weights each)
    std::string residual_path;      // `shoehorn pack` .res.gguf; empty = base only
    double    res_gpu_gb   = 0;     // residual kept in VRAM (layer by layer, up to this many GB); the rest stays in
                                    // pinned RAM. < 0 = auto: free VRAM minus res_gpu_reserve_gb
    double    res_gpu_reserve_gb = 3.0;  // auto mode: VRAM left for the KV window, MTP and compute buffers
    int       max_record   = 16;    // most tokens per recorded eval (speculative verify batch)
    bool      mtp          = false; // load the MTP block for drafting (when the GGUF has one and a GPU exists)
    int       mtp_window   = 4096;  // MTP KV ring size
    std::vector<int> feature_layers;  // with mtp: also keep these trunk layers' outputs (residual stream, all rows of
                                      // each eval) for feature_rows(); training data for a multi-layer draft head
    int       gpu_kv       = -1;    // KV tokens kept in VRAM; fewer than n_ctx keeps the full KV in RAM and a
                                    // window of the most recent tokens in VRAM. -1 = auto (all if it fits)
    double    expert_cache_gb = -1; // MoE models: VRAM for the GPU expert cache; < 0 = auto, 0 = off
    bool      experts_gpu  = false; // MoE models: all experts of GPU layers in VRAM (qwen4exp sets it when they fit and
                                    // expert_cache_gb is auto)
};

// one sparse-attention gather op's parameters (see Qwen35's sparse long-context notes)
struct Qwen35GatherInfo {
    const ggml_tensor * host = nullptr;
    int                 kp_rows = 0, page = 0, win_start = 0, nwin = 0;
};

class Qwen35 : public CausalLM, public Slotted, public Rewindable {
public:
    Qwen35();
    ~Qwen35() override;

    bool load(const std::string & path, const LoadOptions & opt, std::string & err);
    // A second sequence over src's weights and KV cache (own recurrent state, CUDA stream, scheduler): drafts while
    // src verifies. sync_from() makes it continue from src's committed state.
    bool make_shadow(const Qwen35 & src, std::string & err);
    void sync_from(const Qwen35 & src);
    bool is_shadow() const { return shadow_; }

    // Runs `n` tokens (n <= n_ubatch) at positions [n_past(), n_past() + n). Writes n * n_vocab logits to
    // `logits` (row i = token i) when it is non-null, otherwise only advances the state.
    bool eval(const int32_t * tokens, int n, float * logits, std::string & err) override;

    // General form. Writes n (or 1 with last_only) rows of n_vocab logits to `logits`, or with opts.argmax the
    // argmax ids to `ids`. Either output pointer may be null.
    bool eval(const int32_t * tokens, int n, const EvalOpts & opts, float * logits, int32_t * ids, std::string & err);

    // Snapshot / restore the recurrent state and n_past. Two slots: 0 for the committed state of a speculative
    // cycle, 1 (only with MTP) for the base's own check of MTP proposals inside a draft.
    void save_state(int slot = 0);
    void restore_state(int slot = 0);
    // After a recorded eval of n tokens: restore the snapshot `slot` taken before it and re-run only the first `keep`
    // tokens through the DeltaNet layers (attention KV is kept as written). n_past becomes snapshot + keep.
    bool rollback(int keep, std::string & err, int slot = 0);
    // After a dry recorded eval: run the first `keep` tokens through the DeltaNet recurrence and advance n_past by keep
    bool commit(int keep, std::string & err, int seq = 0);
    // whether a tree verify of n tokens fits now (KV exact in the VRAM ring)
    bool can_tree(int n) const { return n_past_ + n <= W_ && n <= opt_.max_record && n <= opt_.n_ubatch; }

    bool has_mtp() const { return mtp_on_; }
    // the trunk's final normed hidden states of the last eval's first n rows (what the MTP layer reads), F32 [n, n_embd]
    bool hidden_rows(int n, float * out, std::string & err) const;
    // output of LoadOptions::feature_layers[j] (un-normed residual stream) for the last eval's first n rows, F32 [n, n_embd]
    bool feature_rows(int j, int n, float * out, std::string & err) const;
    // row of the last eval's hidden states that belongs to position n_past() - 1, or -1 when unknown
    int  hidden_row() const { return hid_row_; }
    // One MTP draft step at position `pos`: reads `tok` (the token at pos + 1) and the hidden state at pos, which is
    // row `hid_row` of the last eval when >= 0, else the previous step's output. Writes the prediction for pos + 2:
    // n_vocab logits, or with `id` non-null and `logits` null the argmax.
    bool mtp_step(int32_t tok, int pos, int hid_row, float * logits, int32_t * id, std::string & err, int topk = 0);

    // DFlash2 (a *DFlash*.gguf beside the base, dense KV in VRAM; dflash.h): up to k tokens following `next` (the token at
    // n_past()) in one pass, each chosen by `pick`
    bool has_dflash() const { return df_.on(); }
    bool dflash_ready() const { return df_.on() && cur_slot_ >= 0 && df_.ready(df_.ring(cur_slot_), n_past_, n_ctx_); }
    bool dflash_draft(int32_t next, int k, const Dflash::Pick & pick, std::vector<int32_t> & drafts, std::string & err);

    bool has_residual() const { return !res_.empty(); }
    uint64_t residual_bytes() const { return res_bytes_; }
    uint64_t residual_gpu_bytes() const { return res_gpu_bytes_; }  // part of residual_bytes() held in VRAM
    // (nearly) all of the residual in VRAM: a verify reads it from VRAM instead of streaming it over PCIe, so it costs
    // tens of ms instead of ~250 (24 GB+ cards with --res-gpu-gb)
    bool     residual_in_vram() const { return res_bytes_ > 0 && res_gpu_bytes_ >= res_bytes_ * 0.9; }
    // ggml type names of the big matrices that have a residual (the base side) and of their residuals, the most
    // common one of each; "" when no residual is loaded
    std::string pack_base_type() const { return pack_type(false); }
    std::string pack_residual_type() const { return pack_type(true); }

    // Sequence slots: each slot is a sequence of its own (RAM KV region, a part of the VRAM ring and of the MTP ring,
    // recurrent state, page summaries, prompt-reuse checkpoint, KV bookkeeping), so several conversations keep their
    // state. One is active at a time; select_slot() parks the active one (recurrent state, page summaries and MTP
    // hidden row copied to RAM; its ring parts stay in VRAM) and resumes slot s, cheap enough to switch every decode
    // cycle. A slot's RAM KV takes memory only as positions are written; when all slots together would pass the pool
    // budget, the least recently used idle slots are emptied first (slot_epoch() changes when that happens).
    int      n_slots() const override { return std::max(1, (int) std::max(slots_.size(), vs_.size())); }
    // VRAM slots (n_slots > 1 and every slot's whole KV fits in VRAM): each slot has a KV of its own in VRAM and runs
    // the one-sequence path; a switch copies only the recurrent state (VRAM to VRAM) and the MTP hidden row
    bool     vram_slots() const override { return !vs_.empty(); }
    // a slot's context (VRAM slots may differ: LoadOptions::slot_ctx), and the biggest
    int      slot_ctx(int s) const override { return !vs_.empty() ? vs_[(size_t) s].ctx : n_ctx_; }
    int      max_ctx() const override {
        int m = n_ctx_;
        for (const VSlot & v : vs_) m = std::max(m, v.ctx);
        return m;
    }
    // VRAM slots: move the active sequence into slot s (at least as big; a VRAM copy of its rows), which becomes active
    bool     move_active(int s, std::string & err) override;
    int      active_slot() const { return cur_slot_; }
    bool     select_slot(int s, std::string & err) override;
    int      slot_n_past(int s) const override { return s == cur_slot_ ? n_past_ : !vs_.empty() ? vs_[(size_t) s].n_past : slots_[(size_t) s].n_past; }
    uint64_t slot_epoch(int s) const override { return !vs_.empty() ? vs_[(size_t) s].epoch : slots_.empty() ? 0 : slots_[(size_t) s].epoch; }
    uint64_t kv_committed_bytes() const { return committed_bytes_; }
    // a pinned slot (a conversation in progress) is never emptied to make room in the KV pool
    void     pin_slot(int s, bool on) { if (!slots_.empty()) slots_[(size_t) s].pinned = on; }

    // Side sequence (one slot, KV in RAM, LoadOptions::side_seq): a second sequence with a RAM KV region of its own,
    // parked while the other one runs, so a short unrelated request (a session title) does not evict a conversation.
    // swap_side() parks the active sequence (its VRAM state: ring rows in use, recurrent state, page summaries, MTP
    // ring; its prompt-reuse checkpoint) in RAM and resumes the parked one, or an empty one. The whole VRAM window
    // stays the active sequence's. side_epoch() changes when the parked sequence is dropped (KV pool full).
    bool     has_side() const { return side_on_; }
    bool     swap_side(std::string & err);
    void     drop_side();
    int      side_n_past() const { return side_.n_past; }
    uint64_t side_epoch() const { return side_.kv.epoch; }

    // Prefix snapshot (KV in RAM, the prefix within the VRAM window): the state after the first n positions of the
    // active sequence, kept in RAM so a later sequence that starts with the same tokens (an agent's system prompt and
    // tool list) restores it instead of prefilling them. Holds the RAM KV rows, the recurrent state and the MTP ring;
    // the VRAM ring is rebuilt from the RAM rows and the page summaries are recomputed when needed.
    struct PrefixSnap {
        int                  n = 0;
        std::vector<uint8_t> kv, rec, mtp;
        std::vector<int>     mtp_slot_pos;
    };
    bool can_snapshot(int n) const { return !slots_.empty() && W_ < n_ctx_ && n > 0 && n <= W_ && n_past_ == n && !dry_pending_; }
    // Recurrent checkpoints (Rewindable): the DeltaNet conv/ssm state, ~157 MB on the 27B; the KV rows come from RAM when the
    // KV is split (refilled into the VRAM ring)
    size_t rec_bytes() const override;
    bool   save_rec(RecSnap & s, std::string & err) override;
    bool   rewind(const RecSnap & s, std::string & err) override;
    bool save_prefix(PrefixSnap & s, std::string & err);
    // replaces the active sequence's state (call after reset()); n_past() becomes s.n
    bool load_prefix(const PrefixSnap & s, std::string & err);

    // Joint verify (sequence slots): the sequences of several slots in one pass over the weights (base + residual), so
    // they share the residual's trip over PCIe. Each sequence runs the recurrence from its slot's committed state and
    // attends its slot's RAM KV (sparse, page summaries from RAM); nothing is committed: commit_seq() then keeps a
    // prefix of each sequence (any order, without switching slots). Rows of `logits` (or with topk > 0, topk values
    // and `ids` per row) follow the sequences in order. Up to max_multi() tokens in all, kSparseMaxN per sequence.
    bool     eval_multi(const std::vector<MultiSeq> & seqs, int topk, float * logits, int32_t * ids, std::string & err);
    bool     commit_seq(int slot, int keep, std::string & err);
    // VRAM slots: one pass over several slots' tokens, each continuing its slot's committed state (the active slot's
    // or a parked one's, in place): the weights once over all rows, the recurrence and dense attention per sequence.
    // Dry (every row recorded; nothing committed until commit_seq). residual = false: base weights only (draft checks).
    bool     eval_multi_vram(const std::vector<MultiSeq> & seqs, bool residual, int topk, bool argmax, float * logits,
                             int32_t * ids, std::string & err);
    int      max_multi() const { return opt_.max_record; }

    // Detached (sequence slots): every slot parked, none in the VRAM state; eval() needs select_slot() first. While
    // detached, a slot drafter (make_slot_drafter, sharing that VRAM state) drafts for one slot at a time on its own
    // CUDA stream and thread (attach_draft / detach_draft), alongside this model's joint verifies of other slots.
    void     detach();
    bool     attached() const { return slots_.empty() || cur_slot_ >= 0; }
    bool     make_slot_drafter(Qwen35 & d, int n_work, std::string & err);
    bool     attach_draft(int slot, std::string & err);
    void     detach_draft();

    // Drafter, several slots at once (lockstep drafting): draft_begin loads each slot's committed state into a
    // working state of its own (at most the n_work given to make_slot_drafter); draft_eval runs one base pass over every
    // member's tokens (an empty list sits out), dry, rows in member order (argmax ids, or top-k values + ids, or logits);
    // draft_commit keeps a prefix of each member's tokens (its working state and position advance); draft_mtp is one MTP
    // step of a member's chain. The slots' committed states never change.
    bool     draft_begin(const std::vector<int> & slots, std::string & err);
    bool     draft_eval(const std::vector<std::vector<int32_t>> & ins, int topk, bool argmax, float * logits, int32_t * ids,
                        std::string & err);
    bool     draft_commit(const std::vector<int> & keep, std::string & err);
    bool     draft_mtp(int member, int32_t tok, int j, float * logits, int32_t * id, int topk, std::string & err);
    // one MTP step for several members' chains at once (item: member, the token at its chain's end, step j)
    struct MtpItem {
        int     member = 0;
        int32_t tok    = 0;
        int     j      = 0;
    };
    bool     draft_mtp_multi(const std::vector<MtpItem> & items, int topk, bool argmax, float * logits, int32_t * ids,
                             std::string & err);
    void     draft_end();
    int      member_n_past(int b) const { return members_[(size_t) b].n_past; }
    bool     member_has_hidden(int b) const { return members_[(size_t) b].hid_row >= 0; }
    int      n_work() const { return (int) work_conv_.size(); }

    // Empties the active slot's KV cache (its RAM pages go back to the OS) and zeroes the recurrent state.
    void reset() override;
    bool eval_last(const int32_t * tokens, int n, float * logits, std::string & err) override {
        EvalOpts o;
        o.last_only = true;
        return eval(tokens, n, o, logits, nullptr, err);
    }
    // Prompt processing in batches of n_ubatch (each batch is one pass over the weights: the residual crosses PCIe
    // once per batch, and with the KV in RAM each attention layer copies the context once per batch, so bigger
    // batches amortize both). E8_PREFILL_CHUNK overrides the batch size (<= n_ubatch).
    // Fast prefill (set_fast_prefill(keep) > 0): batches that end more than `keep` tokens before the prompt's end run
    // without the residual, half the matmul work; the last `keep` tokens (the newest message or tool output) are read
    // at full precision. Measured on 4K-token chunks with the first half base-only: mean KLD 0.0028 vs a full prefill,
    // top-1 agreement 98.6%, perplexity unchanged.
    bool prefill(const int32_t * tokens, int n, float * logits, std::string & err) override {
        static const int env = std::getenv("E8_PREFILL_CHUNK") ? std::atoi(std::getenv("E8_PREFILL_CHUNK")) : 0;
        const int        chunk = std::max(1, env > 0 ? std::min(env, opt_.n_ubatch) : opt_.n_ubatch);
        traffic::prefill_done = 0;
        // the residual-free part ends `keep` tokens before the prompt's end: this call's end, or the whole prompt's
        // when the caller reads it in pieces (set_prompt_end), so the split does not change which tokens get it
        const int base = n_past_, end = prompt_end_ > 0 ? prompt_end_ : base + n;
        // approximate attention only well before the prompt's end: the newest tokens (the last 512) read the whole
        // context exactly. In a 137K context that is ~680 of a 1024-token batch's ~1400 ms
        static const int tail_env   = std::getenv("E8_EXACT_TAIL") ? std::atoi(std::getenv("E8_EXACT_TAIL")) : 512;
        const int        exact_tail = std::max(1, tail_env);
        for (int i = 0, m = 0; i < n; i += m) {
            m = std::min(chunk, n - i);
            // deep in a context a batch does not straddle the start of the exact part: all of it would be read exactly
            const int to_tail = end - exact_tail - (base + i);
            if (base + i >= 32768 && to_tail >= 64 && to_tail < m) m = to_tail;
            EvalOpts  o;
            o.last_only   = true;
            o.residual    = !(fast_keep_ > 0 && base + i + m <= end - fast_keep_);
            o.approx_attn = base + i + m <= end - exact_tail;
            if (!eval(tokens + i, m, o, i + m == n ? logits : nullptr, nullptr, err)) return false;
            traffic::prefill_done = i + m;
        }
        return true;
    }
    void set_fast_prefill(int keep) { fast_keep_ = keep > 0 ? keep : 0; }
    // absolute position where the prompt being read ends (0 = each prefill() call's own end)
    void set_prompt_end(int end) { prompt_end_ = end > 0 ? end : 0; }
    // Vision: text after an image continues at rotary position (index - rope_shift): an image of n tokens on an
    // h x w grid takes max(h, w) positions, not n (Qwen-VL M-RoPE). The KV stays indexed by sequence position, so
    // commit / rollback are unaffected; the caller sets the shift for the point it continues from (prefix reuse).
    // Applies to the active sequence's eval() and mtp_step() only.
    void set_rope_shift(int s) { rope_shift_ = s; }
    int  rope_shift() const { return rope_shift_; }
    // Sampling penalties with a GPU top-k (eval() with EvalOpts::topk, mtp_step() with topk): rows are ranked by
    // logit - dense[token] (n_vocab floats, the penalties of the tokens emitted so far) but return the raw logits of
    // the chosen ids, so the caller applies the exact penalties itself. `ver` changes whenever `dense` does (the copy
    // in VRAM is refreshed then). nullptr: plain top-k. Single-sequence paths only (not eval_multi / draft_eval).
    // testing (E8_PEN_CHECK): the full logits of the last eval that took a GPU top-k, n * n_vocab
    const std::vector<float> & check_logits() const { return chk_logits_; }
    void set_topk_bias(const float * dense, uint64_t ver) {
        pen_src_     = dense;
        pen_ver_req_ = ver;
    }
    void checkpoint_save() override;
    void checkpoint_restore() override;

    // Debug: when >= 0, eval() stops after this layer and writes its output (n * n_embd floats) instead of logits.
    void set_debug_layer(int il) { debug_layer_ = il; }

    int                   n_past() const override { return n_past_; }
    int                   n_ctx() const override { return n_ctx_; }
    // largest batch a speculative verify should use (the sparse long-context attention takes up to 128 queries)
    int                   max_verify() const { return 64; }
    // largest verify for long copied drafts: rollback works within the first max_record tokens, else the kept prefix
    // is evaluated again
    int                   max_batch() const { return opt_.n_ubatch; }
    // every residual product runs on the GPU (host weights staged by the ggml weight prefetch): a verify then costs
    // about the same at any size; else batches below 32 multiply the residual on the CPU
    bool                  res_gpu_all() const {
        static const bool off = std::getenv("E8_NO_PREFETCH") || std::getenv("E8_CPU_SMALL_VERIFY");
        return gpu_ && !off;
    }
    int                   verify_gpu_min() const { return res_gpu_all() ? 1 : 32; }
    int                   max_long_verify() const { return std::min(128, opt_.n_ubatch); }
    bool                  can_rollback(int keep) const { return keep == recorded_full_ || keep <= recorded_n_; }
    int                   max_record() const { return opt_.max_record; }
    int64_t               n_vocab() const override { return hp_.n_vocab; }
    int64_t               n_layer() const override { return hp_.n_layer; }
    bool                  add_bos() const override { return hp_.add_bos; }
    int64_t               bos_token() const override { return hp_.bos; }
    const Qwen35Hparams & hp() const { return hp_; }
    // Weight bytes placed on the GPU and on the CPU.
    uint64_t gpu_weight_bytes() const override { return gpu_bytes_; }
    uint64_t cpu_weight_bytes() const override { return cpu_bytes_; }
    // KV tokens in VRAM (== n_ctx unless the KV is split between RAM and a VRAM window)
    int gpu_kv() const { return W_; }

private:
    std::vector<float> chk_logits_;
    ggml_tensor *      chk_out_ = nullptr;
    ggml_tensor * topk_bias();  // the VRAM copy of set_topk_bias's vector (refreshed if needed), or nullptr
    ggml_context *        pen_ctx_ = nullptr;
    ggml_backend_buffer_t pen_buf_ = nullptr;
    ggml_tensor *         pen_t_   = nullptr;
    const float *         pen_src_ = nullptr;
    uint64_t              pen_ver_req_ = 0, pen_ver_up_ = 0;
    ggml_cgraph * build_graph(ggml_context * ctx, int n, const EvalOpts & o, ggml_tensor *& inp_tok,
                              ggml_tensor *& inp_pos, ggml_tensor *& inp_mask, ggml_tensor *& out, int n_kv);
    // DeltaNet recurrence for layer il on pre-conv qkv [C, n, 1], g/beta [1, Hv, n, 1]: updates conv and ssm state,
    // returns the attention output [S, Hv, n, 1].
    ggml_tensor * gdn_core(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * qkv, ggml_tensor * g,
                           ggml_tensor * beta, int n, int ns = 1, ggml_tensor * cs_in = nullptr, ggml_tensor * ss_in = nullptr);
    // x*W^T, plus x*R^T when the residual is active and W has one
    ggml_tensor * mm(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x);
    // ggml_mul_mat times the weight's per-tensor FP4 scale, when its pack stored one (shoehorn.fp4_scale.<name>)
    ggml_tensor * mulw(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x);
    bool load_residual(const std::string & path, std::string & err);
    bool compute(ggml_context * ctx, ggml_cgraph * gf, std::string & err);
    bool replay(int keep, std::string & err, int row0 = 0,   // the first keep recorded tokens through the DeltaNet recurrence
                const std::vector<ggml_tensor *> * cs = nullptr, const std::vector<ggml_tensor *> * ss = nullptr);
    bool write_state_ = true;                  // while building: gdn_core updates the recurrent state
    ggml_tensor * out_ids_ = nullptr;          // while building: the top-k ids output (EvalOpts::topk)
    // MTP: the layer input from embeddings and hidden states [n_embd, n]
    ggml_tensor * mtp_input(ggml_context * ctx, ggml_tensor * emb, ggml_tensor * hid);
    // MTP layer on x [n_embd, n] at positions `pos`: writes K/V to ring rows `kvidx`; with a mask, also attends and
    // returns the layer output (else nullptr)
    ggml_tensor * mtp_layer(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x, int n, ggml_tensor * pos,
                            ggml_tensor * kvidx, ggml_tensor * mask);
    void embed(const int32_t * tokens, int n, std::vector<float> & out) const;

    Qwen35Hparams            hp_;
    GgufFile                 file_;
    ggml_backend_t           gpu_ = nullptr, cpu_ = nullptr;
    ggml_backend_sched_t     sched_ = nullptr;
    // weights and state live in these contexts/buffers; index 0 = GPU, 1 = CPU
    ggml_context *           wctx_[2] = { nullptr, nullptr };
    ggml_backend_buffer_t    wbuf_[2] = { nullptr, nullptr };
    ggml_context *           sctx_[2] = { nullptr, nullptr };
    ggml_backend_buffer_t    sbuf_[2] = { nullptr, nullptr };

    ggml_tensor *            tok_embd_ = nullptr, * out_norm_ = nullptr, * output_ = nullptr;
    std::vector<Qwen35Layer> layers_;
    // per layer: KV cache (attention) or conv/ssm state (DeltaNet); unused entries are nullptr
    std::vector<ggml_tensor *> k_cache_, v_cache_, conv_state_, ssm_state_;
    // snapshot of conv/ssm state, and the recorded DeltaNet inputs of the last recorded eval
    std::vector<ggml_tensor *> conv_bak_, ssm_bak_, rec_qkv_, rec_g_, rec_beta_, conv_ck_, ssm_ck_;
    std::vector<ggml_tensor *> conv_bak1_, ssm_bak1_;  // snapshot slot 1 (MTP)
    int ck_n_past_ = 0;
    int saved_n_past1_ = 0;

    // MTP block (see the notes at the top)
    bool                 mtp_on_ = false;  // only when the full KV fits in VRAM next to it
    ggml_context *       mctx_ = nullptr;
    ggml_backend_buffer_t mbuf_ = nullptr;
    Qwen35Layer          mtp_;
    ggml_tensor *        mtp_eh_ = nullptr, * mtp_enorm_ = nullptr, * mtp_hnorm_ = nullptr, * mtp_norm_ = nullptr;
    ggml_tensor *        mtp_k_ = nullptr, * mtp_v_ = nullptr;  // KV ring [head_dim * n_head_kv, Wm_]
    ggml_tensor *        mtp_hid_ = nullptr;    // the last eval's trunk hidden states [n_embd, n_ubatch]
    std::vector<int>     feat_layers_;          // LoadOptions::feature_layers (primary instance only)
    std::vector<ggml_tensor *> feat_hid_;       // their outputs of the last eval [n_embd, n_ubatch] each
    ggml_tensor *        mtp_chain_ = nullptr;  // the last MTP step's output [n_embd, 1]
    int                  Wm_ = 0;
    std::vector<int>     mtp_slot_pos_;
    ggml_tensor *        inp_mpos_ = nullptr, * inp_mkvidx_ = nullptr;
    int                  hid_row_ = -1;
    Dflash               df_;       // DFlash2: one ring per VRAM slot (ring(cur_slot_) is the active sequence's)
    Dflash::In           df_in_;    // this graph's inputs
    std::vector<uint8_t> graph_meta_df_;
    // small batches on CUDA: DeltaNet's convolution and gated norm as one fused kernel each (ggml-fused.h); E8_FUSED=0: off
    bool                 fused_ = false;
    ggml_fused_desc      gdn_desc_[3] = {};  // convolution, the same without writing its state, gated norm
    static constexpr int kFuseMax = 64;

    // residual: base weight -> residual tensor (pinned host memory)
    std::unordered_map<const ggml_tensor *, ggml_tensor *> res_;
    std::string pack_type(bool residual) const;
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> res_chunks_;  // big residuals in row pieces
    ggml_context *        rctx_ = nullptr;
    ggml_backend_buffer_t rbuf_ = nullptr;
    ggml_context *        rgctx_ = nullptr;  // residual tensors kept in VRAM (LoadOptions::res_gpu_gb)
    ggml_backend_buffer_t rgbuf_ = nullptr;
    uint64_t              res_gpu_bytes_ = 0;
    uint64_t              res_bytes_ = 0;
    bool                  use_res_   = false;  // while building a graph

    LoadOptions opt_;
    int         n_ctx_  = 0;
    int         n_past_ = 0;
    int         prompt_end_ = 0;  // set_prompt_end
    int         saved_n_past_ = 0;
    int         recorded_n_ = 0;  // recorded tokens of the last recorded eval (0 = none)
    int         recorded_full_ = 0;  // its batch size (rollback beyond recorded_n_ is only possible to keep all)
    bool        dry_pending_ = false;
    int         rec_seqs_ = 1;  // sequences of the last recorded eval (tree verify)  // the last recorded eval was dry: commit() before anything else
    int         debug_layer_ = -1;
    bool        shadow_ = false;
    uint64_t    gpu_bytes_ = 0, cpu_bytes_ = 0;
    std::vector<uint8_t> graph_meta_;  // memory for the per-eval graph context
    std::vector<uint8_t> graph_meta_draft_, graph_meta_mtp_;  // single-token draft evals / MTP steps (CUDA graph reuse)
    std::vector<uint8_t> graph_meta_small_[34];
    std::vector<ggml_tensor *> res_on_gpu_;  // residual products of the graph being built, pinned to the GPU  // base-only batches of 2..16 tokens, by size and dry/not
    // KV rows written by this eval (I64 [n]): an input, not a view offset, so the graph is the same from token to
    // token and CUDA graphs can be replayed
    ggml_tensor *        inp_kvidx_ = nullptr;

    // Split KV (W_ < n_ctx_): k_cache_/v_cache_ are a VRAM ring of W_ slots (slot = pos % W_), and the full KV
    // lives in RAM per (attention layer, KV head) as [head_dim, n_ctx_] (hk_/hv_, index layer * n_head_kv + head).
    // Exact evals attend the RAM copy (CPU flash attention for small batches, GPU with a per-head copy for big
    // ones); drafts attend the ring. host_valid_: positions [0, host_valid_) are in RAM; exact_upto_: positions
    // [0, exact_upto_) were written by exact (non-draft) evals.
    int                        W_ = 0;
    std::vector<int>           slot_pos_;
    std::vector<ggml_tensor *> hk_, hv_;
    ggml_context *             hctx_ = nullptr;
    ggml_backend_buffer_t      hbuf_ = nullptr;
    void *                     hmem_ = nullptr;  // hbuf_'s memory when it comes straight from the OS (not pinned)
    size_t                     hmem_bytes_ = 0;
    // sequence slots (see select_slot); hk_/hv_/conv_ck_/ssm_ck_ are the active slot's
    struct KvSlot {
        std::vector<ggml_tensor *> hk, hv;              // RAM KV per (attention layer, KV head)
        std::vector<ggml_tensor *> conv, ssm;           // parked recurrent state (RAM)
        std::vector<ggml_tensor *> conv_ck, ssm_ck;     // prompt-reuse checkpoint (RAM)
        uint8_t *                  base = nullptr;      // this slot's part of hmem_
        size_t                     bytes = 0;
        int                        committed = 0;       // positions [0, committed) have memory in every head
        int                        n_past = 0, host_valid = 0, exact_upto = 0, ck_n_past = 0;
        int                        rope_shift = 0;      // see set_rope_shift
        uint64_t                   epoch = 0, used = 0;
        bool                       pinned = false;
        // its part of the VRAM ring and of the MTP ring (views into k_cache_ / mtp_k_ of slot 0's allocation)
        std::vector<ggml_tensor *> kr, vr;
        ggml_tensor *              mk = nullptr, * mv = nullptr;
        std::vector<int>           slot_pos, mtp_slot_pos;
        uint8_t *                  summ = nullptr;  // page summaries (RAM copy), per head n_ctx / kPage pages
        int                        sum_upto = 0, sum_saved = 0, far_rows = 0, far_ws = 0;
        std::vector<float>         hid;             // MTP: hidden state at n_past - 1 (empty = none)
        std::vector<ggml_tensor *> sumt;            // per head: its page summaries in summ, as tensors (joint verify)
    };
    // the joint verify waiting for commit_seq: per sequence its slot, first row, length and position
    struct MultiEntry {
        int  slot = 0, off = 0, n = 0, n_past = 0;
        bool done = false;
    };
    std::vector<MultiEntry>    multi_;
    std::vector<float>         multi_hid_;              // its MTP hidden rows
    std::vector<ggml_tensor *> gpu_nodes_;              // while building: ops to run on the GPU whatever their inputs
    void park_active();                                 // the active slot's state to RAM (it stays selected)
    bool ensure_committed_slot(KvSlot & sl, int upto, std::string & err);
    bool commit_seq_vram(int slot, int keep, std::string & err);
    // page summaries [from, upto) of the keys `hk`: per head, (upto - from) * head_dim halves
    std::vector<std::vector<ggml_fp16_t>> summarize(const std::vector<ggml_tensor *> & hk, int from, int upto) const;
    // a sparse verify's selected pages (sel, per head, kp each) into the draft far area of the ring kc/vc
    int  fill_far(const std::vector<ggml_tensor *> & kc, const std::vector<ggml_tensor *> & vc,
                  const std::vector<ggml_tensor *> & hk, const std::vector<ggml_tensor *> & hv,
                  const std::vector<ggml_tensor *> & sel, int kp);
    std::vector<KvSlot>        slots_;
    struct VSlot {  // a VRAM slot (see vram_slots)
        std::vector<ggml_tensor *> kr, vr;           // its KV: views of n_ctx_ rows into k_cache_ / v_cache_
        ggml_tensor *              mk = nullptr, * mv = nullptr;  // its MTP ring
        std::vector<ggml_tensor *> conv, ssm;        // parked recurrent state (VRAM)
        std::vector<ggml_tensor *> conv_ck, ssm_ck;  // prompt-reuse checkpoint (RAM; slot 0's is the model's own)
        int                        n_past = 0, rope_shift = 0, ck_n_past = 0;
        int                        ctx = 0;          // its context (rows of its KV)
        uint64_t                   epoch = 0, used = 0;
        std::vector<int>           slot_pos, mtp_slot_pos;
        std::vector<float>         hid;              // MTP: hidden state at n_past - 1 (empty = none)
    };
    std::vector<int>           vs_ctx_;   // each VRAM slot's context, decided at load
    int64_t                    vs_rows_ = 0;
    std::vector<VSlot>         vs_;
    int                        nvs_ = 1;  // KV allocations (VRAM slots), decided at load
    ggml_context *             vsctx_[2] = { nullptr, nullptr }, * vsctx_ck_ = nullptr;
    ggml_backend_buffer_t      vsbuf_[2] = { nullptr, nullptr };
    bool setup_vslots(std::string & err);
    bool select_vslot(int s, std::string & err);
    struct SideSeq {  // the parked side sequence (swap_side)
        KvSlot               kv;  // its RAM KV region and bookkeeping
        int                  n_past = 0, host_valid = 0, exact_upto = 0, ck_n_past = 0, far_rows = 0, far_ws = 0, sum_upto = 0;
        int                  rope_shift = 0;
        std::vector<int>     slot_pos, mtp_slot_pos;
        std::vector<uint8_t> blob;  // VRAM state and checkpoint bytes
    };
    bool                       side_on_ = false;
    int                        rope_shift_ = 0;
    int                        fast_keep_ = 0;  // fast prefill: tokens at the end of a prompt read with the residual
    SideSeq                    side_;
    int                        cur_slot_ = 0;
    uint64_t                   use_clock_ = 0;
    size_t                     kv_row_bytes_ = 0;      // RAM KV bytes per position (all heads, K and V)
    size_t                     pool_bytes_ = 0, committed_bytes_ = 0, locked_bytes_ = 0;
    ggml_context *             slctx_ = nullptr;       // parked states and checkpoints of slots 1..
    ggml_backend_buffer_t      slbuf_ = nullptr;
    void *                     slmem_ = nullptr;
    size_t                     slmem_bytes_ = 0;
    ggml_context *             rvctx_ = nullptr;       // the slots' ring views
    Qwen35 *                   owner_ = nullptr;       // a slot drafter: the model whose slots it drafts for
    // a slot as the drafter sees it, RAM (slots_) or VRAM (vs_): its MTP ring, KV and bookkeeping in place
    struct SlotView {
        ggml_tensor *                      mk = nullptr, * mv = nullptr;
        const std::vector<ggml_tensor *> * kr = nullptr, * vr = nullptr, * conv = nullptr, * ssm = nullptr;
        std::vector<int> *                 slot_pos = nullptr, * mtp_slot_pos = nullptr;
        const std::vector<float> *         hid = nullptr;
        int                                n_past = 0, rope_shift = 0, ctx = 0, far_rows = 0, far_ws = 0;
        bool                               vram = false;
    };
    SlotView slot_view(int s);
    struct Member {                                     // lockstep drafting: one slot's draft
        int slot = 0, n_past = 0, hid_row = -1, off = 0, n = 0, np = 0;  // np: its rows with padding
        int rope_shift = 0;
    };
    std::map<std::pair<int, int>, std::vector<uint8_t>> draft_metas_;   // draft_eval graph scratch per shape
    std::vector<Member>                     members_;
    std::vector<std::vector<ggml_tensor *>> work_conv_, work_ssm_;  // per member: working recurrent state
    ggml_tensor *                           mtp_chains_ = nullptr;   // per member: its MTP chain's last output
    void *                     summem_ = nullptr;      // the slots' page summary copies
    ggml_backend_buffer_t      slbuf2_ = nullptr;      // ... as a CPU buffer (their tensors: KvSlot::sumt)
    size_t                     summem_bytes_ = 0;
    int                        sum_low_ = 0;           // lowest sum_upto_ since the active slot was resumed
    bool ensure_committed(int upto, std::string & err);  // the active slot's RAM KV has memory for [0, upto)
    // gives its RAM KV back to the OS and empties it; `forget` (an eviction, not the owner's reset) bumps its epoch
    void drop_slot(KvSlot & s, bool forget = true);
    int                        host_valid_ = 0, exact_upto_ = 0;
    int                        attn_mode_  = 0;  // while building: 0 = ring/plain KV, 1 = RAM KV
    int                        host_gpu_min_ = 1;  // RAM-KV attention on the GPU from this batch size (CPU below)
    ggml_tensor *              inp_hidx_ = nullptr;
    std::vector<ggml_tensor *> attn_nodes_;  // RAM-KV attention nodes, to place on CPU or GPU
    bool flush_ring(int from, int to, std::string & err);

    // Sparse long-context attention (small exact batches with the KV in RAM): per (attention layer, KV head) the
    // element-wise min/max of each page of kPage keys lives in VRAM. A batch's queries bound q.k per page with them,
    // take the top pages, and attend exactly over those pages plus the most recent tokens, gathered from RAM.
    using GatherInfo = Qwen35GatherInfo;
    std::vector<ggml_tensor *> pmid_;  // page midpoints of the keys, (min + max) / 2 per element
    // Draft far area: the first Kd_ rows of each VRAM ring hold, per KV head, the pages the last sparse verify
    // selected (positions < far_ws_), so drafts see the far context too. The ring itself is rows [Kd_, Kd_ + W_).
    int                        Kd_ = 0, far_rows_ = 0, far_ws_ = 0, ring_off_ = 0;
    std::vector<ggml_tensor *> sel_nodes_;  // per (attention layer, KV head): the sparse verify's page selection
    void fill_draft_far();
    ggml_context *             pctx_ = nullptr;
    ggml_backend_buffer_t      pbuf_ = nullptr;
    int                        sum_upto_ = 0;  // pages [0, sum_upto_) have summaries
    bool                       sparse_ = false;
    int                        sp_nfar_ = 0, sp_kp_ = 0, sp_ws_ = 0, sp_nwin_ = 0, sp_nsel_ = 0;
    std::vector<GatherInfo>    gi_;
    ggml_tensor *              inp_sbias_ = nullptr, * inp_smask_ = nullptr;
    void update_summaries(int upto);
    // VRAM sparse prefill (EvalOpts::approx_attn, KV in VRAM): positions [0, vsp_far_) are vsp_npf_ pages, of which
    // each (KV head, query sub-chunk) keeps page 0 and the vsp_kp_ best; positions from vsp_far_ on (vsp_nwin_ rows,
    // padded) are exact. Those rows are gathered into a small F16 K/V and attended densely.
    // Page keys are summarized per eval from vsp_samples_ sampled rows each (inp_vidx_), so no state can go stale.
    bool          vsp_ = false, vsp_off_ = false;
    int           vsp_far_ = 0, vsp_npf_ = 0, vsp_kp_ = 0, vsp_nwin_ = 0, vsp_samples_ = 8, vsp_chunk_ = 256;
    ggml_tensor * inp_vidx_ = nullptr, * inp_vbias_ = nullptr, * inp_voff_ = nullptr, * inp_vwin_ = nullptr,
                  * inp_vmask_ = nullptr;
};

} // namespace e8::model
