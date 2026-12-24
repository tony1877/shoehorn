#pragma once

// What the generic tools (ppl, logits) need from a model, so they work for every architecture.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace e8::model {

struct LoadOptions;

class CausalLM {
public:
    virtual ~CausalLM() = default;

    // Runs `n` tokens at positions [n_past(), n_past() + n); writes n * n_vocab logits when `logits` is non-null.
    virtual bool eval(const int32_t * tokens, int n, float * logits, std::string & err) = 0;
    virtual void reset()                                                                 = 0;
    // Like eval(), but `logits` receives only the last token's row (prompt processing).
    virtual bool eval_last(const int32_t * tokens, int n, float * logits, std::string & err) = 0;
    // One saved state (recurrent state, n_past; KV entries past n_past are masked and get overwritten), used to
    // reuse a prompt prefix across requests.
    // Prompt processing of any length: `logits` (may be null) receives the last token's row. Models may override it
    // with a faster path for long prompts.
    virtual bool prefill(const int32_t * tokens, int n, float * logits, std::string & err) {
        for (int i = 0; i < n; i += 512) {
            const int m = n - i < 512 ? n - i : 512;
            if (!eval_last(tokens + i, m, i + m == n ? logits : nullptr, err)) return false;
        }
        return true;
    }
    // Tokens per prefill() call when the server reads a prompt in stoppable pieces (0: the server's default). A
    // model that re-reads its weights on every call (experts streamed from disk) asks for bigger pieces.
    virtual int prefill_piece() const { return 0; }
    virtual void checkpoint_save()    = 0;
    virtual void checkpoint_restore() = 0;
    // The whole sequence state (KV up to n_past, recurrent state, the checkpoint, draft state) to / from host memory,
    // so several conversations can take turns on one model without reading their prompts again. Models without it
    // return false.
    virtual bool save_seq(std::vector<uint8_t> & out) { (void) out; return false; }
    virtual bool load_seq(const std::vector<uint8_t> & in) { (void) in; return false; }

    virtual int64_t  n_vocab() const          = 0;
    virtual int      n_past() const           = 0;
    virtual int      n_ctx() const            = 0;
    virtual int64_t  n_layer() const          = 0;
    virtual bool     add_bos() const          = 0;
    virtual int64_t  bos_token() const        = 0;
    virtual uint64_t gpu_weight_bytes() const = 0;
    virtual uint64_t cpu_weight_bytes() const = 0;
};

// Models with their own draft block (MTP): the server drafts with mtp_draft() (or copies a draft from the context),
// checks the drafts in one verify() pass and keeps the agreeing prefix with commit().
class Speculative {
public:
    virtual ~Speculative() = default;
    virtual bool has_mtp() const = 0;
    virtual int  mtp_max_batch() const = 0;  // largest verify batch
    // up to k greedy drafts following `next` (sampled, not evaluated yet)
    virtual bool mtp_draft(int32_t next, int k, std::vector<int32_t> & drafts, std::string & err) = 0;
    // a block drafter (DFlash), when the model has one and enough context for it: up to k drafts in one pass, ending
    // before the first whose chance of being reached and right falls below `cut`
    virtual bool dflash_ready() const { return false; }
    virtual bool dflash_draft(int32_t next, int k, float cut, std::vector<int32_t> & drafts, std::string & err) {
        (void) next, (void) k, (void) cut, (void) err;
        drafts.clear();
        return true;
    }
    // evaluates n tokens with every row's logits; commit(keep) then keeps the first `keep` of them
    virtual bool verify(const int32_t * tokens, int n, float * logits, std::string & err) = 0;
    virtual bool commit(int keep, std::string & err) = 0;
};

// Recurrent checkpoints: the recurrent state of the active sequence after its first n positions, kept in RAM. rewind() goes
// back to it from any later point of the same sequence: the attention KV of [0, n) is still there, only the recurrence
// needs the copy. A prompt that changes in the middle (an agent pruning old tool output) then reads from the last
// checkpoint before the change instead of from the start.
class Rewindable {
public:
    struct RecSnap {
        int                  n = 0;
        std::vector<uint8_t> rec;
    };
    virtual ~Rewindable() = default;
    virtual size_t rec_bytes() const                              = 0;
    virtual bool   save_rec(RecSnap & s, std::string & err)       = 0;
    virtual bool   rewind(const RecSnap & s, std::string & err)   = 0;
};

// Models that take image embeddings inside a prompt (the 27B has its own path: EvalOpts::embd)
class ImageInput {
public:
    virtual ~ImageInput() = default;
    virtual int64_t embd_size() const = 0;
    // the rotary position of the next token: behind the sequence position once an image has been read (M-RoPE: an image on
    // an h x w grid takes max(h, w) positions, not h * w)
    virtual int     next_rope_pos() const = 0;
    // n rows of n_embd floats; pos: n temporal, n row, n column positions
    virtual bool    eval_image(const float * embd, const int32_t * pos, int n, std::string & err) = 0;
};

// A model that fills the VRAM can hand some of it over for a moment (the vision encoder runs there): lend() frees at least
// `bytes` by dropping weights it keeps a copy of, reclaim() puts them back. An evaluation in between reclaims first.
class VramLender {
public:
    virtual ~VramLender() = default;
    virtual bool lend(size_t bytes, std::string & err) = 0;
    virtual bool reclaim(std::string & err) = 0;
};

// Models with sequence slots: several conversations keep their state in the model. One slot is active at a time (eval,
// prefill, drafting and checkpoints act on it).
class Slotted {
public:
    virtual ~Slotted() = default;
    virtual int      n_slots() const                          = 0;
    virtual bool     vram_slots() const                       = 0;  // each slot has a whole KV of its own in VRAM
    virtual int      slot_ctx(int s) const                    = 0;  // a slot's context (they may differ) ...
    virtual int      max_ctx() const                          = 0;  // ... and the biggest
    virtual bool     select_slot(int s, std::string & err)    = 0;
    // moves the active sequence into slot s (at least as big), which becomes active; the old slot is emptied
    virtual bool     move_active(int s, std::string & err)    = 0;
    virtual int      slot_n_past(int s) const                 = 0;
    virtual uint64_t slot_epoch(int s) const                  = 0;  // changes when the model empties the slot by itself
};

// Picks the implementation from general.architecture (qwen35, qwen4exp, glm5-next).
std::unique_ptr<CausalLM> load_causal_lm(const std::string & path, const LoadOptions & opt, std::string & err);

} // namespace e8::model
