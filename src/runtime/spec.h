#pragma once

// Self-speculative decoding (DESIGN.md section 4): the base weights alone draft k tokens greedily, base + residual
// verify them in one batch. Acceptance follows speculative sampling (Leviathan et al. 2023) specialised to a
// deterministic draft: accept draft d with probability p(d), else sample from p with d removed. The emitted tokens
// therefore follow the base + residual model's distribution exactly (greedy: identical tokens).

#include <cstdlib>
#include "model/qwen35.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace e8::runtime {

struct SamplerParams {
    float    temp  = 0.0f;  // 0 = greedy
    float    top_p = 1.0f;
    int      top_k = 0;     // 0 = off
    float    min_p = 0.0f;
    uint64_t seed  = 0;
    // OpenAI penalties over the tokens generated so far: logit -= frequency * count + presence * (count > 0)
    float    presence_penalty  = 0.0f;
    float    frequency_penalty = 0.0f;
};

using TokenCounts = std::unordered_map<int32_t, int>;

// applies the presence / frequency penalties for `counts` to a row of logits
void apply_penalties(float * logits, const SamplerParams & sp, const TokenCounts & counts);

struct SpecStats {
    int64_t full_cycles = 0;  // cycles whose verify accepted every draft
    int64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0;
    int64_t k_hist[64] = {};  // cycles per chosen k (0..SpecDecoder::kMaxK)
    double  t_draft = 0, t_verify = 0, t_rollback = 0, t_prefill = 0;
    int64_t prefill_tokens = 0;
    int64_t mtp_proposed = 0, mtp_accepted = 0;  // MTP proposals checked by the base / kept
    int64_t echo_proposed = 0, echo_accepted = 0;  // tokens copied from the context as proposals / kept
    int64_t long_cycles = 0, reruns = 0;  // cycles extended past k by a long copy / long verifies re-evaluated
    // draft rounds by proposal source, and where their time goes (seconds)
    int64_t rounds_echo = 0, rounds_mtp = 0, rounds_plain = 0;
    double  t_snap = 0, t_beval = 0, t_rback = 0, t_mtp = 0;
    // pipelined cycles (shadow model): first pre-drafted tokens tested / kept, time spent pre-drafting
    int64_t pipe_tested = 0, pipe_kept = 0, pipe_drafted = 0, pipe_rounds = 0;
    int64_t rej_rank[21] = {};
    int64_t tree_cycles = 0, tree_tried = 0, tree_rescued = 0;
    int64_t rk_tok[16] = {}, rk_top[16] = {}, rk_ent[16] = {};
    int64_t dis_flags = 0, dis_drafts = 0, dis_hit = 0;  // MTP-disagreement drafts, drafts, rejections landing on one  // rejection position's rank by drafted-token prob / top prob / -entropy  // tree cycles; alternatives tested / accepted  // rejections by the correction's rank in the base's sorted candidates (20 = outside)
    double  t_pipe = 0;
};

class SpecDecoder {
public:
    // k = drafts per cycle; 0 disables speculation (plain decoding with base + residual). With `adaptive`, k is the
    // upper bound and each cycle picks the k with the best expected tokens per second from the running acceptance
    // rate and the measured draft / verify costs.
    SpecDecoder(model::Qwen35 & m, int k, const SamplerParams & sp, bool adaptive = false);
    // MTP proposals per base pass while drafting (when the model has its MTP block); 0 drafts with the base alone
    void set_mtp(int n) { mtp_n_ = n > 0 ? n : 0; }
    // echo drafting: propose continuations of earlier occurrences of the last tokens (on by default)
    void set_echo(bool on) { echo_ = on; }
    // Tokens that may not be sampled inside an open tool call (between the `open` and `close` tokens): the
    // end-of-turn tokens, which there can only mean the model is writing that marker as file text (ending the turn
    // would cut the call off). Each one's probability goes to `repl[i]`, the first token of the same marker written
    // as plain text, so the model goes on writing it as characters. Checked per position against the tokens before
    // it; drafts are still proposed freely and rejected by the verify.
    // Tokens never emitted (a request with tool_choice "none": the tool-call opener), whatever the context.
    void set_never(std::vector<int32_t> t) { never_ = std::move(t); }
    void set_call_ban(int32_t open, int32_t close, std::vector<int32_t> ban, std::vector<int32_t> repl) {
        call_open_ = open, call_close_ = close, call_ban_ = std::move(ban), call_repl_ = std::move(repl);
    }
    // The next n emitted tokens may not be the banned (end-of-turn) ones at all: after the server closes the
    // reasoning itself, the model must answer rather than end the turn with nothing (needs set_call_ban's list).
    void set_answer_floor(int n) { floor_left_ = n; }
    // Scoped penalties (opt-in): presence / frequency penalties apply only at answer positions, never inside
    // reasoning (think_open .. think_close) or an open tool call (call_open .. call_close), and only tokens emitted
    // at answer positions count. `in_think`: the prompt ends inside an open reasoning block. Applied identically in
    // the drafts and the verify, so speculative decoding stays exact for the scoped distribution.
    void set_penalty_scope(int32_t think_open, int32_t think_close, int32_t call_open, int32_t call_close, bool in_think) {
        scope_ = true;
        sc_think_open_ = think_open, sc_think_close_ = think_close, sc_call_open_ = call_open, sc_call_close_ = call_close;
        ps_.think = in_think;
    }
    // sampling temperature from the next cycle on (> 0 only: a greedy decoder stays greedy); the drafts already made
    // keep the distribution they were drawn from, so the verify's acceptance stays exact
    void set_temp(float t) {
        if (sp_.temp > 0 && t > 0) sp_.temp = t;
    }
    // the tokens before the first emitted one (the prompt), for echo drafting; prefill() sets it itself
    void set_context(const std::vector<int32_t> & prompt) {
        hist_       = prompt;
        ngram_upto_ = 0;
        ngram_.clear();
    }

    // Evaluates the prompt (base + residual) and samples the first token, which is appended to `out`.
    bool prefill(const std::vector<int32_t> & prompt, std::vector<int32_t> & out, std::string & err);
    // When the caller has evaluated the prompt itself: samples the first token from the last prompt position's
    // logits and appends it to `out`.
    void begin(const float * last_logits, std::vector<int32_t> & out);
    // One cycle: appends 1..k+1 tokens to `out`.
    bool step(std::vector<int32_t> & out, std::string & err);
    // drafts on `d` (a shadow of the verifying model, see Qwen35::make_shadow), pipelined with the verifies
    void set_shadow(model::Qwen35 * d) {
        d_       = d;
        d_dirty_ = true;
        pending_ = false;
    }

    const SpecStats & stats() const { return st_; }

    // Batched cycles (sequence slots, see Qwen35::eval_multi): draft_cycle() drafts on the active slot (its committed
    // state unchanged); the caller verifies several decoders' cycle_tokens() in one eval_multi, each sequence's rows
    // holding verify_topk() values (0: full logits), and hands each decoder its rows: finish_cycle() accepts, commits
    // the kept tokens to `slot` (Qwen35::commit_seq) and appends the emitted tokens to `out`.
    bool                         draft_cycle(std::string & err);
    const std::vector<int32_t> & cycle_tokens() const { return ctoks_; }
    // (joint verifies take no penalty bias: full logits with penalties)
    int verify_topk() const { return sp_.temp > 0 ? (no_penalties() ? gpu_topk() : 0) : (no_penalties() ? 1 : 0); }
    bool finish_cycle(int slot, float * lg, const int32_t * vid, double verify_ms, std::vector<int32_t> & out,
                      std::string & err);
    // batched cycles, drafting several decoders' cycles at once on a slot drafter (Qwen35::draft_begin), decoder i for
    // slot slots[i]; afterwards each decoder's cycle_tokens() are ready for the verify as after draft_cycle()
    static bool draft_lockstep(const std::vector<SpecDecoder *> & ds, const std::vector<int> & slots, model::Qwen35 & dr,
                               std::string & err);
    // batched cycles: draft on this model (a slot drafter attached to the request's slot) instead of the verifier
    void set_drafter(model::Qwen35 * d) { dr_ = d; }
    // most drafts per cycle (batched cycles: the sequences share the verify's capacity)
    void set_max_k(int k) { max_k_ = std::max(1, std::min(k, kMaxK)); }

    static constexpr int kMaxK = 63;  // most drafts per cycle (the model needs max_record >= kMaxK + 1)

private:
    // samples from logits (temperature/top-k/top-p/min-p); with `exclude` >= 0 that token's probability is removed
    // first (rejection resampling)
    int32_t sample(const float * logits, int32_t exclude);
    // probability of `tok` under the sampling distribution of these logits
    double  prob(const float * logits, int32_t tok);
    void    dist(const float * logits, std::vector<std::pair<float, int32_t>> & p);
    // from a row's GPU top-k (k >= top_k, best first); with penalties the k raw logits get them here (counts `c`)
    void    dist_topk(const float * v, const int32_t * id, int k, std::vector<std::pair<float, int32_t>> & p,
                      const TokenCounts & c);
    void    finish_dist(std::vector<std::pair<float, int32_t>> & p);
    bool    no_penalties() const { return sp_.presence_penalty == 0 && sp_.frequency_penalty == 0; }
    // top-k to take on the GPU when sampling needs only that, else 0. With presence / frequency penalties the GPU
    // ranks by logit - (penalties of the tokens emitted before this cycle) (sync_pen_bias) and returns kPenExtra more:
    // within a cycle only the drafts can carry more penalty than that, and there are at most kMaxK + 1 of them, so
    // the exact top_k after each row's own penalties is among the k returned (see dist_topk)
    static constexpr int kPenExtra = kMaxK + 1;
    int     gpu_topk() const {
        static const bool full = std::getenv("E8_PEN_FULL") != nullptr;  // testing: penalties on full logits (old path)
        if (full && !no_penalties()) return 0;
        return sp_.temp > 0 && sp_.top_k > 0 && sp_.top_k <= 64 ? sp_.top_k + (no_penalties() ? 0 : kPenExtra) : 0;
    }
    // hands model `m` the penalty vector of counts_ for its GPU top-k (nullptr without penalties)
    void    sync_pen_bias(model::Qwen35 & m);
    void    pen_check(int row, const std::vector<std::pair<float, int32_t>> & got, const TokenCounts & c);
    std::vector<float>   pen_dense_;
    std::vector<int32_t> pen_ids_;
    uint64_t             counts_ver_ = 1, pen_built_ = 0, pen_gver_ = 0;
    bool    step_plain(std::vector<int32_t> & out, std::string & err);
    bool    step_shadow(std::vector<int32_t> & out, std::string & err);
    bool    tree_cycle(std::vector<int32_t> & toks, std::vector<std::vector<std::pair<float, int32_t>>> & qd,
                       std::vector<int32_t> & out, std::string & err, bool & done);
    int     choose_k() const;
    int     choose_mtp() const;
    double  verify_ms(int n) const;
    using Dist = std::vector<std::pair<float, int32_t>>;
    // drafts k tokens (k may grow with a long copy) into toks (toks[0] = last_) and qd, from the committed state
    bool    draft_part(int & k, std::vector<int32_t> & toks, std::vector<Dist> & qd, std::string & err);
    // speculative sampling of the k drafts against the verify's rows (vk > 0: vk values and ids per row, else full
    // logits): emits the accepted drafts and the next token, which is also returned in `next`
    void    accept(const std::vector<int32_t> & toks, const std::vector<Dist> & qd, int k, float * lg,
                   const int32_t * vid, int vk, std::vector<int32_t> & out, int & acc, int32_t & next);
    std::vector<int32_t> ctoks_;  // batched cycle: last_ + the drafts
    std::vector<Dist>    cqd_;
    int                  ck_    = 0;
    model::Qwen35 *      dr_    = nullptr;  // draft_cycle's model (else m_)
    int                  max_k_ = kMaxK;
    // drafts toks[1..k] (toks[0] = last_) with echo / MTP rounds checked by the base; qd gets the base's
    // distribution at each draft when sampling
    bool    draft_rounds(int k, std::vector<int32_t> & toks, std::vector<Dist> & qd, TokenCounts & cur, std::string & err,
                         bool extend = false);
    static uint64_t ngram_key(const int32_t * t);
    int     find_copy(const int32_t * tail);
    // scoped penalties: the reasoning / tool-call state at a position
    struct PS {
        bool think = false, call = false;
    };
    bool    scope_ = false;
    int32_t sc_think_open_ = -1, sc_think_close_ = -1, sc_call_open_ = -1, sc_call_close_ = -1;
    PS      ps_;  // after the emitted tokens
    PS      ps_step(PS s, int32_t t) const {
        if (t < 0) return s;
        if (t == sc_think_open_) s.think = true;
        else if (t == sc_think_close_) s.think = false;
        else if (t == sc_call_open_) s.call = true;
        else if (t == sc_call_close_) s.call = false;
        return s;
    }
    bool pen_on(PS s) const { return !scope_ || (!s.think && !s.call); }
    // the counts whose penalties apply at a position in state s (none outside the answer when scoped)
    const TokenCounts & pc(const TokenCounts & c, PS s) const {
        static const TokenCounts none;
        return pen_on(s) ? c : none;
    }
    void bump(TokenCounts & c, PS s, int32_t t) const {
        if (pen_on(s)) c[t]++;
    }
    // state after toks[1..n] from ps_ (toks[0] = last_ is already emitted)
    PS walk(const std::vector<int32_t> & toks, int n) const {
        PS s = ps_;
        for (int i = 1; i <= n && i < (int) toks.size(); i++) s = ps_step(s, toks[(size_t) i]);
        return s;
    }
    // GPU top-k penalty bias for an eval whose rows have these states: 1 all penalised (counts_ bias), 0 none (no
    // bias), -1 mixed (the caller takes full logits)
    int  pen_mode(const std::vector<PS> & rows) const {
        if (!scope_ || no_penalties()) return 1;
        int on = 0;
        for (const PS & x : rows) on += pen_on(x);
        return on == (int) rows.size() ? 1 : on == 0 ? 0 : -1;
    }
    void set_bias_mode(model::Qwen35 & m, int mode) {
        if (mode == 1) sync_pen_bias(m);
        else m.set_topk_bias(nullptr, 0);
    }
    void    emit(std::vector<int32_t> & out, int32_t t) {
        out.push_back(t);
        if (pen_on(ps_)) counts_[t]++;
        ps_ = ps_step(ps_, t);
        counts_ver_++;
        call_state_ = step_call(call_state_, t);
        if (floor_left_ > 0) floor_left_--;
        hist_.push_back(t);
    }

    static constexpr int    kGpuBatch    = 32;    // ggml's default batch size for running host weights on the GPU
    static constexpr double kPriorHazard = 0.03;  // prior P(reject at a draft position | reached it), from the 27B
    static constexpr double kPriorWeight = 2;

    model::Qwen35 &    m_;
    int                k_;
    bool               adaptive_ = false;
    // adaptive k: decayed per-position draft counts (index = draft position), draft ms per token, decayed verify ms
    // per batch size (index = k + 1)
    double             seen_[kMaxK + 1] = {}, fail_[kMaxK + 1] = {}, draft_ms_ = 25;
    double             vt_[kMaxK + 2] = {}, vn_[kMaxK + 2] = {};
    SamplerParams      sp_;
    std::mt19937_64    rng_;
    int32_t            last_ = -1;  // sampled, not yet evaluated
    std::vector<float> logits_;
    TokenCounts        counts_;  // tokens emitted so far (penalties)
    // set_call_ban: ban_now_ is set before each verify row is used (inside an open call at that position). "Open" is
    // the last of the open / close tokens seen, not a count: a file that quotes an unbalanced <tool_call> must not
    // keep the ban on after the real call ends (the turn could not end)
    int32_t              call_open_ = -1, call_close_ = -1;
    std::vector<int32_t> call_ban_, call_repl_;
    std::vector<int32_t> never_;
    bool never(int32_t t) const { return !never_.empty() && std::find(never_.begin(), never_.end(), t) != never_.end(); }
    bool                 ban_now_ = false;
    bool                 floor_now_ = false;   // set_answer_floor: drop (not redirect) the banned tokens at this row
    int                  floor_left_ = 0;
    bool                 call_state_ = false;  // after the emitted tokens
    // the ban flags for a row with `ahead` tokens of this cycle before it (beyond the emitted ones)
    void set_ban_row(bool st, int ahead) {
        floor_now_ = !call_ban_.empty() && floor_left_ - ahead > 0;
        ban_now_   = ban_if(st) || floor_now_;
    }
    bool step_call(bool st, int32_t t) const { return t == call_open_ ? true : t == call_close_ ? false : st; }
    bool ban_if(bool st) const { return st && call_open_ >= 0 && !call_ban_.empty(); }
    bool banned(int32_t t) const {
        return ban_now_ && std::find(call_ban_.begin(), call_ban_.end(), t) != call_ban_.end();
    }
    // the plain-text token a banned one stands for here (itself when not banned)
    int32_t unban(int32_t t) const {
        if (!ban_now_) return t;
        const auto it = std::find(call_ban_.begin(), call_ban_.end(), t);
        return it == call_ban_.end() ? t : call_repl_[(size_t) (it - call_ban_.begin())];
    }
    // a greedy top token that is banned: the plain-text one inside a call; under the answer floor the draft when it is
    // allowed (only the top token is known here), else the plain text too
    int32_t unban_top(int32_t top, int32_t d) const {
        if (!banned(top)) return top;
        if (floor_now_ && d >= 0 && !banned(d)) return d;
        return unban(top);
    }
    // argmax over a full row; a banned top token stands for its plain-text replacement, or is skipped under the floor
    int32_t argmax_row(const float * L, int64_t nv, int32_t exclude = -1) const {
        int32_t best = -1;
        for (int32_t i = 0; i < (int32_t) nv; i++) {
            if (i != exclude && !(floor_now_ && banned(i)) && !never(i) && (best < 0 || L[i] > L[best])) best = i;
        }
        return best < 0 ? best : unban(best);
    }
    int                mtp_n_ = 6;  // most MTP proposals per base pass (choose_mtp picks; 0 = draft with the base alone)
    static constexpr int kMaxMtp = 8;
    double               mseen_[kMaxMtp + 1] = {}, mfail_[kMaxMtp + 1] = {};  // MTP proposal survival by position
    double               check_ms_ = 23, step_ms_ = 2.5;                    // base check / MTP step cost (measured)
    static constexpr int kEchoN = 8;  // echo: tokens that must match to propose a copy
    static constexpr int kBigK  = 127;  // most drafts of a verify extended by a long copy
    bool                 last_echo_full_ = false;  // the last draft round was a copy the base kept entirely
    bool                 echo_  = true;
    std::vector<int32_t> hist_;  // prompt + emitted tokens
    std::unordered_map<uint64_t, int> ngram_;  // kEchoN-gram -> history position after its latest occurrence
    int                  ngram_upto_ = 0;
    SpecStats          st_;
    // pipelining with a shadow model
    model::Qwen35 *      d_       = nullptr;
    bool                 d_dirty_ = true;   // the shadow must take over the main model's state before drafting
    bool                 no_echo_ = false;  // while pre-drafting
    std::vector<int>     mtp_dis_;          // this cycle's drafts the base drew after rejecting an MTP proposal
    const std::atomic<bool> * stop_ = nullptr;  // pre-drafting stops between rounds once this is set
    bool                 pending_ = false;  // ptoks_[1..] were pre-drafted during a verify that accepted everything
    std::vector<int32_t> ptoks_;
    std::vector<std::vector<std::pair<float, int32_t>>> pqd_;
    std::vector<std::pair<float, int32_t>>              pend_p_;  // that verify's last row (sampling)
    int32_t              pend_top_ = -1;                          // its argmax (greedy)
};

} // namespace e8::runtime
