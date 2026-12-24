// `shoehorn serve`: OpenAI-compatible HTTP server (DESIGN.md M6).
//
//   shoehorn serve <model.gguf> [--res r.gguf] [--host 127.0.0.1] [--port 8090] [--alias NAME]
//                  [--api-key-file F] [--chat-template-file F] [--ctx N] [--kv f16|q8_0|q4_0] [--kv-v f16|q8_0|q5_1|q4_0] [--kv-lock] [--slots N] [--dense-slots N] [--slot-ctx A,B,..] [--kv-pool-gb G] [--spec auto|K]
//                  [--gpu-layers N] [--expert-cache-gb G] [--threads N] [--mtp N] [--mmproj enc.gguf]
//
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions and POST /v1/completions (stream or not),
// POST /unload (free the model; the next request loads it again). Several models (--also ALIAS=PATH[,RES]): the request's
// "model" picks one; it is loaded on demand and the previous one freed (one model in memory at a time). Chat
// templating (Jinja, tools, chat_template_kwargs such as enable_thinking) and output parsing (reasoning_content,
// tool_calls) come from llama.cpp's common library, so requests and responses look like llama-server's. Sampling:
// temperature, top_p, top_k, min_p, seed, presence_penalty, frequency_penalty, stop, max_tokens. Images in chat
// messages (base64 data URLs or http(s) URLs) with a vision encoder: --mmproj, "mmproj" in the models list, or a single mmproj*.gguf
// next to the model (docs/VISION.md).
//
// Concurrency: the model is used by one request at a time, in turns taken first come first served (Turn). A request
// holds the model for its prompt, then gives it up after every decode cycle, so requests on different sequence slots
// decode concurrently, a cycle each in turn. Model swaps and unloads wait until no request is decoding. A request
// whose client disconnects stops at the next decode cycle.
//
// Sequence slots (--dense-slots N for the 27B; --slots N is for the expert models, parked in RAM): when every slot's whole
// KV fits in VRAM (--ctx is per slot: 2 x 262144 on 48 GB) each slot has a KV of its own and runs the one-sequence path at
// the one-sequence speed, the slots decoding a cycle each in turn (Qwen35::vram_slots); else the KV is in RAM and the
// lanes below apply. The model keeps N sequences, each with its own prompt-reuse state,
// so N conversations (an agent and its subagents) run side by side without evicting each other's prompts. A slot
// serves one request at a time; with more requests than slots the others wait for one. Decoding requests go through
// two lanes that run at the same time: the draft lane (a slot drafter, Qwen35::make_slot_drafter, on its own CUDA
// stream: the requests waiting to draft, up to --draft-batch, drafted together in lockstep) and the verify lane (the model: one joint verify, Qwen35::eval_multi, of
// every request whose drafts are ready, then their acceptance and commits, run_round). A verify is mostly the
// residual crossing PCIe, so the GPU drafts for some requests while others' drafts are verified. Decoding requests
// form two groups that take turns: while one group's drafts are verified together, the other group drafts together
// (each lane waits, briefly, for its group to be complete). A request goes to the slot whose
// state or checkpoint its prompt extends the furthest, else to an empty slot, else to the least recently used one.
// Slots share one RAM KV budget (--kv-pool-gb, default the --ctx tokens' worth); a slot that needs more memory empties
// the least recently used idle slots.
//
// Side sequence (one slot, KV in RAM; --no-side turns it off): a request that continues neither the active sequence
// nor the parked one (a session title, a summary, another conversation) parks the active sequence and starts on an
// empty one, so it does not evict a conversation's prompt; a request that continues the parked sequence swaps it back
// (Qwen35::swap_side, ~0.1 s). The parked sequence is the one swapped out last: one conversation and one side request
// are kept, and the whole VRAM window always belongs to the running request.
//
// Sharing the GPU (--idle-unload SEC, --unload-router URL): the model loads on the first request and is freed after SEC
// idle seconds; before loading, every model loaded by a llama-server router at URL is unloaded (same API key), so the
// two servers take turns on the GPU. The router is also proxied: /v1/models lists its models too, and a completion
// request naming one of them frees this model and is forwarded to the router (which loads it), so a client that only
// talks to this server can switch between all models. Requests of both kinds take turns.
//
// Prompt reuse (per slot): the model state after a request covers prompt + output; a checkpoint is kept at the end of each
// prompt. A new prompt that extends either one only evaluates the new tokens (recurrent state cannot be cut back to an
// arbitrary prefix, so anything else starts over).

#include "tool_recovery.h"
#include "output_policy.h"
#include "generation_guard.h"
#include "cli/commands.h"
#include "model/causal_lm.h"
#include "model/qwen35.h"
#include "model/qwen4exp.h"
#include "model/glm5next.h"
#include "model/deepseek41.h"
#include "runtime/spec.h"
#include "sys/sysinfo.h"

#include "chat.h"
#include "ggml-backend.h"
#include "common.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace e8::cli {

namespace {

using json = nlohmann::ordered_json;

// Reasoning stuck in a loop: a chunk of the last 400 characters seen twice before, or most of the last 40 lines
// repeating earlier lines. Real reasoning (new content) never trips it.
bool reasoning_loops(const std::string & text) {
    const size_t start = text.find("<think>") == std::string::npos ? 0 : text.find("<think>") + 7;
    const size_t end   = text.size();
    if (end - start < 4000) return false;
    // literal repeats of a recent 200-character chunk
    const std::string probe = text.substr(end - 300, 200);
    size_t            hits  = 0;
    for (size_t p = text.find(probe, start); p != std::string::npos && p < end - 300; p = text.find(probe, p + 1)) hits++;
    if (hits >= 2) return true;
    // recent lines that repeat earlier ones
    std::vector<std::string> lines;
    for (size_t a = start; a < end;) {
        size_t b = text.find('\n', a);
        if (b == std::string::npos) b = end;
        if (b - a > 20) lines.push_back(text.substr(a, b - a));
        a = b + 1;
    }
    if (lines.size() < 60) return false;
    std::unordered_map<std::string, int> seen;
    for (size_t i = 0; i + 40 < lines.size(); i++) seen[lines[i]]++;
    int dup = 0;
    for (size_t i = lines.size() - 40; i < lines.size(); i++) dup += seen.count(lines[i]) ? 1 : 0;
    return dup >= 24;
}

// a model this server can load: tokenizer and chat templates stay loaded, the weights only while it is active
struct Entry {
    std::string               alias, path, res;
    int                       n_ctx = 0;  // --also ALIAS=PATH[,RES][@CTX]: this model's own context (0 = --ctx)
    // only in the model list file: "slot_ctx" [A, B, ..] (this model's VRAM slots instead of --slot-ctx) and
    // "chat_template" (a file instead of --chat-template-file, or "model" for the GGUF's own)
    std::vector<int>          slot_ctx;
    std::string               chat_template;
    // "pass_effort": true: the template takes the request's reasoning effort itself (Qwen4: low / high / xhigh)
    bool                      pass_effort = false;
    std::string               mmproj;  // vision encoder (llama.cpp mmproj GGUF): images in chat messages; "" = none
    llama_model *             vocab_model = nullptr;
    const llama_vocab *       vocab       = nullptr;
    common_chat_templates_ptr tmpls;
    mtmd_context *            mtmd = nullptr;  // the encoder, created on the first image (about 1 GB of RAM or VRAM)
    bool                      mtmd_gpu = false;  // the encoder is in VRAM: freed with the model (unload_model)
};

// A download or a pack started from the Models page; runs on its own thread, its output goes to `log`.
struct ModelJob {
    int               id = 0;
    std::string       kind, title, log;            // kind: "pull" or "pack"
    std::string       status = "running", error;   // running, done, failed, cancelled
    std::string       dir;                         // pull: where the files go
    uint64_t          total = 0;                   // pull: bytes expected
    std::atomic<int>  done_n{ 0 }, total_n{ 0 };   // pack: tensors written / all (from its [n/m] lines)
    double            started = 0, ended = 0;
    std::atomic<bool> cancel{ false };
    json              result = json::object();     // the entry it added: {alias, path, res}
    mutable std::mutex mu;                         // guards status, error, ended and result (set by the job's thread)

    void finish(const std::string & st, const std::string & e, const json & r = json::object());
};

struct Server {
    std::unique_ptr<model::CausalLM> model;
    model::Qwen35 *                  q35 = nullptr;  // speculative decoding when it has a residual
    model::Rewindable *              rw  = nullptr;  // recurrent checkpoints along a prompt: the 27B, qwen4exp
    model::Slotted *                 sm  = nullptr;  // the model's own sequence slots: always the 27B, qwen4exp with VRAM slots
    std::vector<Entry>               entries;        // [0] = the main model (positional path, --alias, --res)
    int                              active = -1;    // entry whose weights are loaded
    const llama_vocab *              vocab  = nullptr;  // the active entry's
    common_chat_templates *          tmpl   = nullptr;
    std::string                      alias, api_key;
    int                              spec_k = 12;
    float                            tool_temp = 0.6f;
    int                              ckpt_every = 8192, ckpt_max = 8;  // recurrent checkpoints along a prompt (0 = off)
    int                              fast_prefill = 0;  // --fast-prefill N (see Qwen35::set_fast_prefill)  // sampling temperature inside <tool_call> blocks (0 = as the request)
    bool                             spec_auto = true;
    int                              mtp = 6;  // most MTP proposals per base pass while drafting (adaptive; 0 = off)
    bool                             echo = true;  // echo drafting (copies from the context)
    // Earlier assistant reasoning stays in the prompt as the client sends it: in a tool loop it holds the plan, and the
    // prompt then continues the model's state exactly. --drop-reasoning 1 cuts it (smaller prompts).
    bool                             drop_reasoning = false, think_after_tool = true;
    // presence / frequency penalties: "all" (as the client sends them) or "answer" (only at answer positions, never
    // in reasoning or tool calls; only answer tokens count). A request's "penalty_scope" wins. Off ("all") by default.
    std::string                      penalty_scope = "all";
    int                              keep_reasoning_tail = 0;  // with drop_reasoning: chars of each earlier reasoning kept
    int                              think_budget = 65536;  // hard cap on reasoning tokens (0 = off); loops are cut earlier
    // first-come-first-served turn taking: each request takes a ticket and runs when `serving` reaches it
    std::mutex                       mu;
    std::condition_variable          cv;
    uint64_t                         next_ticket = 0, serving = 0;
    // per sequence slot: tokens in its model state / at its checkpoint; epoch = the model's slot_epoch() they belong to
    struct Slot {
        std::vector<int32_t> state_tokens, ck_tokens;
        // recurrent checkpoints along the sequence (--ckpt-every / --ckpt-max), each with a hash of the tokens before it
        struct Ck {
            uint64_t                 hash = 0;
            model::Rewindable::RecSnap snap;
        };
        std::vector<Ck>      cks;
        uint64_t             epoch = 0, used = 0;
        bool                 busy = false;  // a request is using it
        // models without native slots (Flash-Next): the sequence state while another slot holds the model
        std::vector<uint8_t> parked;
        const void *         parked_owner = nullptr;  // the model the parked state belongs to
        int                  parked_n     = 0;
    };
    Slot                             park;         // the parked side sequence's tokens (one slot, Qwen35::swap_side)
    // the system prompt cache: the state after a cold prompt's head (everything before its first user turn), restored
    // for a new conversation that starts with the same tokens instead of prefilling them again. Several entries
    // (--sys-cache N, least recently used goes first), so clients with different system prompts (two harnesses, an
    // agent and its subagents) do not evict each other.
    struct SysEntry {
        model::Qwen35::PrefixSnap snap;
        std::vector<int32_t>      tokens;
        int                       entry = -1;  // the model entry the snapshot belongs to (it survives an unload: same weights)
        uint64_t                  used  = 0;
    };
    std::vector<SysEntry>            sys_cache;
    int                              sys_cache_max = 4;
    double                           sys_cache_gb  = 3.0;  // RAM cap of all entries (least recently used dropped first)
    uint64_t                         sys_clock     = 0;
    int                              streams = 0;  // requests holding a slot (the model must stay loaded)
    // decode rounds (sequence slots): requests in their decode loop, and the drafted cycles waiting for the verify
    struct Job {
        runtime::SpecDecoder * dec = nullptr;
        int                    slot = 0, group = 0;
        std::chrono::steady_clock::time_point since;
        std::vector<int32_t> * out = nullptr;
        bool                   done = false, ok = true;
        std::string            err;
    };
    int                              n_dec = 0;
    int                              group_n[2] = { 0, 0 };  // decoding requests per group
    int                              in_draft[2] = { 0, 0 };  // per group: requests being drafted
    std::vector<Job *>               pending;
    bool                             verifying = false;      // a request runs the verify lane
    // the draft lane: held by one request at a time (it drafts the queued requests together, or runs a prompt)
    struct DraftReq {
        runtime::SpecDecoder * dec = nullptr;
        int                    slot = 0, group = 0;
        std::chrono::steady_clock::time_point since;
        bool                   done = false, ok = true;
        std::string            err;
    };
    std::vector<DraftReq *>          draft_queue;
    bool                             draft_busy  = false;
    int  lane_waiters = 0;  // prompt reads / reasoning closes waiting for the draft lane: drafting steps aside
    int                              draft_batch = 1;
    json                             config;                 // the dashboard's: --ctx, --kv, --kv-v, --spec
    std::unique_ptr<model::Qwen35>   drafter;                // sequence slots: drafts beside the verifies
    std::vector<Slot>                slots;
    uint64_t                         slot_clock = 0;
    // models without native slots: --slots N conversations take turns on the one sequence, the others parked in RAM
    // (CausalLM::save_seq); one request at a time
    int                              generic_slots = 1;
    int                              active_slot   = -1;
    const void *                     active_owner  = nullptr;
    std::function<bool(int, std::string &)> load;  // loads entry i (lazy mode)
    std::string                      router_url;  // llama-server router to unload / forward to (empty = none)
    std::string                      timing_log;  // JSON lines of per-request timings (no content), when set
    // --encoder-url: a remote vision encoder (`shoehorn encode-server` on another machine's GPU); images go there
    // first, and to the local encoder when it fails (then not again for kRemoteEncoderBackoffS)
    std::string                           encoder_url;
    std::chrono::steady_clock::time_point encoder_down_until{};
    std::string                           encoder_error;      // the last failure (dashboard)
    double                                encoder_fail_t = 0, encoder_ok_t = 0;  // unix seconds of the last failure / success
    // dashboard (/dashboard, /stats): the last requests' timing lines and what is generating now
    std::mutex                       stats_mu;
    std::deque<json>                 recent;
    std::atomic<bool>                live_busy{ false };
    std::atomic<int>                 live_gen{ 0 }, live_prompt{ 0 };
    // slots decode side by side: tokens written by every request together (never reset, so the dashboard's rate
    // does not jump between requests) and the requests in progress
    std::atomic<long long>           live_gen_total{ 0 };
    std::atomic<int>                 live_active{ 0 };
    std::atomic<int64_t>             live_start_ms{ 0 };
    std::atomic<bool>                live_reading{ false };  // reading the prompt (prefill), not writing yet
    std::atomic<int>                 live_read_base{ 0 };   // prompt tokens before the current prefill call
    // hardware sensors for the dashboard, sampled every 2 s by a background thread
    std::mutex                       hw_mu;
    json                             hw = json::object();
#if defined(_WIN32)
    std::string                      hw_url = "http://127.0.0.1:8085";  // LibreHardwareMonitor's web server ("" = off)
#else
    std::string                      hw_url;  // off: Linux reads the hwmon drivers directly (sys::board_sensors)
#endif
    // model management (the Models page): the list file, the jobs, and what an entry added later needs
    std::string                      models_file;                 // --models-file (default ~/.shoehorn/models.json)
    json                             models_cfg = json::object();  // {"dirs": {"download", "pack"}, "models": [...]}
    std::string                      tmpl_file;                   // --chat-template-file, for entries added later
    std::mutex                       jobs_mu;                     // guards jobs, models_cfg and the list file
    std::vector<std::shared_ptr<ModelJob>> jobs;
    int                              next_job = 1;
    std::vector<std::string>         cmd_aliases;                  // models the command line names (remembered as removed)
    // the Settings page: the command line to start again with, and the settings file over it
    std::vector<std::string>         cmdline, args;                // as started / with the settings applied
    std::string                      settings_file;
    json                             settings = json::object();
    int                              port = 8090;  // for the speed check, which calls this server's own API
    std::string                      live_model;
    std::string                      forwarded;  // the router's model, once a request went to it and until ours loads (stats_mu)
    std::chrono::system_clock::time_point last_end{};  // end of the previous request (idle time = tools / user)
    // sampling defaults for requests that do not set them (llama-server's --temperature/--top-k/... ; Qwen's thinking set)
    runtime::SamplerParams           defaults = [] {
        runtime::SamplerParams d;
        d.temp  = 1.0f;
        d.top_p = 0.95f;
        d.top_k = 20;
        d.min_p = 0.0f;
        return d;
    }();
    std::chrono::steady_clock::time_point last_used = std::chrono::steady_clock::now();
    std::atomic<int>                 idle_unload{ 0 };  // seconds idle before the model is freed (0 = stay loaded); the dashboard changes it live
    std::mt19937_64                 rng{ std::random_device{}() };
};

std::string read_file(const std::string & p) {
    std::ifstream     f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string random_id(std::mt19937_64 & rng, const char * prefix, int n = 24) {
    static const char a[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string       s   = prefix;
    for (int i = 0; i < n; i++) s += a[rng() % (sizeof a - 1)];
    return s;
}

// temperature / top-k / top-p / min-p sampling for the plain (non-speculative) path
int32_t sample(const float * lg, int64_t nv, const runtime::SamplerParams & sp, std::mt19937_64 & rng) {
    if (sp.temp <= 0) return (int32_t) (std::max_element(lg, lg + nv) - lg);
    std::vector<std::pair<float, int32_t>> p((size_t) nv);
    for (int64_t i = 0; i < nv; i++) p[(size_t) i] = { lg[i] / sp.temp, (int32_t) i };
    auto   desc = [](const auto & a, const auto & b) { return a.first > b.first; };
    size_t n    = p.size();
    if (sp.top_k > 0 && (size_t) sp.top_k < n) {
        std::partial_sort(p.begin(), p.begin() + sp.top_k, p.end(), desc);
        n = (size_t) sp.top_k;
    } else {
        std::sort(p.begin(), p.end(), desc);
    }
    p.resize(n);
    const float mx = p[0].first;
    double      sum = 0;
    for (auto & e : p) sum += (e.first = std::exp(e.first - mx));
    for (auto & e : p) e.first = (float) (e.first / sum);
    if (sp.min_p > 0) {
        while (p.size() > 1 && p.back().first < p[0].first * sp.min_p) p.pop_back();
    }
    if (sp.top_p < 1.0f) {
        double c = 0;
        for (size_t i = 0; i < p.size(); i++) {
            if ((c += p[i].first) >= sp.top_p) {
                p.resize(i + 1);
                break;
            }
        }
    }
    double tot = 0;
    for (auto & e : p) tot += e.first;
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (auto & e : p) {
        if ((r -= e.first) <= 0) return e.second;
    }
    return p.back().second;
}

// holds the model; waits for the turns asked for earlier. release() / acquire() give it up and queue again (a decoding
// request does so after every cycle). An exclusive turn (unloading or swapping the model) also waits until no request
// holds a sequence slot.
class Turn {
public:
    explicit Turn(Server & S, bool exclusive = false) : S_(S), excl_(exclusive) { acquire(); }
    ~Turn() { release(); }
    void acquire() {
        if (held_) return;
        std::unique_lock<std::mutex> lk(S_.mu);
        for (;;) {
            if (excl_) S_.cv.wait(lk, [&] { return S_.streams == 0; });
            const uint64_t t = S_.next_ticket++;
            S_.cv.wait(lk, [&] { return S_.serving == t; });
            if (!excl_ || S_.streams == 0) break;
            S_.serving++;  // a request started in between: let it run, queue again
            S_.cv.notify_all();
        }
        held_ = true;
    }
    void release() {
        if (!held_) return;
        {
            std::lock_guard<std::mutex> lk(S_.mu);
            S_.serving++;
        }
        held_ = false;
        S_.cv.notify_all();
    }
    // gives up the turn until `ready` (checked under the lock) holds, then queues again
    template <class F> void wait_for(F ready) {
        release();
        {
            std::unique_lock<std::mutex> lk(S_.mu);
            S_.cv.wait(lk, ready);
        }
        acquire();
    }
private:
    Server & S_;
    bool     excl_ = false, held_ = false;
};

// holds the draft lane (the slot drafter and the VRAM recurrent state it shares with the model) for a prompt or a
// reasoning close. Holding the model and then the draft lane is fine; the other way round is not.
class DraftLane {
public:
    explicit DraftLane(Server & S) : S_(S) {
        std::unique_lock<std::mutex> lk(S_.mu);
        S_.lane_waiters++;
        S_.cv.wait(lk, [&] { return !S_.draft_busy; });
        S_.lane_waiters--;
        S_.draft_busy = true;
    }
    ~DraftLane() {
        {
            std::lock_guard<std::mutex> lk(S_.mu);
            S_.draft_busy = false;
        }
        S_.cv.notify_all();
    }
private:
    Server & S_;
};

// frees the model (the next request of ours loads it again); the caller holds a Turn
void unload_model(Server & S) {
    if (!S.model) return;
    S.drafter.reset();  // it shares the model's tensors
    S.q35 = nullptr;
    S.sm  = nullptr;
    S.rw  = nullptr;
    S.model.reset();
    S.active = -1;
    S.slots.clear();
    for (auto & e : S.entries)  // an encoder in VRAM goes with the model; the next image loads it again
        if (e.mtmd && e.mtmd_gpu) {
            mtmd_free(e.mtmd);
            e.mtmd     = nullptr;
            e.mtmd_gpu = false;
        }
    fprintf(stderr, "model unloaded\n");
}

// A request forwarded to the router (--unload-router), as /stats and the timing log show it: the state while it runs, read
// from the event stream, and the numbers of the router's own timings at the end. No prompt or output text is kept.
struct Forwarded {
    Server &    S;
    std::string model, line, finish;
    bool        chat;
    json        timings;
    int         gen = 0;
    float       temp = 0;

    Forwarded(Server & s, const json & body, std::string m, bool c) : S(s), model(std::move(m)), chat(c) {
        size_t chars = body.contains("tools") ? body["tools"].dump().size() : 0;  // ~4 characters a token until it reports
        if (!chat && body["prompt"].is_string()) chars += body["prompt"].get_ref<const std::string &>().size();
        if (chat && body["messages"].is_array())
            for (const auto & msg : body["messages"]) {
                if (!msg.is_object() || !msg.contains("content")) continue;
                const json & ct = msg["content"];
                if (ct.is_string()) chars += ct.get_ref<const std::string &>().size();
                if (ct.is_array())
                    for (const auto & part : ct)
                        if (part.is_object() && part.contains("text") && part["text"].is_string())
                            chars += part["text"].get_ref<const std::string &>().size();
            }
        if (body.contains("temperature") && body["temperature"].is_number()) temp = body["temperature"].get<float>();
        {
            std::lock_guard<std::mutex> lk(S.stats_mu);
            S.forwarded  = model;
            S.live_model = model;
        }
        S.live_gen       = 0;
        S.live_prompt    = (int) std::min<size_t>(chars / 4, 1u << 30);
        S.live_reading   = false;  // the router does not say how far it is
        S.live_start_ms  = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        S.live_active++;
        S.live_busy = true;
    }
    Forwarded(const Forwarded &)             = delete;
    Forwarded & operator=(const Forwarded &) = delete;

    void take(const json & j) {  // one event, or the whole answer
        if (j.contains("timings") && j["timings"].is_object()) timings = j["timings"];
        if (!j.contains("choices") || !j["choices"].is_array() || j["choices"].empty()) return;
        const json & c = j["choices"][0];
        if (c.contains("finish_reason") && c["finish_reason"].is_string()) finish = c["finish_reason"].get<std::string>();
        bool wrote = c.contains("text") && c["text"].is_string() && !c["text"].get_ref<const std::string &>().empty();
        if (c.contains("delta") && c["delta"].is_object())
            for (const char * key : { "content", "reasoning_content", "tool_calls" })
                wrote = wrote || (c["delta"].contains(key) && !c["delta"][key].is_null() && !c["delta"][key].empty() && c["delta"][key] != "");
        if (!wrote) return;
        S.live_gen = ++gen;  // one event a token
        S.live_gen_total++;
    }
    void stream(const char * d, size_t n) {
        for (size_t i = 0; i < n; i++) {
            if (d[i] != '\n') {
                line += d[i];
                continue;
            }
            if (line.rfind("data: {", 0) == 0) {
                const json j = json::parse(line.begin() + 6, line.end(), nullptr, false);
                if (!j.is_discarded()) take(j);
            }
            line.clear();
        }
    }
    ~Forwarded() {
        if (--S.live_active == 0) S.live_busy = false;
        S.last_used = std::chrono::steady_clock::now();
        const auto now = std::chrono::system_clock::now();
        const auto num = [&](const char * k) { return timings.is_object() && timings.contains(k) && timings[k].is_number() ? timings[k].get<double>() : 0.0; };
        if (timings.is_object()) {
            const int    read = (int) num("prompt_n"), reused = (int) num("cache_n");
            const double t_prompt = num("prompt_ms") / 1e3, t_gen = num("predicted_ms") / 1e3;
            const auto   t0 = now - std::chrono::duration_cast<std::chrono::system_clock::duration>(std::chrono::duration<double>(t_prompt + t_gen));
            const json   out = { { "t", (double) std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() / 1e3 },
                                 { "model", model }, { "kind", chat ? "chat" : "completion" }, { "forwarded", true },
                                 { "prompt_tokens", read + reused }, { "reused_tokens", reused }, { "cached_prefix", reused },
                                 { "prefill_s", t_prompt }, { "gen_tokens", (int) num("predicted_n") }, { "decode_s", t_gen },
                                 { "finish", finish },
                                 { "idle_before_s", S.last_end.time_since_epoch().count() == 0 ? -1.0 : std::chrono::duration<double>(t0 - S.last_end).count() },
                                 { "temp", temp }, { "spec", json::object() } };
            {
                std::lock_guard<std::mutex> lk(S.stats_mu);
                S.recent.push_back(out);
                while (S.recent.size() > 3000) S.recent.pop_front();
            }
            if (FILE * f = S.timing_log.empty() ? nullptr : fopen(S.timing_log.c_str(), "ab")) {
                const std::string l = out.dump() + "\n";
                fwrite(l.data(), 1, l.size(), f);
                fclose(f);
            }
        }
        S.last_end = now;
    }
};

// the tokenizer and chat templates of an entry (llama.cpp, vocab only)
bool load_vocab(Entry & e, const std::string & tmpl_file, std::string & err) {
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only         = true;
    e.vocab_model         = llama_model_load_from_file(e.path.c_str(), mp);
    if (!e.vocab_model) {
        // an architecture this llama.cpp does not know (DeepSeek V4.1): a vocab.gguf next to the model holds its
        // metadata under a known architecture name, no tensors
        const std::string side = (std::filesystem::path(e.path).parent_path() / "vocab.gguf").string();
        std::error_code   ec;
        if (std::filesystem::exists(side, ec)) e.vocab_model = llama_model_load_from_file(side.c_str(), mp);
        if (e.vocab_model) fprintf(stderr, "%s: vocabulary and chat template from %s\n", e.alias.c_str(), side.c_str());
    }
    if (!e.vocab_model) {
        err = "cannot load the vocabulary from " + e.path;
        return false;
    }
    e.vocab = llama_model_get_vocab(e.vocab_model);
    const std::string own  = e.chat_template.empty() ? tmpl_file : e.chat_template == "model" ? "" : e.chat_template;
    std::string       tmpl = own.empty() ? "" : read_file(own);
    // a template is written for one tokenizer: when none of its <|...|> markers is a single special token in this
    // vocabulary (the Qwen template's <|im_start|> on GLM), it belongs to another model family and this model keeps
    // its own (some markers, like <|think_off|>, are plain text even for the model the template is for)
    bool any = false, seen = false;
    for (size_t a = tmpl.find("<|"); !tmpl.empty() && !any && a != std::string::npos; a = tmpl.find("<|", a + 2)) {
        const size_t b = tmpl.find("|>", a + 2);
        if (b == std::string::npos || b - a > 40) continue;
        const std::string mark = tmpl.substr(a, b + 2 - a);
        if (mark.find_first_of(" {}'\"\n") != std::string::npos) continue;
        seen = true;
        any  = common_tokenize(e.vocab, mark, false, true).size() == 1;
    }
    if (seen && !any) {
        fprintf(stderr, "%s: the chat template's special tokens are not in its vocabulary; using the model's own template\n",
                e.alias.c_str());
        tmpl.clear();
    }
    e.tmpls = common_chat_templates_init(e.vocab_model, tmpl);
    return true;
}

// the model list file: dirs the Models page last used and the models added from it; caller holds jobs_mu
void save_models(Server & S) {
    if (S.models_file.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(S.models_file).parent_path(), ec);
    std::ofstream f(S.models_file, std::ios::binary | std::ios::trunc);
    f << S.models_cfg.dump(2);
}

// adds a model while serving: its vocabulary first, then the entry under an exclusive turn (requests read entries
// without a lock, so entries has room reserved and only grows); listed in the model file
bool add_entry(Server & S, const std::string & alias, const std::string & path, const std::string & res, std::string & err,
               const std::string & mmproj = "") {
    Entry e;
    e.alias  = alias;
    e.path   = path;
    e.res    = res;
    e.mmproj = mmproj;
    if (!load_vocab(e, S.tmpl_file, err)) return false;
    {
        Turn turn(S, true);
        if (std::any_of(S.entries.begin(), S.entries.end(), [&](const Entry & x) { return x.alias == alias; })) {
            err = "a model named " + alias + " exists already";
            return false;
        }
        if (S.entries.size() >= S.entries.capacity()) {
            err = "too many models";
            return false;
        }
        S.entries.push_back(std::move(e));
    }
    std::lock_guard<std::mutex> lk(S.jobs_mu);
    if (!S.models_cfg["models"].is_array()) S.models_cfg["models"] = json::array();
    json m = { { "alias", alias }, { "path", path }, { "res", res } };
    if (!mmproj.empty()) m["mmproj"] = mmproj;
    S.models_cfg["models"].push_back(m);
    if (S.models_cfg.contains("removed") && S.models_cfg["removed"].is_array()) {  // added again: no longer removed
        json & rm = S.models_cfg["removed"];
        for (size_t k = 0; k < rm.size(); k++)
            if (rm[k] == alias) rm.erase(k--);
    }
    save_models(S);
    fprintf(stderr, "model added: %s (%s)\n", alias.c_str(), path.c_str());
    return true;
}

double now_s();

void ModelJob::finish(const std::string & st, const std::string & e, const json & r) {
    std::lock_guard<std::mutex> lk(mu);
    status = st;
    error  = e;
    result = r;
    ended  = now_s();
}

json job_json(const ModelJob & j) {
    json o;
    {
        std::lock_guard<std::mutex> lk(j.mu);
        o = { { "id", j.id }, { "kind", j.kind }, { "title", j.title }, { "status", j.status }, { "error", j.error },
              { "started", j.started }, { "ended", j.ended }, { "result", j.result } };
    }
    if (j.kind == "pull") {
        std::error_code ec;
        uint64_t        have = 0;
        for (auto it = std::filesystem::recursive_directory_iterator(j.dir, ec); !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec))
            if (it->is_regular_file(ec)) have += it->file_size(ec);
        o["bytes"] = have;
        o["total"] = j.total;
    } else {
        o["done_n"]  = j.done_n.load();
        o["total_n"] = j.total_n.load();
    }
    // the last lines of the output
    std::ifstream f(j.log, std::ios::binary);
    if (f) {
        f.seekg(0, std::ios::end);
        const std::streamoff n = f.tellg(), take = std::min<std::streamoff>(n, 4000);
        std::string tail((size_t) take, '\0');
        f.seekg(n - take);
        f.read(tail.data(), take);
        for (char & c : tail) if (c == '\r') c = '\n';
        o["log"] = tail;
    }
    return o;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

json to_nl(const common_json & j) {
    return json::parse(j.dump());
}

struct Result {
    std::string     spec;  // speculative decoding summary (log)
    json            stats = json::object();  // numbers for the timing log
    common_chat_msg msg;   // chat requests
    std::string     text;  // completion requests
    std::string     finish = "stop";
    int             n_prompt = 0, n_gen = 0, n_reused = 0, slot = 0;
    int             side_swap = 0;
    int             ck_rewind = 0;  // > 0: the prompt was read from the recurrent checkpoint at this token
    std::string     prompt_top;     // E8_LOG_RAW: the top logits after the prompt ("id:logit ...")
    int             n_lcp = 0;      // the longest prefix of this prompt the server held (slot state, checkpoint or parked
                                    // side sequence): lcp - reused tokens were cached but read again (a real cache miss)
    int             n_tool = 0;     // tokens generated inside <tool_call> blocks (at --tool-temp)  // side sequence: 1 = parked the conversation, 2 = resumed the parked one
    double          t_prompt = 0, t_gen = 0;
    int             n_images = 0;              // images in the prompt (encoded now or reused from a cached prefix)
    json            images = json::array();    // the ones encoded for this request: size, tokens, time, where
};

// Runs one request: chat (body has "messages") or completion ("prompt"). `on_delta` (streaming) receives OpenAI delta
// objects as the output grows (chat: {content, reasoning_content, tool_calls}; completion: {text}) and returns false
// when the client is gone, which stops generation (as does `cancelled`).
// E8_LANE_LOG=1: a line per draft and per verify (ms since start, slot(s), duration), to see how the lanes overlap
double lane_ms() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
const bool kLaneLog = std::getenv("E8_LANE_LOG") != nullptr;
// how long a lane waits for the rest of a group (E8_GROUP_WAIT_MS)
const int kGroupWaitMs = std::getenv("E8_GROUP_WAIT_MS") ? std::atoi(std::getenv("E8_GROUP_WAIT_MS")) : 250;

// One verify (the verify lane, holding the model): the pending drafts of `group` (all groups when -1) verified together,
// then each request's acceptance and commit.
void run_round(Server & S, int group = -1) {
    std::vector<Server::Job *> jobs;
    {  // the pending jobs (of `group`, unless -1), in order, as many as one verify holds (the rest wait for the next)
        std::lock_guard<std::mutex> lk(S.mu);
        const int cap = S.q35 ? S.q35->max_multi() : 1 << 30;
        int       n   = 0;
        for (size_t i = 0; i < S.pending.size();) {
            Server::Job * j = S.pending[i];
            const int     t = (int) j->dec->cycle_tokens().size();
            if (group >= 0 && j->group != group) {
                i++;
                continue;
            }
            if (!jobs.empty() && n + t > cap) break;
            n += t;
            jobs.push_back(j);
            S.pending.erase(S.pending.begin() + (long) i);
        }
    }
    if (jobs.empty()) return;
    {
        int vk = jobs[0]->dec->verify_topk();  // one row width for all (full logits when they differ)
        for (auto * j : jobs) {
            if (j->dec->verify_topk() != vk) vk = 0;
        }
        const int64_t                nv = S.q35->n_vocab();
        std::vector<model::MultiSeq> seqs;
        int                          N = 0;
        for (auto * j : jobs) {
            const auto & t = j->dec->cycle_tokens();
            seqs.push_back({ j->slot, t.data(), (int) t.size() });
            N += (int) t.size();
        }
        std::vector<float>   lg((size_t) N * (size_t) (vk > 0 ? vk : nv));
        std::vector<int32_t> ids(vk > 0 ? (size_t) N * (size_t) vk : 0);
        std::string          e;
        const auto           t0 = std::chrono::steady_clock::now();
        const double t_start = lane_ms();
        const bool ok = S.q35->eval_multi(seqs, vk, lg.data(), vk > 0 ? ids.data() : nullptr, e);
        const double tv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (kLaneLog) {
            std::string sl;
            for (auto * j : jobs) sl += std::to_string(j->slot) + ":" + std::to_string(j->dec->cycle_tokens().size()) + " ";
            fprintf(stderr, "lane %9.0f verify [%s] %.0f ms\n", t_start, sl.c_str(), tv);
        }
        int off = 0;
        for (auto * j : jobs) {
            const int n = (int) j->dec->cycle_tokens().size();
            if (!ok) {
                j->ok  = false;
                j->err = e;
                continue;
            }
            j->ok = j->dec->finish_cycle(j->slot, lg.data() + (size_t) off * (size_t) (vk > 0 ? vk : nv),
                                         vk > 0 ? ids.data() + (size_t) off * (size_t) vk : nullptr, tv / (double) jobs.size(),
                                         *j->out, j->err);
            if (!j->ok) S.q35->commit_seq(j->slot, 0, e);  // leave nothing uncommitted
            off += n;
        }
    }
    {
        std::lock_guard<std::mutex> lk(S.mu);
        for (auto * j : jobs) j->done = true;
    }
    S.cv.notify_all();
}

// whether a request's model name names `alias`; names from before the rename (...-eightfer for ...-shoehorn) still do
bool names_alias(const std::string & alias, const std::string & want) {
    if (want == alias) return true;
    const std::string old = "-eightfer", now = "-shoehorn";
    return want.size() > old.size() && want.compare(want.size() - old.size(), old.size(), old) == 0 &&
           want.substr(0, want.size() - old.size()) + now == alias;
}

// ---- images in chat messages (vision)
// An image is a run of placeholder tokens in the prompt, one per image embedding. Their ids come from a hash of the
// image's pixels, so prompt reuse, which compares token ids, only reuses a prefix whose images are the same. The embeddings are computed when the run is read (not when reused).
struct ImgSpan {
    size_t             start = 0;  // first placeholder in the prompt
    int                n = 0, npos = 0;  // embeddings; rotary positions the image takes (M-RoPE: max(h, w))
    mtmd_input_chunk * chunk = nullptr;
    const mtmd_bitmap * bm   = nullptr;  // its decoded pixels (owned by the request; sent to a remote encoder)
};
struct ImgSpans {
    std::vector<ImgSpan> v;
    ~ImgSpans() { for (auto & x : v) mtmd_input_chunk_free(x.chunk); }
    // the model's rope shift at prompt position p (images wholly before it)
    int shift_at(size_t p) const {
        int s = 0;
        for (const auto & x : v) if (x.start + (size_t) x.n <= p) s += x.n - x.npos;
        return s;
    }
};

bool b64_decode(const std::string & in, std::vector<unsigned char> & out) {
    static int8_t t[256];
    static bool   init = false;
    if (!init) {
        std::fill(t, t + 256, (int8_t) -1);
        const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) t[(unsigned char) a[i]] = (int8_t) i;
        t[(unsigned char) '-'] = 62;  // base64url
        t[(unsigned char) '_'] = 63;
        init = true;
    }
    out.clear();
    out.reserve(in.size() * 3 / 4);
    int acc = 0, bits = 0;
    for (unsigned char c : in) {
        if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        if (t[c] < 0) return false;
        acc = (acc << 6) | t[c];
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((unsigned char) ((acc >> bits) & 0xFF));
        }
    }
    return !out.empty();
}

// GPU fit profiles (docs/LINUX-PLAN.md, Phase 4): what the 27B pack should look like on this GPU, from its total VRAM
// (24 GB+, 16 GB, 12 GB: 3-bit base, 8 GB: 2-bit base).
// The default for --res-gpu-gb follows it (residual in VRAM from 24 GB cards up); the Models page shows it.
struct GpuFit {
    double      vram_gb = 0;
    std::string profile, base, residual;
    bool        res_in_vram = false;
};
static GpuFit gpu_fit() {
    GpuFit f;
    if (ggml_backend_dev_t g = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(g, &fr, &tot);
        f.vram_gb = tot / 1e9;
    }
    if (f.vram_gb >= 22) {
        f = { f.vram_gb, "24 GB+", "iq4_xs", "q4_K, part or all of it in VRAM (--res-gpu-gb auto)", true };
    } else if (f.vram_gb >= 15) {
        f = { f.vram_gb, "16 GB", "iq4_xs", "q4_K or q3_K, streamed from RAM", false };
    } else if (f.vram_gb >= 11) {
        f = { f.vram_gb, "12 GB", "iq3_xxs (a 3-bit base: KLD 0.0048 against Q8, ~60% of the 16 GB speed)", "q4_K, streamed from RAM", false };
    } else if (f.vram_gb >= 7) {  // 8 GB cards report a little under 8
        f = { f.vram_gb, "8 GB", "iq2_xxs (a 2-bit base, 6.9 GB: KLD 0.0093 against Q8, ~60% of the 16 GB speed; keep the context small)",
              "q4_K, streamed from RAM (32 GB of RAM)", false };
    } else {
        f.profile = f.vram_gb > 0 ? "under 8 GB: the 27B does not fit" : "no GPU";
    }
    return f;
}

// VRAM the encoder needs beyond its weights (activations of a large image)
constexpr double kEncoderComputeGb = 1.0;

// Encodes images with a GPU encoder that lives only for this call, in VRAM the model lends (NemoChonk fills the card). The
// embeddings of each image, or false: nothing encoded, the caller goes on with the encoder it has.
bool encode_lent(Entry & e, model::VramLender & lender, const std::vector<const ImgSpan *> & v, int64_t n_embd,
                 std::vector<std::vector<float>> & out, std::string & why) {
    std::error_code ec;
    const double    need = std::filesystem::file_size(e.mmproj, ec) / 1e9 + kEncoderComputeGb + 0.3;
    if (ec || !lender.lend((size_t) (need * 1e9), why)) return false;
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu         = true;
    cp.print_timings   = false;
    cp.warmup          = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    mtmd_context * mc  = mtmd_init_from_file(e.mmproj.c_str(), e.vocab_model, cp);
    bool           ok  = mc != nullptr;
    out.clear();
    for (size_t i = 0; ok && i < v.size(); i++) {
        ok = mtmd_encode_chunk(mc, v[i]->chunk) == 0;
        if (ok) {
            const float * p = mtmd_get_output_embd(mc);
            out.emplace_back(p, p + (size_t) v[i]->n * (size_t) n_embd);
        }
    }
    size_t fr = 0, tot = 0;
    if (ggml_backend_dev_t g = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) ggml_backend_dev_memory(g, &fr, &tot);
    if (mc) mtmd_free(mc);
    if (!ok) {
        out.clear();
        why = "the GPU encoder failed";
    } else {
        fprintf(stderr, "vision encoder: %zu image(s) in lent VRAM, %.2f GB of it left over\n", v.size(), fr / 1e9);
    }
    std::string e2;
    if (!lender.reclaim(e2)) fprintf(stderr, "vision encoder: %s (tried again before the next evaluation)\n", e2.c_str());
    return ok;
}

// the encoder of entry e (created on first use)
mtmd_context * entry_mtmd(Entry & e, std::string & err) {
    if (e.mtmd) return e.mtmd;
    if (e.mmproj.empty()) {
        err = "this model has no vision encoder (set \"mmproj\" for it in the models list, or serve --mmproj FILE)";
        return nullptr;
    }
    // On the GPU when the encoder fits in the free VRAM with room for its compute buffers (24 GB+ cards: the
    // residual's auto budget leaves it that room, see serve); otherwise on the CPU (2-5 s per image), as on 16 GB
    std::error_code ec;
    const double    need = std::filesystem::file_size(e.mmproj, ec) / 1e9 + kEncoderComputeGb;
    size_t          fr = 0, tot = 0;
    if (ggml_backend_dev_t g = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) ggml_backend_dev_memory(g, &fr, &tot);
    mtmd_context_params cp = mtmd_context_params_default();
    // (ggml aborts when a buffer does not fit, so the free-VRAM check always applies). SHOEHORN_ENCODER=gpu / cpu:
    // any card when the encoder fits / never (tests)
    const std::string force = std::getenv("SHOEHORN_ENCODER") ? std::getenv("SHOEHORN_ENCODER") : "";
    cp.use_gpu = !ec && force != "cpu" && (force == "gpu" || gpu_fit().res_in_vram) && fr / 1e9 >= need + 0.5;
    cp.print_timings       = false;
    e.mtmd                 = mtmd_init_from_file(e.mmproj.c_str(), e.vocab_model, cp);
    e.mtmd_gpu             = cp.use_gpu && e.mtmd;
    if (!e.mtmd || !mtmd_support_vision(e.mtmd)) {
        err = "cannot load the vision encoder " + e.mmproj;
        if (e.mtmd) mtmd_free(e.mtmd);
        e.mtmd = nullptr;
        return nullptr;
    }
    fprintf(stderr, "vision encoder loaded (%s, %.1f GB VRAM free): %s\n", e.mtmd_gpu ? "GPU" : "CPU", fr / 1e9, e.mmproj.c_str());
    return e.mtmd;
}

// An http(s) image: fetched with curl (as the Models page's downloads), at most kImageMaxBytes in kImageTimeoutS
constexpr long kImageMaxBytes = 20 * 1000 * 1000, kImageTimeoutS = 20;
#if defined(_WIN32)
static constexpr const char * kCurlExe = "curl.exe";  // Windows 10+ ships it in System32
#else
static constexpr const char * kCurlExe = "curl";
#endif
bool fetch_image(const std::string & url, std::vector<unsigned char> & out, std::string & err) {
    static std::atomic<int> seq{ 0 };
    const auto tmp = std::filesystem::temp_directory_path() /
                     ("shoehorn-img-" + std::to_string(sys::self_pid()) + "-" + std::to_string(seq++));
    const std::string body = tmp.string() + ".bin", log = tmp.string() + ".log";
    const std::atomic<bool> never{ false };
    std::string             perr;
    const int rc = sys::run_process({ kCurlExe, "-sS", "-L", "--fail", "-A", "shoehorn/" SHOEHORN_VERSION " (image fetch)", "--max-redirs", "5", "--proto", "=http,https",
                                      "--proto-redir", "=http,https", "--max-time", std::to_string(kImageTimeoutS),
                                      "--max-filesize", std::to_string(kImageMaxBytes), "-o", body, url },
                                    log, never, perr);
    std::error_code ec;
    if (rc == 0) {
        const auto sz = std::filesystem::file_size(body, ec);
        if (ec || sz == 0) err = "the image at " + url + " is empty";
        else if (sz > (uintmax_t) kImageMaxBytes) err = "the image at " + url + " is over 20 MB";
        else {
            std::ifstream f(body, std::ios::binary);
            out.assign(std::istreambuf_iterator<char>(f), {});
        }
    } else if (rc == -1) {
        err = "cannot fetch image URLs: " + perr;
    } else {
        std::ifstream f(log, std::ios::binary);
        std::string   msg((std::istreambuf_iterator<char>(f)), {});
        while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r')) msg.pop_back();
        err = "cannot fetch the image at " + url + (rc == 28 ? std::string(": timed out") : rc == 63 ? std::string(": over 20 MB")
                                                   : ": " + (msg.empty() ? "curl exited with " + std::to_string(rc) : msg));
    }
    std::filesystem::remove(body, ec);
    std::filesystem::remove(log, ec);
    return err.empty();
}

// Image parts of chat messages ({"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}, the
// Anthropic-style {"type": "image", "source": {"type": "base64", "data": ...}}, or {"type": "input_image",
// "image_url": "data:..."}; http(s) URLs are fetched) become media markers in place; their bitmaps are returned in
// prompt order.
bool take_images(json & msgs, Entry & e, std::vector<mtmd_bitmap *> & out, std::string & err) {
    if (!msgs.is_array()) return true;
    for (auto & m : msgs) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
        for (auto & part : m["content"]) {
            if (!part.is_object()) continue;
            const std::string type = part.value("type", "");
            std::string       url;
            if (type == "image_url" || type == "input_image") {
                const json & u = part.contains("image_url") ? part["image_url"] : json();
                url = u.is_string() ? u.get<std::string>() : u.is_object() ? u.value("url", "") : "";
            } else if (type == "image" && part.contains("source") && part["source"].is_object()) {
                const json & src = part["source"];
                url = src.value("type", "") == "url" ? src.value("url", "") : "data:;base64," + src.value("data", "");
            } else {
                continue;
            }
            std::vector<unsigned char> bytes;
            if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
                if (!fetch_image(url, bytes, err)) return false;
            } else {
                const size_t comma = url.find(',');
                if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.find(";base64", 0) > comma) {
                    err = "images must be http(s) URLs or data: URLs with base64 content";
                    return false;
                }
                if (!b64_decode(url.substr(comma + 1), bytes)) {
                    err = "an image's base64 data is invalid";
                    return false;
                }
            }
            mtmd_context * mc = entry_mtmd(e, err);
            if (!mc) return false;
            mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(mc, bytes.data(), bytes.size(), false,
                                                                             mtmd_helper_init_opt_default());
            if (!w.bitmap) {
                err = "cannot decode an image (formats: png, jpeg, bmp, gif)";
                return false;
            }
            out.push_back(w.bitmap);
            part = json{ { "type", "media_marker" }, { "text", mtmd_default_marker() } };
        }
    }
    return true;
}

// A remote encoder (`shoehorn encode-server`, docs/VISION.md) encodes one image: the decoded RGB pixels go there,
// n x n_embd float32 come back. Checked against this end's own tokenization (same token count and width), so a
// different encoder or preprocessing never feeds the model wrong embeddings.
constexpr int kRemoteEncoderBackoffS = 60;
bool remote_encode(const Server & S, const ImgSpan & sp, int n_embd, std::vector<float> & out, std::string & why) {
    if (!sp.bm) {
        why = "no pixels";
        return false;
    }
    const uint32_t nx = mtmd_bitmap_get_nx(sp.bm), ny = mtmd_bitmap_get_ny(sp.bm);
    httplib::Client c(S.encoder_url);
    c.set_connection_timeout(2, 0);
    c.set_read_timeout(120, 0);
    c.set_write_timeout(30, 0);
    httplib::Headers hd = { { "X-Width", std::to_string(nx) }, { "X-Height", std::to_string(ny) } };
    if (!S.api_key.empty()) hd.insert({ "Authorization", "Bearer " + S.api_key });
    auto r = c.Post("/encode", hd, (const char *) mtmd_bitmap_get_data(sp.bm), mtmd_bitmap_get_n_bytes(sp.bm),
                    "application/octet-stream");
    if (!r) {
        why = httplib::to_string(r.error());
        return false;
    }
    if (r->status != 200) {
        why = "HTTP " + std::to_string(r->status);
        return false;
    }
    const int n = std::atoi(r->get_header_value("X-Tokens").c_str()), e = std::atoi(r->get_header_value("X-Embd").c_str());
    if (n != sp.n || e != n_embd || r->body.size() != (size_t) n * (size_t) e * sizeof(float)) {
        why = "it returned " + std::to_string(n) + " x " + std::to_string(e) + " embeddings, expected " + std::to_string(sp.n) +
              " x " + std::to_string(n_embd) + " (a different encoder file?)";
        return false;
    }
    out.resize((size_t) n * (size_t) e);
    std::memcpy(out.data(), r->body.data(), r->body.size());
    return true;
}

// most prompt tokens read between checks for a stopped request (~1 s at 2K tok/s, ~8 s at 240 tok/s 400K deep)
constexpr size_t kCancelPiece = 2048;
constexpr int    kThinkGrace  = 512;  // tokens past the reasoning budget allowed to finish the current sentence

bool run_request(Server & S, Turn & turn, const json & body, Result & R, const std::function<bool(const json &)> & on_delta,
                 const std::function<bool()> & cancelled, std::string & err) {
    int idx = 0;  // the entry this request names (the main model when it names none of ours)
    if (body.contains("model") && body["model"].is_string()) {
        for (size_t i = 0; i < S.entries.size(); i++) {
            if (names_alias(S.entries[i].alias, body["model"].get<std::string>())) idx = (int) i;
        }
    }
    if (S.active != idx || !S.model) {
        if (S.model && S.streams > 0) {  // another model: wait until no request is decoding on this one
            turn.wait_for([&] { return S.streams == 0; });
            if (S.active == idx && S.model) goto loaded;
        }
        unload_model(S);
        if (!S.load(idx, err)) return false;
        S.active = idx;
    }
loaded:
    S.vocab = S.entries[(size_t) idx].vocab;
    S.tmpl  = S.entries[(size_t) idx].tmpls.get();
    S.last_used     = std::chrono::steady_clock::now();
    auto &     m    = *S.model;
    model::ImageInput * const ii = dynamic_cast<model::ImageInput *>(S.model.get());  // (the 27B reads images its own way)
    const bool chat = body.contains("messages");
    runtime::SamplerParams sp;
    const auto & dflt    = S.defaults;
    sp.temp              = body.value("temperature", dflt.temp);
    sp.top_p             = body.value("top_p", dflt.top_p);
    sp.top_k             = body.value("top_k", dflt.top_k);
    sp.min_p             = body.value("min_p", dflt.min_p);
    sp.seed              = body.value("seed", (uint64_t) 0);
    sp.presence_penalty  = body.value("presence_penalty", dflt.presence_penalty);
    sp.frequency_penalty = body.value("frequency_penalty", dflt.frequency_penalty);
    int max_tokens = body.value("max_completion_tokens", body.value("max_tokens", chat ? -1 : 16));
    const int max_content_chars = body.value("max_content_chars", 0);
    if (max_content_chars < 0) { err = "max_content_chars must be nonnegative"; return false; }
    std::vector<std::string> stops;
    if (body.contains("stop")) {
        if (body["stop"].is_string()) stops.push_back(body["stop"].get<std::string>());
        else if (body["stop"].is_array())
            for (auto & s : body["stop"]) stops.push_back(s.get<std::string>());
    }

    std::vector<int32_t>      prompt;
    ImgSpans                  imgs;     // images in the prompt (placeholder runs)
    struct Bitmaps {
        std::vector<mtmd_bitmap *> v;
        ~Bitmaps() { for (auto * b : v) mtmd_bitmap_free(b); }
    } bitmaps;
    size_t                    n_head = 0;  // the prompt-reuse checkpoint goes after this many tokens
    common_chat_parser_params pp;
    std::vector<common_chat_tool> req_tools;
    bool                          think_open = false;  // the prompt ends inside an open reasoning block
    int                           req_think_budget = 0;  // this request's reasoning cap from reasoning_effort (0: server default)
    if (!chat) {
        // ---- completion: the prompt as given (a string, or token ids), no template
        const json & pr = body.contains("prompt") ? body["prompt"] : json("");
        if (pr.is_array() && !pr.empty() && pr[0].is_number_integer()) {
            for (auto & t : pr) prompt.push_back(t.get<int32_t>());
        } else {
            const std::string text = pr.is_array() ? (pr.empty() ? std::string() : pr[0].get<std::string>()) : pr.get<std::string>();
            prompt = common_tokenize(S.vocab, text, /*add_special=*/m.add_bos(), /*parse_special=*/true);
        }
        n_head = prompt.empty() ? 0 : prompt.size() - 1;
    } else {
    // ---- template
    common_chat_templates_inputs in;
    json msgs = body.at("messages");
    const bool after_tool = msgs.is_array() && !msgs.empty() && msgs.back().is_object() && msgs.back().value("role", "") == "tool";
    if (S.drop_reasoning && msgs.is_array()) {
        // earlier assistant turns' reasoning: not resent (smaller prompts). Every turn is cut the same way: keeping the
        // latest one whole would change it in the next request, and everything after it would be read again each step
        for (auto & mm : msgs) {
            if (!mm.is_object() || mm.value("role", "") != "assistant") continue;
            // --keep-reasoning-tail N: keep the end of each earlier reasoning (where the model states its next move),
            // so a tool loop does not lose its plan every step. The cut depends only on the text: the same message
            // renders the same way in every later request, so the prompt stays a cacheable prefix.
            std::string tail;
            if (S.keep_reasoning_tail > 0) {
                for (const char * k : { "reasoning_content", "reasoning" }) {
                    if (tail.empty() && mm.contains(k) && mm[k].is_string()) tail = mm[k].get<std::string>();
                }
                if (tail.size() > (size_t) S.keep_reasoning_tail) {
                    size_t from = tail.size() - (size_t) S.keep_reasoning_tail;
                    while (from < tail.size() && ((unsigned char) tail[from] & 0xC0) == 0x80) from++;  // UTF-8 boundary
                    const size_t nl = tail.find('\n', from);
                    const size_t dot = tail.find(". ", from);
                    const size_t cut = std::min(nl == std::string::npos ? tail.size() : nl + 1,
                                                dot == std::string::npos ? tail.size() : dot + 2);
                    if (cut < tail.size()) from = cut;  // start at a line or sentence
                    tail = "…" + tail.substr(from);
                }
            }
            mm.erase("reasoning_content");
            mm.erase("reasoning");
            if (!tail.empty()) mm["reasoning_content"] = tail;
            if (mm.contains("content") && mm["content"].is_string()) {
                std::string c = mm["content"].get<std::string>();
                for (size_t a; (a = c.find("<think>")) != std::string::npos;) {
                    const size_t b = c.find("</think>", a);
                    c.erase(a, b == std::string::npos ? std::string::npos : b + 8 - a);
                }
                while (!c.empty() && (c.front() == '\n' || c.front() == ' ')) c.erase(0, 1);
                mm["content"] = c;
            }
        }
    }
    // ... unless a tool result since the last assistant message reports trouble (then the model should reason about it)
    bool tool_trouble = false;
    if (after_tool) {
        static const char * const kTrouble[] = { "Traceback", "Error", "error:", "ERROR", "FAIL", "Failed", "failed",
                                                 "Exception", "exception", "assert", "not found", "No such file",
                                                 "denied", "exit code", "Exit code", "non-zero", "SyntaxError" };
        for (size_t i = msgs.size(); i-- > 0 && msgs[i].is_object() && msgs[i].value("role", "") == "tool";) {
            const json & c  = msgs[i].contains("content") ? msgs[i]["content"] : json();
            const std::string s = c.is_string() ? c.get<std::string>() : c.dump();
            for (const char * k : kTrouble) tool_trouble = tool_trouble || s.find(k) != std::string::npos;
        }
    }
    if (!take_images(msgs, S.entries[(size_t) idx], bitmaps.v, err)) return false;
    if (!bitmaps.v.empty() && !S.q35 && !ii) {
        err = "this model does not take images";
        return false;
    }
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(msgs.dump()));
    if (body.contains("tools") && !body["tools"].is_null()) {
        in.tools = common_chat_tools_parse_oaicompat(common_json::parse(body["tools"].dump()));
        if (const char * dir = std::getenv("E8_LOG_RAW")) {  // debugging: the tool schemas (not the messages)
            if (FILE * ft = fopen((std::string(dir) + "/tools.json").c_str(), "wb")) {
                json meta = { { "tools", body["tools"] } };
                if (body.contains("chat_template_kwargs")) meta["chat_template_kwargs"] = body["chat_template_kwargs"];
                if (body.contains("reasoning_effort")) meta["reasoning_effort"] = body["reasoning_effort"];
                const std::string s = meta.dump(1);
                fwrite(s.data(), 1, s.size(), ft);
                fclose(ft);
            }
        }
    }
    if (body.contains("tool_choice") && body["tool_choice"].is_string()) {
        in.tool_choice = common_chat_tool_choice_parse_oaicompat(body["tool_choice"].get<std::string>());
    }
    in.parallel_tool_calls   = body.value("parallel_tool_calls", true);  // several independent calls in one reply
    in.add_generation_prompt = true;
    in.use_jinja             = true;
    in.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        for (auto & [k, v] : body["chat_template_kwargs"].items()) in.chat_template_kwargs[k] = v.dump();
    }
    // The Qwen 3.x template adds a reasoning-effort sentence to the system prompt while thinking is on, except
    // for "medium" (its default is "xhigh"). Thinking toggles between agent steps, so any sentence there would
    // change the prompt 3 tokens in and void the prefix cache: always "medium" (no sentence); the reasoning budget
    // enforces the requested effort instead.
    // A model trained on effort levels of its own ("pass_effort") gets the real one, wherever the request carries it. The
    // sentence stays the same when thinking toggles: the conversation part is always rendered with thinking on (below).
    std::string effort = body.contains("reasoning_effort") && body["reasoning_effort"].is_string() ? body["reasoning_effort"].get<std::string>() : "";
    if (S.entries[(size_t) idx].pass_effort) {
        if (const auto ke = in.chat_template_kwargs.find("reasoning_effort"); ke != in.chat_template_kwargs.end()) {
            const json v = json::parse(ke->second, nullptr, false);
            if (effort.empty() && v.is_string()) effort = v.get<std::string>();
            in.chat_template_kwargs.erase(ke);
        }
        if (!effort.empty() && effort != "none" && effort != "off") in.chat_template_kwargs["reasoning_effort"] = json(effort).dump();
    } else {
        in.chat_template_kwargs["reasoning_effort"] = "\"medium\"";
    }
    auto et = in.chat_template_kwargs.find("enable_thinking");
    if (et != in.chat_template_kwargs.end()) in.enable_thinking = et->second == "true";
    // a client that sets enable_thinking itself, or think_after_tool, decides; otherwise the server default applies
    const bool think_after_tool = et != in.chat_template_kwargs.end() ? in.enable_thinking
                                                                       : body.value("think_after_tool", S.think_after_tool);
    if (after_tool && !tool_trouble && !think_after_tool) {
        // the turn after a tool result: act on it without a reasoning pass (agent loops)
        in.enable_thinking                        = false;
        in.chat_template_kwargs["enable_thinking"] = "false";
    }
    if (body.contains("thinking") && body["thinking"].is_object() && body["thinking"].value("type", "") == "disabled") {
        // DeepSeek / Anthropic-style switch: no reasoning block
        in.enable_thinking                        = false;
        in.chat_template_kwargs["enable_thinking"] = "false";
    }
    if (!effort.empty()) {
        // "none"/"off" turns thinking off; low / medium / high cap the reasoning at 4K / 32K / 64K tokens (the
        // Qwen templates ignore an effort kwarg, so the budget is what makes the setting mean something). Agent
        // steps at medium (dsh's default) ran into 8K mid-plan; xhigh is the model's native default, and the model
        // card recommends far more reasoning than 32K for complex work, so xhigh gets 64K here.
        const std::string & re = effort;
        if (re == "none" || re == "off") {
            in.enable_thinking                        = false;
            in.chat_template_kwargs["enable_thinking"] = "false";
        } else {
            // not passed to the template (but see pass_effort above): Qwen templates add an effort sentence to the system prompt only while
            // thinking is on, so the prompt (and the prefix cache) would change whenever thinking toggles between
            // agent steps. The budget below enforces the effort instead.
            if (re == "minimal" || re == "low") req_think_budget = 4096;
            else if (re == "medium") req_think_budget = 32768;
            else if (re == "high" || re == "xhigh" || re == "max") req_think_budget = 65536;
        }
    }
    const common_chat_params cp = common_chat_templates_apply(S.tmpl, in);
    req_tools                   = in.tools;
    {
        const size_t tp = cp.prompt.rfind("<think>");
        think_open      = tp != std::string::npos && tp + 12 >= cp.prompt.size() &&
                     cp.prompt.find("</think>", tp) == std::string::npos;
    }

    pp                  = common_chat_parser_params(cp);
    pp.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    pp.parse_tool_calls = true;
    if (!cp.parser.empty()) pp.parser.load(cp.parser);

    stops.insert(stops.end(), cp.additional_stops.begin(), cp.additional_stops.end());

    // The checkpoint goes before the generation prompt ("<|im_start|>assistant\n<think>\n"): the next turn re-renders
    // the assistant turn differently, but the conversation before it stays a prefix. The conversation part is always
    // rendered with thinking on: the template's system prompt differs with thinking off (its tool-call example has no
    // <think> block), and thinking toggles between agent steps (think_after_tool), which voided the prefix cache 4K
    // tokens in. Only the generation prompt follows this step's setting.
    std::string head = cp.prompt, tail;
    auto split = [](const common_chat_params & c, std::string & h, std::string & t) {
        h = c.prompt;
        t.clear();
        if (!c.generation_prompt.empty() && h.size() > c.generation_prompt.size() &&
            h.compare(h.size() - c.generation_prompt.size(), std::string::npos, c.generation_prompt) == 0) {
            t = c.generation_prompt;
            h.resize(h.size() - t.size());
            return true;
        }
        return false;
    };
    if (split(cp, head, tail) && !in.enable_thinking) {
        auto in_on                                = in;
        in_on.enable_thinking                     = true;
        in_on.chat_template_kwargs["enable_thinking"] = "true";
        std::string h_on, t_on;
        if (split(common_chat_templates_apply(S.tmpl, in_on), h_on, t_on)) head = h_on;
    }
    if (bitmaps.v.empty()) {
        prompt = common_tokenize(S.vocab, head, /*add_special=*/m.add_bos(), /*parse_special=*/true);
    } else {
        // the encoder's tokenizer splits the text at the media markers; an image becomes a run of placeholders
        mtmd_context *      mc = S.entries[(size_t) idx].mtmd;
        mtmd_input_chunks * ch = mtmd_input_chunks_init();
        mtmd_input_text     tx{ head.c_str(), head.size(), m.add_bos(), true };
        const int32_t       rc = mtmd_tokenize(mc, ch, &tx, (const mtmd_bitmap **) bitmaps.v.data(), bitmaps.v.size());
        if (rc != 0) {
            mtmd_input_chunks_free(ch);
            err = rc == 1 ? "the number of images does not match the prompt's image markers" : "cannot preprocess an image";
            return false;
        }
        // placeholder alphabet: the tokenizer's unused tokens when it has enough, else every token (ids only
        // compared; the model reads the embeddings, never these ids)
        static std::map<const llama_vocab *, std::vector<int32_t>> alphabets;
        auto & alpha = alphabets[S.vocab];
        if (alpha.empty()) {
            const int32_t nt = std::min<int32_t>(llama_vocab_n_tokens(S.vocab), (int32_t) m.n_vocab());
            for (int32_t t = 0; t < nt; t++) {
                if (llama_vocab_get_attr(S.vocab, t) & LLAMA_TOKEN_ATTR_UNUSED) alpha.push_back(t);
            }
            if (alpha.size() < 256) {
                alpha.clear();
                for (int32_t t = 0; t < nt; t++) alpha.push_back(t);
            }
        }
        for (size_t c = 0; c < mtmd_input_chunks_size(ch); c++) {
            const mtmd_input_chunk * k = mtmd_input_chunks_get(ch, c);
            if (mtmd_input_chunk_get_type(k) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t              nt = 0;
                const llama_token * t  = mtmd_input_chunk_get_tokens_text(k, &nt);
                prompt.insert(prompt.end(), t, t + nt);
                continue;
            }
            ImgSpan sp;
            sp.start = prompt.size();
            sp.n     = (int) mtmd_input_chunk_get_n_tokens(k);
            sp.npos  = (int) mtmd_input_chunk_get_n_pos(k);
            sp.chunk = mtmd_input_chunk_copy(k);
            // placeholder ids from a hash of the image's pixels (the k-th image chunk is the k-th bitmap)
            const mtmd_bitmap *   bm  = bitmaps.v[imgs.v.size()];
            sp.bm                     = bm;
            const unsigned char * px  = mtmd_bitmap_get_data(bm);
            uint64_t              hsh = 1469598103934665603ull ^ ((uint64_t) mtmd_bitmap_get_nx(bm) << 32 | mtmd_bitmap_get_ny(bm));
            for (size_t q = 0, nb = mtmd_bitmap_get_n_bytes(bm); q < nb; q++) hsh = (hsh ^ px[q]) * 1099511628211ull;
            for (int i = 0; i < sp.n; i++) {
                uint64_t x = hsh + 0x9E3779B97F4A7C15ull * (uint64_t) (i + 1);
                x = (x ^ (x >> 31)) * 0xBF58476D1CE4E5B9ull;
                prompt.push_back(alpha[(size_t) ((x ^ (x >> 29)) % alpha.size())]);
            }
            imgs.v.push_back(sp);
        }
        mtmd_input_chunks_free(ch);
        R.n_images = (int) imgs.v.size();
    }
    n_head = prompt.size();
    if (!tail.empty()) {
        const std::vector<int32_t> t = common_tokenize(S.vocab, tail, false, true);
        prompt.insert(prompt.end(), t.begin(), t.end());
    }
    if (n_head == prompt.size() && n_head > 0) n_head--;  // keep at least one token after the checkpoint
    }

    // ---- prompt, with prefix reuse
    const int ctx_max = S.sm ? S.sm->max_ctx() : m.n_ctx();  // (VRAM slots may differ in size: the biggest)
    if (prompt.empty() || (int) prompt.size() >= ctx_max - 1) {
        err = "prompt of " + std::to_string(prompt.size()) + " tokens does not fit the context (" + std::to_string(ctx_max) + ")";
        return false;
    }
    if (max_tokens < 0 || max_tokens > ctx_max - (int) prompt.size() - 16) max_tokens = ctx_max - (int) prompt.size() - 16;
    // a slot fits this request when the prompt and a little output fit its context
    const bool sized = S.sm && S.sm->vram_slots();
    // a tiny VRAM slot (under 16K tokens, e.g. --slot-ctx 409600,100352,8192) is for side requests only: short new
    // prompts that also ask for a short reply (titles, prompt suggestions: 64 tokens) and would otherwise evict the main
    // conversation's or a subagent's state between their steps; nothing else goes there. A short prompt alone does not
    // make one: a chat's first message is short too, and its reply must not be cut to the tiny slot's size.
    auto       tiny = [&](int s) { return sized && S.sm->slot_ctx(s) < 16384; };
    const bool side = sized && body.value("small_slot", 0.0) == 0.0 && prompt.size() <= 3072 && max_tokens <= 1024;
    auto fits = [&](int s) {
        if (tiny(s) && !side) return false;
        return !sized || S.sm->slot_ctx(s) >= (int) prompt.size() + std::min(std::max(max_tokens, 0), 4096) + 16;
    };
    auto extends = [&](const std::vector<int32_t> & base) {
        return !base.empty() && base.size() < prompt.size() && std::equal(base.begin(), base.end(), prompt.begin());
    };
    auto tok_hash = [](const int32_t * t, size_t n) {  // FNV-1a over the token ids
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < n; i++) {
            h ^= (uint32_t) t[i];
            h *= 1099511628211ull;
        }
        return h;
    };
    // the furthest recurrent checkpoint of a slot that this prompt starts with (-1: none)
    auto best_ck = [&](const Server::Slot & x) {
        int b = -1;
        for (int i = 0; i < (int) x.cks.size(); i++) {
            const size_t n = (size_t) x.cks[(size_t) i].snap.n;
            if (n < prompt.size() && (b < 0 || n > (size_t) x.cks[(size_t) b].snap.n) &&
                x.cks[(size_t) i].hash == tok_hash(prompt.data(), n)) b = i;
        }
        return b;
    };
    // ---- sequence slot: the one whose state or checkpoint this prompt extends furthest, else an empty one, else the
    // least recently used
    const int  n_slots = S.sm ? S.sm->n_slots() : S.generic_slots;
    const bool parking = !S.sm && n_slots > 1;  // generic slots: one request at a time, the others' states parked
    if ((int) S.slots.size() != n_slots) S.slots.assign((size_t) n_slots, Server::Slot{});
    if (parking && S.active_owner != (const void *) &m) {  // a new model: no slot's state is in it
        for (auto & x : S.slots) {
            x.state_tokens.clear();
            x.ck_tokens.clear();
            x.cks.clear();
            std::vector<uint8_t>().swap(x.parked);
            x.parked_owner = nullptr;
        }
        S.active_slot  = 0;
        S.active_owner = &m;
        if (m.n_past() > 0) m.reset();
    }
    auto any_free = [&] {
        if (S.model.get() != &m) return true;
        if (parking) return std::none_of(S.slots.begin(), S.slots.end(), [](const Server::Slot & x) { return x.busy; });
        for (int s = 0; s < (int) S.slots.size(); s++) {
            if (!S.slots[(size_t) s].busy && fits(s)) return true;
        }
        return false;
    };
    if (!any_free()) turn.wait_for(any_free);
    if (S.model.get() != &m || (int) S.slots.size() != n_slots) {
        err = "the model changed while this request waited for a slot";
        return false;
    }
    auto sync_slot = [&](int s) {  // forget tokens of a sequence the model has dropped
        auto & sl = S.slots[(size_t) s];
        if (S.sm && S.sm->slot_epoch(s) != sl.epoch) {
            sl.state_tokens.clear();
            sl.ck_tokens.clear();
            sl.cks.clear();
            sl.epoch = S.sm->slot_epoch(s);
        }
    };
    // a subagent's request ("small_slot": 1, dsh's subagent route) stays in the smallest slot that fits, never
    // resuming from a prefix held in a bigger one (the main conversation's); the main conversation takes the biggest
    const bool want_small = sized && body.value("small_slot", 0.0) != 0.0;
    auto       too_big    = [&](int s) {
        if (!want_small) return false;
        for (int t = 0; t < n_slots; t++) {
            if (fits(t) && S.sm->slot_ctx(t) < S.sm->slot_ctx(s)) return true;
        }
        return false;
    };
    int slot = -1, move_from = -1;
    for (;;) {  // the slot choice; repeated after waiting for a busy slot (see below)
        slot = -1;
        size_t best = 0;
        for (int s = 0; s < n_slots; s++) {
            sync_slot(s);
            const auto & sl  = S.slots[(size_t) s];
            if (sl.busy || too_big(s)) continue;
            const int    np  = S.sm ? S.sm->slot_n_past(s) : !parking || s == S.active_slot ? m.n_past() : sl.parked_n;
            size_t       len = 0;
            if (extends(sl.state_tokens) && (int) sl.state_tokens.size() == np) len = sl.state_tokens.size();
            else if (extends(sl.ck_tokens)) len = sl.ck_tokens.size();
            if (len > best) {
                best = len;
                slot = s;
            }
        }
        // VRAM slots of different sizes: a conversation that outgrew its slot moves to a free one that fits (a VRAM copy
        // of its state, no prompt read again); new conversations take the biggest empty slot that fits: the main
        // conversation gets the big slot and a subagent arriving beside it gets the small one
        move_from = -1;
        if (slot >= 0 && !fits(slot)) {
            int to = -1;
            for (int s = 0; s < n_slots; s++) {
                if (s == slot || S.slots[(size_t) s].busy || !fits(s)) continue;
                if (to < 0 || S.slots[(size_t) s].used < S.slots[(size_t) to].used) to = s;
            }
            if (to >= 0 && !S.slots[(size_t) slot].state_tokens.empty() &&
                (int) S.slots[(size_t) slot].state_tokens.size() == S.sm->slot_n_past(slot)) {
                move_from = slot;
            }
            slot = to;
        }
        auto smaller = [&](int a, int b) {
            return sized && (want_small ? S.sm->slot_ctx(a) < S.sm->slot_ctx(b) : S.sm->slot_ctx(a) > S.sm->slot_ctx(b));
        };
        // a subagent with no state of its own here goes to the smallest slot that fits, evicting whatever was there
        // last (an earlier subagent); while that slot is busy it waits rather than taking the main conversation's
        // a new main conversation (no state here, not a subagent or a side request) takes the biggest slot even when an
        // idle conversation sits in it, so the main agent always gets the big window; short side requests (titles,
        // suggestions) still take an empty or cheap slot below
        if (slot < 0 && sized && !want_small && !side) {
            int s_max = -1;
            for (int s = 0; s < n_slots; s++) {
                if (fits(s) && (s_max < 0 || S.sm->slot_ctx(s) > S.sm->slot_ctx(s_max))) s_max = s;
            }
            if (s_max >= 0 && !S.slots[(size_t) s_max].busy) slot = s_max;
        }
        int wait_small = -1;
        if (slot < 0 && side) {  // a side request with no state here: the tiny slot, waiting for it while busy
            for (int s = 0; s < n_slots; s++) {
                if (!tiny(s) || !fits(s)) continue;
                if (!S.slots[(size_t) s].busy) { slot = s; break; }
                wait_small = s;
            }
            if (slot >= 0) wait_small = -1;
        }
        if (slot < 0 && wait_small < 0 && want_small) {
            int s_min = -1;
            for (int s = 0; s < n_slots; s++) {
                if (fits(s) && (s_min < 0 || S.sm->slot_ctx(s) < S.sm->slot_ctx(s_min))) s_min = s;
            }
            if (s_min >= 0 && !S.slots[(size_t) s_min].busy) slot = s_min;
            else if (s_min >= 0) wait_small = s_min;
        }
        if (slot < 0) {
            for (int s = 0; s < n_slots; s++) {
                const auto & x = S.slots[(size_t) s];
                if (!x.busy && fits(s) && x.state_tokens.empty() && x.ck_tokens.empty() && (slot < 0 || smaller(s, slot))) slot = s;
            }
        }
        // no empty slot: take the free slot that is cheapest to lose (the fewest saved tokens; least recently used on a
        // tie), but never throw away a long conversation's state for this one while another slot that fits is only busy
        // for now: wait for that slot instead (a subagent arriving while a side request holds the small slot would
        // otherwise take the main agent's slot, which then reads its whole prompt again)
        int wait_on = wait_small;
        if (slot < 0 && wait_on < 0) {
            auto cost = [&](int s) { return std::max(S.slots[(size_t) s].state_tokens.size(), S.slots[(size_t) s].ck_tokens.size()); };
            for (int s = 0; s < n_slots; s++) {
                if (S.slots[(size_t) s].busy || !fits(s)) continue;
                if (slot < 0 || cost(s) < cost(slot) || (cost(s) == cost(slot) && S.slots[(size_t) s].used < S.slots[(size_t) slot].used)) slot = s;
            }
            if (sized && slot >= 0 && cost(slot) > std::max<size_t>(4096, prompt.size())) {
                for (int s = 0; s < n_slots; s++) {
                    if (s != slot && S.slots[(size_t) s].busy && fits(s)) wait_on = s;
                }
            }
        }
        if (wait_on >= 0) {
            turn.wait_for([&] { return S.model.get() != &m || !S.slots[(size_t) wait_on].busy; });
            if (S.model.get() != &m || (int) S.slots.size() != n_slots) {
                err = "the model changed while this request waited for a slot";
                return false;
            }
            continue;  // choose again: the slot that was busy is free now
        }
        break;
    }
    if (slot < 0) {
        err = "no free slot fits this prompt";
        return false;
    }
    if (parking && slot != S.active_slot) {  // park the active conversation, bring this one's state back
        const auto t0 = std::chrono::steady_clock::now();
        auto       forget = [](Server::Slot & x) {
            x.state_tokens.clear();
            x.ck_tokens.clear();
            x.cks.clear();
            std::vector<uint8_t>().swap(x.parked);
            x.parked_owner = nullptr;
        };
        if (S.active_slot >= 0 && S.active_slot < n_slots) {
            auto & a = S.slots[(size_t) S.active_slot];
            if (!a.state_tokens.empty() && m.save_seq(a.parked)) {
                a.parked_owner = &m;
                a.parked_n     = m.n_past();
            } else {
                forget(a);
            }
        }
        auto & b = S.slots[(size_t) slot];
        if (!(b.parked_owner == (const void *) &m && !b.parked.empty() && m.load_seq(b.parked))) {
            m.reset();
            b.state_tokens.clear();
            b.ck_tokens.clear();
            b.cks.clear();
        }
        std::vector<uint8_t>().swap(b.parked);
        b.parked_owner = nullptr;
        S.active_slot  = slot;
        fprintf(stderr, "slot %d: state swapped in (%d tokens) in %.0f ms\n", slot, m.n_past(),
                1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::optional<DraftLane> dlane;
    if (S.drafter) dlane.emplace(S);
    if (move_from >= 0) {  // the conversation's state from its old slot into this one
        const auto t0 = std::chrono::steady_clock::now();
        if (!S.sm->select_slot(move_from, err) || !S.sm->move_active(slot, err)) return false;
        auto & a = S.slots[(size_t) move_from];
        auto & b = S.slots[(size_t) slot];
        b.state_tokens = std::move(a.state_tokens);
        b.ck_tokens    = std::move(a.ck_tokens);
        b.cks          = std::move(a.cks);
        a.state_tokens.clear();
        a.ck_tokens.clear();
        a.cks.clear();
        a.epoch = S.sm->slot_epoch(move_from);
        b.epoch = S.sm->slot_epoch(slot);
        fprintf(stderr, "slot %d -> slot %d: conversation moved (%d tokens) in %.0f ms\n", move_from, slot, S.sm->slot_n_past(slot),
                1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    if (S.sm && !S.sm->select_slot(slot, err)) return false;
    sync_slot(slot);
    if (sized && max_tokens > S.sm->slot_ctx(slot) - (int) prompt.size() - 16) max_tokens = S.sm->slot_ctx(slot) - (int) prompt.size() - 16;
    // hold the slot (and keep the model loaded) until this request ends
    struct Hold {
        Server & S;
        int      slot;
        Hold(Server & s, int i) : S(s), slot(i) {
            std::lock_guard<std::mutex> lk(S.mu);
            S.slots[(size_t) slot].busy = true;
            S.streams++;
            if (S.q35) S.q35->pin_slot(slot, true);
        }
        ~Hold() {
            {
                std::lock_guard<std::mutex> lk(S.mu);
                if (slot < (int) S.slots.size()) S.slots[(size_t) slot].busy = false;
                S.streams--;
                if (S.q35) S.q35->pin_slot(slot, false);
            }
            S.cv.notify_all();
        }
    } slot_hold(S, slot);
    auto & SL = S.slots[(size_t) slot];
    SL.used   = ++S.slot_clock;
    // this request's position and context (another request's slot may be the active one between cycles)
    auto my_past = [&] { return S.sm ? S.sm->slot_n_past(slot) : m.n_past(); };
    auto my_ctx  = [&] { return S.sm ? S.sm->slot_ctx(slot) : m.n_ctx(); };
    R.slot    = slot;
    // between decode cycles: let the other requests run a cycle, then continue on this slot
    auto yield = [&]() {
        // holding the draft lane too (a prompt read with a slot drafter): give it up as well, the model first taken
        // back and the lane after it (the order the lanes allow), and park this slot meanwhile, as the drafter drafts
        // on the model's working recurrent state while it holds the lane
        const bool lane = dlane.has_value();
        if (lane) {
            if (S.q35) S.q35->detach();
            dlane.reset();
        }
        turn.release();
        turn.acquire();
        if (lane) dlane.emplace(S);
        S.last_used = std::chrono::steady_clock::now();
        return !S.sm || S.sm->select_slot(slot, err);
    };

    // ---- side sequence (one slot): park the active sequence for a request that does not continue it, swap back for
    // one that continues the parked sequence
    if (S.q35 && S.q35->has_side() && n_slots == 1) {
        if (S.q35->side_epoch() != S.park.epoch) {  // dropped (KV pool full)
            S.park.state_tokens.clear();
            S.park.ck_tokens.clear();
            S.park.cks.clear();
            S.park.epoch = S.q35->side_epoch();
        }
        auto reuse = [&](const Server::Slot & x, int np) -> size_t {
            if (extends(x.state_tokens) && (int) x.state_tokens.size() == np) return x.state_tokens.size();
            if (extends(x.ck_tokens)) return x.ck_tokens.size();
            // a prompt that changed in the middle (pruned tool output) still continues the sequence when a recurrent
            // checkpoint covers a good part of it: rewinding beats parking it and reading everything again
            const int b = best_ck(x);
            if (b >= 0 && (size_t) x.cks[(size_t) b].snap.n * 4 >= prompt.size()) return (size_t) x.cks[(size_t) b].snap.n;
            return 0;
        };
        constexpr size_t kSideMin = 2048;  // an active sequence worth keeping
        const size_t     ra = reuse(SL, m.n_past()), rp = reuse(S.park, S.q35->side_n_past());
        const size_t     ka = std::max(SL.state_tokens.size(), SL.ck_tokens.size());
        const bool       back = rp > ra, fresh = !back && ra == 0 && ka >= kSideMin;
        if (back || fresh) {
            const auto ts = std::chrono::steady_clock::now();
            if (fresh) {  // the new request starts on an empty sequence: forget the parked one
                S.q35->drop_side();
                S.park.state_tokens.clear();
                S.park.ck_tokens.clear();
                S.park.cks.clear();
            }
            if (!S.q35->swap_side(err)) {
                SL.state_tokens.clear();
                SL.ck_tokens.clear();
                SL.cks.clear();
                return false;
            }
            std::swap(SL.state_tokens, S.park.state_tokens);
            std::swap(SL.ck_tokens, S.park.ck_tokens);
            std::swap(SL.cks, S.park.cks);
            SL.epoch     = S.sm->slot_epoch(0);
            S.park.epoch = S.q35->side_epoch();
            fprintf(stderr, "side sequence: %s (%zu tokens parked, %.0f ms)\n",
                    back ? "resumed the parked sequence" : "parked the conversation for an unrelated request",
                    std::max(S.park.state_tokens.size(), S.park.ck_tokens.size()),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count());
            R.side_swap = back ? 2 : 1;
        }
    }

    {
        auto lcp = [&](const std::vector<int32_t> & t) {
            const size_t n = std::min(t.size(), prompt.size());
            size_t       i = 0;
            while (i < n && t[i] == prompt[i]) i++;
            return i;
        };
        R.n_lcp = (int) std::max({ lcp(SL.state_tokens), lcp(SL.ck_tokens), lcp(S.park.state_tokens), lcp(S.park.ck_tokens) });
    }
    size_t start = 0;
    if (extends(SL.state_tokens) && (int) SL.state_tokens.size() == m.n_past()) {
        start = SL.state_tokens.size();
    } else if (extends(SL.ck_tokens)) {
        m.checkpoint_restore();
        start = SL.ck_tokens.size();
    } else if (const int b = S.rw ? best_ck(SL) : -1; b >= 0 && [&] {
                   std::string e;
                   if (S.rw->rewind(SL.cks[(size_t) b].snap, e)) return true;
                   fprintf(stderr, "prompt reuse: %s\n", e.c_str());
                   return false;
               }()) {
        // the prompt changed after this checkpoint: read from it, forget what lay past it
        start = (size_t) SL.cks[(size_t) b].snap.n;
        SL.cks.resize((size_t) b + 1);
        SL.ck_tokens.clear();
        R.ck_rewind = (int) start;
        fprintf(stderr, "prompt reuse: rewound to the checkpoint at token %zu of %zu (%zu read again)\n", start, prompt.size(),
                prompt.size() - start);
    } else {
        SL.cks.clear();
        if (!SL.ck_tokens.empty()) {
            // reuse miss: where the new prompt leaves the checkpointed one (debugging cache hit rates)
            size_t d = 0;
            while (d < SL.ck_tokens.size() && d < prompt.size() && SL.ck_tokens[d] == prompt[d]) d++;
            auto piece = [&](const std::vector<int32_t> & v, size_t a, size_t b) {
                std::string s;
                for (size_t i = a; i < std::min(b, v.size()); i++) s += common_token_to_piece(S.vocab, v[i], true);
                for (auto & c : s) if (c == '\n') c = '|';
                return s.substr(0, 160);
            };
            fprintf(stderr, "prompt reuse miss: diverges at token %zu of %zu (checkpoint %zu)\n  before: %s\n  old:    %s\n  new:    %s\n",
                    d, prompt.size(), SL.ck_tokens.size(), piece(prompt, d > 25 ? d - 25 : 0, d).c_str(),
                    piece(SL.ck_tokens, d, d + 30).c_str(), piece(prompt, d, d + 30).c_str());
        }
        m.reset();
    }
    // ---- system prompt cache: a prompt read from scratch starts with the agent's system prompt and tools (every new
    // conversation does); restore their state if a cached cold prompt had the same ones, else snapshot it on the way
    size_t sys_n = 0;
    if (start == 0 && S.q35 && chat) {
        static const std::vector<int32_t> user_turn = common_tokenize(S.vocab, "<|im_start|>user", false, true);
        auto it = std::search(prompt.begin(), prompt.end(), user_turn.begin(), user_turn.end());
        if (it != prompt.end() && it - prompt.begin() >= 1024) sys_n = (size_t) (it - prompt.begin());
        decltype(S.sys_cache.data()) hit = nullptr;
        if (sys_n > 0) {
            for (auto & c : S.sys_cache) {
                if (c.entry == S.active && sys_n == c.tokens.size() && std::equal(c.tokens.begin(), c.tokens.end(), prompt.begin())) hit = &c;
            }
        }
        if (hit) {
            std::string e;
            hit->used = ++S.sys_clock;
            if (S.q35->load_prefix(hit->snap, e)) {
                start = sys_n;
                sys_n = 0;  // nothing to snapshot
                fprintf(stderr, "system prompt cache: restored %zu tokens\n", start);
            } else {
                fprintf(stderr, "system prompt cache: %s\n", e.c_str());
                m.reset();
            }
        }
    }
    R.n_prompt = (int) prompt.size();
    R.n_reused = (int) start;
    const auto         t0 = std::chrono::steady_clock::now();
    std::vector<float> last((size_t) m.n_vocab());
    // the dashboard shows the prompt being read: live from here, with the tokens read so far
    S.live_gen       = 0;
    S.live_prompt    = R.n_prompt;
    S.live_read_base = (int) start;
    model::traffic::prefill_done = 0;
    S.live_reading   = true;
    S.live_busy      = true;
    S.live_start_ms  = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    S.live_active++;
    struct LiveEnd {  // a request that fails or stops early leaves the live state idle (when it was the only one)
        Server & S;
        ~LiveEnd() {
            if (--S.live_active == 0) {
                S.live_busy    = false;
                S.live_reading = false;
            }
        }
    } live_end{ S };
    // text runs through prefill(); an image run is encoded (GPU or CPU) and read as embeddings at its M-RoPE positions
    std::map<const ImgSpan *, std::vector<float>> lent_embd;  // images encoded ahead, all in one go
    bool lent_tried = false;
    auto eval_image = [&](const ImgSpan & sp) {
        mtmd_context *     mc = S.entries[(size_t) idx].mtmd;
        const auto         te = std::chrono::steady_clock::now();
        std::vector<float> remote;
        bool               fallback = false;  // the remote encoder failed and this image was encoded here
        const char *       where = S.entries[(size_t) idx].mtmd_gpu ? "GPU" : "CPU";
        if (!S.encoder_url.empty() && te >= S.encoder_down_until) {
            std::string why;
            const double now_unix = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
            if (remote_encode(S, sp, (int) (S.q35 ? S.q35->hp().n_embd : ii->embd_size()), remote, why)) {
                where = "remote encoder";
                std::lock_guard<std::mutex> lk(S.stats_mu);
                S.encoder_ok_t = now_unix;
            } else {
                remote.clear();
                fallback = true;
                {
                    std::lock_guard<std::mutex> lk(S.stats_mu);
                    S.encoder_error      = why;
                    S.encoder_fail_t     = now_unix;
                    S.encoder_down_until = te + std::chrono::seconds(kRemoteEncoderBackoffS);
                }
                fprintf(stderr, "remote encoder %s: %s; encoding here (remote not tried again for %d s)\n",
                        S.encoder_url.c_str(), why.c_str(), kRemoteEncoderBackoffS);
            }
        }
        bool on_gpu = S.entries[(size_t) idx].mtmd_gpu;
        if (auto * lender = dynamic_cast<model::VramLender *>(S.model.get());
            remote.empty() && lender && ii && !on_gpu && !(std::getenv("SHOEHORN_ENCODER") && !std::strcmp(std::getenv("SHOEHORN_ENCODER"), "cpu"))) {
            if (!lent_tried) {  // this image and those behind it
                lent_tried = true;
                std::vector<const ImgSpan *>    v;
                std::vector<std::vector<float>> o;
                std::string                     why;
                for (const auto & x : imgs.v) if (x.start >= sp.start) v.push_back(&x);
                if (encode_lent(S.entries[(size_t) idx], *lender, v, ii->embd_size(), o, why)) {
                    for (size_t i = 0; i < v.size(); i++) lent_embd[v[i]] = std::move(o[i]);
                } else {
                    fprintf(stderr, "vision encoder: %s; encoding on the CPU\n", why.c_str());
                }
            }
            if (auto f = lent_embd.find(&sp); f != lent_embd.end()) {
                remote = std::move(f->second);
                lent_embd.erase(f);
                on_gpu = true;
                where  = "GPU";
            }
        }
        const bool local = remote.empty() || on_gpu;
        if (remote.empty() && (!mc || mtmd_encode_chunk(mc, sp.chunk) != 0)) {
            err = "encoding an image failed";
            return false;
        }
        const double              t_enc = std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count();
        const float *             embd = remote.empty() ? mtmd_get_output_embd(mc) : remote.data();
        R.images.push_back({ { "w", sp.bm ? mtmd_bitmap_get_nx(sp.bm) : 0 }, { "h", sp.bm ? mtmd_bitmap_get_ny(sp.bm) : 0 },
                             { "tokens", sp.n }, { "encode_s", t_enc },
                             { "where", local ? (on_gpu ? "gpu" : "cpu") : "remote" },
                             { "fallback", fallback } });
        const mtmd_image_tokens * it   = mtmd_input_chunk_get_tokens_image(sp.chunk);
        const int64_t             ne   = S.q35 ? S.q35->hp().n_embd : ii->embd_size();
        const int                 ub   = S.q35 ? S.q35->max_batch() : sp.n, p0 = S.q35 ? m.n_past() - S.q35->rope_shift() : ii->next_rope_pos();
        for (int i = 0; i < sp.n; i += ub) {
            const int            k = std::min(sp.n - i, ub);
            std::vector<int32_t> pos((size_t) k * 4);
            for (int j = 0; j < k; j++) {
                const mtmd_decoder_pos d = mtmd_image_tokens_get_decoder_pos(it, p0, (size_t) (i + j));
                pos[(size_t) j]           = (int32_t) d.t;
                pos[(size_t) (k + j)]     = (int32_t) d.y;
                pos[(size_t) (2 * k + j)] = (int32_t) d.x;
                pos[(size_t) (3 * k + j)] = (int32_t) d.z;
            }
            if (!S.q35) {
                if (!ii->eval_image(embd, pos.data(), k, err)) return false;
                continue;
            }
            model::EvalOpts eo;
            eo.last_only = true;
            eo.embd      = embd + (size_t) i * ne;
            eo.pos       = pos.data();
            if (!S.q35->eval(nullptr, k, eo, nullptr, nullptr, err)) return false;
        }
        if (S.q35) S.q35->set_rope_shift(S.q35->rope_shift() + sp.n - sp.npos);
        fprintf(stderr, "image: %d tokens read (encoded in %.2f s on the %s, encoded and read in %.1f s)\n", sp.n, t_enc,
                where, std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count());
        return true;
    };
    auto save_ck = [&](size_t n) {
        if (!SL.cks.empty() && (size_t) SL.cks.back().snap.n >= n) return;  // already have one here
        Server::Slot::Ck c;
        std::string      e;
        if (!S.rw->save_rec(c.snap, e)) {
            fprintf(stderr, "recurrent checkpoint: %s\n", e.c_str());
            return;
        }
        c.hash = tok_hash(prompt.data(), n);
        SL.cks.push_back(std::move(c));
        while ((int) SL.cks.size() > S.ckpt_max) {
            // drop the one whose removal leaves the smallest gap (never the newest)
            size_t drop = 0, gap = SIZE_MAX;
            for (size_t i = 0; i + 1 < SL.cks.size(); i++) {
                const size_t g = (size_t) SL.cks[i + 1].snap.n - (i ? (size_t) SL.cks[i - 1].snap.n : 0);
                if (g < gap) { gap = g; drop = i; }
            }
            SL.cks.erase(SL.cks.begin() + (long long) drop);
        }
        static bool told = false;
        if (!told) {
            told = true;
            fprintf(stderr, "recurrent checkpoints: every %d tokens, up to %d (%.0f MB each)\n", S.ckpt_every, S.ckpt_max,
                    S.rw->rec_bytes() / 1e6);
        }
    };
    if (S.q35) S.q35->set_prompt_end((int) prompt.size());
    struct PromptEnd {
        model::Qwen35 * q;
        ~PromptEnd() { if (q) q->set_prompt_end(0); }
    } prompt_end{ S.q35 };
    auto eval_range = [&](size_t a, size_t b) {
        S.live_read_base = (int) a;
        model::traffic::prefill_done = 0;
        if (S.q35) S.q35->set_rope_shift(imgs.shift_at(a));
        bool ok = true;
        for (size_t p = a; ok && p < b;) {
            const ImgSpan * in_img = nullptr;  // the image run at p, or the next one before b
            size_t          next   = b;
            for (const auto & x : imgs.v) {
                if (x.start <= p && p < x.start + (size_t) x.n) in_img = &x;
                else if (x.start > p && x.start < next) next = x.start;
            }
            if (in_img) {
                if (in_img->start != p || in_img->start + (size_t) in_img->n > b) {
                    err = "prompt reuse split an image";
                    ok  = false;
                    break;
                }
                ok = eval_image(*in_img);
                p += (size_t) in_img->n;
            } else {
                // stop at each multiple of --ckpt-every to keep a recurrent checkpoint there
                size_t to = next;
                if (S.rw && S.ckpt_every > 0 && S.ckpt_max > 0) {
                    const size_t q = (p / (size_t) S.ckpt_every + 1) * (size_t) S.ckpt_every;
                    if (q < next && q + 1 < prompt.size()) to = q;
                }
                // read in pieces so a stopped request ends within one piece (a 400K-token prompt reads for ~15
                // minutes); set_prompt_end keeps --fast-prefill's split where it would be in one call
                // (VRAM slots: also so the other slots' requests decode a cycle between pieces)
                const bool   share = S.sm && S.sm->vram_slots();
                const size_t mp    = m.prefill_piece() > 0 ? (size_t) m.prefill_piece() : kCancelPiece;
                const size_t piece = cancelled || share ? std::max(kCancelPiece, mp) : to - p;
                const size_t end   = std::min(to, p + piece);
                // prefill() counts from 0 on every call: move the base along, or progress restarts at each checkpoint
                S.live_read_base = (int) p;
                model::traffic::prefill_done = 0;
                ok = m.prefill(prompt.data() + p, (int) (end - p), last.data(), err);
                p  = end;
                if (ok && p == to && to < next) save_ck(to);
                if (ok && share && p < b) {  // (another request may have changed the prompt end meanwhile)
                    ok = yield();
                    if (S.q35) S.q35->set_prompt_end((int) prompt.size());
                }
                if (ok && p < b && cancelled && cancelled()) {
                    // keep what was read: the state holds exactly prompt[0, p), so a resend continues from p
                    SL.state_tokens.assign(prompt.begin(), prompt.begin() + (long long) p);
                    R.finish = "cancelled";
                    err      = "cancelled while reading the prompt";
                    fprintf(stderr, "prompt read stopped at %zu of %zu tokens\n", p, prompt.size());
                    return false;
                }
            }
        }
        if (!ok) {
            SL.state_tokens.clear();
            SL.ck_tokens.clear();
            SL.cks.clear();
            return false;
        }
        return true;
    };
    if (sys_n > 0 && sys_n < n_head) {
        // read up to the end of the system prompt, keep its state, then go on
        if (!eval_range(0, sys_n)) return false;
        start = sys_n;
        std::string e;
        decltype(S.sys_cache.data()) slot = nullptr;
        if (S.sys_cache_max > 0 && S.q35->can_snapshot((int) sys_n)) {
            if ((int) S.sys_cache.size() < S.sys_cache_max) slot = &S.sys_cache.emplace_back();
            else slot = &*std::min_element(S.sys_cache.begin(), S.sys_cache.end(),
                                           [](const auto & a, const auto & b) { return a.used < b.used; });
        }
        if (slot && S.q35->save_prefix(slot->snap, e)) {
            slot->tokens.assign(prompt.begin(), prompt.begin() + (long long) sys_n);
            slot->entry = S.active;
            slot->used  = ++S.sys_clock;
            auto bytes  = [](const auto & c) { return (double) (c.snap.kv.size() + c.snap.rec.size() + c.snap.mtp.size()); };
            for (;;) {  // over the RAM cap: drop the least recently used other entries
                double total = 0;
                for (const auto & c : S.sys_cache) total += bytes(c);
                if (total <= S.sys_cache_gb * 1e9 || S.sys_cache.size() <= 1) break;
                auto lru = S.sys_cache.end();
                for (auto c = S.sys_cache.begin(); c != S.sys_cache.end(); ++c) {
                    if (&*c != slot && (lru == S.sys_cache.end() || c->used < lru->used)) lru = c;
                }
                const auto used = slot->used;
                S.sys_cache.erase(lru);
                for (auto & c : S.sys_cache) if (c.used == used) slot = &c;  // erase moved it
            }
            double total = 0;
            for (const auto & c : S.sys_cache) total += bytes(c);
            fprintf(stderr, "system prompt cache: kept %zu tokens (%.0f MB; %zu entries, %.0f MB)\n", sys_n,
                    bytes(*slot) / 1e6, S.sys_cache.size(), total / 1e6);
        } else if (!e.empty()) {
            fprintf(stderr, "system prompt cache: %s\n", e.c_str());
        }
    }
    if (start < n_head) {
        if (!eval_range(start, n_head)) return false;
        start = n_head;
    }
    if (start == n_head) {
        m.checkpoint_save();
        SL.ck_tokens.assign(prompt.begin(), prompt.begin() + (long long) n_head);
    }
    if (!eval_range(start, prompt.size())) return false;
    if (std::getenv("E8_LOG_RAW")) {  // debugging prompt reuse: the read must end in the same logits however it started
        std::vector<int> ix(last.size());
        for (size_t i = 0; i < ix.size(); i++) ix[i] = (int) i;
        std::partial_sort(ix.begin(), ix.begin() + 8, ix.end(), [&](int a, int b) { return last[(size_t) a] > last[(size_t) b]; });
        char buf[48];
        for (int i = 0; i < 8; i++) {
            snprintf(buf, sizeof buf, "%d:%.4f ", ix[(size_t) i], last[(size_t) ix[(size_t) i]]);
            R.prompt_top += buf;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    S.live_gen   = 0;
    S.live_reading = false;
    S.live_busy  = true;
    S.live_prompt = R.n_prompt;
    S.live_start_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    {
        std::lock_guard<std::mutex> lk(S.stats_mu);
        S.live_model = S.entries[(size_t) S.active].alias;
    }
    R.t_prompt    = std::chrono::duration<double>(t1 - t0).count();

    // ---- generation
    std::vector<int32_t> out;  // every token produced (some may be past a stop)
    runtime::TokenCounts counts;  // plain path: penalties
    // scoped penalties (--penalty-scope answer / "penalty_scope": "answer"): only answer positions are penalised and
    // only answer tokens count (plain path: pcounts; speculative path: SpecDecoder::set_penalty_scope)
    const bool           pen_scope = body.value("penalty_scope", S.penalty_scope) == "answer";
    runtime::TokenCounts pcounts;
    bool                 p_think = false, p_call = false;
    std::string          text;
    common_chat_msg      prev;
    std::vector<std::string> ids_cache;
    auto gen_id = [&]() { return random_id(S.rng, "call_"); };
    bool done   = false;
    bool recovery_stream = false;
    bool generation_loop = false;
    const bool detect_repetition = body.value("detect_repetition", true);
    size_t next_generation_check = 8192;
    size_t next_bound_check      = (size_t) std::max(max_content_chars, 0);  // no answer can exceed the cap before
    size_t used = 0;  // tokens of `out` consumed into `text`
    size_t sent = 0;  // completion streaming: bytes of `text` sent
    size_t hold = 0;  // completion streaming: a stop string may still be forming in the last hold bytes
    for (const std::string & s : stops) hold = std::max(hold, s.empty() ? 0 : s.size() - 1);
    auto last_sent = std::chrono::steady_clock::now();  // streaming: when the last delta went out
    // tool calls sample cooler: arguments (paths, numbers, copied values) need precision, prose and reasoning keep
    // the request's temperature. Switched between decode cycles, from the <tool_call> / </tool_call> tokens.
    const float base_temp = sp.temp;
    const float tool_temp = body.value("tool_temperature", S.tool_temp);
    auto special_id = [&](const char * s) {
        const auto v = common_tokenize(S.vocab, s, false, true);
        return v.size() == 1 ? v[0] : -1;
    };
    const int32_t tc_open = tool_temp > 0 && tool_temp < base_temp ? special_id("<tool_call>") : -1;
    const int32_t tc_close = tc_open >= 0 ? special_id("</tool_call>") : -1;
    // Inside an open tool call the end-of-turn tokens are banned (SpecDecoder::set_call_ban): there the model only
    // samples one when the file it writes mentions the marker (a ChatML note, a template), and ending the turn would
    // cut the call off mid-argument. Each one's probability goes to the first token of the same marker written as
    // plain text ("<|im_end|>" as characters), so the model goes on writing what it meant.
    const int32_t call_open = special_id("<tool_call>"), call_close = special_id("</tool_call>");
    std::vector<int32_t> call_ban, call_repl;
    if (call_open >= 0 && call_close >= 0) {
        const std::vector<int32_t> lt = common_tokenize(S.vocab, "<", false, false);
        for (int32_t t = 0, n = llama_vocab_n_tokens(S.vocab); t < n; t++) {
            if (!llama_vocab_is_eog(S.vocab, t)) continue;
            const std::vector<int32_t> plain = common_tokenize(S.vocab, common_token_to_piece(S.vocab, t, true), false, false);
            const int32_t r = !plain.empty() ? plain[0] : !lt.empty() ? lt[0] : -1;
            if (r < 0 || r == t) continue;
            call_ban.push_back(t);
            call_repl.push_back(r);
        }
    }
    // tool_choice "none": the tools stay in the prompt (a client keeps its cached prefix, as an agent's summary
    // request does) but no call may start. Greedy decoding only sees the top token, so it samples near-greedily here.
    std::vector<int32_t> never;
    if (chat && call_open >= 0 && body.contains("tool_choice") && body["tool_choice"].is_string() &&
        body["tool_choice"].get<std::string>() == "none") {
        never.push_back(call_open);
        if (sp.temp <= 0) {
            sp.temp  = 1e-3f;
            sp.top_k = std::max(sp.top_k, 8);
        }
    }
    auto consume = [&]() {
        for (; used < out.size() && !done; used++) {
            const int32_t t = out[used];
            if (t == tc_open) sp.temp = tool_temp;
            else if (t == tc_close && tc_close >= 0) sp.temp = base_temp;
            else if (tc_open >= 0 && sp.temp == tool_temp) R.n_tool++;
            if (llama_vocab_is_eog(S.vocab, t)) {
                done = true;
                break;
            }
            text += common_token_to_piece(S.vocab, t, true);
            R.n_gen++;
            S.live_gen = R.n_gen;
            S.live_gen_total++;
            for (const std::string & s : stops) {
                const size_t pos = s.empty() ? std::string::npos : text.find(s);
                if (pos != std::string::npos) {
                    text.resize(pos);
                    done = true;
                    break;
                }
            }
            if (R.n_gen >= max_tokens) {
                R.finish = "length";
                done     = true;
            }
        }
        if (detect_repetition && text.size() >= next_generation_check) {
            next_generation_check = text.size() + 512;
            // inside an open tool call (a file being written) legitimately repetitive content is common (data rows,
            // fixtures, padding): require 32 KiB of exact repetition there instead of 8 KiB; max_tokens bounds the rest
            const size_t lo = text.rfind("<tool_call>"), lc = text.rfind("</tool_call>");
            const bool   in_call = lo != std::string::npos && (lc == std::string::npos || lc < lo);
            if (generation_repeats(text, in_call ? 32768 : 8192)) {
                generation_loop = true;
                done = true;
                return; // Never publish a completed/truncated tool call.
            }
        }
        if (cancelled && cancelled()) {
            R.finish = "cancelled";
            done     = true;
        }
        // (parsed every 256 bytes, not every token: a full parse per token is quadratic on long answers)
        if (chat && !on_delta && max_content_chars > 0 && text.size() >= next_bound_check &&
            text.find("<tool_call>") == std::string::npos) {
            next_bound_check = text.size() + 256;
            try {
                auto content = common_chat_parse(text, true, pp);
                if (bound_answer(content, static_cast<size_t>(max_content_chars))) {
                    R.finish = "length";
                    done = true;
                }
            } catch (const std::exception &) {
                // Partial grammar may require more tokens before content exists.
            }
        }
        if (on_delta && !chat) {
            const size_t upto = done ? text.size() : (text.size() > hold ? text.size() - hold : 0);
            if (upto > sent) {
                // never split a UTF-8 character
                size_t e = upto;
                while (!done && e > sent && (text[e] & 0xC0) == 0x80) e--;
                if (e > sent && !on_delta(json{ { "text", text.substr(sent, e - sent) } })) {
                    R.finish = "cancelled";
                    done     = true;
                }
                sent = e;
            }
        } else if (on_delta) {
            try {
                common_chat_msg cur;
                bool            strict_ok = !recovery_stream;
                if (strict_ok) {
                    try {
                        cur = common_chat_parse(text, !done, pp);
                    } catch (const std::exception &) {
                        // the grammar cannot read this text (yet): keep the prose so far, the XML parser below
                        // still reads the tool calls
                        if (text.find("<tool_call>") == std::string::npos) throw;
                        strict_ok = false;
                    }
                }
                if (!strict_ok) {
                    cur.reasoning_content = prev.reasoning_content;
                    cur.content = prev.content;
                }
                const bool strict_empty = cur.tool_calls.empty();
                lenient_tool_calls(text, req_tools, cur, !done);
                if (strict_empty && !cur.tool_calls.empty()) recovery_stream = true;
                if (bound_answer(cur, static_cast<size_t>(max_content_chars))) {
                    R.finish = "length";
                    done = true;
                }
                // a tool call goes out only once complete (its </tool_call> is in): partial arguments from the strict
                // and the lenient parsers need not extend each other, the diff then threw, and the client was left with
                // the first argument alone ("Expected ',' or '}'" in dsh)
                if (!done && text.find("<tool_call>") != std::string::npos) {
                    size_t closed = 0;
                    for (size_t at = text.find("</tool_call>"); at != std::string::npos; at = text.find("</tool_call>", at + 1)) closed++;
                    if (cur.tool_calls.size() > closed) cur.tool_calls.resize(closed);
                }
                cur.set_tool_call_ids(ids_cache, gen_id);
                const auto diffs = common_chat_msg_diff::compute_diffs(prev, cur);
                const auto now_t = std::chrono::steady_clock::now();
                if (!diffs.empty()) last_sent = now_t;
                else if (now_t - last_sent > std::chrono::seconds(5)) {
                    // nothing new to show (e.g. a tool call that only parses once complete): an empty delta keeps the
                    // stream alive, so clients with an idle timeout do not drop a long generation
                    last_sent = now_t;
                    if (!on_delta(json::object())) {
                        R.finish = "cancelled";
                        done     = true;
                    }
                }
                for (const auto & d : diffs) {
                    json delta = json::object();
                    if (!d.reasoning_content_delta.empty()) delta["reasoning_content"] = d.reasoning_content_delta;
                    if (!d.content_delta.empty()) delta["content"] = d.content_delta;
                    if (d.tool_call_index != std::string::npos) {
                        json tc = { { "index", d.tool_call_index } };
                        if (!d.tool_call_delta.id.empty()) {
                            tc["id"]   = d.tool_call_delta.id;
                            tc["type"] = "function";
                        }
                        json fn = json::object();
                        if (!d.tool_call_delta.name.empty()) fn["name"] = d.tool_call_delta.name;
                        if (!d.tool_call_delta.arguments.empty()) fn["arguments"] = d.tool_call_delta.arguments;
                        if (!fn.empty()) tc["function"] = fn;
                        delta["tool_calls"] = json::array({ tc });
                    }
                    if (!on_delta(delta)) {
                        R.finish = "cancelled";
                        done     = true;
                    }
                }
                prev = cur;
            } catch (const std::exception &) {
                // partial text the parser cannot handle yet: wait for more tokens
            }
        }
    };

    // the reasoning cap: the request's effort or --think-budget, less when max_tokens would leave no room for an answer
    // (a subagent's output limit can be below the cap)
    int think_cap = req_think_budget > 0 ? req_think_budget : S.think_budget;
    if (think_cap > 0 && max_tokens > 0) think_cap = std::min(think_cap, max_tokens - std::min(8192, max_tokens / 4));
    // whether the open reasoning block must be closed now: over its token budget, or going in circles
    int    next_loop_check = 512;
    size_t budget_seen     = std::string::npos;  // reasoning over budget: text checked for a sentence end so far
    auto   close_reasoning = [&](int budget) {
        if (think_open && text.find("</think>") != std::string::npos) think_open = false;
        bool cut = false;
        // over budget: close after the next sentence or line end (a decoding step adds several tokens, so look in
        // all the text it added, not only at its end), up to kThinkGrace tokens later, not mid-thought
        if (think_open && budget > 0 && R.n_gen >= budget) {
            if (budget_seen == std::string::npos) budget_seen = text.size();
            bool boundary = false;
            for (size_t i = budget_seen; i + 1 < text.size() && !boundary; i++) {
                boundary = text[i] == '\n' ||
                           ((text[i] == '.' || text[i] == '!' || text[i] == '?' || text[i] == ':') && text[i + 1] == ' ');
            }
            if (!text.empty() && text.back() == '\n') boundary = true;
            budget_seen = text.size() ? text.size() - 1 : 0;
            cut         = boundary || R.n_gen >= budget + kThinkGrace;
        }
        if (think_open && !cut && R.n_gen >= next_loop_check) {
            next_loop_check = R.n_gen + 128;
            cut             = reasoning_loops(text);
        }
        return cut;
    };

    const bool spec = S.q35 && S.q35->has_residual();
    if (spec) {
        auto make_dec = [&]() {
            auto d = std::make_unique<runtime::SpecDecoder>(*S.q35, S.spec_k, sp, S.spec_auto);
            d->set_mtp(S.mtp);
            d->set_echo(S.echo);
            if (!call_ban.empty()) d->set_call_ban(call_open, call_close, call_ban, call_repl);
            if (!never.empty()) d->set_never(never);
            if (pen_scope) d->set_penalty_scope(special_id("<think>"), special_id("</think>"), call_open, call_close, think_open);
            return d;
        };
        auto   dec_p    = make_dec();
        double t_server = 0;  // consuming tokens between decode steps (detokenize, stop strings, streaming)
        // the two lanes (sequence slots with a drafter): the model is detached, this request holds neither the model
        // nor the draft lane except while it drafts, verifies, or (rarely) closes the reasoning
        const bool rounds = S.drafter != nullptr;
        struct Member {
            Server & S;
            bool     on;
            int      group = 0;
            Member(Server & s, bool r) : S(s), on(r) {
                if (!on) return;
                std::lock_guard<std::mutex> lk(S.mu);
                S.n_dec++;
                // VRAM slots: one group, drafted together and verified together (the lanes share one GPU, so a
                // second group's drafts overlapping a verify gain little; one joint pass reads the weights once)
                group = S.q35 && S.sm->vram_slots() ? 0 : S.group_n[0] <= S.group_n[1] ? 0 : 1;
                S.group_n[group]++;
            }
            ~Member() {
                if (!on) return;
                {
                    std::lock_guard<std::mutex> lk(S.mu);
                    S.n_dec--;
                    S.group_n[group]--;
                }
                S.cv.notify_all();  // a lane may be waiting for this request's group
            }
        } member(S, rounds);
        struct Reacquire {  // run_request returns holding the model
            Turn & t;
            bool   on;
            ~Reacquire() {
                if (on) t.acquire();
            }
        } reacquire{ turn, rounds };
        dec_p->set_context(prompt);
        dec_p->begin(last.data(), out);
        consume();
        if (rounds) {
            S.q35->detach();
            dlane.reset();
            turn.release();
        }
        while (!done && S.sm->slot_n_past(slot) + S.spec_k + 2 < S.sm->slot_ctx(slot)) {
            if (think_open && text.find("</think>") != std::string::npos) think_open = false;
            const int  budget = think_cap;
            const bool cut    = close_reasoning(budget);
            if (cut) {
                think_open = false;
                {
                    // reasoning over budget: close it ourselves and let the model act (the last sampled token is not
                    // evaluated yet: it goes in with the closing tag)
                    const bool                 looped = R.n_gen < budget;
                    const std::vector<int32_t> f      = common_tokenize(
                        S.vocab, looped ? "\n\nI have gone in circles; I will act on the best plan so far.\n</think>\n\n"
                                        : "\n\nI have thought about this enough; I will act on the best plan so far.\n</think>\n\n",
                        false, true);
                    std::vector<int32_t>       ev(1, out.back());
                    ev.insert(ev.end(), f.begin(), f.end());
                    if (rounds) {  // the model for one eval: both lanes
                        turn.acquire();
                        DraftLane dl(S);
                        const bool ok = S.sm->select_slot(slot, err) &&
                                        S.q35->eval_last(ev.data(), (int) ev.size(), last.data(), err);
                        S.q35->detach();
                        turn.release();
                        if (!ok) return false;
                    } else if (!S.q35->eval_last(ev.data(), (int) ev.size(), last.data(), err)) {
                        return false;
                    }
                    out.insert(out.end(), f.begin(), f.end());
                    consume();
                    fprintf(stderr, "reasoning closed (%s) after %d tokens\n", R.n_gen >= budget ? "budget" : "repetition loop", R.n_gen);
                    std::vector<int32_t> ctx_now = prompt;
                    ctx_now.insert(ctx_now.end(), out.begin(), out.end());
                    dec_p = make_dec();
                    // the model must answer after the closing note: an end of turn right away left an empty reply
                    dec_p->set_answer_floor(16);
                    dec_p->set_context(ctx_now);
                    dec_p->begin(last.data(), out);
                    consume();
                    continue;
                }
            }
            bool alone = false;
            if (rounds && S.sm->vram_slots()) {
                std::lock_guard<std::mutex> lk(S.mu);
                alone = S.n_dec == 1 && S.draft_queue.empty() && S.pending.empty();
            }
            if (alone) {
                // VRAM slots, the only decoding request: the one-sequence path this cycle (no partner to draft or
                // verify with); the model first, then the draft lane (its working state), the slot parked after
                turn.acquire();
                bool ok;
                {
                    DraftLane dl(S);
                    ok = S.sm->select_slot(slot, err) && dec_p->step(out, err);
                    S.q35->detach();
                }
                turn.release();
                if (!ok) return false;
                S.last_used = std::chrono::steady_clock::now();
            } else if (rounds) {
                int ng;  // a verify holds one group's drafts
                {
                    std::lock_guard<std::mutex> lk(S.mu);
                    ng = std::max(1, S.group_n[member.group]);
                }
                dec_p->set_max_k(S.q35->max_multi() / ng - 1);
                {  // draft lane: queue up; whoever takes the lane drafts every queued request together
                    const double     tw = lane_ms();
                    Server::DraftReq rq;
                    rq.dec   = dec_p.get();
                    rq.slot  = slot;
                    rq.group = member.group;
                    rq.since = std::chrono::steady_clock::now();
                    std::unique_lock<std::mutex> lk(S.mu);
                    S.draft_queue.push_back(&rq);
                    S.cv.notify_all();
                    while (!rq.done) {
                        if (S.draft_busy || S.lane_waiters > 0) {  // a prompt read waiting for the lane goes first
                            S.cv.wait(lk);
                            continue;
                        }
                        // the queue head's group, drafted together: wait (a while) for its requests that are being
                        // verified or about to queue, not for those waiting for a verify (they need this lane first)
                        const int  g   = S.draft_queue.front()->group;
                        const auto due = S.draft_queue.front()->since + std::chrono::milliseconds(kGroupWaitMs);
                        int        nq = 0, np = 0;
                        for (auto * r : S.draft_queue) nq += r->group == g;
                        for (auto * j : S.pending) np += j->group == g;
                        const int coming = S.group_n[g] - nq - np - S.in_draft[g];  // being verified, or between lanes
                        if (coming > 0 && nq < S.draft_batch && std::chrono::steady_clock::now() < due) {
                            S.cv.wait_until(lk, due);
                            continue;
                        }
                        S.draft_busy = true;
                        std::vector<Server::DraftReq *> grp;
                        for (size_t i = 0; i < S.draft_queue.size() && (int) grp.size() < std::max(1, S.draft_batch);) {
                            if (S.draft_queue[i]->group != g) {
                                i++;
                                continue;
                            }
                            grp.push_back(S.draft_queue[i]);
                            S.draft_queue.erase(S.draft_queue.begin() + (long) i);
                        }
                        S.in_draft[g] += (int) grp.size();
                        lk.unlock();
                        std::vector<runtime::SpecDecoder *> decs;
                        std::vector<int>                    sls;
                        for (auto * r : grp) {
                            decs.push_back(r->dec);
                            sls.push_back(r->slot);
                        }
                        const double td = lane_ms();
                        std::string  e;
                        const bool   ok = runtime::SpecDecoder::draft_lockstep(decs, sls, *S.drafter, e);
                        if (kLaneLog) {
                            std::string sl;
                            for (auto * r : grp) sl += std::to_string(r->slot) + ":" + std::to_string(r->dec->cycle_tokens().size()) + " ";
                            fprintf(stderr, "lane %9.0f draft  [%s] %.0f ms (waited %.0f)\n", td, sl.c_str(), lane_ms() - td, td - tw);
                        }
                        lk.lock();
                        for (auto * r : grp) {
                            r->ok   = ok;
                            r->err  = e;
                            r->done = true;
                        }
                        S.in_draft[g] -= (int) grp.size();
                        S.draft_busy = false;
                        S.cv.notify_all();
                    }
                    if (!rq.ok) {
                        err = rq.err;
                        return false;
                    }
                }
                // verify lane: verify everything pending (these drafts and others') unless a verify is running
                Server::Job job;
                job.dec  = dec_p.get();
                job.slot = slot;
                job.out  = &out;
                job.group = member.group;
                job.since = std::chrono::steady_clock::now();
                {
                    // the pending head's group, verified together once all its drafts are here (a verify of one
                    // request's drafts costs nearly as much as of three: the residual crosses PCIe once)
                    std::unique_lock<std::mutex> lk(S.mu);
                    S.pending.push_back(&job);
                    S.cv.notify_all();
                    while (!job.done) {
                        if (S.verifying || S.pending.empty()) {
                            S.cv.wait(lk);
                            continue;
                        }
                        // the head's group: wait (a while) for its requests being drafted right now, not for those
                        // queued for the draft lane (they may be waiting for this verify's requests)
                        const int  g   = S.pending.front()->group;
                        const auto due = S.pending.front()->since + std::chrono::milliseconds(kGroupWaitMs);
                        if (S.in_draft[g] > 0 && std::chrono::steady_clock::now() < due) {
                            S.cv.wait_until(lk, due);
                            continue;
                        }
                        S.verifying = true;
                        lk.unlock();
                        turn.acquire();
                        run_round(S, g);
                        turn.release();
                        lk.lock();
                        S.verifying = false;
                        S.cv.notify_all();
                    }
                }
                if (!job.ok) {
                    err = job.err;
                    return false;
                }
                S.last_used = std::chrono::steady_clock::now();
            } else if (!yield() || !dec_p->step(out, err)) {
                return false;
            }
            const auto tc0 = std::chrono::steady_clock::now();
            consume();
            t_server += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
            dec_p->set_temp(sp.temp);  // inside or outside a tool call, for the next cycle
        }
        const auto & st = dec_p->stats();
        R.stats         = { { "cycles", st.cycles }, { "draft_s", st.t_draft }, { "verify_s", st.t_verify },
                            { "echo_proposed", st.echo_proposed }, { "echo_kept", st.echo_accepted },
                            { "mtp_proposed", st.mtp_proposed }, { "mtp_kept", st.mtp_accepted },
                            { "rounds_mtp", st.rounds_mtp }, { "rounds_echo", st.rounds_echo }, { "rounds_plain", st.rounds_plain },
                            { "long_cycles", st.long_cycles }, { "reruns", st.reruns },
                            { "rollback_s", st.t_rollback }, { "mtp_s", st.t_mtp }, { "beval_s", st.t_beval },
                            { "snap_s", st.t_snap }, { "rback_s", st.t_rback }, { "pipe_s", st.t_pipe }, { "server_s", t_server } };
        char         b[160];
        snprintf(b, sizeof b, "%lld cycles, %.1f tokens/cycle, draft %.0f / verify %.0f ms per cycle, echo %lld/%lld kept",
                 (long long) st.cycles, st.cycles ? (double) (st.emitted - 1) / st.cycles : 0.0,
                 st.cycles ? 1e3 * st.t_draft / st.cycles : 0.0, st.cycles ? 1e3 * st.t_verify / st.cycles : 0.0,
                 (long long) st.echo_accepted, (long long) st.echo_proposed);
        R.spec = b;
    } else {
        std::mt19937_64 rng(sp.seed ? sp.seed : S.rng());
        auto            next = [&]() {
            runtime::apply_penalties(last.data(), sp, !pen_scope ? counts : !p_think && !p_call ? pcounts : runtime::TokenCounts{});
            for (const int32_t t : never) last[(size_t) t] = -INFINITY;
            if (!call_ban.empty() && counts[call_open] > counts[call_close])  // inside an open tool call
                for (size_t i = 0; i < call_ban.size(); i++) {  // its probability to the plain-text token
                    float & a = last[(size_t) call_ban[i]], & b = last[(size_t) call_repl[i]];
                    const float m = std::max(a, b);
                    b = m + std::log(std::exp(a - m) + std::exp(b - m));
                    a = -INFINITY;
                }
            out.push_back(sample(last.data(), m.n_vocab(), sp, rng));
            counts[out.back()]++;
            if (pen_scope) {
                const int32_t t = out.back();
                if (!p_think && !p_call) pcounts[t]++;
                if (t == special_id("<think>")) p_think = true;
                else if (t == special_id("</think>")) p_think = false;
                else if (t == call_open) p_call = true;
                else if (t == call_close) p_call = false;
            }
        };
        p_think = think_open;
        next();
        consume();
        auto cap_reasoning = [&]() {  // before a decode cycle: closes the block when due; false on an eval error
            if (!close_reasoning(think_cap)) return true;
            const bool        over = R.n_gen >= think_cap;
            const std::string gap  = S.entries[(size_t) idx].pass_effort ? "" : "\n";  // (Qwen4 writes its tags tight)
            const std::vector<int32_t> f = common_tokenize(
                S.vocab, (over ? "\n\nI have thought about this enough; I will act on the best plan so far."
                               : "\n\nI have gone in circles; I will act on the best plan so far.") + gap + "</think>" + gap + gap, false, true);
            std::vector<int32_t> ev(1, out.back());  // the last sampled token is not evaluated yet
            ev.insert(ev.end(), f.begin(), f.end());
            if (!m.eval_last(ev.data(), (int) ev.size(), last.data(), err)) return false;
            out.insert(out.end(), f.begin(), f.end());
            think_open = p_think = false;
            consume();
            fprintf(stderr, "reasoning closed (%s) after %d tokens\n", over ? "budget" : "repetition loop", R.n_gen);
            if (!done) {
                next();
                consume();
            }
            return true;
        };
        // Flash-Next with its MTP block: draft k tokens, verify them in one pass, keep the agreeing prefix. Each
        // row is sampled from the model's own logits exactly as without drafts, so the output distribution is the same.
        auto *    q4    = dynamic_cast<model::Speculative *>(&m);
        static const int flash_k = std::getenv("E8_FLASH_MTP_K") ? std::atoi(std::getenv("E8_FLASH_MTP_K")) : 3;
        const int mtp_k = q4 && q4->has_mtp() && S.mtp > 0 ? std::max(0, std::min({ S.mtp, flash_k, q4->mtp_max_batch() - 1 })) : 0;
        // with a block drafter too (DFlash): it proposes up to 7 tokens in one pass, as far as it is sure enough
        static const std::string drafter = std::getenv("E8_FLASH_DRAFTER") ? std::getenv("E8_FLASH_DRAFTER") : "auto";  // auto, dflash, mtp
        static const float       df_cut  = std::getenv("E8_DFLASH_CUT") ? (float) std::atof(std::getenv("E8_DFLASH_CUT")) : 0.3f;
        if (mtp_k > 0) {
            const size_t         nv = (size_t) m.n_vocab();
            std::vector<float>   all;
            std::vector<int32_t> dr, toks;
            long long            cycles = 0, proposed = 0, accepted = 0;
            double               t_draft = 0, t_verify = 0;
            long long            d_cycles = 0;  // drafted by the block drafter
            long long            e_cycles = 0, e_proposed = 0, e_accepted = 0;
            using sclk = std::chrono::steady_clock;
            static const int echo_n = std::getenv("E8_FLASH_ECHO_N") ? std::atoi(std::getenv("E8_FLASH_ECHO_N")) : 6;
            const int        echo_k = q4->mtp_max_batch() - 1;
            auto tok_at = [&](int i) { return i < (int) prompt.size() ? prompt[(size_t) i] : out[(size_t) i - prompt.size()]; };
            auto key_at = [&](int i) {  // FNV-1a over echo_n tokens from i
                uint64_t k = 1469598103934665603ull;
                for (int j = 0; j < echo_n; j++) k = (k ^ (uint32_t) tok_at(i + j)) * 1099511628211ull;
                return k;
            };
            std::unordered_map<uint64_t, int> seen;  // echo_n-gram -> position after its latest occurrence
            int                               seen_upto = echo_n;
            auto index_upto = [&]() {  // index every n-gram ending before the last position
                const int h = (int) (prompt.size() + out.size());
                for (; seen_upto < h; seen_upto++) seen[key_at(seen_upto - echo_n)] = seen_upto;
            };
            while (!done && my_past() + echo_k + 2 < my_ctx()) {
                if (!yield() || !cap_reasoning()) return false;
                if (done) break;
                const auto a = sclk::now();
                // echo (prompt lookup): when the last echo_n tokens occurred earlier in the prompt or the output, propose
                // what followed them there (agents re-emit file contents, code and arguments); otherwise the MTP block
                bool echo = false;
                if (echo_n > 0) {
                    index_upto();
                    const int h = (int) (prompt.size() + out.size());
                    if (h > echo_n) {
                        const auto it = seen.find(key_at(h - echo_n));
                        if (it != seen.end() && it->second < h) {
                            const int e = it->second;
                            bool      same = true;
                            for (int i = 0; i < echo_n && same; i++) same = tok_at(e - echo_n + i) == tok_at(h - echo_n + i);
                            if (same) {
                                dr.clear();
                                for (int i = e; i < h && (int) dr.size() < echo_k; i++) dr.push_back(tok_at(i));
                                echo = (int) dr.size() > mtp_k;
                            }
                        }
                    }
                }
                const bool block = !echo && drafter != "mtp" && q4->dflash_ready();
                if (block && !q4->dflash_draft(out.back(), echo_k, df_cut, dr, err)) return false;
                if (!echo && !block && !q4->mtp_draft(out.back(), mtp_k, dr, err)) return false;
                const auto b = sclk::now();
                toks.assign(1, out.back());
                toks.insert(toks.end(), dr.begin(), dr.end());
                all.resize(toks.size() * nv);
                if (!q4->verify(toks.data(), (int) toks.size(), all.data(), err)) return false;
                t_draft += std::chrono::duration<double>(b - a).count();
                t_verify += std::chrono::duration<double>(sclk::now() - b).count();
                int keep = 0;
                for (size_t i = 0; i < toks.size(); i++) {
                    std::copy(all.begin() + (ptrdiff_t) (i * nv), all.begin() + (ptrdiff_t) ((i + 1) * nv), last.begin());
                    next();
                    consume();
                    keep = (int) i + 1;
                    if (done || i >= dr.size() || out.back() != dr[i]) break;
                }
                if (!q4->commit(keep, err)) return false;
                cycles++;
                proposed += (long long) dr.size();
                accepted += keep - 1;
                d_cycles += block;
                if (echo) {
                    e_cycles++;
                    e_proposed += (long long) dr.size();
                    e_accepted += keep - 1;
                }
            }
            while (!done && my_past() + 2 < my_ctx()) {  // the last few positions of the context
                if (!yield() || !cap_reasoning()) return false;
                if (done) break;
                if (!m.eval_last(&out.back(), 1, last.data(), err)) return false;
                next();
                consume();
            }
            char b[300];
            snprintf(b, sizeof b,
                     "MTP: %lld cycles, %.2f tokens/cycle, drafts kept %lld/%lld (block %lld cycles; echo %lld cycles, kept %lld/%lld), draft %.1f / verify %.1f ms per cycle",
                     cycles, cycles ? (double) (accepted + cycles) / cycles : 0.0, accepted, proposed, d_cycles, e_cycles, e_accepted, e_proposed,
                     cycles ? 1e3 * t_draft / cycles : 0.0, cycles ? 1e3 * t_verify / cycles : 0.0);
            R.spec = b;
        } else {
            while (!done && my_past() + 2 < my_ctx()) {
                if (!yield() || !cap_reasoning()) return false;
                if (done) break;
                if (!m.eval_last(&out.back(), 1, last.data(), err)) return false;
                next();
                consume();
            }
        }
    }
    if (generation_loop) {
        SL.state_tokens.clear();
        SL.ck_tokens.clear();
        SL.cks.clear();
        err = "Generation stopped: sustained repeated output. The unfinished response must not be executed; regenerate a concise implementation. Set detect_repetition=false only for deliberately repetitive output.";
        fprintf(stderr, "generation repetition stopped after %d tokens\n", R.n_gen);
        return false;
    }
    if (!done) R.finish = "length";
    // the model state now holds prompt + every produced token except the last (sampled, not evaluated)
    SL.state_tokens = prompt;
    SL.state_tokens.insert(SL.state_tokens.end(), out.begin(), out.end() - 1);
    R.t_gen = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    if (chat) {  // final parse (also needed by the timing log below)
        try {
            R.msg = common_chat_parse(text, false, pp);
        } catch (const std::exception & e) {
            if (text.find("<tool_call>") == std::string::npos) throw;
            // the grammar rejects the text; the XML parser reads the calls, the prose is what precedes them
            fprintf(stderr, "strict parse failed (%s); tool calls from the XML parser\n", e.what());
            R.msg = common_chat_msg();
            R.msg.role    = "assistant";
            R.msg.content = text.substr(0, text.find("<tool_call>"));
        }
        lenient_tool_calls(text, req_tools, R.msg);
        if (bound_answer(R.msg, static_cast<size_t>(max_content_chars))) R.finish = "length";
        // generation that stopped inside a tool call (end of turn or a stop string; max_tokens says "length"):
        // its last call is cut off and must never be reported as a finished call for a client to execute
        const size_t lo = text.rfind("<tool_call>"), lc = text.rfind("</tool_call>");
        if (lo != std::string::npos && (lc == std::string::npos || lc < lo) && R.finish != "length" &&
            !R.msg.tool_calls.empty()) {
            fprintf(stderr, "generation stopped inside tool call '%s': dropped, not reported as a finished call\n",
                    R.msg.tool_calls.back().name.c_str());
            R.msg.tool_calls.pop_back();
        }
        // cut by max_tokens inside a call (a file bigger than the output limit): the call was not run; say so in the
        // reply, which the client keeps in the conversation, so the model writes it in parts instead of retrying it whole
        if (lo != std::string::npos && (lc == std::string::npos || lc < lo) && R.finish == "length") {
            const size_t      fn   = text.find("<function=", lo);
            const size_t      fe   = fn == std::string::npos ? fn : text.find('>', fn);
            const std::string name = fe == std::string::npos ? std::string("tool") : text.substr(fn + 10, fe - fn - 10);
            const std::string note = std::string(R.msg.content.empty() ? "" : "\n\n") + "[The " + name +
                                     " call was cut off at the output limit (max_tokens) and was not run. Write large files "
                                     "in parts: a first part, then the rest in further calls (edit, or more files).]";
            R.msg.content += note;
            if (on_delta) on_delta(json{ { "content", note } });
            fprintf(stderr, "tool call '%s' cut off by max_tokens: noted in the reply\n", name.c_str());
        }
    }

    S.last_used = std::chrono::steady_clock::now();
    if (S.live_active <= 1) S.live_busy = false;
    {  // numbers only: never prompt or output text
        const auto now_sys = std::chrono::system_clock::now();
        const auto t0_sys  = now_sys - std::chrono::duration_cast<std::chrono::system_clock::duration>(
                                          std::chrono::duration<double>(R.t_prompt + R.t_gen));
        json line = { { "t", (double) std::chrono::duration_cast<std::chrono::milliseconds>(now_sys.time_since_epoch()).count() / 1e3 },
                      { "model", S.entries[(size_t) S.active].alias }, { "kind", chat ? "chat" : "completion" },
                      { "prompt_tokens", R.n_prompt }, { "reused_tokens", R.n_reused }, { "cached_prefix", R.n_lcp }, { "ck_rewind", R.ck_rewind }, { "slot", R.slot }, { "prefill_s", R.t_prompt },
                      { "gen_tokens", R.n_gen }, { "decode_s", R.t_gen }, { "finish", R.finish },
                      { "idle_before_s", S.last_end.time_since_epoch().count() == 0 ? -1.0
                                         : std::chrono::duration<double>(t0_sys - S.last_end).count() },
                      { "temp", sp.temp }, { "spec", R.stats } };
        if (R.n_tool) line["tool_tokens"] = R.n_tool;
        if (R.n_images) {  // images: how many the prompt held, and the ones encoded for it
            line["images_in_prompt"] = R.n_images;
            line["images"]           = R.images;
        }
        if (R.side_swap) line["side"] = R.side_swap == 1 ? "parked" : "resumed";
        if (chat) {  // shape of the output (sizes and a repetition score, no text)
            auto rep = [](const std::string & s) {  // share of repeated lines (a reasoning loop shows as high)
                std::unordered_map<std::string, int> seen;
                int lines = 0, dup = 0;
                size_t a = 0;
                while (a < s.size()) {
                    size_t b = s.find('\n', a);
                    if (b == std::string::npos) b = s.size();
                    if (b - a > 8) {
                        lines++;
                        dup += seen[s.substr(a, b - a)]++ > 0;
                    }
                    a = b + 1;
                }
                return lines ? (double) dup / lines : 0.0;
            };
            line["reasoning_chars"] = R.msg.reasoning_content.size();
            line["content_chars"]   = R.msg.content.size();
            line["tool_calls"]      = R.msg.tool_calls.size();
            line["reasoning_repeat"] = rep(R.msg.reasoning_content);
            line["content_repeat"]  = rep(R.msg.content);
        }
        S.last_end = now_sys;
        {
            std::lock_guard<std::mutex> lk(S.stats_mu);
            S.recent.push_back(line);
            while (S.recent.size() > 3000) S.recent.pop_front();
        }
        if (FILE * f = S.timing_log.empty() ? nullptr : fopen(S.timing_log.c_str(), "ab")) {
            const std::string l = line.dump() + "\n";
            fwrite(l.data(), 1, l.size(), f);
            fclose(f);
        }
    }
    const std::string slot_tag = S.slots.size() > 1 ? " [slot " + std::to_string(R.slot) + "]" : std::string();
    fprintf(stderr, "%s%s: prompt %d tokens (%d reused) in %.1f s, %d generated at %.1f tok/s (temp %.2f top_k %d top_p %.2f)%s%s\n",
            S.entries[(size_t) S.active].alias.c_str(), slot_tag.c_str(), R.n_prompt, R.n_reused, R.t_prompt, R.n_gen,
            R.n_gen / std::max(R.t_gen, 1e-9), sp.temp, sp.top_k, sp.top_p, R.spec.empty() ? "" : "; ", R.spec.c_str());
    if (!chat) {
        R.text = text;
        return true;
    }
    // Reuse the final parse above: parsing again would undo the bounded content.
    R.msg.set_tool_call_ids(ids_cache, gen_id);
    if (!R.msg.tool_calls.empty() && R.finish == "stop") R.finish = "tool_calls";
    if (const char * dir = std::getenv("E8_LOG_RAW")) {
        // debugging: the raw generated text of every chat turn with its final parse, and the request body (last 32 kept)
        static int  seq  = 0;
        const int   n    = seq++ % 32;
        const std::string base = std::string(dir) + "/raw-" + std::to_string(n);
        if (FILE * fr = fopen((base + ".txt").c_str(), "wb")) {
            fprintf(fr, "finish=%s n_gen=%d n_prompt=%d reused=%d ck_rewind=%d reasoning=%zu content=%zu calls=%zu\nprompt_top=%s\n----\n",
                    R.finish.c_str(), R.n_gen, R.n_prompt, R.n_reused, R.ck_rewind, R.msg.reasoning_content.size(),
                    R.msg.content.size(), R.msg.tool_calls.size(), R.prompt_top.c_str());
            fwrite(text.data(), 1, text.size(), fr);
            fclose(fr);
        }
        if (FILE * fb = fopen((base + ".req.json").c_str(), "wb")) {
            const std::string b = body.dump();
            fwrite(b.data(), 1, b.size(), fb);
            fclose(fb);
        }
    }
    return true;
}

json usage(const Result & R) {
    return { { "prompt_tokens", R.n_prompt }, { "completion_tokens", R.n_gen }, { "total_tokens", R.n_prompt + R.n_gen },
             { "prompt_tokens_details", { { "cached_tokens", R.n_reused } } } };
}

json timings(const Result & R) {
    return { { "prompt_n", R.n_prompt - R.n_reused }, { "prompt_ms", R.t_prompt * 1e3 },
             { "prompt_per_second", (R.n_prompt - R.n_reused) / std::max(R.t_prompt, 1e-9) }, { "predicted_n", R.n_gen },
             { "predicted_ms", R.t_gen * 1e3 }, { "predicted_per_second", R.n_gen / std::max(R.t_gen, 1e-9) } };
}

} // namespace

// Flags the Settings page may change (saved in ~/.shoehorn/settings.json, applied over the command line at start).
// Paths, host, port and the API key are not here: changing them would cut off the clients and the page itself.
struct SettingOpt {
    const char * flag, * def, * group, * help, * choices;  // choices: "a|b|c" or "" (free value)
};
const SettingOpt kSettings[] = {
    { "--ctx", "16384", "Context and memory", "Context window in tokens (prompt + answer).", "" },
    { "--kv", "f16", "Context and memory", "K cache type (q8_0 halves the RAM of f16, quality unchanged in tests).", "f16|q8_0|q4_0" },
    { "--kv-v", "", "Context and memory", "V cache type (empty: same as K; q5_1: 6 bits, near q8_0 quality).", "|f16|q8_0|q5_1|q4_0" },
    { "--idle-unload", "0", "Context and memory", "Free the GPU after this many idle seconds (0 = keep the model loaded).", "" },
    { "--sys-cache", "4", "Context and memory", "System prompts kept in RAM for new conversations (0 = off).", "" },
    { "--sys-cache-gb", "3", "Context and memory", "RAM cap of the system prompt cache, GB.", "" },
    { "--ckpt-every", "8192", "Context and memory", "Keep a recurrent checkpoint every N prompt tokens, so a prompt changed in the middle (an agent pruning old tool output) is read again from there, not from the start (0 = off).", "" },
    { "--ckpt-max", "8", "Context and memory", "Recurrent checkpoints kept per conversation (about 160 MB of RAM each on the 27B).", "" },
    { "--res-gpu-gb", "", "Context and memory", "Residual kept in VRAM, GB, or auto (faster verify; on 16 GB only about 1 GB fits). Empty: auto from 24 GB of VRAM up, else 0.", "" },
    { "--spec", "auto", "Speed", "Speculative decoding: auto, or a fixed draft length.", "" },
    { "--fast-prefill", "0", "Speed", "Read all but the last N prompt tokens without the residual (about 1.7x prefill; KLD 0.0028).", "" },
    { "--ubatch", "1024", "Speed", "Prompt batch size in tokens.", "" },
    { "--think-budget", "65536", "Reasoning", "Hard cap on reasoning tokens (0 = off; low/medium/high requests cap at 4K/32K/64K).", "" },
    { "--think-after-tool", "0", "Reasoning", "Reason on the turn after a tool result (a request's own setting wins).", "0|1" },
    { "--tool-temp", "0.6", "Sampling defaults", "Temperature inside tool calls (0 = the request's).", "" },
    { "--temperature", "1.0", "Sampling defaults", "Temperature for requests that set none.", "" },
    { "--top-p", "0.95", "Sampling defaults", "Top-p for requests that set none.", "" },
    { "--top-k", "20", "Sampling defaults", "Top-k for requests that set none.", "" },
    { "--min-p", "0", "Sampling defaults", "Min-p for requests that set none.", "" },
    { "--presence-penalty", "0", "Sampling defaults", "Presence penalty for requests that set none.", "" },
    { "--penalty-scope", "all", "Sampling defaults", "Where presence / frequency penalties apply: all, or answer (not in reasoning or tool calls; a request's penalty_scope wins).", "all|answer" },
};

int serve(const std::vector<std::string> & args_in) {
    // The Settings page's flags (~/.shoehorn/settings.json, or --settings PATH) go after the command line's, so they
    // win (the last occurrence of a flag counts). --wait-pid N: a restart, wait for the old process to free the port.
    std::vector<std::string> cmdline;  // the command line without --wait-pid, to start again with
    std::string              settings_file;
    int                      wait_for = 0;
    for (size_t i = 0; i < args_in.size(); i++) {
        if (args_in[i] == "--wait-pid" && i + 1 < args_in.size()) { wait_for = std::atoi(args_in[++i].c_str()); continue; }
        if (args_in[i] == "--settings" && i + 1 < args_in.size()) settings_file = args_in[i + 1];
        cmdline.push_back(args_in[i]);
    }
    if (wait_for > 0) sys::wait_pid(wait_for, 60000);
    if (settings_file.empty()) {
        const char * home = std::getenv("USERPROFILE") ? std::getenv("USERPROFILE") : std::getenv("HOME");
        if (home) settings_file = sys::join_path(sys::join_path(home, ".shoehorn"), "settings.json");
    }
    json settings = json::object();
    std::vector<std::string> args = cmdline;
    try {
        const std::string txt = settings_file.empty() ? std::string() : read_file(settings_file);
        if (!txt.empty()) settings = json::parse(txt);
    } catch (const std::exception & ex) {
        fprintf(stderr, "%s: %s (ignored)\n", settings_file.c_str(), ex.what());
    }
    if (settings.contains("flags") && settings["flags"].is_object()) {
        for (const auto & o : kSettings) {
            if (!settings["flags"].contains(o.flag) || !settings["flags"][o.flag].is_string()) continue;
            args.push_back(o.flag);
            args.push_back(settings["flags"][o.flag].get<std::string>());
        }
    }
    std::string model_path, res, host = "127.0.0.1", key_file, tmpl_file, kv = "f16", kv_v;
    int         port = 8090, n_ctx = 16384, gpu_layers = 999, threads = 0;
    int gpu_kv = -1, idle_unload = 0;
    bool kv_lock = false, side = true, preload = false;
    int  ubatch = 0;  // prompt batch size (0 = the model's default)
    int  fast_prefill = 0;  // > 0: read all but the last N prompt tokens without the residual
    int n_slots = 1, dense_slots = 1, draft_batch = 0;
    std::vector<int> slot_ctx;
    double kv_pool_gb = 0, res_gpu_gb = 0;
    bool   res_gpu_given = false;  // without --res-gpu-gb the GPU fit profile decides
    std::string router_url;
    std::vector<Entry> extra;
    std::string main_mmproj;  // --mmproj: the main model's vision encoder
    double      cache_gb = -1;
    auto        S = std::make_unique<Server>();
    S->cmdline       = cmdline;  // (S->port is set once the flags are read)
    S->args          = args;
    S->settings_file = settings_file;
    S->settings      = settings;
    for (size_t i = 2; i < args.size(); i++) {
        const std::string & a   = args[i];
        auto                val = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--res") res = val();
        else if (a == "--host") host = val();
        else if (a == "--port") port = std::atoi(val().c_str());
        else if (a == "--alias") S->alias = val();
        else if (a == "--also") {  // ALIAS=PATH[,RES][@CTX]
            std::string       v  = val();
            int               ectx = 0;
            if (const size_t at = v.rfind('@'); at != std::string::npos && at + 1 < v.size() &&
                v.find_first_not_of("0123456789", at + 1) == std::string::npos) {
                ectx = std::atoi(v.c_str() + at + 1);
                v.resize(at);
            }
            const size_t      eq = v.find('='), cm = v.find(',', eq == std::string::npos ? 0 : eq);
            if (eq == std::string::npos) {
                fprintf(stderr, "--also needs ALIAS=PATH[,RES]\n");
                return 1;
            }
            Entry e;
            e.alias = v.substr(0, eq);
            e.path  = v.substr(eq + 1, cm == std::string::npos ? std::string::npos : cm - eq - 1);
            if (cm != std::string::npos) e.res = v.substr(cm + 1);
            e.n_ctx = ectx;
            extra.push_back(std::move(e));
        }
        else if (a == "--api-key-file") key_file = val();
        else if (a == "--mmproj") main_mmproj = val();
        else if (a == "--chat-template-file") tmpl_file = val();
        else if (a == "--ctx") n_ctx = std::atoi(val().c_str());
        else if (a == "--gpu-kv") gpu_kv = std::atoi(val().c_str());
        else if (a == "--kv") kv = val();
        else if (a == "--kv-v") kv_v = val();
        else if (a == "--kv-lock") kv_lock = true;
        else if (a == "--ubatch") ubatch = std::atoi(val().c_str());
        else if (a == "--fast-prefill") fast_prefill = std::atoi(val().c_str());
        else if (a == "--ckpt-every") S->ckpt_every = std::max(0, std::atoi(val().c_str()));
        else if (a == "--ckpt-max") S->ckpt_max = std::max(0, std::atoi(val().c_str()));
        else if (a == "--no-side") side = false;
        else if (a == "--slots") n_slots = std::max(1, std::atoi(val().c_str()));
        // the dense model's own slots: each extra slot moves its KV to RAM and gathers it every verify (27B: 18-27
        // vs 47-53 tok/s at 15K context), so --slots applies to the expert models (parked states) and this stays 1
        else if (a == "--dense-slots") dense_slots = std::max(1, std::atoi(val().c_str()));
        else if (a == "--slot-ctx") {  // VRAM slots' contexts, e.g. 409600,116736 (--ctx should be the biggest)
            slot_ctx.clear();
            const std::string v = val();
            for (size_t i = 0; i < v.size();) {
                const size_t j = v.find(',', i);
                slot_ctx.push_back(std::atoi(v.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
                i = j == std::string::npos ? v.size() : j + 1;
            }
        }
        else if (a == "--kv-pool-gb") kv_pool_gb = std::atof(val().c_str());
        else if (a == "--res-gpu-gb") {  // G, or "auto" (all free VRAM but 3 GB)
            const std::string v = val();
            res_gpu_gb          = v == "auto" ? -1 : std::atof(v.c_str());
            res_gpu_given       = true;
        }
        else if (a == "--draft-batch") draft_batch = std::max(1, std::atoi(val().c_str()));
        else if (a == "--gpu-layers") gpu_layers = std::atoi(val().c_str());
        else if (a == "--expert-cache-gb") cache_gb = std::atof(val().c_str());
        else if (a == "--threads") threads = std::atoi(val().c_str());
        else if (a == "--mtp") S->mtp = std::atoi(val().c_str());
        else if (a == "--echo") S->echo = std::atoi(val().c_str()) != 0;
        else if (a == "--drop-reasoning") S->drop_reasoning = std::atoi(val().c_str()) != 0;
        else if (a == "--keep-reasoning-tail") S->keep_reasoning_tail = std::max(0, std::atoi(val().c_str()));
        else if (a == "--think-after-tool") S->think_after_tool = std::atoi(val().c_str()) != 0;
        else if (a == "--sys-cache") S->sys_cache_max = std::atoi(val().c_str());
        else if (a == "--sys-cache-gb") S->sys_cache_gb = std::atof(val().c_str());
        else if (a == "--think-budget") S->think_budget = std::atoi(val().c_str());
        else if (a == "--idle-unload") idle_unload = std::atoi(val().c_str());
        else if (a == "--temperature" || a == "--temp") S->defaults.temp = (float) std::atof(val().c_str());
        else if (a == "--top-p") S->defaults.top_p = (float) std::atof(val().c_str());
        else if (a == "--top-k") S->defaults.top_k = std::atoi(val().c_str());
        else if (a == "--min-p") S->defaults.min_p = (float) std::atof(val().c_str());
        else if (a == "--presence-penalty") S->defaults.presence_penalty = (float) std::atof(val().c_str());
        else if (a == "--penalty-scope") S->penalty_scope = val();
        else if (a == "--unload-router") router_url = val();
        else if (a == "--hw-monitor") S->hw_url = val();
        else if (a == "--models-file") S->models_file = val();
        else if (a == "--timing-log") S->timing_log = val();
        else if (a == "--encoder-url") S->encoder_url = val();
        else if (a == "--tool-temp") S->tool_temp = (float) std::atof(val().c_str());
        else if (a == "--spec") {
            const std::string v = val();
            S->spec_auto        = v == "auto";
            S->spec_k           = S->spec_auto ? runtime::SpecDecoder::kMaxK : std::max(1, std::min(runtime::SpecDecoder::kMaxK, std::atoi(v.c_str())));
        } else if (a == "--settings") val();  // read above
        else if (a == "--preload") preload = true;
        else if (model_path.empty() && a[0] != '-') model_path = a;
        else {
            fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 1;
        }
    }
    // no model on the command line: serve the model list file's models (all of them live there anyway)
    if (S->models_file.empty()) {
        const char * home = std::getenv("USERPROFILE") ? std::getenv("USERPROFILE") : std::getenv("HOME");
        if (home) S->models_file = sys::join_path(sys::join_path(home, ".shoehorn"), "models.json");
    }
    bool listed = false;
    if (model_path.empty() && !S->models_file.empty()) {
        try {
            const json f = json::parse(read_file(S->models_file));
            listed       = f.contains("models") && f["models"].is_array() && !f["models"].empty();
        } catch (...) {}
    }
    if (model_path.empty() && !listed) {
        fprintf(stderr, "usage: shoehorn serve [<model.gguf>] [--res r.gguf] [--host H] [--port 8090] [--alias NAME]\n"
                        "         [--api-key-file F] [--chat-template-file F] [--ctx 16384] [--kv f16|q8_0|q4_0] [--spec auto|K]\n"
                        "         [--kv-v TYPE (V cache type, default: --kv)] [--kv-lock (keep the RAM KV in physical memory)]\n"
                        "         [--slots N (sequences kept, one per conversation)] [--kv-pool-gb G (RAM KV of all slots)]\n"
                        "         [--res-gpu-gb G|auto (residual kept in VRAM, faster verify; the rest streams from RAM)]\n"
                        "         [--no-side (one slot: no parked side sequence for unrelated requests)]\n"
                        "         [--sys-cache N (system prompts kept in RAM for new conversations, default 4; 0 = off)]\n"
                        "         [--sys-cache-gb G (RAM cap of those, default 3)]\n"
                        "         [--draft-batch N (slots: requests drafted together, default min(slots, 2))]\n"
                        "         [--gpu-layers N] [--expert-cache-gb G] [--threads N] [--mtp N (0 = off)]\n"
                        "         [--idle-unload SEC (load on demand, free after SEC idle)] [--preload (load at start anyway)]\n"
                        "         [--unload-router URL]\n"
                        "         [--hw-monitor URL (LibreHardwareMonitor web server, for CPU / RAM temperatures;\n"
                        "          default http://127.0.0.1:8085, \"\" = off)]\n"
                        "         [--models-file PATH (models added from the Models page, default ~/.shoehorn/models.json)]\n"
                        "         [--mmproj enc.gguf (vision encoder of the main model: images in chat messages)]\n"
                        "         [--encoder-url http://HOST:PORT (a remote `shoehorn encode-server`; local encoder on failure)]\n"
                        "         [--temperature 1.0] [--top-p 0.95] [--top-k 20] [--min-p 0] [--presence-penalty 0] (request defaults)\n"
                        "         [--fast-prefill N (read all but the last N prompt tokens without the residual: ~2x prefill)]\n"
                        "         [--tool-temp 0.6 (temperature inside <tool_call> blocks; 0 = the request's)]\n"
                        "         [--think-budget N (reasoning token cap, default 65536)] [--think-after-tool 0|1]\n"
                        "         [--drop-reasoning 0|1 (cut earlier reasoning from the prompt; default 0)]\n"
                        "         [--keep-reasoning-tail N (with --drop-reasoning 1: chars of each kept, default 0)]\n"
                        "         [--timing-log FILE (JSON lines of per-request timings, no content)]\n"
                        "  without <model.gguf>: the models of the model list file (--models-file)\n");
        return 1;
    }
    if (!key_file.empty()) {  // last non-comment line (same format as the llama-server key file)
        std::istringstream ks(read_file(key_file));
        for (std::string line; std::getline(ks, line);) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty() && line[0] != '#') S->api_key = line;
        }
    }
    if (S->alias.empty() && !model_path.empty()) {
        S->alias = model_path.substr(model_path.find_last_of("/\\") + 1);
    }

    // tokenizer + chat templates (llama.cpp, vocab only)
    llama_backend_init();
    S->entries.reserve(64);  // entries added while serving never move the existing ones (see add_entry)
    S->tmpl_file = tmpl_file;
    S->port      = port;
    // One model list for all models (the Models page can remove any of them): the model file. The command line's
    // models (the main one and --also) are merged into it at the front, in their order, unless the page removed them
    // earlier ("removed" in the file, so a restart does not bring them back); for those it lists, the command line
    // keeps the path current. A model whose files are missing is skipped.
    if (!S->models_file.empty()) {
        try {
            const std::string txt = read_file(S->models_file);
            if (!txt.empty()) S->models_cfg = json::parse(txt);
        } catch (const std::exception & ex) {
            fprintf(stderr, "%s: %s\n", S->models_file.c_str(), ex.what());
        }
    }
    if (!S->models_cfg.is_object()) S->models_cfg = json::object();
    if (!S->models_cfg.contains("models") || !S->models_cfg["models"].is_array()) S->models_cfg["models"] = json::array();
    {
        std::vector<Entry> cmd;
        Entry              main;
        main.alias = S->alias;
        main.path  = model_path;
        main.res   = res;
        if (!model_path.empty()) cmd.push_back(std::move(main));
        for (auto & e : extra) cmd.push_back(std::move(e));
        for (const Entry & c : cmd) S->cmd_aliases.push_back(c.alias);
        json &       ms      = S->models_cfg["models"];
        const json & removed = S->models_cfg.contains("removed") && S->models_cfg["removed"].is_array() ? S->models_cfg["removed"] : json::array();
        size_t       front   = 0;  // where the next command-line model goes when the file does not list it yet
        bool         changed = false;
        for (const Entry & c : cmd) {
            if (std::find(removed.begin(), removed.end(), json(c.alias)) != removed.end()) continue;
            auto it = std::find_if(ms.begin(), ms.end(), [&](const json & m) { return m.value("alias", std::string()) == c.alias; });
            if (it == ms.end()) {
                json j = { { "alias", c.alias }, { "path", c.path }, { "res", c.res } };
                if (c.n_ctx > 0) j["ctx"] = c.n_ctx;
                ms.insert(ms.begin() + (long long) front++, j);
                changed = true;
            } else {
                // the command line's models come first, in its order (the first one is the default)
                const size_t at = (size_t) (it - ms.begin());
                if (at != front) {
                    json j = *it;
                    ms.erase(it);
                    ms.insert(ms.begin() + (long long) front, j);
                    changed = true;
                }
                json & e = ms[front++];
                if (e.value("path", std::string()) != c.path || e.value("res", std::string()) != c.res ||
                    e.value("ctx", 0) != c.n_ctx) {
                    e["path"] = c.path;
                    e["res"]  = c.res;
                    if (c.n_ctx > 0) e["ctx"] = c.n_ctx;
                    else e.erase("ctx");
                    changed = true;
                }
            }
        }
        if (changed) save_models(*S);
    }
    for (const auto & m : S->models_cfg["models"]) {
        Entry e;
        e.alias = m.value("alias", std::string());
        e.path  = m.value("path", std::string());
        e.res   = m.value("res", std::string());
        e.mmproj = m.value("mmproj", std::string());
        e.n_ctx  = m.value("ctx", 0);
        e.chat_template = m.value("chat_template", std::string());
        e.pass_effort   = m.value("pass_effort", false);
        if (m.contains("slot_ctx") && m["slot_ctx"].is_array())
            for (const auto & c : m["slot_ctx"])
                if (c.is_number_integer() && c.get<int>() > 0) e.slot_ctx.push_back(c.get<int>());
        if (e.mmproj.empty()) {  // a single mmproj*.gguf next to the model
            std::error_code ec;
            std::vector<std::string> found;
            for (const auto & f : std::filesystem::directory_iterator(std::filesystem::path(e.path).parent_path(), ec)) {
                const std::string n = f.path().filename().string();
                if (n.rfind("mmproj", 0) == 0 && f.path().extension() == ".gguf") found.push_back(f.path().string());
            }
            if (found.size() == 1) e.mmproj = found[0];
        }
        if (S->entries.empty() && !main_mmproj.empty()) e.mmproj = main_mmproj;
        std::string err;
        if (e.alias.empty() || std::any_of(S->entries.begin(), S->entries.end(), [&](const Entry & x) { return x.alias == e.alias; }))
            continue;
        if (!load_vocab(e, tmpl_file, err)) {
            fprintf(stderr, "%s: skipped %s: %s\n", S->models_file.c_str(), e.alias.c_str(), err.c_str());
            continue;
        }
        S->entries.push_back(std::move(e));
    }
    if (S->entries.empty()) {
        fprintf(stderr, "no model to serve: every model in %s was removed or is missing\n", S->models_file.c_str());
        return 1;
    }

    model::LoadOptions o;
    o.n_gpu_layers    = gpu_layers;
    o.n_ctx           = n_ctx;
    o.gpu_kv = gpu_kv;
    o.n_threads       = threads;
    auto kv_type = [](const std::string & t, ggml_type & out) {
        if (t == "f16") out = GGML_TYPE_F16;
        else if (t == "q8_0") out = GGML_TYPE_Q8_0;
        else if (t == "q4_0") out = GGML_TYPE_Q4_0;
        else if (t == "q5_1") out = GGML_TYPE_Q5_1;
        else return false;
        return true;
    };
    if (!kv_type(kv, o.kv_type) || (!kv_v.empty() && !kv_type(kv_v, o.kv_type_v))) {
        fprintf(stderr, "error: KV cache types are f16, q8_0, q5_1 or q4_0\n");
        return 1;
    }
    S->config = { { "ctx", n_ctx }, { "kv", kv }, { "kv_v", kv_v.empty() ? kv : kv_v }, { "slots", n_slots } };
    o.kv_lock         = kv_lock;
    S->fast_prefill   = fast_prefill;
    if (ubatch > 0) o.n_ubatch = ubatch;
    o.side_seq        = side && dense_slots == 1;
    o.n_slots         = dense_slots;
    o.slot_ctx        = slot_ctx;
    S->generic_slots  = n_slots;
    o.kv_pool_gb      = kv_pool_gb;
    o.draft_batch     = dense_slots > 1 ? (draft_batch > 0 ? std::min(draft_batch, dense_slots) : std::min(dense_slots, 2)) : 1;
    S->draft_batch    = o.draft_batch;
    o.residual_path   = res;
    o.res_gpu_gb      = res_gpu_given ? res_gpu_gb : gpu_fit().res_in_vram ? -1 : 0;
    o.expert_cache_gb = cache_gb;
    o.max_record      = n_slots > 1 ? 64 : S->spec_k + 1;  // slots: a joint verify's sequences (VRAM: see qwen35.cpp)
    o.mtp             = S->mtp > 0;
    S->router_url = router_url;
    Server * sp = S.get();
    S->load     = [sp, o, router_url](int idx, std::string & e) {
        {
            std::lock_guard<std::mutex> lk(sp->stats_mu);
            sp->forwarded.clear();
        }
        bool unloaded = false;
        if (!router_url.empty()) {  // free the GPU: unload whatever the llama-server router has loaded
            httplib::Client  rc(router_url);
            httplib::Headers hd = { { "Authorization", "Bearer " + sp->api_key } };
            std::vector<std::string> asked;
            for (int tries = 0; tries < 60; tries++) {
                auto r = rc.Get("/v1/models", hd);
                if (!r || r->status != 200) {  // no router: nothing to free
                    fprintf(stderr, "router %s: %s\n", router_url.c_str(),
                            r ? ("HTTP " + std::to_string(r->status)).c_str() : httplib::to_string(r.error()).c_str());
                    break;
                }
                std::vector<std::string> busy;
                try {
                    const json list = json::parse(r->body);
                    for (auto & m : list.at("data")) {
                        const std::string st = m.contains("status") ? m["status"].value("value", std::string()) : std::string();
                        if (st == "loaded" || st == "loading") busy.push_back(m.value("id", std::string()));
                    }
                } catch (const std::exception &) {
                    break;
                }
                if (busy.empty()) break;
                for (auto & id : busy) {  // once per model; the router takes ~15 s to stop it
                    if (std::find(asked.begin(), asked.end(), id) != asked.end()) continue;
                    asked.push_back(id);
                    auto u = rc.Post("/models/unload", hd, json{ { "model", id } }.dump(), "application/json");
                    fprintf(stderr, "router: unloading %s (%s)\n", id.c_str(), u ? std::to_string(u->status).c_str() : "no response");
                }
                unloaded = true;
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }
        // the router reports a model unloaded before its process has released the VRAM: wait for the memory
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU); dev && unloaded) {
            size_t fr = 0, tot = 0, last = 0;
            for (int i = 0; i < 120; i++) {
                ggml_backend_dev_memory(dev, &fr, &tot);
                if (fr + (size_t) 1.5e9 >= tot || (i > 4 && fr == last)) break;
                last = fr;
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        model::LoadOptions lo = o;
        lo.residual_path      = sp->entries[(size_t) idx].res;
        if (sp->entries[(size_t) idx].n_ctx > 0) lo.n_ctx = sp->entries[(size_t) idx].n_ctx;
        if (const auto & sc = sp->entries[(size_t) idx].slot_ctx; !sc.empty()) {
            lo.slot_ctx = sc;
            lo.n_slots  = (int) sc.size();
            lo.side_seq = false;
            lo.n_ctx    = *std::max_element(sc.begin(), sc.end());
        }
        if (lo.res_gpu_gb < 0 && !sp->entries[(size_t) idx].mmproj.empty()) {  // auto budget: room for the encoder
            std::error_code ec;
            const auto      sz = std::filesystem::file_size(sp->entries[(size_t) idx].mmproj, ec);
            if (!ec) lo.res_gpu_reserve_gb += sz / 1e9 + kEncoderComputeGb + 0.5;
        }
        sp->model             = model::load_causal_lm(sp->entries[(size_t) idx].path, lo, e);
        if (!sp->model) {
            e = "load failed: " + e;
            return false;
        }
        sp->q35 = dynamic_cast<model::Qwen35 *>(sp->model.get());
        sp->sm  = sp->q35;
        sp->rw  = dynamic_cast<model::Rewindable *>(sp->model.get());
        if (auto * q4 = dynamic_cast<model::Qwen4Exp *>(sp->model.get()); q4 && q4->vram_slots()) sp->sm = q4;
        if (sp->q35 && sp->q35->has_residual()) sp->q35->set_fast_prefill(sp->fast_prefill);
        sp->slots.clear();
        sp->drafter.reset();
        // VRAM slots run the one-sequence path, a cycle each in turn, unless E8_VRAM_LANES=1: then, as with the KV in
        // RAM, a slot drafter and the two lanes (lockstep drafting and joint verifies over the slots, Qwen35::eval_multi_vram)
        static const bool vram_lanes = std::getenv("E8_VRAM_LANES") && std::atoi(std::getenv("E8_VRAM_LANES")) != 0;
        if (sp->q35 && sp->q35->n_slots() > 1 && (!sp->q35->vram_slots() || vram_lanes) && sp->q35->has_residual()) {
            auto d = std::make_unique<model::Qwen35>();
            if (!sp->q35->make_slot_drafter(*d, std::max(1, o.draft_batch), e)) {
                e = "slot drafter: " + e;
                return false;
            }
            sp->drafter = std::move(d);
        }
        sp->active = idx;
        fprintf(stderr, "%s loaded in %.1f s\n", sp->entries[(size_t) idx].alias.c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    };
    std::string err;
    if (idle_unload <= 0 && !S->load(0, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    // hardware sensors: GPU (NVML), drive temperatures, and, when LibreHardwareMonitor's web server answers, its
    // temperature and voltage sensors (CPU, memory modules, GPU memory, board); every 2 s, so /stats never waits on them
    std::thread([sp] {
        // a sensor server without a snapshot stamp (LibreHardwareMonitor, older shoehorn-hwmon) that stops sampling
        // keeps answering with the same bytes; live readings always move, so an unchanged body for 30 s is stale
        size_t                                body_hash = 0;
        std::chrono::steady_clock::time_point body_since = std::chrono::steady_clock::now();
        for (;;) {
            json h = json::object();
            const sys::GpuSensors g = sys::gpu_sensors();
            if (g.ok) {
                h["gpu"] = { { "temp_c", g.temp_c }, { "power_w", g.power_w }, { "mem_util", g.mem_util }, { "fan_pct", g.fan_pct } };
                if (g.vram_total) {
                    h["gpu"]["vram_total"] = g.vram_total;
                    h["gpu"]["vram_used"]  = g.vram_used;
                }
                if (g.pcie_rx_gbs >= 0) {
                    h["gpu"]["pcie_rx_gbs"] = g.pcie_rx_gbs;
                    h["gpu"]["pcie_tx_gbs"] = g.pcie_tx_gbs;
                }
            }
            h["drives"] = json::array();
            for (const auto & d : sys::drive_temps()) h["drives"].push_back({ { "name", d.name }, { "temp_c", d.temp_c } });
            if (!sp->hw_url.empty()) {
                httplib::Client c(sp->hw_url);
                c.set_connection_timeout(0, 300000);
                c.set_read_timeout(1, 0);
                if (auto r = c.Get("/data.json"); r && r->status == 200) {
                    // the tree: root > computer > hardware > (sub-hardware or sensor group) > ... > sensors; a sensor
                    // carries SensorId ("/amdcpu/0/temperature/2"), Type and Value ("45.5 C")
                    json sensors = json::array();
                    std::function<void(const json &, int, const std::string &)> walk = [&](const json & n, int depth, const std::string & hw) {
                        if (!n.is_object()) return;
                        const std::string id = n.value("SensorId", std::string()), here = depth == 2 ? n.value("Text", std::string()) : hw;
                        const std::string type = n.value("Type", std::string());
                        if (!id.empty() && (type == "Temperature" || type == "Voltage" || type == "Fan" || type == "Power")) {
                            const std::string v = n.value("Value", std::string());
                            char *            end = nullptr;
                            const double      t   = std::strtod(v.c_str(), &end);
                            const size_t      a   = id.find('/', 1);
                            if (end != v.c_str())
                                sensors.push_back({ { "kind", id.substr(1, a == std::string::npos ? std::string::npos : a - 1) },
                                                    { "hw", here }, { "name", n.value("Text", std::string()) },
                                                    { type == "Voltage" ? "v" : type == "Fan" ? "rpm" : type == "Power" ? "w" : "c", t } });
                        }
                        if (n.contains("Children") && n["Children"].is_array())
                            for (const auto & ch : n["Children"]) walk(ch, depth + 1, here);
                    };
                    try {
                        const json root = json::parse(r->body);
                        // shoehorn-hwmon stamps each snapshot ("Updated", Unix ms); a stalled sampler would otherwise
                        // keep serving its last values. LibreHardwareMonitor's own server has no stamp: taken as fresh.
                        const long long now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                                     std::chrono::system_clock::now().time_since_epoch()).count();
                        const size_t hash = std::hash<std::string>{}(r->body);
                        if (hash != body_hash) {
                            body_hash  = hash;
                            body_since = std::chrono::steady_clock::now();
                        }
                        const long long unchanged_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                                           std::chrono::steady_clock::now() - body_since).count();
                        const long long age_ms = root.contains("Updated") && root["Updated"].is_number()
                                                     ? now_ms - root["Updated"].get<long long>()
                                                     : (unchanged_ms > 30000 ? unchanged_ms : 0);
                        if (age_ms > 10000) {
                            h["sensors_stale_s"] = age_ms / 1000;
                            h["sensors"]         = json::array();
                        } else {
                            walk(root, 0, "");
                            h["sensors"] = sensors;
                            if (root.contains("Skipped") && root["Skipped"].is_array() && !root["Skipped"].empty())
                                h["sensors_skipped"] = root["Skipped"];
                        }
                    } catch (...) {}
                }
            }
            if (!h.contains("sensors")) {  // Linux: the hwmon drivers' sensors, under the same names
                json sensors = json::array();
                for (const auto & b : sys::board_sensors()) {
                    json s = { { "kind", b.kind }, { "hw", b.hw }, { "name", b.name }, { b.power ? "w" : b.fan ? "rpm" : b.volt ? "v" : "c", b.value } };
                    if (b.pwm >= 0) s["pwm"] = b.pwm;
                    if (b.pwm_auto >= 0) s["auto"] = b.pwm_auto == 1;
                    sensors.push_back(s);
                }
                if (!sensors.empty()) h["sensors"] = sensors;
            }
            // when this snapshot was taken: the pages flag readings that stop updating (a hung sensor query here)
            h["at"] = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
            {
                std::lock_guard<std::mutex> lk(sp->hw_mu);
                sp->hw = std::move(h);
            }
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
    }).detach();

    if (idle_unload > 0 && preload) {  // --preload (a restart from the Settings page): load now, not on the first request
        std::thread([sp] {
            Turn turn(*sp, true);
            std::string e;
            if (!sp->model && !sp->load(0, e)) fprintf(stderr, "preload: %s\n", e.c_str());
        }).detach();
    }
    // free the model after S->idle_unload seconds without requests; always running, so the dashboard can switch it on
    // and off without a restart. It takes the turn, so it never cuts into a generation, and checks again once it has it.
    S->idle_unload = std::max(0, idle_unload);
    std::thread([sp] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            const int lim = sp->idle_unload;
            if (lim <= 0 || !sp->model ||
                std::chrono::steady_clock::now() - sp->last_used < std::chrono::seconds(lim)) continue;
            Turn turn(*sp, true);
            const int lim2 = sp->idle_unload;
            if (lim2 > 0 && sp->model && std::chrono::steady_clock::now() - sp->last_used >= std::chrono::seconds(lim2)) {
                sp->drafter.reset();
                sp->q35 = nullptr;
                sp->sm  = nullptr;
                sp->rw  = nullptr;
                sp->model.reset();
                sp->slots.clear();
                fprintf(stderr, "idle for %d s: model unloaded\n", lim2);
            }
        }
    }).detach();

    if (!S->timing_log.empty()) {  // the dashboard starts with the last requests from the timing log
        std::ifstream tl(S->timing_log);
        std::deque<std::string> tail;
        for (std::string l; std::getline(tl, l);) {
            tail.push_back(l);
            if (tail.size() > 3000) tail.pop_front();
        }
        std::lock_guard<std::mutex> lk(S->stats_mu);
        for (auto & l : tail) {
            try {
                S->recent.push_back(json::parse(l));
            } catch (...) {}
        }
    }
    httplib::Server http;
    auto authorized = [&](const httplib::Request & req, httplib::Response & resp) {
        if (S->api_key.empty() || req.get_header_value("Authorization") == "Bearer " + S->api_key) return true;
        resp.status = 401;
        resp.set_content(json{ { "error", { { "message", "invalid API key" }, { "type", "authentication_error" } } } }.dump(),
                         "application/json");
        return false;
    };
    http.Get("/health", [](const httplib::Request &, httplib::Response & resp) {
        resp.set_content(R"({"status":"ok"})", "application/json");
    });
    // dashboard: numbers only (the timing-log lines of recent requests and the live state), no prompts or outputs
    http.Get("/dashboard", [](const httplib::Request &, httplib::Response & resp) {
        static const char * page =
#include "dashboard.inc"
            ;
        resp.set_content(page, "text/html; charset=utf-8");
    });
    http.Get("/sensors", [](const httplib::Request &, httplib::Response & resp) {  // temperatures, voltages, power
        static const char * page =
#include "sensors.inc"
            ;
        resp.set_content(page, "text/html; charset=utf-8");
    });
    // /stats?since=T: only the timing lines after T (the dashboard polls with its newest line's t)
    http.Get("/favicon.ico", [](const httplib::Request &, httplib::Response & resp) {  // the dashboard's mark
        resp.set_header("Cache-Control", "max-age=86400");
        resp.set_content(R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="7" fill="#08090a"/>)"
                         R"(<path d="M13.2 4h5.6a2 2 0 0 1 2 2v5c0 2.5 3.2 5.7 3.2 10.8 0 4.2-3.8 6.7-8 6.7s-8-2.5-8-6.7c0-5.1 3.2-8.3 3.2-10.8V6a2 2 0 0 1 2-2z" fill="#d9a54a"/>)"
                         R"(<circle cx="16" cy="7.6" r="1.5" fill="#08090a"/></svg>)", "image/svg+xml");
    });
    http.Get("/stats", [&](const httplib::Request & req, httplib::Response & resp) {
        const double since = req.has_param("since") ? std::atof(req.get_param_value("since").c_str()) : -1;
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        json out;
        {
            std::lock_guard<std::mutex> lk(S->stats_mu);
            out["recent"] = json::array();
            for (auto & r : S->recent)
                if (r.value("t", 0.0) > since) out["recent"].push_back(r);
            out["live"] = { { "busy", S->live_busy.load() || S->live_active.load() > 0 }, { "model", S->live_model }, { "gen", S->live_gen.load() },
                            { "gen_total", S->live_gen_total.load() }, { "active", S->live_active.load() },
                            { "prompt", S->live_prompt.load() }, { "elapsed_s", (now_ms - S->live_start_ms.load()) / 1e3 } };
            if (S->live_busy && S->live_reading) {  // prompt tokens read so far (cached ones count as read)
                out["live"]["reading"] = true;
                out["live"]["read"]    = std::min(S->live_prompt.load(), S->live_read_base.load() + model::traffic::prefill_done.load());
            }
            if (!S->recent.empty()) out["live"]["last_end_s"] = now_ms / 1e3 - S->recent.back().value("t", 0.0);
        }
        json models = json::array();
        for (auto & e : S->entries) models.push_back(e.alias);
        out["models"] = models;
        out["loaded"] = S->model ? S->entries[(size_t) S->active].alias : "";
        out["idle_unload"] = S->idle_unload.load();
        out["config"] = S->config;
        if (!S->model) {  // a model the router serves: its name; context and KV settings are the router's, not ours
            std::lock_guard<std::mutex> lk(S->stats_mu);
            if (!S->forwarded.empty()) {
                out["loaded"] = S->forwarded;
                out["config"] = json::object();
            }
        }
        {  // vision encoder (the dashboard's images panel)
            json enc = { { "vision", false }, { "local", "" } };
            for (auto & e : S->entries) {
                if (!e.mmproj.empty()) enc["vision"] = true;
                if (e.mtmd) enc["local"] = e.mtmd_gpu ? "gpu" : "cpu";
            }
            if (!S->encoder_url.empty()) {
                std::lock_guard<std::mutex> lk(S->stats_mu);
                enc["url"]     = S->encoder_url;
                const auto now = std::chrono::steady_clock::now();
                enc["skip_s"]  = now < S->encoder_down_until ? std::chrono::duration<double>(S->encoder_down_until - now).count() : 0.0;
                enc["error"]   = S->encoder_error;
                enc["fail_t"]  = S->encoder_fail_t;
                enc["ok_t"]    = S->encoder_ok_t;
            }
            out["encoder"] = enc;
        }
        {  // where the model lives (the dashboard's memory view)
            json   mem = json::object();
            size_t fr = 0, tot = 0;
            if (ggml_backend_dev_t g = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) ggml_backend_dev_memory(g, &fr, &tot);
            const auto si = sys::query();
            {  // NVML sees every process's VRAM; cudaMemGetInfo under WDDM only this one's
                std::lock_guard<std::mutex> lk(S->hw_mu);
                if (S->hw.contains("gpu") && S->hw["gpu"].contains("vram_total")) {
                    tot = S->hw["gpu"]["vram_total"].get<unsigned long long>();
                    fr  = tot - std::min<unsigned long long>(tot, S->hw["gpu"]["vram_used"].get<unsigned long long>());
                }
            }
            mem["vram_total"] = tot;
            mem["vram_free"]  = fr;
            mem["ram_total"]  = si.ram_total;
            mem["ram_avail"]  = si.ram_avail;
            if (S->model) {
                mem["weights_gpu"] = S->model->gpu_weight_bytes();
                mem["weights_cpu"] = S->model->cpu_weight_bytes();
                if (auto * q4 = dynamic_cast<model::Qwen4Exp *>(S->model.get())) {
                    // the experts are read from the file mapping (the OS file cache, not process memory), the hot ones
                    // copied into VRAM slots
                    mem["experts_gpu"]    = q4->expert_cache_bytes();
                    mem["experts_mapped"] = S->model->cpu_weight_bytes();
                    mem["weights_cpu"]    = 0;
                    // what the weights are made of, by tensor type (experts apart), and the tables read on the host from
                    // the file mapping: the token embeddings and the n-gram table, which never enter VRAM
                    const ggml_tensor * emb = q4->host_tok_embd(), * ple = q4->host_ple_table();
                    std::map<std::pair<bool, std::string>, uint64_t> by;
                    for (const ggml_tensor * t : q4->gguf().tensors()) {
                        if (t == emb || t == ple) continue;
                        if (emb && !std::strcmp(t->name, emb->name)) continue;
                        if (ple && !std::strcmp(t->name, ple->name)) continue;
                        by[{ std::strstr(t->name, "_exps") != nullptr, ggml_type_name(t->type) }] += ggml_nbytes(t);
                    }
                    json types = json::array();
                    for (auto & [key, bytes] : by) types.push_back({ { "expert", key.first }, { "type", key.second }, { "bytes", bytes } });
                    mem["weight_types"] = types;
                    json host = json::array();
                    if (emb) host.push_back({ { "what", "embeddings" }, { "type", ggml_type_name(emb->type) }, { "bytes", ggml_nbytes(emb) } });
                    if (ple) host.push_back({ { "what", "ngram" }, { "type", ggml_type_name(ple->type) }, { "bytes", ggml_nbytes(ple) } });
                    mem["host_tables"] = host;
                } else if (auto * ds = dynamic_cast<model::Deepseek41 *>(S->model.get())) {
                    mem["experts_gpu"]    = ds->expert_cache_bytes();
                    mem["experts_mapped"] = S->model->cpu_weight_bytes();
                    mem["weights_cpu"]    = 0;
                } else if (auto * g5 = dynamic_cast<model::Glm5Next *>(S->model.get())) {
                    mem["experts_gpu"]    = g5->expert_cache_bytes();
                    mem["experts_mapped"] = S->model->cpu_weight_bytes();
                    mem["weights_cpu"]    = 0;
                }
            }
            if (S->q35) {
                mem["residual"]   = S->q35->residual_bytes();
                mem["residual_gpu"] = S->q35->residual_gpu_bytes();
                mem["base_type"]    = S->q35->pack_base_type();
                mem["residual_type"] = S->q35->pack_residual_type();
                mem["kv_ram"]     = S->q35->kv_committed_bytes();
                mem["side_parked"] = S->q35->has_side() ? S->q35->side_n_past() : 0;
            }
            out["mem"] = mem;
        }
        {
            std::lock_guard<std::mutex> lk(S->hw_mu);
            out["hw"] = S->hw;
        }
        out["hw"]["vram_read"] = model::traffic::vram_read.load();  // weight bytes read since start (see traffic.h)
        out["hw"]["ram_read"]  = model::traffic::ram_read.load();
        if (S->model) out["config"]["ctx"] = S->model->n_ctx();  // the loaded model's own context
        if (S->q35) out["config"]["window"] = S->q35->gpu_kv();
        // VRAM slots: n_ctx / gpu_kv follow whichever slot ran last; show the main (biggest) slot and list them all
        if (S->sm && S->sm->n_slots() > 1) {
            int big = 0;
            json sl = json::array();
            for (int s = 0; s < S->sm->n_slots(); s++) {
                big = std::max(big, S->sm->slot_ctx(s));
                sl.push_back(S->sm->slot_ctx(s));
            }
            out["config"]["ctx"] = big;
            out["config"]["window"] = big;
            out["config"]["slot_ctx"] = sl;
            // how full each slot is (tokens it holds now) and which one ran last
            json used = json::array();
            for (int s = 0; s < S->sm->n_slots(); s++) used.push_back(S->sm->slot_n_past(s));
            out["config"]["slot_used"] = used;
            if (auto * q4 = dynamic_cast<model::Qwen4Exp *>(S->model.get())) out["config"]["slot_active"] = q4->cur_slot();
        }
        resp.set_header("Cache-Control", "no-store");
        // pages served from this machine or the local network (a client's dashboard, on any LAN device) may read the numbers
        const std::string origin = req.get_header_value("Origin");
        auto lan_origin = [](const std::string & o) {
            if (o.rfind("http://", 0) != 0) return false;
            const std::string h = o.substr(7, o.find(':', 7) == std::string::npos ? std::string::npos : o.find(':', 7) - 7);
            if (h == "localhost" || h.rfind("127.", 0) == 0 || h.rfind("10.", 0) == 0 || h.rfind("192.168.", 0) == 0) return true;
            if (h.rfind("172.", 0) == 0) {  // 172.16.0.0/12
                const int b = std::atoi(h.c_str() + 4);
                return b >= 16 && b <= 31;
            }
            return false;
        };
        if (lan_origin(origin)) {
            resp.set_header("Access-Control-Allow-Origin", origin);
            resp.set_header("Vary", "Origin");
        }
        resp.set_content(out.dump(), "application/json");
    });
    http.Get("/v1/models", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!authorized(req, resp)) return;
        json data = json::array();
        for (size_t i = 0; i < S->entries.size(); i++) {
            data.push_back(json{ { "id", S->entries[i].alias }, { "object", "model" }, { "owned_by", "shoehorn" }, { "created", 0 },
                                 { "status", { { "value", S->model && S->active == (int) i ? "loaded" : "unloaded" } } } });
        }
        if (!S->router_url.empty()) {  // and the router's models
            httplib::Client rc(S->router_url);
            rc.set_connection_timeout(2, 0);
            const httplib::Headers hd = { { "Authorization", req.get_header_value("Authorization") } };
            auto                   r  = rc.Get("/v1/models", hd);
            if (r && r->status == 200) {
                try {
                    const json list = json::parse(r->body);
                    for (const auto & m : list.at("data")) data.push_back(m);
                } catch (const std::exception &) {
                }
            }
        }
        resp.set_content(json{ { "object", "list" }, { "data", data } }.dump(), "application/json");
    });
    // ---- the Models page: list, load / unload, add, Hugging Face downloads and packs. Changes are allowed from this
    // machine, or from the LAN with the API key (when the server has one)
    auto local = [](const httplib::Request & req) { return req.remote_addr == "127.0.0.1" || req.remote_addr == "::1"; };
    auto may_change = [&](const httplib::Request & req, httplib::Response & resp) {
        if (local(req) || S->api_key.empty() || req.get_header_value("Authorization") == "Bearer " + S->api_key) return true;
        resp.status = 401;
        resp.set_content(json{ { "error", "from another device, changes need the API key" } }.dump(), "application/json");
        return false;
    };
    auto body_of = [](const httplib::Request & req) {
        try {
            return json::parse(req.body);
        } catch (...) {
            return json::object();
        }
    };
    auto fail = [](httplib::Response & resp, const std::string & e, int status = 400) {
        resp.status = status;
        resp.set_content(json{ { "error", e } }.dump(), "application/json");
    };
    http.Get("/models", [](const httplib::Request &, httplib::Response & resp) {
        static const char * page =
#include "models.inc"
            ;
        resp.set_content(page, "text/html; charset=utf-8");
    });
    http.Get("/models/state", [&](const httplib::Request & req, httplib::Response & resp) {
        json out = { { "models", json::array() }, { "jobs", json::array() } };
        for (size_t i = 0; i < S->entries.size(); i++) {
            const Entry & e = S->entries[i];
            std::error_code ec;
            const uint64_t  sz = std::filesystem::file_size(e.path, ec) + (e.res.empty() ? 0 : std::filesystem::file_size(e.res, ec));
            out["models"].push_back({ { "alias", e.alias }, { "path", e.path }, { "res", e.res }, { "mmproj", e.mmproj }, { "bytes", sz },
                                      { "loaded", S->model && S->active == (int) i }, { "removable", S->entries.size() > 1 } });
        }
        {
            std::lock_guard<std::mutex> lk(S->jobs_mu);
            for (auto it = S->jobs.rbegin(); it != S->jobs.rend(); ++it) out["jobs"].push_back(job_json(**it));
            out["dirs"] = S->models_cfg.value("dirs", json::object());
        }
#if defined(_WIN32)
        out["can_pick"]   = local(req);
#else  // sys::pick_path needs a desktop session (headless servers and pods type the path)
        out["can_pick"]   = local(req) && (std::getenv("DISPLAY") || std::getenv("WAYLAND_DISPLAY"));
#endif
        out["can_change"] = local(req) || S->api_key.empty() || req.get_header_value("Authorization") == "Bearer " + S->api_key;
        out["key_needed"] = !local(req) && !S->api_key.empty();
        {
            const GpuFit f = gpu_fit();
            out["fit"] = { { "vram_gb", f.vram_gb }, { "profile", f.profile }, { "base", f.base }, { "residual", f.residual } };
        }
        resp.set_header("Cache-Control", "no-store");
        resp.set_content(out.dump(), "application/json");
    });
    http.Post("/models/load", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        const std::string alias = body_of(req).value("alias", std::string());
        int idx = -1;
        for (size_t i = 0; i < S->entries.size(); i++) if (S->entries[i].alias == alias) idx = (int) i;
        if (idx < 0) return fail(resp, "no model named " + alias, 404);
        Turn turn(*S, true);
        std::string err;
        if (!(S->model && S->active == idx)) {
            unload_model(*S);
            if (!S->load(idx, err)) return fail(resp, err, 500);
            S->active = idx;
        }
        // a load counts as use: without this the idle unloader (--idle-unload) drops a model loaded after a long
        // quiet spell within 5 s, since the last request is still older than the idle limit
        S->last_used = std::chrono::steady_clock::now();
        resp.set_content(json{ { "success", true }, { "loaded", alias } }.dump(), "application/json");
    });
    http.Post("/models/unload", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        Turn turn(*S, true);
        const bool was = S->model != nullptr;
        unload_model(*S);
        resp.set_content(json{ { "success", true }, { "unloaded", was } }.dump(), "application/json");
    });
    http.Post("/models/add", [&](const httplib::Request & req, httplib::Response & resp) {  // a GGUF already on disk
        if (!may_change(req, resp)) return;
        const json        b     = body_of(req);
        const std::string alias = b.value("alias", std::string()), path = b.value("path", std::string()), res = b.value("res", std::string()),
                          mmproj = b.value("mmproj", std::string());
        std::error_code   ec;
        if (alias.empty() || !std::filesystem::is_regular_file(path, ec)) return fail(resp, "need a name and an existing .gguf file");
        if (!res.empty() && !std::filesystem::is_regular_file(res, ec)) return fail(resp, "the residual file does not exist");
        if (!mmproj.empty() && !std::filesystem::is_regular_file(mmproj, ec)) return fail(resp, "the encoder file does not exist");
        std::string err;
        if (!add_entry(*S, alias, path, res, err, mmproj)) return fail(resp, err);
        resp.set_content(json{ { "success", true } }.dump(), "application/json");
    });
    // a model's vision encoder (mmproj GGUF; "" = none): images in its chat messages (docs/VISION.md)
    http.Post("/models/mmproj", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        const json        b      = body_of(req);
        const std::string alias  = b.value("alias", std::string()), mmproj = b.value("mmproj", std::string());
        std::error_code   ec;
        if (!mmproj.empty() && !std::filesystem::is_regular_file(mmproj, ec)) return fail(resp, "the encoder file does not exist");
        {
            Turn turn(*S, true);
            auto it = std::find_if(S->entries.begin(), S->entries.end(), [&](const Entry & e) { return e.alias == alias; });
            if (it == S->entries.end()) return fail(resp, "no model named " + alias, 404);
            if (it->mtmd) mtmd_free(it->mtmd);  // the next image loads the new one
            it->mtmd   = nullptr;
            it->mmproj = mmproj;
        }
        std::lock_guard<std::mutex> lk(S->jobs_mu);
        json & ms = S->models_cfg["models"];
        if (ms.is_array())
            for (auto & m : ms)
                if (m.value("alias", std::string()) == alias) {
                    if (mmproj.empty()) m.erase("mmproj");
                    else m["mmproj"] = mmproj;
                }
        save_models(*S);
        resp.set_content(json{ { "success", true } }.dump(), "application/json");
    });
    http.Post("/models/remove", [&](const httplib::Request & req, httplib::Response & resp) {  // from the list; files stay
        if (!may_change(req, resp)) return;
        const std::string alias = body_of(req).value("alias", std::string());
        {
            Turn turn(*S, true);
            size_t i = 0;
            while (i < S->entries.size() && S->entries[i].alias != alias) i++;
            if (i >= S->entries.size()) return fail(resp, "no model named " + alias, 404);
            if (S->entries.size() == 1) return fail(resp, "the last model cannot be removed");
            if (S->model && S->active == (int) i) return fail(resp, "unload it first");
            if (S->active > (int) i) S->active--;
            if (S->entries[i].mtmd) mtmd_free(S->entries[i].mtmd);
            llama_model_free(S->entries[i].vocab_model);
            S->entries.erase(S->entries.begin() + (long long) i);
        }
        std::lock_guard<std::mutex> lk(S->jobs_mu);
        json & ms = S->models_cfg["models"];
        if (ms.is_array())
            for (size_t k = 0; k < ms.size(); k++)
                if (ms[k].value("alias", std::string()) == alias) ms.erase(k--);
        // a model the start command names would come back at the next start: remember that it was removed
        if (std::find(S->cmd_aliases.begin(), S->cmd_aliases.end(), alias) != S->cmd_aliases.end()) {
            if (!S->models_cfg.contains("removed") || !S->models_cfg["removed"].is_array()) S->models_cfg["removed"] = json::array();
            S->models_cfg["removed"].push_back(alias);
        }
        save_models(*S);
        resp.set_content(json{ { "success", true } }.dump(), "application/json");
    });
    // ---- the dashboard's idle switch: {"seconds": N} frees the model after N idle seconds, 0 keeps it loaded and warm.
    // Applied at once without a restart (a running generation is never touched: the unloader waits for its turn) and
    // saved as --idle-unload in the settings file. Switching to "stay loaded" loads the model now if it was freed.
    http.Post("/idle-unload", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        const json b = body_of(req);
        if (!b.contains("seconds") || !b["seconds"].is_number_integer()) return fail(resp, "need seconds (0 = stay loaded)");
        const int sec = std::max(0, b["seconds"].get<int>());
        S->idle_unload = sec;
        S->last_used   = std::chrono::steady_clock::now();  // the countdown starts now, not at the last request
        if (!S->settings.contains("flags") || !S->settings["flags"].is_object()) S->settings["flags"] = json::object();
        S->settings["flags"]["--idle-unload"] = std::to_string(sec);
        bool saved = false;
        if (!S->settings_file.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(std::filesystem::path(S->settings_file).parent_path(), ec);
            std::ofstream f(S->settings_file, std::ios::binary | std::ios::trunc);
            f << S->settings.dump(2);
            f.close();
            saved = (bool) f;
        }
        if (sec == 0 && !S->model)
            std::thread([sp = S.get()] {
                Turn        turn(*sp, true);
                std::string e;
                if (!sp->model && sp->idle_unload == 0 && !sp->load(sp->active < 0 ? 0 : sp->active, e))
                    fprintf(stderr, "stay loaded: %s\n", e.c_str());
            }).detach();
        fprintf(stderr, "idle unload: %s\n", sec ? (std::to_string(sec) + " s").c_str() : "off (stay loaded)");
        resp.set_content(json{ { "success", true }, { "idle_unload", sec }, { "saved", saved } }.dump(), "application/json");
    });
    // ---- the Settings page: the editable flags with their current values, saved to the settings file; applying
    // restarts the server (a new process with the same command line, which waits for this one to exit)
    http.Get("/settings", [](const httplib::Request &, httplib::Response & resp) {
        static const char * page =
#include "settings.inc"
            ;
        resp.set_content(page, "text/html; charset=utf-8");
    });
    http.Get("/settings/state", [&](const httplib::Request & req, httplib::Response & resp) {
        json fields = json::array();
        for (const auto & o : kSettings) {
            std::string value = o.def, from = "default";
            for (size_t i = 2; i + 1 < S->cmdline.size(); i++)
                if (S->cmdline[i] == o.flag) { value = S->cmdline[i + 1]; from = "start command"; }
            const json & fl = S->settings.contains("flags") ? S->settings["flags"] : json::object();
            if (fl.is_object() && fl.contains(o.flag) && fl[o.flag].is_string()) { value = fl[o.flag].get<std::string>(); from = "settings"; }
            fields.push_back({ { "flag", o.flag }, { "value", value }, { "default", o.def }, { "from", from }, { "group", o.group },
                               { "help", o.help }, { "choices", o.choices } });
        }
        std::string host_v = "127.0.0.1", port_v = "8090";
        for (size_t i = 2; i + 1 < S->args.size(); i++) {
            if (S->args[i] == "--host") host_v = S->args[i + 1];
            if (S->args[i] == "--port") port_v = S->args[i + 1];
        }
        resp.set_header("Cache-Control", "no-store");
        resp.set_content(json{ { "fields", fields }, { "host", host_v }, { "port", port_v }, { "api_key", !S->api_key.empty() },
                               { "settings_file", S->settings_file }, { "models_file", S->models_file },
                               { "can_change", local(req) || S->api_key.empty() || req.get_header_value("Authorization") == "Bearer " + S->api_key } }.dump(),
                         "application/json");
    });
    auto restart = [&]() {  // after the response has gone out: start the new process, then leave
        std::thread([sp = S.get()] {
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            // under systemd (it sets INVOCATION_ID) the unit restarts the server: exit with the status that
            // packaging/systemd/shoehorn.service restarts on (RestartForceExitStatus=75); the settings come from the file
            if (std::getenv("INVOCATION_ID")) {
                fprintf(stderr, "restarting with the new settings (systemd)\n");
                fflush(stderr);
                std::_Exit(75);
            }
            std::vector<std::string> a = { sys::self_exe() };
            a.insert(a.end(), sp->cmdline.begin() + 1, sp->cmdline.end());  // [0] is the program name
            a.insert(a.end(), { "--wait-pid", std::to_string(sys::self_pid()), "--preload" });
            std::string err;
            if (!sys::spawn_detached(a, err)) {
                fprintf(stderr, "restart: %s\n", err.c_str());
                return;
            }
            fprintf(stderr, "restarting with the new settings\n");
            fflush(stderr);
            std::_Exit(0);
        }).detach();
    };
    http.Post("/settings/apply", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        const json b = body_of(req);
        if (!b.contains("flags") || !b["flags"].is_object()) return fail(resp, "need flags");
        json flags = json::object();
        for (auto & it : b["flags"].items()) {
            // plain variables, not a structured binding: Clang before 16 cannot capture those in the lambda below
            const std::string k = it.key();
            const json &      v = it.value();
            const auto * o = std::find_if(std::begin(kSettings), std::end(kSettings), [&](const SettingOpt & x) { return k == x.flag; });
            if (o == std::end(kSettings)) return fail(resp, "not a setting: " + k);
            if (!v.is_string()) return fail(resp, k + " needs a text value");
            const std::string val = v.get<std::string>();
            if (val.find_first_of(" \t\"") != std::string::npos) return fail(resp, k + ": no spaces or quotes");
            if (!val.empty() || std::string(o->choices).rfind("|", 0) == 0) flags[k] = val;  // empty = back to the start command / default
        }
        S->settings["flags"] = flags;
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(S->settings_file).parent_path(), ec);
        std::ofstream f(S->settings_file, std::ios::binary | std::ios::trunc);
        f << S->settings.dump(2);
        f.close();
        if (!f) return fail(resp, "cannot write " + S->settings_file, 500);
        resp.set_content(json{ { "success", true }, { "restarting", b.value("restart", true) } }.dump(), "application/json");
        if (b.value("restart", true)) restart();
    });
    http.Post("/settings/restart", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        resp.set_content(json{ { "success", true } }.dump(), "application/json");
        restart();
    });
    auto start_job = [&](const std::string & kind, const std::string & title, const std::string & dir) {
        auto j = std::make_shared<ModelJob>();
        std::lock_guard<std::mutex> lk(S->jobs_mu);
        j->id      = S->next_job++;
        j->kind    = kind;
        j->title   = title;
        j->dir     = dir;
        j->started = now_s();
        std::error_code ec;  // job output goes next to the model list file, not into the download folder
        const std::filesystem::path logs = S->models_file.empty() ? std::filesystem::temp_directory_path(ec)
                                                                  : std::filesystem::path(S->models_file).parent_path() / "logs";
        std::filesystem::create_directories(logs, ec);
        std::filesystem::create_directories(dir, ec);
        j->log = (logs / (kind + "-" + std::to_string(j->id) + "-" + std::to_string((long long) j->started) + ".log")).string();
        S->jobs.push_back(j);
        return j;
    };
    // ---- speed check: the bench prompts (bench/prompts/make-prompts.ps1) through this server's own API, greedy so runs
    // compare, then one long uncached prompt for prefill; results kept in bench.json next to the model list
    auto bench_file = [&]() {
        return S->models_file.empty() ? std::string() : (std::filesystem::path(S->models_file).parent_path() / "bench.json").string();
    };
    http.Get("/bench/state", [&](const httplib::Request &, httplib::Response & resp) {
        json out = { { "runs", json::array() }, { "job", nullptr } };
        try {
            const std::string t = read_file(bench_file());
            if (!t.empty()) out["runs"] = json::parse(t);
        } catch (...) {}
        std::lock_guard<std::mutex> lk(S->jobs_mu);
        for (auto it = S->jobs.rbegin(); it != S->jobs.rend(); ++it)
            if ((*it)->kind == "bench") { out["job"] = job_json(**it); break; }
        resp.set_header("Cache-Control", "no-store");
        resp.set_content(out.dump(), "application/json");
    });
    http.Post("/bench/run", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        {
            std::lock_guard<std::mutex> lk(S->jobs_mu);
            for (auto & j : S->jobs) {
                std::lock_guard<std::mutex> jl(j->mu);
                if (j->kind == "bench" && j->status == "running") return fail(resp, "a speed check is running already");
            }
        }
        const std::string model = S->model && S->active >= 0 ? S->entries[(size_t) S->active].alias : S->entries[0].alias;
        auto j = start_job("bench", "Speed check: " + model, std::filesystem::temp_directory_path().string());
        j->total_n = 5;
        std::thread([j, sp = S.get(), model, file = bench_file()] {
            static const char * const kTests[][2] = {
                { "code", "Write a Python function that parses an ISO 8601 duration string like \"P3DT4H12M\" into a datetime.timedelta. Handle years and months by raising ValueError, and include a few doctest examples." },
                { "reasoning", "A train leaves city A at 9:00 traveling at 80 km/h toward city B, 300 km away. Another train leaves city B at 9:30 traveling at 100 km/h toward city A. At what time do they meet, and how far from city A? Explain step by step." },
                { "prose", "Write a short, vivid paragraph describing a thunderstorm rolling over a mountain village at dusk, from the point of view of an old shepherd." },
                { "explain", "Explain how a hash map handles collisions, comparing separate chaining and open addressing, and when you would choose each one." },
            };
            httplib::Client c("127.0.0.1", sp->port);
            c.set_read_timeout(900, 0);
            httplib::Headers hd;
            if (!sp->api_key.empty()) hd.emplace("Authorization", "Bearer " + sp->api_key);
            json results = json::array();
            const sys::CpuSample cpu0 = sys::cpu_sample();  // other programs' CPU during the run (see below)
            auto call = [&](const std::string & name, const std::string & text, int max_tokens, std::string & err) -> json {
                json body = { { "model", model }, { "messages", json::array({ { { "role", "user" }, { "content", text } } }) },
                              { "max_tokens", max_tokens }, { "temperature", 0 }, { "seed", 1 } };
                auto r = c.Post("/v1/chat/completions", hd, body.dump(), "application/json");
                if (!r || r->status != 200) {
                    err = name + ": " + (r ? "HTTP " + std::to_string(r->status) + " " + r->body.substr(0, 200) : httplib::to_string(r.error()));
                    return json();
                }
                return json::parse(r->body).value("timings", json::object());
            };
            std::string err;
            // warm-up, not recorded: right after a load the first answer pays one-time costs (measured: code 46.0
            // tok/s cold, 52.8 warm, the same greedy text). Decode still varies up to about 10% between fresh starts.
            call("warm-up", "Count from one to twenty in words.", 64, err);
            if (!err.empty()) return j->finish("failed", err);
            for (const auto & t : kTests) {
                if (j->cancel) return j->finish("cancelled", "");
                const json tm = call(t[0], t[1], 512, err);
                if (!err.empty()) return j->finish("failed", err);
                results.push_back({ { "test", t[0] }, { "kind", "decode" }, { "tok_s", tm.value("predicted_per_second", 0.0) },
                                    { "tokens", tm.value("predicted_n", 0) } });
                j->done_n++;
            }
            // prefill: about 6K tokens nobody has sent before (a fresh number up front defeats every prompt cache)
            std::string longp = "Run " + std::to_string((long long) (now_s() * 1000)) + ". Summarize the log below in one line.\n";
            for (int i = 0; i < 300; i++)
                longp += "entry " + std::to_string(i) + ": worker " + std::to_string(i * 7 % 13) + " finished batch " + std::to_string(i * 31 % 97) +
                         " in " + std::to_string(100 + i * 17 % 400) + " ms with status ok\n";
            const json tm = call("prefill", longp, 1, err);
            if (!err.empty()) return j->finish("failed", err);
            results.push_back({ { "test", "prefill" }, { "kind", "prefill" }, { "tok_s", tm.value("prompt_per_second", 0.0) },
                                { "tokens", tm.value("prompt_n", 0) } });
            j->done_n++;
            // other programs compete for the memory bandwidth the residual crosses on every verify (measured: two
            // threads copying memory took verify from 265 to 581 ms per cycle), so a busy PC gives low decode numbers;
            // their CPU share during the run is a rough sign of it
            const sys::CpuSample cpu1 = sys::cpu_sample();
            const double other = cpu1.total > cpu0.total
                ? 100.0 * (double) ((cpu1.busy - cpu0.busy) - std::min(cpu1.busy - cpu0.busy, cpu1.self - cpu0.self)) / (double) (cpu1.total - cpu0.total)
                : 0.0;
            const json run = { { "t", now_s() }, { "model", model }, { "results", results }, { "other_cpu_pct", other } };
            json runs = json::array();
            try {
                const std::string txt = read_file(file);
                if (!txt.empty()) runs = json::parse(txt);
            } catch (...) {}
            runs.push_back(run);
            while (runs.size() > 30) runs.erase(runs.begin());
            std::ofstream f(file, std::ios::binary | std::ios::trunc);
            f << runs.dump(1);
            j->finish("done", "", run);
        }).detach();
        resp.set_content(json{ { "success", true }, { "id", j->id } }.dump(), "application/json");
    });
    // the system's folder / file picker, shown on this machine's desktop (so only for pages opened on this machine)
    http.Post("/models/pick", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!local(req)) return fail(resp, "the picker opens on the server's screen: use it there, or type the path", 403);
        const json b = body_of(req);
        const std::string path = sys::pick_path(b.value("folder", true), b.value("title", std::string()), b.value("start", std::string()),
                                                b.value("pattern", std::string()));
        resp.set_content(json{ { "path", path } }.dump(), "application/json");
    });
    http.Get("/models/inspect", [&](const httplib::Request & req, httplib::Response & resp) {  // a pack source's size
        const std::string dir = req.get_param_value("path");
        std::error_code   ec;
        uint64_t          bytes = 0;
        int               files = 0;
        if (std::filesystem::is_directory(dir, ec))
            for (const auto & f : std::filesystem::directory_iterator(dir, ec))
                if (f.path().extension() == ".safetensors") {
                    bytes += f.file_size(ec);
                    files++;
                }
        json out = { { "exists", std::filesystem::is_directory(dir, ec) }, { "safetensors_bytes", bytes }, { "files", files } };
        try {  // the token embedding stays in RAM at BF16: the page needs its size (vocab x hidden) to estimate VRAM
            json c = json::parse(read_file((std::filesystem::path(dir) / "config.json").string()));
            if (c.contains("text_config") && c["text_config"].is_object()) c = c["text_config"];
            out["vocab_size"]  = c.value("vocab_size", 0);
            out["hidden_size"] = c.value("hidden_size", 0);
        } catch (...) {}
        resp.set_content(out.dump(), "application/json");
    });
    http.Post("/models/dirs", [&](const httplib::Request & req, httplib::Response & resp) {  // remembered folders
        if (!may_change(req, resp)) return;
        const json b = body_of(req);
        std::lock_guard<std::mutex> lk(S->jobs_mu);
        for (const char * k : { "download", "pack" })
            if (b.contains(k) && b[k].is_string()) S->models_cfg["dirs"][k] = b[k];
        save_models(*S);
        resp.set_content(json{ { "success", true } }.dump(), "application/json");
    });
    // Hugging Face download: each file with curl (resumable), into DIR\<owner>__<repo>\; HF_TOKEN in the server's
    // environment opens gated repos
    http.Post("/models/pull", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        const json        b    = body_of(req);
        const std::string repo = b.value("repo", std::string()), dir = b.value("dir", std::string());
        if (repo.empty() || repo.find("..") != std::string::npos || dir.empty() || !b.contains("files") || !b["files"].is_array() || b["files"].empty())
            return fail(resp, "need a repo, a folder and at least one file");
        std::string sub = repo;
        std::replace(sub.begin(), sub.end(), '/', '_');
        const std::string dest = (std::filesystem::path(dir) / (sub.substr(0, sub.find('_')) + "__" + sub.substr(sub.find('_') + 1))).string();
        std::vector<std::pair<std::string, uint64_t>> files;
        for (const auto & f : b["files"]) {
            const std::string path = f.value("path", std::string());
            if (path.empty() || path.find("..") != std::string::npos) return fail(resp, "bad file name " + path);
            files.push_back({ path, f.value("size", (uint64_t) 0) });
        }
        auto j = start_job("pull", repo + " (" + std::to_string(files.size()) + " files)", dest);
        for (auto & f : files) j->total += f.second;
        {
            std::lock_guard<std::mutex> lk(S->jobs_mu);
            S->models_cfg["dirs"]["download"] = dir;
            save_models(*S);
        }
        std::thread([j, files, repo, dest] {
            const char * tok = std::getenv("HF_TOKEN");
            for (const auto & f : files) {
                const std::string out = (std::filesystem::path(dest) / std::filesystem::path(f.first)).string();
                std::error_code   ec;
                std::filesystem::create_directories(std::filesystem::path(out).parent_path(), ec);
                std::vector<std::string> a = { kCurlExe, "-L", "--fail", "-sS", "-C", "-", "--retry", "3", "-o", out,
                                               "https://huggingface.co/" + repo + "/resolve/main/" + f.first };
                if (tok && *tok) a.insert(a.begin() + 1, { "-H", std::string("Authorization: Bearer ") + tok });
                std::string err;
                const int   rc = sys::run_process(a, j->log, j->cancel, err);
                if (rc != 0) {
                    j->finish(rc == -2 ? "cancelled" : "failed",
                              rc == -1 ? err : rc == -2 ? "" : "curl exited with " + std::to_string(rc) + " on " + f.first);
                    return;
                }
            }
            json r = { { "dir", dest } };
            for (const auto & f : files) {  // a vision encoder among the files: the Models page sets it on the new model
                const auto n = std::filesystem::path(f.first).filename().string();
                if (n.rfind("mmproj", 0) == 0 && std::filesystem::path(n).extension() == ".gguf") {
                    r["mmproj"] = (std::filesystem::path(dest) / std::filesystem::path(f.first)).string();
                    break;
                }
            }
            j->finish("done", "", r);
        }).detach();
        resp.set_content(json{ { "success", true }, { "id", j->id }, { "dir", dest } }.dump(), "application/json");
    });
    // pack: `shoehorn pack` on a downloaded safetensors folder; on success the pair becomes a model of this server
    http.Post("/models/pack", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        const json        b = body_of(req);
        const std::string src = b.value("src", std::string()), tmpl = b.value("template", std::string()), out = b.value("out", std::string()),
                          alias = b.value("alias", std::string()), base = b.value("base", std::string("iq4_xs")), res = b.value("res", std::string("q4_K")),
                          imat = b.value("imatrix", std::string()), mmproj = b.value("mmproj", std::string());
        std::error_code ec;
        if (!std::filesystem::is_directory(src, ec)) return fail(resp, "the source folder does not exist");
        if (!std::filesystem::is_regular_file(tmpl, ec)) return fail(resp, "the template GGUF does not exist");
        if (out.empty() || alias.empty()) return fail(resp, "need an output name and a model name");
        if (!imat.empty() && !std::filesystem::is_regular_file(imat, ec)) return fail(resp, "the imatrix file does not exist");
        if (!mmproj.empty() && !std::filesystem::is_regular_file(mmproj, ec)) return fail(resp, "the encoder file does not exist");
        const std::string exe = sys::self_exe();
        if (exe.empty()) return fail(resp, "cannot find shoehorn.exe", 500);
        const bool unload_first = b.value("unload", true);
        auto       j            = start_job("pack", alias + " from " + std::filesystem::path(src).filename().string(),
                                            std::filesystem::path(out).parent_path().string());
        {
            std::lock_guard<std::mutex> lk(S->jobs_mu);
            S->models_cfg["dirs"]["pack"] = std::filesystem::path(out).parent_path().string();
            save_models(*S);
        }
        Server * sp = S.get();
        std::thread([j, sp, exe, src, tmpl, out, alias, base, res, imat, mmproj, unload_first] {
            if (unload_first) {  // packing reads tens of GB: give it the RAM the residual holds
                Turn turn(*sp, true);
                unload_model(*sp);
            }
            std::vector<std::string> a = { exe, "pack", "--src", src, "--template", tmpl, "--out", out, "--base", base, "--res", res };
            if (!imat.empty()) a.insert(a.end(), { "--imatrix", imat });
            std::atomic<bool> stop{ false };
            std::thread       watch([&] {  // progress from the [n/m] lines
                while (!stop) {
                    std::ifstream f(j->log, std::ios::binary);
                    std::string   all((std::istreambuf_iterator<char>(f)), {});
                    const size_t  p = all.rfind("\n[");
                    if (p != std::string::npos) {
                        int n = 0, m = 0;
                        if (sscanf(all.c_str() + p + 2, "%d/%d", &n, &m) == 2) {
                            j->done_n  = n;
                            j->total_n = m;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                }
            });
            std::string err;
            const int   rc = sys::run_process(a, j->log, j->cancel, err);
            stop = true;
            watch.join();
            if (rc != 0) {
                j->finish(rc == -2 ? "cancelled" : "failed", rc == -1 ? err : rc == -2 ? "" : "pack exited with " + std::to_string(rc));
            } else {
                const std::string bp = out + ".base.gguf", rp = res == "none" ? std::string() : out + ".res.gguf";
                if (!add_entry(*sp, alias, bp, rp, err, mmproj)) j->finish("failed", "packed, but adding the model failed: " + err);
                else j->finish("done", "", { { "alias", alias }, { "path", bp }, { "res", rp }, { "mmproj", mmproj } });
            }
        }).detach();
        resp.set_content(json{ { "success", true }, { "id", j->id } }.dump(), "application/json");
    });
    http.Post("/models/cancel", [&](const httplib::Request & req, httplib::Response & resp) {
        if (!may_change(req, resp)) return;
        const int                   id = body_of(req).value("id", 0);
        std::lock_guard<std::mutex> lk(S->jobs_mu);
        for (auto & j : S->jobs)
            if (j->id == id) j->cancel = true;
        resp.set_content(json{ { "success", true } }.dump(), "application/json");
    });
    http.Post("/unload", [&](const httplib::Request & req, httplib::Response & resp) {  // free the GPU now
        if (!authorized(req, resp)) return;
        Turn turn(*S, true);
        const bool was = S->model != nullptr;
        unload_model(*S);
        resp.set_content(json{ { "success", true }, { "unloaded", was } }.dump(), "application/json");
    });
    // chat.completion(.chunk) or text_completion objects around a delta / message / text
    auto handler = [&](bool chat) {
        return [&, chat](const httplib::Request & req, httplib::Response & resp) {
            if (!authorized(req, resp)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                resp.status = 400;
                resp.set_content(json{ { "error", { { "message", e.what() } } } }.dump(), "application/json");
                return;
            }
            if (chat ? !body.contains("messages") : !body.contains("prompt")) {
                resp.status = 400;
                resp.set_content(json{ { "error", { { "message", chat ? "missing messages" : "missing prompt" } } } }.dump(),
                                 "application/json");
                return;
            }
            const std::string want = body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>() : "";
            const bool ours = std::any_of(S->entries.begin(), S->entries.end(), [&](const Entry & e) { return names_alias(e.alias, want); });
            if (!S->router_url.empty() && !want.empty() && !ours) {
                // another model: free ours and let the router serve it (it loads the model on demand)
                const std::string path = req.path, rbody = req.body, url = S->router_url;
                httplib::Headers  hd   = { { "Authorization", req.get_header_value("Authorization") } };
                Server *          srv  = S.get();
                auto client = [url] {
                    auto c = std::make_unique<httplib::Client>(url);
                    c->set_read_timeout(3600, 0);
                    c->set_write_timeout(600, 0);
                    return c;
                };
                if (!body.value("stream", false)) {
                    Turn turn(*S, true);
                    unload_model(*S);
                    Forwarded fw(*S, body, want, chat);
                    auto r = client()->Post(path, hd, rbody, "application/json");
                    if (!r) {
                        resp.status = 502;
                        resp.set_content(json{ { "error", { { "message", "router: " + httplib::to_string(r.error()) } } } }.dump(),
                                         "application/json");
                        return;
                    }
                    if (const json j = json::parse(r->body, nullptr, false); r->status == 200 && j.is_object()) fw.take(j);
                    resp.status = r->status;
                    resp.set_content(r->body, r->has_header("Content-Type") ? r->get_header_value("Content-Type") : "application/json");
                    return;
                }
                resp.set_chunked_content_provider("text/event-stream", [srv, path, rbody, hd, client, body, want, chat](size_t, httplib::DataSink & sink) {
                    Turn turn(*srv, true);
                    unload_model(*srv);
                    Forwarded fw(*srv, body, want, chat);
                    auto r = client()->Post(path, hd, rbody, "application/json", [&](const char * d, size_t n) {
                        fw.stream(d, n);
                        return sink.is_writable() && sink.write(d, n);
                    });
                    if (!r) {
                        const std::string e = "data: " + json{ { "error", { { "message", "router: " + httplib::to_string(r.error()) } } } }.dump() + "\n\n";
                        sink.write(e.data(), e.size());
                    }
                    sink.done();
                    return true;
                });
                return;
            }
            const std::string id      = random_id(S->rng, chat ? "chatcmpl-" : "cmpl-");
            const int64_t     created = (int64_t) std::time(nullptr);
            const std::string alias   = ours ? want : S->entries[0].alias;  // the first model is the default
            auto obj = [id, created, alias, chat](const json & choice, bool chunk) {
                return json{ { "id", id }, { "object", chat ? (chunk ? "chat.completion.chunk" : "chat.completion") : "text_completion" },
                             { "created", created }, { "model", alias }, { "choices", json::array({ choice }) } };
            };
            if (!body.value("stream", false)) {
                Turn        turn(*S);
                Result      R;
                std::string e;
                bool        ok = false;
                try {
                    ok = run_request(*S, turn, body, R, nullptr, [&] { return req.is_connection_closed(); }, e);
                } catch (const std::exception & ex) {
                    e = ex.what();
                }
                if (!ok) {
                    resp.status = 400;
                    resp.set_content(json{ { "error", { { "message", e } } } }.dump(), "application/json");
                    return;
                }
                json choice = { { "index", 0 } };
                if (chat) {
                    json msg    = to_nl(R.msg.to_json_oaicompat());
                    msg["role"] = "assistant";
                    choice["message"] = msg;
                } else {
                    choice["text"]     = R.text;
                    choice["logprobs"] = nullptr;
                }
                choice["finish_reason"] = R.finish;
                json r       = obj(choice, false);
                r["usage"]   = usage(R);
                r["timings"] = timings(R);
                resp.set_content(r.dump(), "application/json");
                return;
            }
            // runs after this handler returns: capture by value only
            Server * srv = S.get();
            resp.set_chunked_content_provider("text/event-stream", [srv, body, obj, chat](size_t, httplib::DataSink & sink) {
                Server &   SS = *srv;
                std::mutex wm;  // the keep-alive thread writes too
                auto       last_write = std::chrono::steady_clock::now();
                auto       send = [&](const json & j) {
                    const std::string           s = "data: " + j.dump() + "\n\n";
                    std::lock_guard<std::mutex> lk(wm);
                    last_write = std::chrono::steady_clock::now();
                    return sink.is_writable() && sink.write(s.data(), s.size());
                };
                // Keep-alive: an empty delta after 5 s without output, so a client with an idle timeout does not drop
                // the request while it waits for its turn, the model loads (~40 s after an idle unload) or a long
                // prompt is read (minutes at 200K tokens). Generation sends its own (on_delta with an empty object).
                std::atomic<bool> finished{ false };
                std::thread       ka([&] {
                    while (!finished) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(500));
                        if (finished) break;
                        std::lock_guard<std::mutex> lk(wm);
                        if (std::chrono::steady_clock::now() - last_write < std::chrono::seconds(5)) continue;
                        json c = { { "index", 0 }, { "finish_reason", nullptr } };
                        if (chat) c["delta"] = json::object();
                        else {
                            c["text"]     = "";
                            c["logprobs"] = nullptr;
                        }
                        const std::string s = "data: " + obj(c, true).dump() + "\n\n";
                        last_write          = std::chrono::steady_clock::now();
                        if (!sink.is_writable() || !sink.write(s.data(), s.size())) break;
                    }
                });
                struct KaStop {
                    std::atomic<bool> & f;
                    std::thread &       t;
                    ~KaStop() {
                        f = true;
                        if (t.joinable()) t.join();
                    }
                } ka_stop{ finished, ka };
                auto delta = [&](const json & d, const json & finish) {
                    json c = { { "index", 0 } };
                    if (chat) c["delta"] = d;
                    else {
                        c["text"]     = d.value("text", std::string());
                        c["logprobs"] = nullptr;
                    }
                    c["finish_reason"] = finish;
                    return obj(c, true);
                };
                if (chat) send(delta({ { "role", "assistant" }, { "content", nullptr } }, nullptr));
                Turn        turn(SS);  // (may wait for another request: the keep-alive covers it)
                Result      R;
                std::string e;
                bool        ok = false;
                try {
                    ok = run_request(SS, turn, body, R, [&](const json & d) { return send(delta(d, nullptr)); },
                                     [&] { return !sink.is_writable(); }, e);
                } catch (const std::exception & ex) {
                    e = ex.what();
                }
                if (!ok) {
                    send(json{ { "error", { { "message", e } } } });
                } else {
                    json last       = delta(json::object(), R.finish);
                    last["usage"]   = usage(R);
                    last["timings"] = timings(R);
                    send(last);
                }
                finished = true;  // no keep-alive after the end
                if (ka.joinable()) ka.join();
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return true;
            });
        };
    };
    http.Post("/v1/chat/completions", handler(true));
    http.Post("/v1/completions", handler(false));

    printf("shoehorn serve: %s on http://%s:%d (model id \"%s\", ctx %d, %s)\n", S->entries[0].path.c_str(), host.c_str(), port,
           S->entries[0].alias.c_str(), n_ctx,
           S->idle_unload > 0 ? "loaded on demand" : S->q35 && S->q35->has_residual() ? "base + residual, speculative" : "plain decoding");
    fflush(stdout);
    if (!http.listen(host, port)) {
        fprintf(stderr, "cannot listen on %s:%d\n", host.c_str(), port);
        return 1;
    }
    return 0;
}

// `shoehorn parsetest <model.gguf> --raw raw.txt --meta tools.json [--template t.jinja]`: runs the server's chat
// output parser on a logged raw turn (E8_LOG_RAW) with the request's tool schemas, and prints what it extracted.
int parsetest(const std::vector<std::string> & args) {
    std::string model, raw_path, meta_path, tmpl_file;
    for (size_t i = 2; i < args.size(); i++) {
        auto val = [&]() { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (args[i] == "--raw") raw_path = val();
        else if (args[i] == "--meta") meta_path = val();
        else if (args[i] == "--template") tmpl_file = val();
        else model = args[i];
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only         = true;
    llama_model * vm      = llama_model_load_from_file(model.c_str(), mp);
    if (!vm) {
        fprintf(stderr, "cannot load %s\n", model.c_str());
        return 1;
    }
    auto        tmpls = common_chat_templates_init(vm, tmpl_file.empty() ? "" : read_file(tmpl_file));
    std::string text  = read_file(raw_path);
    const size_t sep  = text.find("----\n");
    if (sep != std::string::npos) text = text.substr(sep + 5);
    const json meta = json::parse(read_file(meta_path));
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(R"([{"role":"user","content":"x"}])"));
    in.tools    = common_chat_tools_parse_oaicompat(common_json::parse(meta.at("tools").dump()));
    in.add_generation_prompt = true;
    in.use_jinja             = true;
    in.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
    if (meta.contains("chat_template_kwargs")) {
        for (auto & [k, v] : meta["chat_template_kwargs"].items()) in.chat_template_kwargs[k] = v.dump();
    }
    const common_chat_params cp = common_chat_templates_apply(tmpls.get(), in);
    common_chat_parser_params pp(cp);
    pp.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    pp.parse_tool_calls = true;
    if (!cp.parser.empty()) pp.parser.load(cp.parser);
    printf("format: %s, prompt ends: %s\n", common_chat_format_name(cp.format),
           json(cp.prompt.substr(cp.prompt.size() > 40 ? cp.prompt.size() - 40 : 0)).dump().c_str());
    try {
        common_chat_msg msg = common_chat_parse(text, false, pp);
        lenient_tool_calls(text, in.tools, msg);
        printf("reasoning: %zu chars, content: %s\ntool calls: %zu\n", msg.reasoning_content.size(),
               json(msg.content.substr(0, 300)).dump().c_str(), msg.tool_calls.size());
        for (auto & tc : msg.tool_calls) printf("  %s %s\n", tc.name.c_str(), tc.arguments.substr(0, 300).c_str());
    } catch (const std::exception & e) {
        printf("parse threw: %s\n", e.what());
    }
    return 0;
}
} // namespace e8::cli
