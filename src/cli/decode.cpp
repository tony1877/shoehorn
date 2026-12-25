// `shoehorn decode <model.gguf> [--tokens prompt_ids.txt] [-n 64] [--gpu-layers N] [--ctx N] [--expert-cache-gb G]`:
// greedy decoding speed for any architecture (prefill the prompt, then one token per eval). Prints tok/s; with
// a Flash-Next model also the expert cache hit rate.

#include "cli/commands.h"
#include "model/causal_lm.h"
#include "model/qwen35.h"
#include "model/qwen4exp.h"
#include "model/glm5next.h"
#include "model/deepseek41.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace e8::cli {

static void print_tokens(const std::vector<int32_t> & out) {
    printf("tokens:");
    for (int32_t t : out) printf(" %d", t);
    printf("\n");
}

// prefills the prompt, then decodes n_gen tokens greedily, with `drafts` MTP drafts per cycle
static int measure(model::CausalLM & m, const std::vector<int32_t> & prompt, int n_gen, int drafts, bool tokens) {
    std::string err;
    const int64_t      nv = m.n_vocab();
    std::vector<float> lg((size_t) nv * std::min<size_t>(prompt.size(), 512));
    auto               t0 = std::chrono::steady_clock::now();
    if (!m.prefill(prompt.data(), (int) prompt.size(), lg.data(), err)) {
        fprintf(stderr, "prefill failed: %s\n", err.c_str());
        return 1;
    }
    const double tp  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int32_t      tok = (int32_t) (std::max_element(lg.begin(), lg.begin() + nv) - lg.begin());
    printf("prefill: %zu tokens in %.1f s (%.1f tok/s), next token %d (logit %.4f)\n", prompt.size(), tp,
           prompt.size() / tp, tok, lg[(size_t) tok]);
    std::vector<int32_t> out;
    std::vector<double>  times;
    if (auto * sp = drafts > 0 ? dynamic_cast<model::Speculative *>(&m) : nullptr; sp && sp->has_mtp()) {
        using clk = std::chrono::steady_clock;
        auto                 sec = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        std::vector<int32_t> dr;
        std::vector<int>     kept((size_t) drafts + 1, 0);
        double               td = 0, tv = 0, tc = 0;
        int                  cycles = 0;
        lg.resize((size_t) nv * (size_t) (drafts + 1));
        const auto g0 = clk::now();
        while ((int) out.size() < n_gen) {
            const auto a = clk::now();
            if (!sp->mtp_draft(tok, drafts, dr, err)) break;
            const auto b = clk::now();
            dr.insert(dr.begin(), tok);
            if (!sp->verify(dr.data(), (int) dr.size(), lg.data(), err)) break;
            const auto c    = clk::now();
            size_t     keep = 0;
            for (; keep < dr.size(); keep++) {
                out.push_back(dr[keep]);
                const float * r = lg.data() + keep * (size_t) nv;
                tok             = (int32_t) (std::max_element(r, r + nv) - r);
                if (keep + 1 == dr.size() || tok != dr[keep + 1]) break;
            }
            const auto d = clk::now();
            if (!sp->commit((int) keep + 1, err)) break;
            kept[std::min(keep, kept.size() - 1)]++;
            td += sec(a, b), tv += sec(b, c), tc += sec(d, clk::now()), cycles++;
        }
        if (!err.empty()) {
            fprintf(stderr, "decode failed: %s\n", err.c_str());
            return 1;
        }
        const double total = sec(g0, clk::now());
        printf("drafting %d: %zu tok in %.2f s = %.2f tok/s; %.2f tok/cycle; draft %.2f, verify %.2f, commit %.2f ms/cycle; kept", drafts, out.size(),
               total, out.size() / total, (double) out.size() / cycles, 1e3 * td / cycles, 1e3 * tv / cycles, 1e3 * tc / cycles);
        for (size_t i = 0; i < kept.size(); i++) printf(" %zu:%d", i, kept[i]);
        printf("\n");
        if (tokens) print_tokens(out);
        return 0;
    }
    for (int i = 0; i < n_gen; i++) {
        const auto t1 = std::chrono::steady_clock::now();
        if (!m.eval(&tok, 1, lg.data(), err)) {
            fprintf(stderr, "decode failed: %s\n", err.c_str());
            return 1;
        }
        times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
        out.push_back(tok);
        tok = (int32_t) (std::max_element(lg.begin(), lg.begin() + nv) - lg.begin());
    }
    double total = 0;
    for (double t : times) total += t;
    std::vector<double> s = times;
    std::sort(s.begin(), s.end());
    printf("prefill %zu tok in %.2f s; decode %d tok in %.2f s = %.2f tok/s (median %.1f ms, p90 %.1f ms)\n",
           prompt.size(), tp, n_gen, total, n_gen / total, 1e3 * s[s.size() / 2], 1e3 * s[s.size() * 9 / 10]);
    // second half only: once a cache has warmed up
    double tail = 0;
    for (size_t i = times.size() / 2; i < times.size(); i++) tail += times[i];
    printf("second half: %.2f tok/s\n", (times.size() - times.size() / 2) / tail);
    if (auto * q = dynamic_cast<model::Qwen4Exp *>(&m)) {
        printf("%s\n", q->cache_report().c_str());
    }
    if (auto * g = dynamic_cast<model::Glm5Next *>(&m)) printf("%s\n", g->cache_report().c_str());
    if (auto * d = dynamic_cast<model::Deepseek41 *>(&m)) printf("%s\n", d->cache_report().c_str());
    if (tokens) print_tokens(out);
    return 0;
}

int decode(const std::vector<std::string> & args) {
    std::string model, tokens_path;
    int         n_gen = 64, gpu_layers = 999, n_ctx = 4096, threads = 0;
    int gpu_kv = -1;
    double      cache_gb = -1;
    int         drafts = 0;       // --mtp K: draft K tokens per cycle with the model's own block and check them in one pass
    std::vector<std::string> runs;
    int         ubatch = 0;       // prompt batch size (0: the default)
    std::string kv = "f16";       // --kv f16|served (q8_0 keys, q5_1 values)|q8_0
    for (size_t i = 2; i < args.size(); i++) {
        const std::string & a   = args[i];
        auto                val = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (a == "--tokens") tokens_path = val();
        else if (a == "-n") n_gen = std::atoi(val().c_str());
        else if (a == "--gpu-layers") gpu_layers = std::atoi(val().c_str());
        else if (a == "--ctx") n_ctx = std::atoi(val().c_str());
        else if (a == "--gpu-kv") gpu_kv = std::atoi(val().c_str());
        else if (a == "--threads") threads = std::atoi(val().c_str());
        else if (a == "--expert-cache-gb") cache_gb = std::atof(val().c_str());
        else if (a == "--mtp") drafts = std::atoi(val().c_str());
        else if (a == "--ubatch") ubatch = std::atoi(val().c_str());
        else if (a == "--kv") kv = val();
        else if (a == "--run") runs.push_back(val());  // tokens.txt:K[:ENV=value ...]: several measurements on one load
        else if (model.empty() && a[0] != '-') model = a;
        else {
            fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 1;
        }
    }
    std::vector<int32_t> prompt = tokens_path.empty() ? std::vector<int32_t>{} : read_token_ids(tokens_path);
    if (model.empty() || n_gen < 1) {
        fprintf(stderr, "usage: shoehorn decode <model.gguf> [--tokens ids.txt] [-n 64] [--gpu-layers N] [--ctx N]\n"
                        "                       [--threads N] [--expert-cache-gb G]\n");
        return 1;
    }
    if (prompt.empty()) prompt = { 248045, 846, 198 };  // "<|im_start|>user\n"
    model::LoadOptions o;
    o.n_gpu_layers    = gpu_layers;
    o.n_ctx           = std::max(n_ctx, (int) prompt.size() + n_gen + 16);
    o.gpu_kv = gpu_kv;
    o.n_threads       = threads;
    if (ubatch > 0) o.n_ubatch = ubatch;
    o.expert_cache_gb = cache_gb;
    o.mtp             = drafts > 0 || !runs.empty();
    if (kv != "f16") {
        o.kv_type   = GGML_TYPE_Q8_0;
        o.kv_type_v = kv == "served" ? GGML_TYPE_Q5_1 : GGML_TYPE_Q8_0;
    }
    std::string  err;
    const auto   tl = std::chrono::steady_clock::now();
    auto         mp = model::load_causal_lm(model, o, err);
    if (!mp) {
        fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    model::CausalLM & m = *mp;
    printf("loaded in %.1f s: %.2f GB GPU, %.2f GB CPU/mapped\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count(), m.gpu_weight_bytes() / 1e9,
           m.cpu_weight_bytes() / 1e9);
    if (runs.empty()) return measure(m, prompt, n_gen, drafts, true);
    for (const std::string & r : runs) {
        std::stringstream ss(r);
        std::string       file, k, env;
        std::getline(ss, file, ':');
        std::getline(ss, k, ':');
        std::getline(ss, env);
        std::stringstream es(env);
        for (std::string e; es >> e;) {
            const size_t q = e.find('=');
#if defined(_WIN32)
            _putenv_s(e.substr(0, q).c_str(), e.substr(q + 1).c_str());
#else
            setenv(e.substr(0, q).c_str(), e.substr(q + 1).c_str(), 1);
#endif
        }
        printf("== %s\n", r.c_str());
        m.reset();
        if (measure(m, read_token_ids(file), n_gen, std::atoi(k.c_str()), false)) return 1;
        fflush(stdout);
    }
    return 0;
}

} // namespace e8::cli
