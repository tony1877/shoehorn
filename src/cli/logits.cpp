// `shoehorn logits <model.gguf> --tokens ids.txt --out logits.f32 [--gpu-layers N] [--batch B] [--kv f16|f32|served (q8_0 keys, q5_1 values)]`: evaluates the token
// ids (whitespace/comma separated) from position 0 in batches of B and writes n_tokens * n_vocab float32 logits,
// row-major. Used to compare against reference implementations (tests/tiny).

#include "cli/commands.h"
#include "model/causal_lm.h"
#include "model/qwen35.h"
#include "model/qwen4exp.h"
#include "util/path.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace e8::cli {

std::vector<int32_t> read_token_ids(const std::string & path) {
    std::ifstream     f(e8::u8path(path), std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string    s = ss.str();
    std::vector<int32_t> toks;
    for (size_t i = 0; i < s.size();) {
        if (s[i] >= '0' && s[i] <= '9') {
            char * end = nullptr;
            toks.push_back((int32_t) std::strtol(s.c_str() + i, &end, 10));
            i = (size_t) (end - s.c_str());
        } else {
            i++;
        }
    }
    return toks;
}

int logits(const std::vector<std::string> & args) {
    std::string model, tokens_path, out_path, res_path, feat_path, draft_path;
    std::vector<int> feat;  // --feat L1,L2,.. --feat-out FILE (qwen4exp): per eval i32 n, then f16 [layers][n][hc * n_embd]
    std::string kv = "f16";
    int         gpu_layers = 0, batch = 512, last = 0;
    double      cache_gb = -1;
    for (size_t i = 2; i < args.size(); i++) {
        const std::string & k   = args[i];
        auto                val = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
        if (k == "--tokens") tokens_path = val();
        else if (k == "--out") out_path = val();
        else if (k == "--gpu-layers") gpu_layers = std::atoi(val().c_str());
        else if (k == "--batch") batch = std::atoi(val().c_str());
        else if (k == "--kv") kv = val();
        else if (k == "--res") res_path = val();
        else if (k == "--expert-cache-gb") cache_gb = std::atof(val().c_str());  // MoE: 0 = every expert from the mapping
        else if (k == "--feat-out") feat_path = val();
        else if (k == "--drafts") draft_path = val();  // after every batch, the block drafter's tokens given the true next one
        else if (k == "--feat") {
            std::stringstream ss(val());
            for (std::string v; std::getline(ss, v, ',');) feat.push_back(std::atoi(v.c_str()));
        }
        else if (k == "--last") last = std::atoi(val().c_str());  // only the last N rows; the rest is prefilled
        else if (model.empty() && k[0] != '-') model = k;
    }
    const std::vector<int32_t> toks = read_token_ids(tokens_path);
    if (model.empty() || out_path.empty() || toks.empty() || batch < 1) {
        fprintf(stderr, "usage: shoehorn logits <model.gguf> --tokens <ids.txt> --out <file> [--gpu-layers N] [--batch B]\n"
                        "                       [--kv f16|f32|served (q8_0 keys, q5_1 values)] [--res <pack .res.gguf>]\n");
        return 1;
    }
    model::LoadOptions o;
    o.n_gpu_layers = gpu_layers;
    o.output_gpu   = gpu_layers > 0;
    o.n_ctx        = (int) toks.size();
    o.n_ubatch     = batch;
    if (last > 0) o.n_ubatch = std::max(batch, 512);  // (the part before the last rows)
    o.kv_type      = kv == "f32" ? GGML_TYPE_F32 : kv == "served" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    if (kv == "served") o.kv_type_v = GGML_TYPE_Q5_1;
    o.residual_path = res_path;
    o.expert_cache_gb = cache_gb;
    o.feature_layers = feat;
    o.mtp            = !draft_path.empty();
    std::string err;
    auto        mp = model::load_causal_lm(model, o, err);
    if (!mp) {
        fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    model::CausalLM &  m  = *mp;
    const size_t       nv = (size_t) m.n_vocab();
    std::ofstream      ff;
    if (!feat.empty()) {
        auto * q4 = dynamic_cast<model::Qwen4Exp *>(&m);
        if (!q4 || feat_path.empty()) {
            fprintf(stderr, "--feat needs a qwen4exp model and --feat-out\n");
            return 1;
        }
        ff.open(e8::u8path(feat_path), std::ios::binary);
        q4->feature_sink = [&](const std::vector<std::vector<float>> & layers, int n) {
            ff.write((const char *) &n, 4);
            std::vector<ggml_fp16_t> h;
            for (const auto & l : layers) {
                h.resize(l.size());
                ggml_fp32_to_fp16_row(l.data(), h.data(), (int64_t) l.size());
                ff.write((const char *) h.data(), (std::streamsize) (h.size() * 2));
            }
        };
    }
    const size_t       skip = last > 0 && (size_t) last < toks.size() ? toks.size() - (size_t) last : 0;
    if (skip && !m.prefill(toks.data(), (int) skip, nullptr, err)) {
        fprintf(stderr, "prefill failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> all((toks.size() - skip) * nv);
    for (size_t i = skip; i < toks.size(); i += (size_t) batch) {
        const int n = (int) std::min(toks.size() - i, (size_t) batch);
        if (!m.eval(toks.data() + i, n, all.data() + (i - skip) * nv, err)) {
            fprintf(stderr, "eval failed: %s\n", err.c_str());
            return 1;
        }
        if (auto * sp = draft_path.empty() ? nullptr : dynamic_cast<model::Speculative *>(&m); sp && i + n < toks.size() && sp->dflash_ready()) {
            std::vector<int32_t> d;
            if (!sp->dflash_draft(toks[i + (size_t) n], 7, 0.0f, d, err)) {
                fprintf(stderr, "draft failed: %s\n", err.c_str());
                return 1;
            }
            static std::ofstream df(e8::u8path(draft_path));
            df << i + (size_t) n;
            for (const int32_t t : d) df << ' ' << t;
            df << '\n';
        }
    }
    std::ofstream f(e8::u8path(out_path), std::ios::binary);
    f.write((const char *) all.data(), (std::streamsize) (all.size() * sizeof(float)));
    printf("%zu tokens x %zu vocab -> %s\n", toks.size() - skip, nv, out_path.c_str());
    return f ? 0 : 1;
}

} // namespace e8::cli
