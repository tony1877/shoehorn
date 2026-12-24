#include "model/traffic.h"
#include "model/qwen4exp.h"
#include "model/glm5next.h"
#include "model/deepseek41.h"
#include "model/nemochonk.h"

#include "kernels/moe_cpu.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <atomic>
#include <thread>
#include <unordered_map>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace e8::model {

namespace {

constexpr int kGraphSize = 32768;
constexpr int kKvPad     = 256;

std::string key(const char * k) {
    return std::string("qwen4exp.") + k;
}

} // namespace

bool Qwen4ExpHparams::load(const GgufSet & s, std::string & err) {
    const GgufFile & f = s.meta();
    if (f.arch() != "qwen4exp") {
        err = "architecture \"" + f.arch() + "\" is not qwen4exp";
        return false;
    }
    n_layer              = f.i64(key("block_count"), 0) - f.i64(key("nextn_predict_layers"), 0);
    n_embd               = f.i64(key("embedding_length"), 0);
    n_head               = f.i64(key("attention.head_count"), 0);
    n_head_kv            = f.i64(key("attention.head_count_kv"), 0);
    head_dim             = f.i64(key("attention.key_length"), 0);
    n_ctx_train          = f.i64(key("context_length"), 0);
    n_rot                = f.i64(key("rope.dimension_count"), head_dim);
    rope_freq_base       = f.f32(key("rope.freq_base"), 1e7f);
    rms_eps              = f.f32(key("attention.layer_norm_rms_epsilon"), 1e-6f);
    expert_weights_scale = f.f32(key("expert_weights_scale"), 0.0f);
    ssm_d_conv           = f.i64(key("ssm.conv_kernel"), 0);
    ssm_d_inner          = f.i64(key("ssm.inner_size"), 0);
    ssm_d_state          = f.i64(key("ssm.state_size"), 0);
    ssm_n_v              = f.i64(key("ssm.time_step_rank"), 0);
    ssm_n_k              = f.i64(key("ssm.group_count"), 0);
    n_expert             = f.i64(key("expert_count"), 0);
    n_expert_used        = f.i64(key("expert_used_count"), 0);
    n_ff_exp             = f.i64(key("expert_feed_forward_length"), 0);
    n_ff_shexp           = f.i64(key("expert_shared_feed_forward_length"), n_ff_exp);
    hc                   = f.i64(key("hyper_connection.count"), 0);
    hc_lr                = f.i64(key("hyper_connection.low_rank"), 0);
    idx_n_head           = f.i64(key("attention.indexer.head_count"), 0);
    idx_dim              = f.i64(key("attention.indexer.key_length"), 0);
    idx_budget           = f.i64(key("attention.indexer.top_k"), 0);
    add_bos              = f.b("tokenizer.ggml.add_bos_token", false);
    bos                  = f.i64("tokenizer.ggml.bos_token_id", -1);

    const std::vector<int64_t> sec = f.i64_arr(key("rope.dimension_sections"));
    for (size_t i = 0; i < 4 && i < sec.size(); i++) rope_sections[i] = (int) sec[i];

    compress = f.i64_arr(key("attention.compress_ratios"));
    if (compress.size() == 1) compress.assign((size_t) n_layer, compress[0]);
    compress.resize((size_t) n_layer, 0);

    recurrent.assign((size_t) n_layer, false);
    const std::vector<int64_t> rl = f.i64_arr(key("attention.recurrent_layers"));
    const int64_t              interval = f.i64(key("full_attention_interval"), 4);
    for (int64_t il = 0; il < n_layer; il++) {
        recurrent[(size_t) il] = il < (int64_t) rl.size() ? rl[(size_t) il] != 0 : (il + 1) % interval != 0;
    }

    ple_layer.assign((size_t) n_layer, false);
    for (int64_t il : f.i64_arr(key("ple.layers"))) {
        if (il >= 0 && il < n_layer) ple_layer[(size_t) il] = true;
    }
    ple_ngram       = f.i64(key("ple.ngram_size"), 0);
    ple_per_gram    = f.i64(key("ple.heads_per_ngram"), 0);
    ple_conv_kernel = f.i64(key("ple.conv_kernel"), 0);
    ple_eos         = f.i64(key("ple.eos_token_id"), 0);
    ple_image       = f.i64(key("ple.image_token_id"), 0);  // what the n-gram table sees for an image's rows
    ple_head_dim    = f.i64(key("embedding_length_per_layer_input"), 0);
    for (int64_t v : f.i64_arr(key("ple.layer_multipliers"))) ple_mult.push_back((uint64_t) v);
    for (int64_t v : f.i64_arr(key("ple.head_offsets"))) ple_offset.push_back((uint64_t) v);
    for (int64_t v : f.i64_arr(key("ple.head_vocab_sizes"))) ple_vocab.push_back((uint64_t) v);

    const ggml_tensor * emb = s.tensor("token_embd.weight");
    n_vocab                 = emb ? emb->ne[1] : 0;

    const bool has_ple = std::find(ple_layer.begin(), ple_layer.end(), true) != ple_layer.end();
    if (n_layer <= 0 || n_embd <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0 || n_vocab <= 0 || hc < 2 ||
        hc_lr <= 0 || n_expert <= 0 || n_expert_used <= 0 || ssm_d_state <= 0 || ssm_n_k <= 0 || ssm_n_v % ssm_n_k != 0 ||
        (has_ple && (ple_ngram < 2 || ple_mult.size() < (size_t) ple_ngram || ple_offset.size() < (size_t) ple_n_heads() ||
                     ple_vocab.size() < (size_t) ple_n_heads() || ple_head_dim * ple_n_heads() != n_embd))) {
        err = "incomplete or unsupported qwen4exp hyperparameters";
        return false;
    }
    return true;
}

Qwen4Exp::Qwen4Exp() = default;

Qwen4Exp::~Qwen4Exp() {
    if (sched_) ggml_backend_sched_free(sched_);
    if (cur_slot_ != 0) {  // slot 0's buffers belong to sctx_
        std::string e;
        rec_n_ = 0;
        select_slot(0, e);
    }
    for (auto & s : vs_) {
        if (!s.ctx) continue;
        if (s.buf[0]) ggml_backend_buffer_free(s.buf[0]);
        ggml_free(s.ctx);
    }
    if (mtp_buf_) ggml_backend_buffer_free(mtp_buf_);
    if (mtp_ctx_) ggml_free(mtp_ctx_);
    for (int i = 0; i < 2; i++) {
        if (rec_buf_[i]) ggml_backend_buffer_free(rec_buf_[i]);
        if (rec_ctx_[i]) ggml_free(rec_ctx_[i]);
    }
    if (ec_.buf) ggml_backend_buffer_free(ec_.buf);
    if (ec_.ctx) ggml_free(ec_.ctx);
    if (wbuf_gpu_) ggml_backend_buffer_free(wbuf_gpu_);
    for (auto b : map_bufs_) {
        if (b) ggml_backend_buffer_free(b);
    }
    for (int i = 0; i < 2; i++) {
        if (sbuf_[i]) ggml_backend_buffer_free(sbuf_[i]);
        if (wctx_[i]) ggml_free(wctx_[i]);
        if (sctx_[i]) ggml_free(sctx_[i]);
    }
    if (gpu_) ggml_backend_free(gpu_);
    if (cpu_) ggml_backend_free(cpu_);
}

bool Qwen4Exp::experts_fit(int64_t n_ctx) const {
    const auto & h = hp_;
    size_t       free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(gpu_), &free, &total);
    double need = 2.5e9;  // compute buffers
    for (const ggml_tensor * t : file_.tensors()) {
        const std::string n = ggml_get_name(t);
        if (n != "token_embd.weight" && n != "per_layer_token_embd.weight") need += (double) ggml_nbytes(t);
        if (n.find("hc_") != std::string::npos && t->type == GGML_TYPE_Q8_0) need += (double) ggml_nbytes(t);  // repacked copies
    }
    const double row = (double) (ggml_row_size(opt_.kv_type, h.head_dim * h.n_head_kv) + ggml_row_size(opt_.kv_type_v, h.head_dim * h.n_head_kv));
    for (int64_t il = 0; il < h.n_layer; il++) {
        if (h.recurrent[(size_t) il]) continue;
        need += row * n_ctx;
        if (h.compress[(size_t) il] > 0) need += 2.0 * h.idx_dim * n_ctx / h.compress[(size_t) il];
    }
    if (opt_.mtp) need += row * n_ctx + 1.5e9;  // the MTP block, the block drafter and their buffers
    return need < (double) free;
}

bool Qwen4Exp::load(const std::string & path, const LoadOptions & opt, std::string & err) {
    opt_ = opt;
    if (!file_.open(path, err) || !hp_.load(file_, err)) {
        return false;
    }
    const auto & h = hp_;

    cpu_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu_) {
        err = "cannot initialize the CPU backend";
        return false;
    }
    ggml_backend_cpu_set_n_threads(cpu_, opt.n_threads > 0 ? opt.n_threads : (int) std::max(1u, std::thread::hardware_concurrency()));
    if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        gpu_ = ggml_backend_dev_init(dev, nullptr);
    }
    const int  n_gpu_layers = gpu_ ? std::clamp(opt.n_gpu_layers, 0, (int) h.n_layer) : 0;
    const bool out_gpu      = gpu_ && opt.output_gpu && n_gpu_layers > 0;
    if (opt_.kv_type_v == GGML_TYPE_COUNT) opt_.kv_type_v = opt_.kv_type;
    // sequence slots need all of it in VRAM; with a model too big for that, conversations take turns on one sequence
    std::vector<int> want = opt_.slot_ctx;
    if (want.empty() && opt_.n_slots > 1) want.assign((size_t) opt_.n_slots, opt_.n_ctx);
    if (opt.expert_cache_gb < 0 && gpu_ && n_gpu_layers == h.n_layer) {
        int64_t sum = 0;
        for (const int c : want) sum += c;
        if (want.size() > 1 && experts_fit(sum)) {
            opt_.experts_gpu = true;
            vs_ctx_          = want;
        } else if (!opt_.experts_gpu && experts_fit(opt_.n_ctx)) {
            opt_.experts_gpu = true;
            if (want.size() > 1) fprintf(stderr, "%zu slots do not fit in VRAM: one slot of %d tokens\n", want.size(), opt_.n_ctx);
        }
        if (opt_.experts_gpu) fprintf(stderr, "experts: all in VRAM\n");
    }
    for (int & c : vs_ctx_) c = std::max(kKvPad, (c + kKvPad - 1) / kKvPad * kKvPad);

    const size_t     n_tens = 2 * file_.tensors().size() + 8;  // (with the repacked copies)
    ggml_init_params ip     = { ggml_tensor_overhead() * n_tens, nullptr, true };
    wctx_[0]                = ggml_init(ip);
    wctx_[1]                = ggml_init(ip);
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> to_gpu, to_map;
    bool missing = false;
    auto make = [&](const std::string & name, bool gpu, bool required = true) -> ggml_tensor * {
        const ggml_tensor * m = file_.tensor(name);
        if (!m) {
            if (required) {
                err     = "tensor missing: " + name;
                missing = true;
            }
            return nullptr;
        }
        ggml_tensor * t = ggml_dup_tensor(wctx_[gpu ? 0 : 1], m);
        ggml_set_name(t, name.c_str());
        (gpu ? to_gpu : to_map).emplace_back(t, m);
        return t;
    };

    tok_embd_  = file_.tensor("token_embd.weight");
    ple_table_ = file_.tensor("per_layer_token_embd.weight");
    if (!tok_embd_) {
        err = "tensor missing: token_embd.weight";
        return false;
    }
    output_      = make("output.weight", out_gpu, false);
    if (!output_) output_ = make("token_embd.weight", out_gpu);
    out_hc_norm_ = make("output_hc_norm.weight", out_gpu);
    out_hc_down_ = make("output_hc_down.weight", out_gpu);
    out_hc_up_   = make("output_hc_up.weight", out_gpu);

    layers_.resize((size_t) h.n_layer);
    bool any_ple = false;
    for (int64_t il = 0; il < h.n_layer; il++) {
        Qwen4ExpLayer &   L = layers_[(size_t) il];
        const bool        g = il >= h.n_layer - n_gpu_layers;
        const std::string p = "blk." + std::to_string(il) + ".";
        L.on_gpu            = g;
        L.hca_norm   = make(p + "hc_attn_norm.weight", g);
        L.hca_down   = make(p + "hc_attn_down.weight", g);
        L.hca_up     = make(p + "hc_attn_up.weight", g);
        L.hca_inject = make(p + "hc_attn_inject.weight", g);
        L.hcf_norm   = make(p + "hc_ffn_norm.weight", g);
        L.hcf_down   = make(p + "hc_ffn_down.weight", g);
        L.hcf_up     = make(p + "hc_ffn_up.weight", g);
        L.hcf_inject = make(p + "hc_ffn_inject.weight", g);
        if (h.recurrent[(size_t) il]) {
            L.wqkv     = make(p + "attn_qkv.weight", g);
            L.wz       = make(p + "attn_gate.weight", g);
            L.conv1d   = make(p + "ssm_conv1d.weight", g);
            L.dt_bias  = make(p + "ssm_dt.bias", g);
            L.a        = make(p + "ssm_a", g);
            L.w_beta   = make(p + "ssm_beta.weight", g);
            L.w_alpha  = make(p + "ssm_alpha.weight", g);
            L.ssm_norm = make(p + "ssm_norm.weight", g);
            L.ssm_out  = make(p + "ssm_out.weight", g);
        } else {
            L.wq     = make(p + "attn_q.weight", g);
            L.wk     = make(p + "attn_k.weight", g);
            L.wv     = make(p + "attn_v.weight", g);
            L.wo     = make(p + "attn_output.weight", g);
            L.q_norm = make(p + "attn_q_norm.weight", g);
            L.k_norm = make(p + "attn_k_norm.weight", g);
            if (h.compress[(size_t) il] > 0) {
                L.idx_q      = make(p + "indexer.q_proj.weight", g);
                L.idx_k      = make(p + "indexer.k_proj.weight", g);
                L.idx_q_norm = make(p + "indexer.q_norm.weight", g);
                L.idx_k_norm = make(p + "indexer.k_norm.weight", g);
                if (kpool_ && kpool_ != h.compress[(size_t) il]) {
                    err = "QSA layers must share one compress ratio";
                    return false;
                }
                kpool_ = (int) h.compress[(size_t) il];
            }
        }
        if (h.ple_layer[(size_t) il]) {
            any_ple          = true;
            L.ple_key        = make(p + "ple_key.weight", g);
            L.ple_value      = make(p + "ple_value.weight", g);
            L.ple_norm_key   = make(p + "ple_norm_key.weight", g);
            L.ple_norm_query = make(p + "ple_norm_query.weight", g);
            L.ple_norm_conv  = make(p + "ple_norm_conv.weight", g);
            L.ple_conv1d     = make(p + "ple_conv1d.weight", g);
        }
        L.gate_inp     = make(p + "ffn_gate_inp.weight", g);
        const bool xg  = g && opt_.experts_gpu;  // experts normally stay in the mapping
        L.gate_up_exps = make(p + "ffn_gate_up_exps.weight", xg, false);
        if (!L.gate_up_exps) {
            L.gate_exps = make(p + "ffn_gate_exps.weight", xg);
            L.up_exps   = make(p + "ffn_up_exps.weight", xg);
        }
        L.down_exps      = make(p + "ffn_down_exps.weight", xg);
        L.gate_inp_shexp = make(p + "ffn_gate_inp_shexp.weight", g, false);
        L.gate_shexp     = make(p + "ffn_gate_shexp.weight", g, false);
        L.up_shexp       = make(p + "ffn_up_shexp.weight", g, false);
        L.down_shexp     = make(p + "ffn_down_shexp.weight", g, false);
        if (missing) return false;
    }
    if (missing) return false;
    if (any_ple && !ple_table_) {
        err = "tensor missing: per_layer_token_embd.weight";
        return false;
    }
    if (kpool_ > 0 && (h.idx_budget % kpool_ != 0 || h.idx_dim <= 0 || h.idx_n_head <= 0)) {
        err = "QSA budget must be a multiple of the compress ratio";
        return false;
    }

    fused_ = can_fuse(n_gpu_layers);
    if (fused_) {
        for (int k = 1; k < GGML_FUSED_COUNT; k++) {
            fdesc_[k] = { GGML_FUSED_MAGIC, (ggml_fused_kind) k, (int32_t) h.hc, (int32_t) h.n_expert_used, (int32_t) h.ssm_d_state,
                          (int32_t) (2 * h.ssm_n_k * h.ssm_d_state), h.rms_eps };
        }
        if (const char * m = std::getenv("E8_FUSED_MAX")) fuse_max_ = std::atoi(m);
        const bool kv_ok = (opt_.kv_type == GGML_TYPE_Q8_0 || opt_.kv_type == GGML_TYPE_F16) &&
                           (opt_.kv_type_v == GGML_TYPE_Q5_1 || opt_.kv_type_v == GGML_TYPE_Q8_0 || opt_.kv_type_v == GGML_TYPE_F16);
        if (kpool_ > 0 && kv_ok && h.head_dim % 32 == 0 && h.idx_dim % 16 == 0 && h.idx_dim <= 256 && 16 % h.idx_n_head == 0 && h.idx_budget + kpool_ <= 4096 && h.n_head % h.n_head_kv == 0 &&
            h.n_head / h.n_head_kv <= 16) {
            qsa_desc_ = { GGML_FUSED_MAGIC, GGML_FUSED_QSA, (int32_t) h.n_head_kv, (int32_t) (h.idx_budget / kpool_), (int32_t) kpool_, 0, 0.0f };
            qsa_max_  = std::getenv("E8_QSA_FUSED") ? std::atoi(std::getenv("E8_QSA_FUSED")) : 1 << 20;
            if (const char * m = std::getenv("E8_QSA_MIN")) qsa_min_ = std::atoi(m);
            if (const char * m = std::getenv("E8_QSA_MIN_BATCH")) qsa_min_batch_ = std::atoi(m);
        }
        add_packed(wctx_[0], { out_hc_down_, out_hc_up_ });
        for (const auto & L : layers_) add_packed(wctx_[0], { L.hca_down, L.hca_up, L.hca_inject, L.hcf_down, L.hcf_up, L.hcf_inject });
        fprintf(stderr, "fused kernels: batches of up to %d tokens\n", fuse_max_);
    }
    // GPU copies
    if (gpu_ && ggml_get_first_tensor(wctx_[0])) {
        wbuf_gpu_ = ggml_backend_alloc_ctx_tensors_from_buft(wctx_[0], ggml_backend_get_default_buffer_type(gpu_));
        if (!wbuf_gpu_) {
            err = "not enough VRAM for the GPU layers (lower --gpu-layers)";
            return false;
        }
        ggml_backend_buffer_set_usage(wbuf_gpu_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        gpu_bytes_ = ggml_backend_buffer_get_size(wbuf_gpu_);
        for (auto & [t, m] : to_gpu) upload(t, file_.data(m));
    }
    // CPU tensors: used in place from the mapping
    map_bufs_.assign(file_.n_files(), nullptr);
    for (size_t i = 0; i < file_.n_files(); i++) {
        const auto & mf = file_.map(i);
        map_bufs_[i]    = ggml_backend_cpu_buffer_from_ptr((void *) mf.data(), (size_t) mf.size());
        ggml_backend_buffer_set_usage(map_bufs_[i], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    for (auto & [t, m] : to_map) {
        if (ggml_backend_tensor_alloc(map_bufs_[file_.file_of(m)], t, (void *) file_.data(m)) != GGML_STATUS_SUCCESS) {
            err = std::string("cannot map tensor ") + ggml_get_name(t);
            return false;
        }
        cpu_bytes_ += ggml_nbytes(t);
    }

    // state
    n_ctx_                = vs_ctx_.empty() ? std::max(kKvPad, (opt.n_ctx + kKvPad - 1) / kKvPad * kKvPad) : vs_ctx_[0];
    ggml_init_params sp   = { ggml_tensor_overhead() * (size_t) (h.n_layer * 12 + 8), nullptr, true };
    sctx_[0]              = ggml_init(sp);
    sctx_[1]              = ggml_init(sp);
    const size_t nl       = (size_t) h.n_layer;
    k_cache_.assign(nl, nullptr);
    v_cache_.assign(nl, nullptr);
    idx_raw_.assign(nl, nullptr);
    idx_pool_.assign(nl, nullptr);
    conv_state_.assign(nl, nullptr);
    ssm_state_.assign(nl, nullptr);
    ple_state_.assign(nl, nullptr);
    conv_ck_.assign(nl, nullptr);
    ssm_ck_.assign(nl, nullptr);
    ple_ck_.assign(nl, nullptr);
    raw_ck_.assign(nl, nullptr);
    if (kpool_ > 0) raw_ring_ = std::min(n_ctx_, (std::max(opt_.n_ubatch, 2048) + 64 + kpool_ - 1) / kpool_ * kpool_) / kpool_ * kpool_;
    for (int64_t il = 0; il < h.n_layer; il++) {
        ggml_context * c = sctx_[layers_[(size_t) il].on_gpu ? 0 : 1];
        const size_t   l = (size_t) il;
        if (h.recurrent[l]) {
            conv_state_[l] = ggml_new_tensor_1d(c, GGML_TYPE_F32, (h.ssm_d_conv - 1) * h.conv_channels());
            ssm_state_[l]  = ggml_new_tensor_1d(c, GGML_TYPE_F32, h.ssm_d_state * h.ssm_d_state * h.ssm_n_v);
            conv_ck_[l]    = ggml_dup_tensor(c, conv_state_[l]);
            ssm_ck_[l]     = ggml_dup_tensor(c, ssm_state_[l]);
        } else {
            k_cache_[l] = ggml_new_tensor_2d(c, opt.kv_type, h.head_dim * h.n_head_kv, n_ctx_);
            v_cache_[l] = ggml_new_tensor_2d(c, opt_.kv_type_v, h.head_dim * h.n_head_kv, n_ctx_);
            if (h.compress[l] > 0) {
                idx_raw_[l]  = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.idx_dim, raw_ring_);
                idx_pool_[l] = ggml_new_tensor_2d(c, GGML_TYPE_F16, h.idx_dim, n_ctx_ / kpool_ + 1);
                raw_ck_[l]   = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.idx_dim, kpool_);
            }
        }
        if (h.ple_layer[l]) {
            ple_state_[l] = ggml_new_tensor_2d(c, GGML_TYPE_F32, (h.ple_conv_kernel - 1) * h.ple_ngram, h.hc * h.n_embd);
            ple_ck_[l]    = ggml_dup_tensor(c, ple_state_[l]);
        }
    }
    for (int i = 0; i < 2; i++) {
        ggml_backend_t be = i == 0 ? gpu_ : cpu_;
        if (!be || !ggml_get_first_tensor(sctx_[i])) continue;
        sbuf_[i] = ggml_backend_alloc_ctx_tensors_from_buft(sctx_[i], ggml_backend_get_default_buffer_type(be));
        if (!sbuf_[i]) {
            err = "not enough memory for the KV cache / recurrent state (lower --ctx)";
            return false;
        }
    }
    // MTP first: the expert cache (auto) takes the VRAM that is left
    if (opt.mtp && gpu_) {
        std::string e;
        // the block drafter (it reads features of whole graphs); with it the MTP block is not needed: ~1.9 GB of VRAM and
        // every batch's residuals stay out of the way. E8_FLASH_DRAFTER=mtp: the MTP block only
        const char * want = std::getenv("E8_FLASH_DRAFTER");
        const bool   df   = fused_ && !(std::getenv("E8_DFLASH") && std::atoi(std::getenv("E8_DFLASH")) == 0) && !(want && std::string(want) == "mtp");
        if (df && df_.load(path, hp_.n_embd, hp_.n_vocab, hp_.n_layer, opt_.n_ubatch, gpu_, 1, e)) df_ring_ = df_.ring(0);
        else if (df) fprintf(stderr, "DFlash: off (%s)\n", e.c_str());
        if (!df_.on() && !load_mtp(path, e)) {
            fprintf(stderr, "MTP: off (%s)\n", e.c_str());
        } else {
            spec_ = true;
            // verify buffers: each DeltaNet / PLE layer's inputs for up to kRecMax tokens, and its state before
            ggml_init_params rp = { ggml_tensor_overhead() * (nl * 8 + 8), nullptr, true };
            rec_ctx_[0] = ggml_init(rp);
            rec_ctx_[1] = ggml_init(rp);
            for (auto * v : { &rec_qkv_, &rec_g_, &rec_beta_, &rec_ple_, &sp_conv_, &sp_ssm_, &sp_ple_ }) v->assign(nl, nullptr);
            for (size_t l = 0; l < nl; l++) {
                ggml_context * c = rec_ctx_[layers_[l].on_gpu ? 0 : 1];
                if (h.recurrent[l]) {
                    rec_qkv_[l]  = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.conv_channels(), kRecMax);
                    rec_g_[l]    = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.ssm_n_v, kRecMax);
                    rec_beta_[l] = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.ssm_n_v, kRecMax);
                    sp_conv_[l]  = ggml_dup_tensor(c, conv_state_[l]);
                    sp_ssm_[l]   = ggml_dup_tensor(c, ssm_state_[l]);
                }
                if (h.ple_layer[l]) {
                    rec_ple_[l] = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.hc * h.n_embd, kRecMax);
                    sp_ple_[l]  = ggml_dup_tensor(c, ple_state_[l]);
                }
            }
            for (int i = 0; i < 2; i++) {
                ggml_backend_t be = i == 0 ? gpu_ : cpu_;
                if (!ggml_get_first_tensor(rec_ctx_[i])) continue;
                rec_buf_[i] = ggml_backend_alloc_ctx_tensors_from_buft(rec_ctx_[i], ggml_backend_get_default_buffer_type(be));
                if (!rec_buf_[i]) {
                    err = "not enough memory for the MTP verify buffers";
                    return false;
                }
            }
        }
    }
    if (!init_expert_cache(err)) {
        return false;
    }
    if (mtp_) {  // the MTP block becomes layer n_layer: attn() / moe() take it like any other
        mtp_il_ = (int64_t) layers_.size();
        layers_.push_back(mtp_layer_);
        k_cache_.push_back(mtp_k_);
        v_cache_.push_back(mtp_v_);
        idx_raw_.push_back(nullptr);
        idx_pool_.push_back(nullptr);
        if (ec_.C > 0) {
            for (auto * v : { &ec_.gate, &ec_.up, &ec_.gate_up, &ec_.down, &ec_.gmap, &ec_.cmap, &ec_.gmask }) v->push_back(nullptr);
        }
        sel_out_.push_back(nullptr);
    }
    reset();
    if (vs_ctx_.size() > 1) {
        vs_.resize(vs_ctx_.size());
        for (size_t s = 1; s < vs_.size(); s++) {
            if (!alloc_slot(vs_[s], vs_ctx_[s], err)) return false;
        }
    }

    std::vector<ggml_backend_t> bes;
    if (gpu_) bes.push_back(gpu_);
    bes.push_back(cpu_);
    sched_ = ggml_backend_sched_new(bes.data(), nullptr, (int) bes.size(), kGraphSize, false, true);
    graph_meta_.resize(ggml_tensor_overhead() * kGraphSize + ggml_graph_overhead_custom(kGraphSize, false));
    return true;
}

void Qwen4Exp::swap_state(SlotState & s) {
    std::swap(sbuf_[0], s.buf[0]);
    std::swap(sbuf_[1], s.buf[1]);
    std::swap(n_ctx_, s.n_ctx);
    std::swap(raw_ring_, s.raw_ring);
    std::swap(n_past_, s.n_past);
    std::swap(ck_n_past_, s.ck_n_past);
    std::swap(mtp_h0_, s.mtp_h0);
    std::swap(mtp_n_, s.mtp_n);
    k_cache_.swap(s.k);
    v_cache_.swap(s.v);
    idx_raw_.swap(s.raw);
    idx_pool_.swap(s.pool);
    conv_state_.swap(s.conv);
    ssm_state_.swap(s.ssm);
    ple_state_.swap(s.ple);
    conv_ck_.swap(s.conv_ck);
    ssm_ck_.swap(s.ssm_ck);
    ple_ck_.swap(s.ple_ck);
    raw_ck_.swap(s.raw_ck);
    std::swap(df_ring_, s.df);
    history_.swap(s.history);
    rope_.swap(s.rope);
    mtp_h_.swap(s.mtp_h);
}

bool Qwen4Exp::alloc_slot(SlotState & s, int n_ctx, std::string & err) {
    // the active slot's tensors (slot 0, whole on the GPU) with this slot's number of rows
    ggml_init_params ip = { ggml_tensor_overhead() * (k_cache_.size() * 12 + 8), nullptr, true };
    s.ctx      = ggml_init(ip);
    s.n_ctx    = n_ctx;
    s.raw_ring = kpool_ > 0 ? std::min(n_ctx, (std::max(opt_.n_ubatch, 2048) + 64 + kpool_ - 1) / kpool_ * kpool_) / kpool_ * kpool_ : 0;
    auto like = [&](const std::vector<ggml_tensor *> & from, std::vector<ggml_tensor *> & to, int64_t rows) {
        to.assign(from.size(), nullptr);
        for (size_t l = 0; l < from.size(); l++) {
            if (!from[l]) continue;
            to[l] = rows > 0 ? ggml_new_tensor_2d(s.ctx, from[l]->type, from[l]->ne[0], rows) : ggml_dup_tensor(s.ctx, from[l]);
        }
    };
    like(k_cache_, s.k, n_ctx);
    like(v_cache_, s.v, n_ctx);
    like(idx_raw_, s.raw, s.raw_ring);
    like(idx_pool_, s.pool, kpool_ > 0 ? n_ctx / kpool_ + 1 : 0);
    like(conv_state_, s.conv, 0);
    like(ssm_state_, s.ssm, 0);
    like(ple_state_, s.ple, 0);
    like(conv_ck_, s.conv_ck, 0);
    like(ssm_ck_, s.ssm_ck, 0);
    like(ple_ck_, s.ple_ck, 0);
    like(raw_ck_, s.raw_ck, 0);
    like(df_ring_.k, s.df.k, 0);
    like(df_ring_.v, s.df.v, 0);
    s.buf[0] = ggml_backend_alloc_ctx_tensors_from_buft(s.ctx, ggml_backend_get_default_buffer_type(gpu_));
    if (!s.buf[0]) {
        err = "not enough VRAM for a sequence slot of " + std::to_string(n_ctx) + " tokens (lower --slot-ctx)";
        return false;
    }
    ggml_backend_buffer_clear(s.buf[0], 0);
    return true;
}

bool Qwen4Exp::select_slot(int s, std::string & err) {
    if (s < 0 || s >= n_slots()) {
        err = "no sequence slot " + std::to_string(s);
        return false;
    }
    if (s == cur_slot_) return true;
    if (rec_n_ > 0) {
        err = "select_slot: a verify is waiting for its commit";
        return false;
    }
    swap_state(vs_[(size_t) cur_slot_]);  // the active state back into its slot, then the other one out
    swap_state(vs_[(size_t) s]);
    cur_slot_ = s;
    return true;
}

bool Qwen4Exp::move_active(int s, std::string & err) {
    if (s < 0 || s >= n_slots() || s == cur_slot_ || rec_n_ > 0 || vs_ctx_[(size_t) s] < n_past_) {
        err = "move_active: no such slot, or it is too small";
        return false;
    }
    const int   from = cur_slot_;
    SlotState & t    = vs_[(size_t) s];
    ggml_init_params ip = { ggml_tensor_overhead() * (k_cache_.size() * 8 + 8), nullptr, true };
    ggml_context *   c  = ggml_init(ip);
    auto rows = [&](const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b, int ra, int rb, int n) {
        for (size_t l = 0; l < a.size() && n > 0; l++) {
            if (!a[l]) continue;
            ggml_tensor * x = ggml_new_tensor_2d(c, a[l]->type, a[l]->ne[0], n), * y = ggml_dup_tensor(c, x);
            ggml_backend_tensor_alloc(a[l]->buffer, x, (char *) a[l]->data + (size_t) ra * a[l]->nb[1]);
            ggml_backend_tensor_alloc(b[l]->buffer, y, (char *) b[l]->data + (size_t) rb * b[l]->nb[1]);
            ggml_backend_tensor_copy(x, y);
        }
    };
    auto whole = [&](const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
        for (size_t l = 0; l < a.size(); l++) {
            if (a[l]) ggml_backend_tensor_copy(a[l], b[l]);
        }
    };
    rows(k_cache_, t.k, 0, 0, n_past_);
    rows(v_cache_, t.v, 0, 0, n_past_);
    if (kpool_ > 0) {
        const int b0 = n_past_ / kpool_ * kpool_;  // of the raw keys only the incomplete block is still needed
        rows(idx_raw_, t.raw, b0 % raw_ring_, b0 % t.raw_ring, kpool_);
        rows(idx_pool_, t.pool, 0, 0, n_past_ / kpool_ + 1);
    }
    ggml_free(c);
    whole(conv_state_, t.conv);
    whole(ssm_state_, t.ssm);
    whole(ple_state_, t.ple);
    whole(conv_ck_, t.conv_ck);
    whole(ssm_ck_, t.ssm_ck);
    whole(ple_ck_, t.ple_ck);
    whole(raw_ck_, t.raw_ck);
    whole(df_ring_.k, t.df.k);
    whole(df_ring_.v, t.df.v);
    t.df.lo     = df_ring_.lo;
    t.df.hi     = df_ring_.hi;
    t.history   = std::move(history_);
    t.rope      = std::move(rope_);
    t.mtp_h     = std::move(mtp_h_);
    t.n_past    = n_past_;
    t.ck_n_past = ck_n_past_;
    t.mtp_h0    = mtp_h0_;
    t.mtp_n     = mtp_n_;
    reset();
    ck_n_past_ = 0;
    vs_[(size_t) from].epoch++;
    return select_slot(s, err);
}

bool Qwen4Exp::eval_last(const int32_t * tokens, int n, float * logits, std::string & err) {
    last_only_    = true;
    const bool ok = eval(tokens, n, logits, err);
    last_only_    = false;
    return ok;
}

void Qwen4Exp::checkpoint_save() {
    for (size_t l = 0; l < conv_state_.size(); l++) {
        if (conv_state_[l]) {
            ggml_backend_tensor_copy(conv_state_[l], conv_ck_[l]);
            ggml_backend_tensor_copy(ssm_state_[l], ssm_ck_[l]);
        }
        if (ple_state_[l]) ggml_backend_tensor_copy(ple_state_[l], ple_ck_[l]);
        if (raw_ck_[l]) {  // the incomplete block's raw index keys
            std::vector<uint8_t> b(ggml_nbytes(raw_ck_[l]));
            ggml_backend_tensor_get(idx_raw_[l], b.data(), (size_t) (n_past_ / kpool_ * kpool_ % raw_ring_) * idx_raw_[l]->nb[1], b.size());
            ggml_backend_tensor_set(raw_ck_[l], b.data(), 0, b.size());
        }
    }
    ck_n_past_ = n_past_;
}

void Qwen4Exp::checkpoint_restore() {
    for (size_t l = 0; l < conv_state_.size(); l++) {
        if (conv_state_[l]) {
            ggml_backend_tensor_copy(conv_ck_[l], conv_state_[l]);
            ggml_backend_tensor_copy(ssm_ck_[l], ssm_state_[l]);
        }
        if (ple_state_[l]) ggml_backend_tensor_copy(ple_ck_[l], ple_state_[l]);
        if (raw_ck_[l]) {
            std::vector<uint8_t> b(ggml_nbytes(raw_ck_[l]));
            ggml_backend_tensor_get(raw_ck_[l], b.data(), 0, b.size());
            ggml_backend_tensor_set(idx_raw_[l], b.data(), (size_t) (ck_n_past_ / kpool_ * kpool_ % raw_ring_) * idx_raw_[l]->nb[1], b.size());
        }
    }
    n_past_ = ck_n_past_;
    cut_history(n_past_);
    mtp_keep_h(n_past_);
    mtp_n_ = std::max(1, std::min(mtp_n_, n_past_));
}

template <class F> void Qwen4Exp::for_rec(int n, F f) const {
    for (size_t l = 0; l < conv_state_.size(); l++) {
        for (ggml_tensor * t : { conv_state_[l], ssm_state_[l], ple_state_[l] }) {
            if (t) f(t, (size_t) 0, ggml_nbytes(t));
        }
        // the incomplete block's raw index keys (finished blocks are in the pool, whose rows below n stay)
        if (raw_ck_[l]) f(idx_raw_[l], (size_t) (n / kpool_ * kpool_ % raw_ring_) * idx_raw_[l]->nb[1], ggml_nbytes(raw_ck_[l]));
    }
}

size_t Qwen4Exp::rec_bytes() const {
    size_t b = 0;
    for_rec(0, [&](ggml_tensor *, size_t, size_t n) { b += n; });
    return b;
}

bool Qwen4Exp::save_rec(RecSnap & s, std::string & err) {
    if (rec_n_ > 0) {
        err = "save_rec: an uncommitted verify is pending";
        return false;
    }
    s.n = n_past_;
    s.rec.resize(rec_bytes());
    size_t off = 0;
    for_rec(s.n, [&](ggml_tensor * t, size_t at, size_t n) {
        ggml_backend_tensor_get(t, s.rec.data() + off, at, n);
        off += n;
    });
    return true;
}

bool Qwen4Exp::rewind(const RecSnap & s, std::string & err) {
    if (rec_n_ > 0 || s.n <= 0 || s.n > n_past_ || s.rec.size() != rec_bytes()) {
        err = "rewind: checkpoint does not fit this sequence";
        return false;
    }
    size_t off = 0;
    for_rec(s.n, [&](ggml_tensor * t, size_t at, size_t n) {
        ggml_backend_tensor_set(t, s.rec.data() + off, at, n);
        off += n;
    });
    n_past_ = s.n;
    cut_history(n_past_);
    mtp_keep_h(n_past_);
    mtp_n_     = std::max(1, std::min(mtp_n_, n_past_));
    ck_n_past_ = 0;
    return true;
}

// Sequence state blob: a header of ints, the token history, the MTP residual rows, then every state tensor in a fixed
// order (rows below n_past for the positional ones: KV, MTP KV, the sparse-attention index; whole for the recurrent
// state and its checkpoint).
namespace {
template <class F> void for_state(const std::vector<ggml_tensor *> & k, const std::vector<ggml_tensor *> & v,
                                  const std::vector<ggml_tensor *> & ir, const std::vector<ggml_tensor *> & ip,
                                  std::initializer_list<const std::vector<ggml_tensor *> *> whole, int n, int kpool, F f) {
    auto rows = [&](ggml_tensor * t, int64_t r) {
        if (t) f(t, (size_t) std::min<int64_t>(r, t->ne[1]) * t->nb[1]);
    };
    for (size_t l = 0; l < k.size(); l++) {
        rows(k[l], n);
        rows(v[l], n);
    }
    for (size_t l = 0; l < ir.size(); l++) {
        rows(ir[l], n);
        rows(ip[l], kpool > 0 ? n / kpool + 1 : 0);
    }
    for (const auto * w : whole) {
        for (ggml_tensor * t : *w) {
            if (t) f(t, ggml_nbytes(t));
        }
    }
}
} // namespace

bool Qwen4Exp::save_seq(std::vector<uint8_t> & out) {
    if (rec_n_ > 0) return false;  // in the middle of a verify
    const int hdr[8] = { n_past_, ck_n_past_, mtp_h0_, mtp_n_, (int) history_.size(), df_ring_.lo, df_ring_.hi, (int) rope_.size() };
    out.clear();
    auto put = [&](const void * p, size_t n) {
        const size_t o = out.size();
        out.resize(o + n);
        if (n) std::memcpy(out.data() + o, p, n);
    };
    const uint64_t nh = mtp_h_.size();
    put(hdr, sizeof hdr);
    put(&nh, sizeof nh);
    put(history_.data(), history_.size() * sizeof(int32_t));
    put(rope_.data(), rope_.size() * sizeof(int32_t));
    put(mtp_h_.data(), mtp_h_.size() * sizeof(float));
    for_state(k_cache_, v_cache_, idx_raw_, idx_pool_, { &conv_state_, &ssm_state_, &ple_state_, &conv_ck_, &ssm_ck_, &ple_ck_, &raw_ck_, &df_ring_.k, &df_ring_.v },
              n_past_, kpool_, [&](ggml_tensor * t, size_t n) {
                  const size_t o = out.size();
                  out.resize(o + n);
                  if (n) ggml_backend_tensor_get(t, out.data() + o, 0, n);
              });
    return true;
}

bool Qwen4Exp::load_seq(const std::vector<uint8_t> & in) {
    int      hdr[8];
    uint64_t nh = 0;
    size_t   o  = 0;
    auto get = [&](void * p, size_t n) {
        if (o + n > in.size()) return false;
        if (n) std::memcpy(p, in.data() + o, n);
        o += n;
        return true;
    };
    if (!get(hdr, sizeof hdr) || !get(&nh, sizeof nh) || hdr[0] < 0 || hdr[0] > n_ctx_ || hdr[4] < 0 || hdr[7] < 0) return false;
    std::vector<int32_t> hist((size_t) hdr[4]), rp((size_t) hdr[7]);
    std::vector<float>   mh((size_t) nh);
    if (!get(hist.data(), hist.size() * sizeof(int32_t)) || !get(rp.data(), rp.size() * sizeof(int32_t)) || !get(mh.data(), mh.size() * sizeof(float))) return false;
    bool ok = true;
    for_state(k_cache_, v_cache_, idx_raw_, idx_pool_, { &conv_state_, &ssm_state_, &ple_state_, &conv_ck_, &ssm_ck_, &ple_ck_, &raw_ck_, &df_ring_.k, &df_ring_.v },
              hdr[0], kpool_, [&](ggml_tensor * t, size_t n) {
                  if (!ok || o + n > in.size()) {
                      ok = false;
                      return;
                  }
                  if (n) ggml_backend_tensor_set(t, in.data() + o, 0, n);
                  o += n;
              });
    if (!ok || o != in.size()) {
        reset();
        return false;
    }
    n_past_    = hdr[0];
    ck_n_past_ = hdr[1];
    mtp_h0_    = hdr[2];
    mtp_n_     = hdr[3];
    df_ring_.lo     = hdr[5];
    df_ring_.hi     = hdr[6];
    history_   = std::move(hist);
    rope_      = std::move(rp);
    mtp_h_     = std::move(mh);
    rec_n_     = 0;
    return true;
}

int32_t Qwen4Exp::rope_at(int p, int c) const {
    const int n = (int) rope_.size() / 3;
    if (p < n) return rope_[(size_t) (3 * p + c)];
    if (n == 0) return p;
    // text after the last row goes on past its largest position (an image's last row is its bottom right corner)
    const int32_t * l = rope_.data() + (size_t) (3 * (n - 1));
    return std::max({ l[0], l[1], l[2] }) + 1 + (p - n);
}

void Qwen4Exp::cut_history(int n) {
    history_.resize((size_t) n);
    if (rope_.size() > (size_t) n * 3) rope_.resize((size_t) n * 3);
}

bool Qwen4Exp::eval_image(const float * embd, const int32_t * pos, int n, std::string & err) {
    if (!opt_.experts_gpu) {
        err = "images need every expert in VRAM";
        return false;
    }
    const int32_t              id = hp_.ple_image > 0 ? (int32_t) hp_.ple_image : (int32_t) hp_.ple_eos;
    const std::vector<int32_t> ids((size_t) std::max(n, 1), id);
    for (int i = 0; i < n;) {
        const int m = prompt_batch(n - i);
        if (rope_.empty()) {
            for (int p = 0; p < n_past_; p++) rope_.insert(rope_.end(), 3, p);
        }
        for (int p = (int) rope_.size() / 3; p < n_past_; p++) {
            const int32_t t = rope_at(p, 0);
            rope_.insert(rope_.end(), 3, t);
        }
        for (int j = 0; j < m; j++) {
            for (int c = 0; c < 3; c++) rope_.push_back(pos[(size_t) c * n + i + j]);
        }
        embd_in_      = embd + (size_t) i * hp_.n_embd;
        const bool ok = eval_last(ids.data(), m, nullptr, err);
        embd_in_      = nullptr;
        if (!ok) return false;
        i += m;
    }
    return !mtp_ || mtp_fill(n_past_, err);
}

void Qwen4Exp::reset() {
    for (auto b : sbuf_) {
        if (b) ggml_backend_buffer_clear(b, 0);
    }
    history_.clear();
    rope_.clear();
    n_past_ = 0;
    mtp_h_.clear();
    mtp_h0_ = 0;
    mtp_n_  = 1;
    df_ring_.lo = df_ring_.hi = 0;
}

// ---- building blocks -------------------------------------------------------------------------------------------

bool Qwen4Exp::can_fuse(int n_gpu_layers) const {
    const auto & h = hp_;
    const char * e = std::getenv("E8_FUSED");
    if ((e && std::atoi(e) == 0) || !opt_.experts_gpu || n_gpu_layers != h.n_layer || h.hc * h.n_embd != 8192 || h.hc * h.hc_lr != 1024 ||
        (h.expert_weights_scale != 0.0f && h.expert_weights_scale != 1.0f)) return false;
    auto q8  = [](const ggml_tensor * t) { return t && t->type == GGML_TYPE_Q8_0; };
    auto f32 = [](const ggml_tensor * t) { return t && t->type == GGML_TYPE_F32; };
    auto any = [](const ggml_tensor * t) {
        return t && (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F32);
    };
    if (!q8(out_hc_down_) || !q8(out_hc_up_)) return false;
    for (const auto & L : layers_) {
        for (const ggml_tensor * t : { L.hca_down, L.hca_up, L.hca_inject, L.hcf_down, L.hcf_up, L.hcf_inject }) {
            if (!q8(t)) return false;
        }
        if (L.w_alpha && (!any(L.w_alpha) || !any(L.w_beta) || !f32(L.conv1d) || !f32(L.dt_bias) || !f32(L.a) || !f32(L.ssm_norm))) return false;
        if (L.up_shexp && !f32(L.gate_inp_shexp)) return false;
    }
    return true;
}

void Qwen4Exp::add_packed(ggml_context * ctx, std::initializer_list<ggml_tensor *> ts) {
    for (ggml_tensor * t : ts) {
        ggml_tensor * q = ggml_dup_tensor(ctx, t);
        ggml_format_name(q, "%s.packed", ggml_get_name(t));
        packed_[t] = q;
    }
}

void Qwen4Exp::upload(ggml_tensor * t, const void * data) const {
    ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    const auto it = packed_.find(t);
    if (it == packed_.end()) return;
    std::vector<uint8_t> p(ggml_nbytes(t));
    ggml_fused_pack_q8(data, p.data(), (int64_t) (p.size() / 34));
    ggml_backend_tensor_set(it->second, p.data(), 0, p.size());
}

ggml_tensor * Qwen4Exp::fuse(ggml_context * ctx, ggml_fused_kind kind, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2,
                             std::initializer_list<ggml_tensor *> src) {
    ggml_tensor * a[GGML_MAX_SRC] = {};
    std::copy(src.begin(), src.end(), a);
    return ggml_custom_4d(ctx, type, ne0, ne1, ne2, 1, a, (int) src.size(), ggml_fused_cpu_stub, 1, &fdesc_[kind]);
}

ggml_tensor * Qwen4Exp::hc_mix(ggml_context * ctx, ggml_tensor * x, ggml_tensor * wn, ggml_tensor * wd, ggml_tensor * wu,
                               ggml_tensor * wi, ggml_tensor ** inject) {
    const int64_t ne = hp_.n_embd, hc = hp_.hc, n = x->ne[2];
    if (fuse_now_) {  // *inject: the HC_DOWN output, which holds the injection terms
        ggml_tensor * dn = fuse(ctx, GGML_FUSED_HC_DOWN, GGML_TYPE_F32, ((wd->ne[1] + hc + 1) * hc + GGML_FUSED_HC_SCRATCH) * n, 1, 1, { x, wn, packed_.at(wd), inject ? packed_.at(wi) : nullptr });
        if (inject) *inject = dn;
        return fuse(ctx, GGML_FUSED_HC_UP, GGML_TYPE_F32, ne, n, 1, { x, wn, dn, packed_.at(wu) });
    }
    // grouped RMSNorm: over each stream, gamma [n_embd, hc]
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, hp_.rms_eps), ggml_reshape_2d(ctx, wn, ne, hc));
    ggml_tensor * x2 = ggml_reshape_2d(ctx, xn, ne * hc, n);
    ggml_tensor * lo = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, wd, x2), 1.0f / (float) hc));
    ggml_tensor * g  = ggml_mul(ctx, x2, ggml_sigmoid(ctx, ggml_mul_mat(ctx, wu, lo)));
    g                = ggml_reshape_3d(ctx, g, ne, hc, n);
    ggml_tensor * mixed = ggml_cont(ctx, ggml_view_2d(ctx, g, ne, n, g->nb[2], 0));
    for (int64_t c = 1; c < hc; c++) {
        mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, g, ne, n, g->nb[2], (size_t) c * g->nb[1]));
    }
    mixed = ggml_scale(ctx, mixed, 1.0f / (float) hc);
    if (inject) {
        *inject = ggml_mul_mat(ctx, wi, x2);  // [hc, n]
    }
    return mixed;
}

ggml_tensor * Qwen4Exp::hc_combine(ggml_context * ctx, ggml_tensor * res, ggml_tensor * out, ggml_tensor * inject) {
    const int64_t ne = hp_.n_embd, hc = hp_.hc, n = res->ne[2];
    if (fuse_now_) return fuse(ctx, GGML_FUSED_HC_COMBINE, GGML_TYPE_F32, ne, hc, n, { res, out, inject });
    // 2*sigmoid(inject/hc): a zero injection is a plain residual add
    ggml_tensor * w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 1.0f / (float) hc)), 2.0f);
    w               = ggml_reshape_3d(ctx, w, 1, hc, n);
    ggml_tensor * b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, out, ne, 1, n), ne, hc, n, 1);
    return ggml_add(ctx, res, ggml_mul(ctx, b, w));
}

ggml_tensor * Qwen4Exp::gdn(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * cur, int n) {
    const auto &          h = hp_;
    const Qwen4ExpLayer & L = layers_[(size_t) il];
    const int64_t S = h.ssm_d_state, Hk = h.ssm_n_k, Hv = h.ssm_n_v, C = h.conv_channels();
    const float   eps = h.rms_eps;

    ggml_tensor * qkv   = ggml_mul_mat(ctx, L.wqkv, cur);
    ggml_tensor * z     = ggml_mul_mat(ctx, L.wz, cur);
    ggml_tensor * beta = nullptr, * g = nullptr;
    if (fuse_now_) {
        ggml_tensor * t = fuse(ctx, GGML_FUSED_GDN_GATES, GGML_TYPE_F32, 2 * Hv * n, 1, 1, { cur, L.w_alpha, L.w_beta, L.dt_bias, L.a });
        const size_t  f = sizeof(float);
        g    = ggml_view_4d(ctx, t, 1, Hv, n, 1, f, f * Hv, f * Hv * n, 0);
        beta = ggml_view_4d(ctx, t, 1, Hv, n, 1, f, f * Hv, f * Hv * n, f * Hv * n);
    } else {
        beta                = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, ggml_mul_mat(ctx, L.w_beta, cur)), 1, Hv, n, 1);
        ggml_tensor * alpha = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.w_alpha, cur), Hv, n, 1);
        g                   = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, L.dt_bias)), L.a), 1, Hv, n, 1);
    }
    if (record_ && !rec_qkv_.empty() && rec_qkv_[(size_t) il] && n <= kRecMax) {  // verify: keep the inputs for commit()
        const size_t l = (size_t) il;
        ggml_build_forward_expand(gf, ggml_cpy(ctx, qkv, ggml_view_2d(ctx, rec_qkv_[l], C, n, rec_qkv_[l]->nb[1], 0)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, g, Hv, n), ggml_view_2d(ctx, rec_g_[l], Hv, n, rec_g_[l]->nb[1], 0)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, beta, Hv, n), ggml_view_2d(ctx, rec_beta_[l], Hv, n, rec_beta_[l]->nb[1], 0)));
    }
    ggml_tensor * out = gdn_core(ctx, gf, il, qkv, g, beta, n);

    if (fuse_now_) {
        return ggml_mul_mat(ctx, L.ssm_out, fuse(ctx, GGML_FUSED_GDN_OUT, GGML_TYPE_F32, S * Hv, n, 1, { ggml_reshape_3d(ctx, out, S, Hv, n), L.ssm_norm, z }));
    }
    // gated norm with a sigmoid gate (Qwen3.5 uses silu)
    ggml_tensor * o = ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, out, eps), L.ssm_norm),
                               ggml_sigmoid(ctx, ggml_reshape_4d(ctx, z, S, Hv, n, 1)));
    return ggml_mul_mat(ctx, L.ssm_out, ggml_reshape_2d(ctx, o, S * Hv, n));
}

ggml_tensor * Qwen4Exp::gdn_core(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * qkv, ggml_tensor * g,
                                 ggml_tensor * beta, int n) {
    const auto &          h = hp_;
    const Qwen4ExpLayer & L = layers_[(size_t) il];
    const int64_t S = h.ssm_d_state, Hk = h.ssm_n_k, Hv = h.ssm_n_v, C = h.conv_channels();
    const float   eps = h.rms_eps;

    ggml_tensor * cs   = conv_state_[(size_t) il];
    ggml_tensor * ss   = ssm_state_[(size_t) il];
    if (fuse_now_) {
        ggml_tensor * c  = fuse(ctx, GGML_FUSED_GDN_CONV, GGML_TYPE_F32, C, n, 1, { cs, qkv, L.conv1d });  // (updates cs)
        const size_t  fs = sizeof(float);
        auto          part = [&](int64_t heads, int64_t first) { return ggml_view_4d(ctx, c, S, heads, n, 1, fs * S, fs * C, fs * C * n, fs * S * first); };
        ggml_tensor * res  = ggml_gated_delta_net(ctx, part(Hk, 0), part(Hk, Hk), part(Hv, 2 * Hk), g, beta, ggml_reshape_4d(ctx, ss, S, S, Hv, 1), 1);
        ggml_tensor * out  = ggml_view_4d(ctx, res, S, Hv, n, 1, fs * S, fs * S * Hv, fs * S * Hv * n, 0);
        // a [D, 1, 1] view as the target: the form the CUDA backend fuses, so the kernel writes the state itself
        const int64_t D = S * S * Hv;
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_1d(ctx, res, D, fs * S * Hv * n), ggml_view_3d(ctx, ss, D, 1, 1, fs * D, fs * D, 0)));
        return out;
    }
    ggml_tensor * cin  = ggml_concat(ctx, ggml_reshape_3d(ctx, cs, h.ssm_d_conv - 1, C, 1),
                                     ggml_transpose(ctx, ggml_reshape_3d(ctx, qkv, C, n, 1)), 0);
    ggml_tensor * last = ggml_view_3d(ctx, cin, h.ssm_d_conv - 1, C, 1, cin->nb[1], cin->nb[2],
                                      ggml_row_size(cin->type, cin->ne[0] - (h.ssm_d_conv - 1)));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, last, cs));

    ggml_tensor * conv = ggml_silu(ctx, ggml_ssm_conv(ctx, cin, L.conv1d));
    const size_t  nb1  = ggml_row_size(conv->type, C);
    ggml_tensor * q = ggml_view_4d(ctx, conv, S, Hk, n, 1, ggml_row_size(conv->type, S), nb1, nb1 * n, 0);
    ggml_tensor * k = ggml_view_4d(ctx, conv, S, Hk, n, 1, ggml_row_size(conv->type, S), nb1, nb1 * n, ggml_row_size(conv->type, S * Hk));
    ggml_tensor * v = ggml_view_4d(ctx, conv, S, Hv, n, 1, ggml_row_size(conv->type, S), nb1, nb1 * n, ggml_row_size(conv->type, 2 * S * Hk));
    q = ggml_scale(ctx, ggml_rms_norm(ctx, q, eps / (float) S), 1.0f / sqrtf((float) S));
    k = ggml_scale(ctx, ggml_rms_norm(ctx, k, eps / (float) S), 1.0f / sqrtf((float) S));

    ggml_tensor * res = ggml_gated_delta_net(ctx, q, k, v, g, beta, ggml_reshape_4d(ctx, ss, S, S, Hv, 1), 1);
    ggml_tensor * out = ggml_view_4d(ctx, res, S, Hv, n, 1, ggml_row_size(res->type, S), ggml_row_size(res->type, S * Hv),
                                     ggml_row_size(res->type, S * Hv * n), 0);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_1d(ctx, res, S * S * Hv, ggml_row_size(res->type, S * Hv * n)), ss));
    return out;
}

ggml_tensor * Qwen4Exp::attn(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * cur, int n, int n_kv,
                             bool sparse, Inputs & in) {
    const auto &          h  = hp_;
    const Qwen4ExpLayer & L  = layers_[(size_t) il];
    const int64_t         hd = h.head_dim;
    int sections[4] = { h.rope_sections[0], h.rope_sections[1], h.rope_sections[2], h.rope_sections[3] };
    auto rope = [&](ggml_tensor * x, ggml_tensor * pos) {
        return ggml_rope_multi(ctx, x, pos, nullptr, (int) h.n_rot, sections, GGML_ROPE_TYPE_IMROPE, (int) h.n_ctx_train,
                               h.rope_freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    };
    auto norm = [&](ggml_tensor * x, ggml_tensor * w) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, h.rms_eps), w); };

    ggml_tensor * mask = in.mask, * iq = nullptr;  // iq: the index's queries, when the fused sparse attention runs
    if (L.idx_k) {
        // QSA indexer: raw keys into the cache, pool the blocks this batch completes, score blocks when sparse
        const int64_t d = h.idx_dim, r = kpool_;
        ggml_tensor * raw  = idx_raw_[(size_t) il];
        ggml_tensor * pool = idx_pool_[(size_t) il];
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, raw, ggml_mul_mat(ctx, L.idx_k, cur), in.rawidx));
        {
            // re-pool every block this batch touches (an incomplete one gets a provisional key that is masked until
            // the block completes and is pooled again)
            const int64_t np   = in.pool_blk->ne[0];
            ggml_tensor * rows = ggml_reshape_3d(ctx, ggml_get_rows(ctx, raw, in.pool_rows), d, r, np);
            ggml_tensor * sum  = ggml_cont(ctx, ggml_view_2d(ctx, rows, d, np, rows->nb[2], 0));
            for (int64_t i = 1; i < r; i++) {
                sum = ggml_add(ctx, sum, ggml_view_2d(ctx, rows, d, np, rows->nb[2], (size_t) i * rows->nb[1]));
            }
            ggml_tensor * pk = norm(ggml_scale(ctx, sum, 1.0f / (float) r), L.idx_k_norm);
            pk               = rope(ggml_reshape_3d(ctx, pk, d, 1, np), in.pool_pos);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, pool, ggml_reshape_2d(ctx, pk, d, np), in.pool_blk));
        }
        if (sparse) {
            const int64_t H = h.idx_n_head, NB = n_kv / r, K = h.idx_budget / r;
            ggml_tensor * q = norm(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.idx_q, cur), d, H, n), L.idx_q_norm);
            q               = rope(q, in.pos);
            if (in.qsa) iq = q;
            else {
            ggml_tensor * s = ggml_mul_mat(ctx, ggml_view_2d(ctx, pool, d, NB, pool->nb[1], 0), ggml_reshape_2d(ctx, q, d, H * n));
            s = ggml_relu(ctx, s);                                                           // [NB, H*n]
            s = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, s, NB, H, n), 1, 0, 2, 3));  // [H, NB, n]
            s = ggml_scale(ctx, ggml_reshape_2d(ctx, ggml_sum_rows(ctx, s), NB, n), 1.0f / sqrtf((float) d));
            s = ggml_add(ctx, s, in.bvis);                                                   // complete-and-visible blocks
            ggml_tensor * top = ggml_top_k(ctx, s, (int) K);                                 // [K, n]
            ggml_tensor * blk = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, NB, n), -INFINITY);
            ggml_tensor * zer = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, n), 0.0f);
            blk = ggml_set_rows(ctx, blk, zer, ggml_reshape_3d(ctx, top, K, n, 1));
            blk = ggml_add(ctx, ggml_reshape_2d(ctx, blk, NB, n), in.bvis);
            // plus the token's own incomplete block, whose cells past the token the causal mask below removes
            blk = ggml_set_rows(ctx, ggml_reshape_3d(ctx, blk, 1, NB, n), ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, n), 0.0f), in.own);
            ggml_tensor * tok = ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, blk, 1, NB, n), r, NB, n, 1), r * NB, n);
            if (r * NB < n_kv) {
                tok = ggml_concat(ctx, tok, ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv - r * NB, n), -INFINITY), 0);
            }
            // causal: made on the GPU for batches (the host mask is n_kv x n); a single token takes the host's row, so
            // its graph is the same every step
            tok  = n > 1 ? ggml_diag_mask_inf(ctx, tok, n_past_) : ggml_add(ctx, tok, ggml_cast(ctx, in.mask, GGML_TYPE_F32));
            mask = ggml_cast(ctx, tok, GGML_TYPE_F16);
            if (std::getenv("E8_QSA_DUMP") && !dbg_mask_) {  // debug: the first sparse layer's attention mask
                dbg_mask_ = mask;
                ggml_set_output(mask);
                dbg_scores_ = s;
                ggml_set_output(s);
            }
            }
        }
    }

    ggml_tensor * qg = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wq, cur), hd * 2, h.n_head, n);
    const size_t  es = ggml_element_size(qg);
    ggml_tensor * Q  = ggml_view_3d(ctx, qg, hd, h.n_head, n, es * hd * 2, es * hd * 2 * h.n_head, 0);
    ggml_tensor * gate = ggml_cont_2d(ctx, ggml_view_3d(ctx, qg, hd, h.n_head, n, es * hd * 2, es * hd * 2 * h.n_head, es * hd), hd * h.n_head, n);
    ggml_tensor * Kc = norm(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wk, cur), hd, h.n_head_kv, n), L.k_norm);
    ggml_tensor * Vc = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.wv, cur), hd, h.n_head_kv, n);
    Q  = rope(norm(Q, L.q_norm), in.pos);
    Kc = rope(Kc, in.pos);

    ggml_tensor * kc  = k_cache_[(size_t) il];
    ggml_tensor * vc  = v_cache_[(size_t) il];
    const int64_t row = hd * h.n_head_kv;
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_reshape_2d(ctx, Kc, row, n), in.kvidx));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, Vc, row, n), in.kvidx));
    ggml_tensor * K = ggml_view_3d(ctx, kc, hd, h.n_head_kv, n_kv, ggml_row_size(kc->type, hd), kc->nb[1], 0);
    ggml_tensor * V = ggml_view_3d(ctx, vc, hd, h.n_head_kv, n_kv, ggml_row_size(vc->type, hd), vc->nb[1], 0);
    ggml_tensor * a = nullptr;
    if (iq) {
        const int64_t NB     = n_kv / kpool_;
        ggml_tensor * pool   = idx_pool_[(size_t) il];
        ggml_tensor * src[6] = { Q, iq, ggml_view_2d(ctx, pool, h.idx_dim, NB, pool->nb[1], 0), kc, vc, in.qsa };
        ggml_tensor * o = ggml_custom_4d(ctx, GGML_TYPE_F32, GGML_FUSED_QSA_SIZE(hd, h.n_head, n, NB, qsa_desc_.k, qsa_desc_.S, h.idx_dim, h.idx_n_head), 1, 1, 1, src, 6,
                                         ggml_fused_cpu_stub, 1, &qsa_desc_);
        a = ggml_view_4d(ctx, o, hd, h.n_head, n, 1, sizeof(float) * hd, sizeof(float) * hd * h.n_head, sizeof(float) * hd * h.n_head * n, 0);
    } else {
        a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3), ggml_permute(ctx, K, 0, 2, 1, 3), ggml_permute(ctx, V, 0, 2, 1, 3), mask,
                                1.0f / sqrtf((float) hd), 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
    }
    a = ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1], a->ne[2] * a->ne[3]);
    a = ggml_mul(ctx, a, ggml_sigmoid(ctx, gate));
    return ggml_mul_mat(ctx, L.wo, a);
}

ggml_tensor * Qwen4Exp::moe(ggml_context * ctx, int64_t il, ggml_tensor * cur, int n) {
    const auto &          h  = hp_;
    const Qwen4ExpLayer & L  = layers_[(size_t) il];
    const int64_t         ne = h.n_embd, k = h.n_expert_used;

    if (fuse_now_) {
        ggml_tensor * lg  = L.gate_inp->type == GGML_TYPE_F32 && ne <= 2048
                                ? fuse(ctx, GGML_FUSED_ROUTER, GGML_TYPE_F32, L.gate_inp->ne[1], n, 1, { cur, L.gate_inp })
                                : ggml_mul_mat(ctx, L.gate_inp, cur);
        ggml_tensor * rt  = fuse(ctx, GGML_FUSED_MOE_ROUTE, GGML_TYPE_I32, 2 * k, n, 1, { lg });
        ggml_tensor * ids = ggml_view_2d(ctx, rt, k, n, rt->nb[1], 0);
        ggml_tensor * d   = experts(ctx, L.gate_exps, L.up_exps, L.gate_up_exps, L.down_exps, ggml_reshape_3d(ctx, cur, ne, 1, n), ids, nullptr, n);
        if (!L.up_shexp) return fuse(ctx, GGML_FUSED_MOE_SUM, GGML_TYPE_F32, ne, n, 1, { d, rt });
        ggml_tensor * sh = ggml_mul_mat(ctx, L.down_shexp, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, L.gate_shexp, cur), ggml_mul_mat(ctx, L.up_shexp, cur)));
        return fuse(ctx, GGML_FUSED_MOE_SUM, GGML_TYPE_F32, ne, n, 1, { d, rt, sh, cur, L.gate_inp_shexp });
    }
    ggml_tensor * probs = ggml_soft_max(ctx, ggml_mul_mat(ctx, L.gate_inp, cur));                 // [n_expert, n]
    ggml_tensor * sel   = ggml_argsort_top_k(ctx, probs, (int) k);                                 // [k, n]
    ggml_tensor * w     = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, h.n_expert, n), sel);  // [1, k, n]
    w = ggml_reshape_2d(ctx, w, k, n);
    w = ggml_div(ctx, w, ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5f, INFINITY));
    if (h.expert_weights_scale != 0.0f && h.expert_weights_scale != 1.0f) {
        w = ggml_scale(ctx, w, h.expert_weights_scale);
    }
    w = ggml_reshape_3d(ctx, w, 1, k, n);

    ggml_tensor * x3  = ggml_reshape_3d(ctx, cur, ne, 1, n);
    ggml_tensor * out = nullptr;
    const size_t  l   = (size_t) il;
    ggml_tensor * sel_c = nullptr;
    if (ec_.C > 0 && ec_.gmap[l]) {
        sel_c       = ggml_cont(ctx, sel);  // argsort_top_k returns a view
        sel_out_[l] = sel_c;
        ggml_set_output(sel_c);
    }
    // The split needs batches below ggml's op-offload threshold (32): the CPU half then runs on the CPU, where
    // repeated ids in a token row are fine; CUDA's mul_mat_id assumes each token uses an expert at most once.
    if (sel_c && n < 32) {
        auto look = [&](ggml_tensor * table) {  // per-selection value of a [n_expert] table: [1, k, n]
            ggml_tensor * v = ggml_get_rows(ctx, ggml_reshape_2d(ctx, table, 1, h.n_expert), ggml_reshape_1d(ctx, sel_c, k * n));
            return ggml_reshape_3d(ctx, v, 1, k, n);
        };
        // GPU ids: the slot when cached, else a per-position zero slot C+j, so ids in a token row stay distinct
        ggml_tensor * gm   = look(ec_.gmask[l]);
        ggml_tensor * jix  = ggml_reshape_3d(ctx, ec_.jidx, 1, k, 1);
        ggml_tensor * gidf = ggml_add(ctx, ggml_mul(ctx, gm, ggml_sub(ctx, look(ec_.gmap[l]), jix)), jix);
        ggml_tensor * gids = ggml_reshape_2d(ctx, ggml_cast(ctx, gidf, GGML_TYPE_I32), k, n);
        ggml_tensor * cids = ggml_reshape_2d(ctx, ggml_cast(ctx, look(ec_.cmap[l]), GGML_TYPE_I32), k, n);
        ggml_tensor * wg   = ggml_mul(ctx, w, gm);
        ggml_tensor * wc   = ggml_sub(ctx, w, wg);
        // CPU half: only the pairs routed to the CPU (nonzero weight); the sparse kernel skips the others
        static const bool no_cpu = std::getenv("E8_DEBUG_NO_CPU_MOE") != nullptr;  // timing experiments only
        // opt-in: on Flash-Next IQ3_XXS the mispredicted reads cost more than the hits save (15.2 vs 15.7 tok/s)
        static const bool no_la  = std::getenv("E8_LOOKAHEAD") == nullptr;
        // lookahead: the next layer's router applied to this layer's input predicts its selection
        ggml_tensor * next_ids = nullptr;
        if (!no_la && l + 1 < layers_.size() && layers_[l + 1].gate_inp && !hints_.empty() && hints_[l].gate) {
            next_ids = ggml_cont(ctx, ggml_argsort_top_k(ctx, ggml_mul_mat(ctx, layers_[l + 1].gate_inp, cur), (int) k));
        }
        ggml_tensor * cpu_out = no_cpu ? ggml_scale(ctx, cur, 0.0f)
            : L.gate_up_exps
            ? experts(ctx, L.gate_exps, L.up_exps, L.gate_up_exps, L.down_exps, x3, cids, wc, n)
            : kernels::moe_cpu_sparse(ctx, cur, cids, ggml_reshape_2d(ctx, wc, k, n), L.gate_exps, L.up_exps, L.down_exps,
                                      next_ids, next_ids ? &hints_[l] : nullptr);
        out = ggml_add(ctx, experts(ctx, ec_.gate[l], ec_.up[l], ec_.gate_up[l], ec_.down[l], x3, gids, wg, n), cpu_out);
    } else {
        out = experts(ctx, L.gate_exps, L.up_exps, L.gate_up_exps, L.down_exps, x3, sel, w, n);
    }
    if (L.up_shexp) {
        ggml_tensor * sh = ggml_mul_mat(ctx, L.down_shexp, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, L.gate_shexp, cur), ggml_mul_mat(ctx, L.up_shexp, cur)));
        if (L.gate_inp_shexp) {
            sh = ggml_mul(ctx, sh, ggml_sigmoid(ctx, ggml_mul_mat(ctx, ggml_reshape_2d(ctx, L.gate_inp_shexp, ne, 1), cur)));
        }
        out = ggml_add(ctx, out, sh);
    }
    return out;
}

ggml_tensor * Qwen4Exp::experts(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * gate_up,
                                ggml_tensor * down, ggml_tensor * x3, ggml_tensor * ids, ggml_tensor * w, int n) {
    const int64_t ne = hp_.n_embd, k = ids->ne[0];
    ggml_tensor * gt = nullptr, * u = nullptr;
    if (gate_up) {
        ggml_tensor * gu = ggml_mul_mat_id(ctx, gate_up, x3, ids);  // [2*n_ff, k, n]: gate | up
        const int64_t ff = gu->ne[0] / 2;
        gt = ggml_view_3d(ctx, gu, ff, k, n, gu->nb[1], gu->nb[2], 0);
        u  = ggml_view_3d(ctx, gu, ff, k, n, gu->nb[1], gu->nb[2], ggml_row_size(gu->type, ff));
    } else {
        gt = ggml_mul_mat_id(ctx, gate, x3, ids);
        u  = ggml_mul_mat_id(ctx, up, x3, ids);
    }
    ggml_tensor * d = ggml_mul_mat_id(ctx, down, ggml_swiglu_split(ctx, gt, u), ids);  // [ne, k, n]
    if (!w) return d;  // the caller weighs and sums them
    d = ggml_mul(ctx, d, w);
    ggml_tensor * out = ggml_view_2d(ctx, d, ne, n, d->nb[2], 0);
    for (int64_t i = 1; i < k; i++) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, d, ne, n, d->nb[2], (size_t) i * d->nb[1]));
    }
    return out;
}

bool Qwen4Exp::init_expert_cache(std::string & err) {
    const auto & h  = hp_;
    const size_t nl = (size_t) h.n_layer;
    sel_out_.assign(nl, nullptr);
    if (!gpu_ || opt_.expert_cache_gb == 0 || opt_.experts_gpu) {
        return true;
    }
    // bytes of one expert (all of its matrices) and the number of GPU layers
    uint64_t per_expert = 0;
    int      n_gpu      = 0;
    for (const auto & L : layers_) {
        if (!L.on_gpu) continue;
        n_gpu++;
        if (!per_expert) {
            for (ggml_tensor * t : { L.gate_exps, L.up_exps, L.gate_up_exps, L.down_exps }) {
                if (t) per_expert += t->nb[2];
            }
        }
    }
    if (!n_gpu || !per_expert) {
        return true;
    }
    double budget = opt_.expert_cache_gb * 1e9;
    if (budget < 0) {  // auto: free VRAM minus room for compute buffers (prefill offloads whole expert tensors)
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(gpu_), &free, &total);
        budget = std::max(0.0, (double) free - 3.0e9);
    }
    const int k = (int) h.n_expert_used;
    const int C = (int) std::min<int64_t>(h.n_expert - 1, (int64_t) (budget / ((double) per_expert * n_gpu)) - k);
    if (C < 1) {
        return true;
    }
    ggml_init_params ip = { ggml_tensor_overhead() * (nl * 8 + 8), nullptr, true };
    ec_.ctx             = ggml_init(ip);
    for (auto * v : { &ec_.gate, &ec_.up, &ec_.gate_up, &ec_.down, &ec_.gmap, &ec_.cmap, &ec_.gmask }) v->assign(nl, nullptr);
    auto slots = [&](ggml_tensor * t) -> ggml_tensor * {
        return t ? ggml_new_tensor_3d(ec_.ctx, t->type, t->ne[0], t->ne[1], C + k) : nullptr;
    };
    for (size_t l = 0; l < nl; l++) {
        const auto & L = layers_[l];
        if (!L.on_gpu) continue;
        ec_.gate[l]    = slots(L.gate_exps);
        ec_.up[l]      = slots(L.up_exps);
        ec_.gate_up[l] = slots(L.gate_up_exps);
        ec_.down[l]    = slots(L.down_exps);
        ec_.gmap[l]    = ggml_new_tensor_1d(ec_.ctx, GGML_TYPE_F32, h.n_expert);
        ec_.cmap[l]    = ggml_new_tensor_1d(ec_.ctx, GGML_TYPE_F32, h.n_expert);
        ec_.gmask[l]   = ggml_new_tensor_1d(ec_.ctx, GGML_TYPE_F32, h.n_expert);
    }
    ec_.jidx = ggml_new_tensor_1d(ec_.ctx, GGML_TYPE_F32, k);
    ec_.buf  = ggml_backend_alloc_ctx_tensors_from_buft(ec_.ctx, ggml_backend_get_default_buffer_type(gpu_));
    if (!ec_.buf) {
        err = "not enough VRAM for the expert cache (set --expert-cache-gb lower)";
        return false;
    }
    ggml_backend_buffer_clear(ec_.buf, 0);  // the dummy slots must hold finite (zero) weights
    {
        std::vector<float> j((size_t) k);
        for (int i = 0; i < k; i++) j[(size_t) i] = (float) (C + i);
        ggml_backend_tensor_set(ec_.jidx, j.data(), 0, j.size() * sizeof(float));
    }
    ec_.C     = C;
    ec_.bytes = ggml_backend_buffer_get_size(ec_.buf);
    ec_.slot_of.assign(nl, std::vector<int>((size_t) h.n_expert, -1));
    ec_.expert_in.assign(nl, std::vector<int>((size_t) C, -1));
    ec_.heat.assign(nl, std::vector<float>((size_t) h.n_expert, 0.0f));
    ec_.dummy.assign(nl, 0);
    hints_.assign(nl, {});
    for (size_t l = 0; l + 1 < nl; l++) {
        const auto & N = layers_[l + 1];
        if (!N.gate_exps || !N.up_exps || !N.down_exps) continue;
        hints_[l] = { N.gate_exps, N.up_exps, N.down_exps, ec_.gmap[l + 1] ? &ec_.slot_of[l + 1] : nullptr };
    }
    // empty cache: everything routes to the CPU
    for (size_t l = 0; l < nl; l++) {
        if (!ec_.gmap[l]) continue;
        std::vector<float> gm((size_t) h.n_expert, (float) C), cm((size_t) h.n_expert), mk((size_t) h.n_expert, 0.0f);
        for (int64_t e = 0; e < h.n_expert; e++) cm[(size_t) e] = (float) e;
        ggml_backend_tensor_set(ec_.gmap[l], gm.data(), 0, gm.size() * 4);
        ggml_backend_tensor_set(ec_.cmap[l], cm.data(), 0, cm.size() * 4);
        ggml_backend_tensor_set(ec_.gmask[l], mk.data(), 0, mk.size() * 4);
    }
    return true;
}

void Qwen4Exp::update_expert_cache(int n) {
    const auto & h = hp_;
    if (ec_.C <= 0) return;
    const int     k         = (int) h.n_expert_used;
    const float   decay     = std::pow(0.995f, (float) n);
    const int     max_swaps = std::max(4, std::min(64, n));  // per layer per eval
    std::vector<int32_t> ids;
    for (size_t l = 0; l < sel_out_.size(); l++) {
        ggml_tensor * s = sel_out_[l];
        if (!s || !s->buffer) continue;
        ids.resize((size_t) ggml_nelements(s));
        ggml_backend_tensor_get(s, ids.data(), 0, ids.size() * sizeof(int32_t));
        auto & heat = ec_.heat[l];
        auto & slot = ec_.slot_of[l];
        auto & in   = ec_.expert_in[l];
        for (float & x : heat) x *= decay;
        std::vector<int> used;
        for (int32_t e : ids) {
            if (e < 0 || e >= h.n_expert) continue;
            heat[(size_t) e] += 1.0f;
            ec_.uses++;
            ec_.uses_recent++;
            if (slot[(size_t) e] >= 0) {
                ec_.hits++;
                ec_.hits_recent++;
            } else {
                used.push_back(e);
            }
        }
        // admit the hottest missed experts: into free slots, else over the coldest cached one if clearly hotter
        std::sort(used.begin(), used.end());
        used.erase(std::unique(used.begin(), used.end()), used.end());
        std::sort(used.begin(), used.end(), [&](int a, int b) { return heat[(size_t) a] > heat[(size_t) b]; });
        int  swaps   = 0;
        bool changed = false;
        for (int e : used) {
            if (swaps >= max_swaps) break;
            int target = -1;
            for (int c = 0; c < ec_.C && target < 0; c++) {
                if (in[(size_t) c] < 0) target = c;
            }
            if (target < 0) {
                float coldest = 1e30f;
                for (int c = 0; c < ec_.C; c++) {
                    const float hv = heat[(size_t) in[(size_t) c]];
                    if (hv < coldest) {
                        coldest = hv;
                        target  = c;
                    }
                }
                if (heat[(size_t) e] < coldest * 1.25f + 0.5f) continue;
                slot[(size_t) in[(size_t) target]] = -1;
            }
            const Qwen4ExpLayer & L = layers_[l];
            auto copy = [&](ggml_tensor * dst, ggml_tensor * src) {
                if (!dst) return;
                ggml_backend_tensor_set(dst, (const char *) src->data + (size_t) e * src->nb[2], (size_t) target * dst->nb[2], dst->nb[2]);
            };
            copy(ec_.gate[l], L.gate_exps);
            copy(ec_.up[l], L.up_exps);
            copy(ec_.gate_up[l], L.gate_up_exps);
            copy(ec_.down[l], L.down_exps);
            in[(size_t) target] = e;
            slot[(size_t) e]    = target;
            ec_.swaps++;
            swaps++;
            changed = true;
        }
        (void) k;
        if (changed) {
            // the CPU-side dummy (rows carrying zero weight) is a cached expert, so it never coincides with a
            // selected uncached expert: a token row repeating an id (real weight + zero weight) is miscomputed
            int & dm = ec_.dummy[l];
            if (slot[(size_t) dm] < 0) {
                for (int64_t e = 0; e < h.n_expert; e++) {
                    if (slot[(size_t) e] >= 0) {
                        dm = (int) e;
                        break;
                    }
                }
            }
            std::vector<float> gm((size_t) h.n_expert), cm((size_t) h.n_expert), mk((size_t) h.n_expert);
            static const bool cpu_only = std::getenv("E8_CACHE_CPU_ONLY") != nullptr;  // debug: route all to the CPU
            for (int64_t e = 0; e < h.n_expert; e++) {
                const bool c   = slot[(size_t) e] >= 0 && !cpu_only;
                gm[(size_t) e] = c ? (float) slot[(size_t) e] : (float) ec_.C;
                cm[(size_t) e] = c ? (float) dm : (float) e;
                mk[(size_t) e] = c ? 1.0f : 0.0f;
            }
            ggml_backend_tensor_set(ec_.gmap[l], gm.data(), 0, gm.size() * 4);
            ggml_backend_tensor_set(ec_.cmap[l], cm.data(), 0, cm.size() * 4);
            ggml_backend_tensor_set(ec_.gmask[l], mk.data(), 0, mk.size() * 4);
        }
        sel_out_[l] = nullptr;
    }
}

std::string Qwen4Exp::cache_report() const {
    char prof[512] = "";
    if (n_timed_) {
        const double d = 1e3 / (double) n_timed_;
        snprintf(prof, sizeof prof, "\nper decode token: build %.1f ms, alloc %.1f ms, inputs %.1f ms, compute %.1f ms, cache update %.1f ms (graph %d splits)",
                 t_build_ * d, t_alloc_ * d, t_inputs_ * d, t_compute_ * d, t_update_ * d, ggml_backend_sched_get_n_splits(sched_));
    }
    {
        double gu = 0, dn = 0;
        long long calls = 0;
        kernels::moe_cpu_times(gu, dn, calls);
        if (calls && n_timed_) {
            char extra[160];
            snprintf(extra, sizeof extra, "\nCPU MoE ops, per 48-layer pass: gate/up %.1f ms, down %.1f ms (%lld calls)",
                     gu * 1e3 / ((double) calls / 48), dn * 1e3 / ((double) calls / 48), calls);
            strncat(prof, extra, sizeof prof - strlen(prof) - 1);
        }
    }
    if (ec_.C <= 0) return std::string("expert cache: off") + prof;
    char buf[256];
    snprintf(buf, sizeof buf, "expert cache: %d slots/layer (%.2f GB), hit rate %.1f%% overall, %.1f%% recent, %lld swaps",
             ec_.C, ec_.bytes / 1e9, 100.0 * ec_.hits / std::max<int64_t>(1, ec_.uses),
             100.0 * ec_.hits_recent / std::max<int64_t>(1, ec_.uses_recent), (long long) ec_.swaps);
    return std::string(buf) + prof;
}

ggml_tensor * Qwen4Exp::ple(ggml_context * ctx, ggml_cgraph * gf, int64_t il, ggml_tensor * res, ggml_tensor * emb, int n) {
    const auto &          h  = hp_;
    const Qwen4ExpLayer & L  = layers_[(size_t) il];
    const int64_t         ne = h.n_embd, hc = h.hc, hcd = hc * ne;
    auto gnorm = [&](ggml_tensor * x, ggml_tensor * w) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, x, ne, hc, n), h.rms_eps), ggml_reshape_2d(ctx, w, ne, hc));
    };
    ggml_tensor * key   = gnorm(ggml_mul_mat(ctx, L.ple_key, emb), L.ple_norm_key);  // [ne, hc, n]
    ggml_tensor * value = ggml_mul_mat(ctx, L.ple_value, emb);                       // [ne, n]
    ggml_tensor * query = gnorm(res, L.ple_norm_query);
    ggml_tensor * s     = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, key, query)), 1.0f / sqrtf((float) ne));  // [1, hc, n]
    ggml_tensor * mag   = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
    ggml_tensor * gate  = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));
    ggml_tensor * gated = ggml_mul(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, value, ne, 1, n), ne, hc, n, 1), gate);
    ggml_tensor * normed = ggml_reshape_2d(ctx, gnorm(ggml_reshape_2d(ctx, gated, hcd, n), L.ple_norm_conv), hcd, n);
    if (record_ && !rec_ple_.empty() && rec_ple_[(size_t) il] && n <= kRecMax) {
        ggml_tensor * rp = rec_ple_[(size_t) il];
        ggml_build_forward_expand(gf, ggml_cpy(ctx, normed, ggml_view_2d(ctx, rp, hcd, n, rp->nb[1], 0)));
    }

    // dilated causal depthwise conv over [history | batch]: out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    const int64_t K = h.ple_conv_kernel, dil = h.ple_ngram, hist = (K - 1) * dil;
    ggml_tensor * st     = ple_state_[(size_t) il];
    ggml_tensor * padded = ggml_concat(ctx, st, ggml_transpose(ctx, normed), 0);  // [hist + n, hcd]
    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_2d(ctx, padded, hist, hcd, padded->nb[1], ggml_row_size(padded->type, n)), st));
    ggml_tensor * conv = nullptr;
    for (int64_t k = 0; k < K; k++) {
        const int64_t start   = hist - (K - 1 - k) * dil;
        ggml_tensor * shifted = ggml_cont(ctx, ggml_transpose(ctx, ggml_view_2d(ctx, padded, n, hcd, padded->nb[1], ggml_row_size(padded->type, start))));
        ggml_tensor * wk      = ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, L.ple_conv1d, 1, hcd, L.ple_conv1d->nb[1], (size_t) k * L.ple_conv1d->nb[0])), hcd);
        if (wk->type != GGML_TYPE_F32) wk = ggml_cast(ctx, wk, GGML_TYPE_F32);
        ggml_tensor * term = ggml_mul(ctx, shifted, wk);
        conv               = conv ? ggml_add(ctx, conv, term) : term;
    }
    conv = ggml_reshape_3d(ctx, ggml_silu(ctx, conv), ne, hc, n);
    return ggml_add(ctx, res, ggml_add(ctx, gated, conv));
}

void Qwen4Exp::ple_want(const int32_t * tokens, int n, std::vector<int64_t> & want, bool start) const {
    const auto &  h      = hp_;
    const int64_t ng     = h.ple_ngram, nh = h.ple_n_heads();
    const int64_t rows   = ple_table_->ne[1];
    std::vector<int64_t> ctxv((size_t) ng);
    want.assign((size_t) (n * nh), -1);
    for (int t = 0; t < n; t++) {
        const int64_t p = n_past_ + t;
        auto tok_at     = [&](int64_t q) -> int64_t {  // -1 when before the sequence start
            if (q < 0) return -1;
            return q < n_past_ ? history_[(size_t) q] : tokens[q - n_past_];
        };
        ctxv[0]  = tokens[t];
        bool cut = false;
        for (int64_t s = 1; s < ng; s++) {
            const int64_t tk = cut ? -1 : tok_at(p - s);
            cut              = cut || tk < 0 || tk == h.ple_eos;
            ctxv[(size_t) s] = cut ? h.ple_eos : tk;
        }
        for (int64_t g = 2; g <= ng; g++) {
            uint64_t mixed = (uint64_t) ctxv[0] * h.ple_mult[0];
            for (int64_t j = 1; j < g; j++) mixed ^= (uint64_t) ctxv[(size_t) j] * h.ple_mult[(size_t) j];
            for (int64_t q = 0; q < h.ple_per_gram; q++) {
                const int64_t hi  = (g - 2) * h.ple_per_gram + q;
                const int64_t row = (int64_t) (mixed % h.ple_vocab[(size_t) hi] + h.ple_offset[(size_t) hi]);
                if (row >= 0 && row < rows) want[(size_t) (t * nh + hi)] = row;
            }
        }
    }
#if !defined(_WIN32)
    if (!start) return;
    const size_t rs    = ggml_row_size(ple_table_->type, h.ple_head_dim);
    const char * table = (const char *) file_.data(ple_table_);
    // the rows are scattered over a table far larger than RAM: start every page's read before waiting on the first
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    for (const int64_t row : want) {
        if (row < 0) continue;
        const uintptr_t a = (uintptr_t) (table + rs * (size_t) row) & ~(pg - 1), e = (uintptr_t) (table + rs * (size_t) (row + 1));
        madvise((void *) a, e - a, MADV_WILLNEED);
    }
#else
    (void) start;
#endif
}

void Qwen4Exp::ple_rows(const int32_t * tokens, int n, std::vector<float> & out) const {
    const int64_t hd    = hp_.ple_head_dim;
    const size_t  rs    = ggml_row_size(ple_table_->type, hd);
    const auto *  tt    = ggml_get_type_traits(ple_table_->type);
    const char *  table = (const char *) file_.data(ple_table_);
    std::vector<int64_t> want;
    ple_want(tokens, n, want, true);
    out.assign(want.size() * (size_t) hd, 0.0f);
    for (size_t i = 0; i < want.size(); i++) {
        if (want[i] < 0) continue;
        float *      dst = out.data() + i * (size_t) hd;
        const char * src = table + rs * (size_t) want[i];
        if (ple_table_->type == GGML_TYPE_F32) std::memcpy(dst, src, sizeof(float) * hd);
        else tt->to_float(src, dst, hd);
    }
}

ggml_cgraph * Qwen4Exp::build_graph(ggml_context * ctx, int n, int n_kv, bool sparse, Inputs & in, ggml_tensor *& out) {
    const auto &  h  = hp_;
    fuse_now_        = fused_ && n <= fuse_max_;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, kGraphSize, false);

    in.embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.n_embd, n);
    ggml_set_input(in.embd);
    new_inputs(ctx, n, n_kv, sparse, in);

    feat_.clear();
    df_.begin();
    // the wide residual starts as hc copies of the embedding
    ggml_tensor * res = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, in.embd, h.n_embd, 1, n), h.n_embd, h.hc, n, 1);
    for (int64_t il = 0; il < h.n_layer; il++) {
        const Qwen4ExpLayer & L = layers_[(size_t) il];
        if (h.ple_layer[(size_t) il]) {
            res = ple(ctx, gf, il, res, in.ple, n);
        }
        ggml_tensor * inject = nullptr;
        ggml_tensor * cur    = hc_mix(ctx, res, L.hca_norm, L.hca_down, L.hca_up, L.hca_inject, &inject);
        df_.tap(il, cur, ctx, gf, n, df_ring_, in.df);  // (what the layer's hyper-connection mix hands to the token mixer)
        cur = h.recurrent[(size_t) il] ? gdn(ctx, gf, il, cur, n) : attn(ctx, gf, il, cur, n, n_kv, sparse, in);
        res = hc_combine(ctx, res, cur, inject);
        cur = hc_mix(ctx, res, L.hcf_norm, L.hcf_down, L.hcf_up, L.hcf_inject, &inject);
        cur = moe(ctx, il, cur, n);
        res = hc_combine(ctx, res, cur, inject);
        if (feature_sink && std::find(opt_.feature_layers.begin(), opt_.feature_layers.end(), (int) il) != opt_.feature_layers.end()) {
            feat_.push_back(res);
            ggml_set_output(res);
        }
    }
    h_all_ = nullptr;
    if (mtp_) {  // every row's final residual feeds the MTP block
        h_all_ = res;
        ggml_set_output(res);
    }
    if (last_only_ && n > 1) {  // prompt processing: only the last token's logits
        res = ggml_view_3d(ctx, res, res->ne[0], res->ne[1], 1, res->nb[1], res->nb[2], res->nb[2] * (size_t) (n - 1));
    }
    // the final mixer is the output norm
    ggml_tensor * cur = hc_mix(ctx, res, out_hc_norm_, out_hc_down_, out_hc_up_, nullptr, nullptr);
    out               = ggml_mul_mat(ctx, output_, cur);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return gf;
}

void Qwen4Exp::new_inputs(ggml_context * ctx, int n, int n_kv, bool sparse, Inputs & in) {
    const auto & h = hp_;
    in.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n * 4);
    ggml_set_input(in.pos);
    in.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n);
    ggml_set_input(in.mask);
    in.kvidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
    ggml_set_input(in.kvidx);
    if (std::find(h.ple_layer.begin(), h.ple_layer.end(), true) != h.ple_layer.end()) {
        in.ple = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.n_embd, n);
        ggml_set_input(in.ple);
    }
    if (kpool_ > 0) {
        const int64_t np = (n_past_ + n - 1) / kpool_ - n_past_ / kpool_ + 1;
        in.rawidx        = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
        ggml_set_input(in.rawidx);
        in.pool_pos      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * np);
        ggml_set_input(in.pool_pos);
        in.pool_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, np * kpool_);
        ggml_set_input(in.pool_rows);
        in.pool_blk = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, np);
        ggml_set_input(in.pool_blk);
        if (sparse && qsa_at(n, n_kv)) {
            in.qsa = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n);
            ggml_set_input(in.qsa);
        } else if (sparse) {
            in.bvis = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv / kpool_, n);
            ggml_set_input(in.bvis);
            in.own = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 1, n, 1);
            ggml_set_input(in.own);
        }
    }
}

bool Qwen4Exp::qsa_at(int n, int n_kv) const {
    return n <= qsa_max_ && n_kv >= (n <= fuse_max_ ? qsa_min_ : qsa_min_batch_) && n_kv / kpool_ % 16 == 0;
}

int Qwen4Exp::prompt_batch(int left) const {
    // the fused sparse attention needs no mask; else batches are sized so the masks (n_kv x n) stay small
    const int     n  = std::min(left, opt_.n_ubatch);
    const int64_t kv = std::max<int64_t>(kKvPad, n_past_ + n);
    if (sparse_at(n) && qsa_at(n, (int) std::min<int64_t>(n_ctx_, (kv + kKvPad) / kKvPad * kKvPad))) return n;
    return std::min(n, (int) std::max<int64_t>(32, 96'000'000 / kv / 32 * 32));
}

bool Qwen4Exp::sparse_at(int n) const {
    // QSA is dense while every token's complete blocks fit the budget
    if (kpool_ <= 0) return false;
    return (n_past_ + n) / kpool_ > hp_.idx_budget / kpool_;
}


// prompt steps that do not fit in VRAM are retried at half the rows, down to 32 (see oom_)
static int prefill_shrink(int n, const char * what) {
    const int s = std::max(32, n / 2 / 32 * 32);
    if (s < n) fprintf(stderr, "prefill: no VRAM for a %d-row %s step, retrying with %d rows\n", n, what, s);
    return s;
}

bool Qwen4Exp::run_part(int part, int64_t il, const int32_t * tokens, int n, float * r, float * logits, std::string & err) {
    fuse_now_ = false;
    const auto &  h      = hp_;
    const int64_t hcd    = h.hc * h.n_embd;
    const int     n_kv   = std::min(n_ctx_, (n_past_ + n + kKvPad) / kKvPad * kKvPad);  // a cell past the batch: see in.own
    const bool    sparse = sparse_at(n);
    ggml_init_params ip  = { graph_meta_.size(), graph_meta_.data(), true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_cgraph *    gf  = ggml_new_graph_custom(ctx, kGraphSize, false);
    Inputs           in;
    in.res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, h.n_embd, h.hc, part == 2 ? 1 : n);
    ggml_set_input(in.res);
    ggml_tensor * res = in.res, * out = nullptr, * inject = nullptr;
    const Qwen4ExpLayer & L = layers_[(size_t) (part == 2 ? 0 : il)];
    if (part == 0) {
        new_inputs(ctx, n, n_kv, sparse, in);
        if (h.ple_layer[(size_t) il]) res = ple(ctx, gf, il, res, in.ple, n);
        ggml_tensor * cur = hc_mix(ctx, res, L.hca_norm, L.hca_down, L.hca_up, L.hca_inject, &inject);
        cur = h.recurrent[(size_t) il] ? gdn(ctx, gf, il, cur, n) : attn(ctx, gf, il, cur, n, n_kv, sparse, in);
        out = hc_combine(ctx, res, cur, inject);
    } else if (part == 1) {
        ggml_tensor * cur = hc_mix(ctx, res, L.hcf_norm, L.hcf_down, L.hcf_up, L.hcf_inject, &inject);
        out = hc_combine(ctx, res, moe(ctx, il, cur, n), inject);
    } else {
        out = ggml_mul_mat(ctx, output_, hc_mix(ctx, res, out_hc_norm_, out_hc_down_, out_hc_up_, nullptr, nullptr));
    }
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    ggml_backend_sched_reset(sched_);
    oom_ = false;
    // testing: E8_PREFILL_OOM_ABOVE=<rows> fails bigger steps as if VRAM were short
    static const int oom_above = std::getenv("E8_PREFILL_OOM_ABOVE") ? std::atoi(std::getenv("E8_PREFILL_OOM_ABOVE")) : 0;
    if ((oom_above > 0 && part <= 1 && n > oom_above) || !ggml_backend_sched_alloc_graph(sched_, gf)) {
        ggml_free(ctx);
        oom_ = true;  // nothing was computed: the caller may retry the same rows in a smaller step
        err  = "prefill: cannot allocate the compute graph";
        return false;
    }
    ggml_backend_tensor_set(in.res, part == 2 ? r + (size_t) (n - 1) * hcd : r, 0, ggml_nbytes(in.res));
    if (part == 0 && !set_inputs(in, tokens, n, n_kv, err)) {
        ggml_free(ctx);
        return false;
    }
    if (ggml_backend_sched_graph_compute(sched_, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        err = "prefill: graph compute failed";
        return false;
    }
    if (part == 2) {
        if (logits) ggml_backend_tensor_get(out, logits, 0, ggml_nbytes(out));
    } else {
        ggml_backend_tensor_get(out, r, 0, ggml_nbytes(out));
    }
    ggml_free(ctx);
    return true;
}

bool Qwen4Exp::prefill(const int32_t * tokens, int N, float * logits, std::string & err) {
    const auto & h = hp_;
    // short prompts: the whole-model graph per 512 tokens
    static const int min_layered = std::getenv("E8_LAYERED_MIN") ? std::atoi(std::getenv("E8_LAYERED_MIN")) : 256;  // the experts rarely fit in RAM: read them once per prompt
    // Up to a couple of thousand tokens (a tool result, a new message, a title request): pieces of 31 tokens on the
    // expert cache + sparse CPU path. Batches of 32 or more go through op offload, which copies every expert tensor
    // of every layer to the GPU (the whole model read from disk: ~100 s whether 50 or 5000 tokens are new).
    static const int sparse_max = std::getenv("E8_SPARSE_PREFILL_MAX") ? std::atoi(std::getenv("E8_SPARSE_PREFILL_MAX")) : 2048;
    if (ec_.C > 0 && N <= sparse_max) {
        traffic::prefill_done = 0;
        for (int i = 0; i < N; i += 31) {
            const int m = std::min(31, N - i);
            if (!eval_last(tokens + i, m, i + m == N ? logits : nullptr, err)) return false;
            traffic::prefill_done = i + m;
        }
        return !mtp_ || mtp_fill(n_past_, err);
    }
    if (opt_.experts_gpu) {  // nothing streams from disk: the whole graph per batch, sized so the masks stay small
        traffic::prefill_done = 0;
        for (int i = 0; i < N;) {
            const int m = prompt_batch(N - i);
            if (!eval_last(tokens + i, m, i + m == N ? logits : nullptr, err)) return false;
            i += m;
            traffic::prefill_done = i;
        }
        return !mtp_ || mtp_fill(n_past_, err);
    }
    if (N < min_layered) return CausalLM::prefill(tokens, N, logits, err) && (!mtp_ || mtp_fill(n_past_, err));
    if (n_past_ + N > n_ctx_) {
        err = "prefill: context full (" + std::to_string(n_ctx_) + " tokens)";
        return false;
    }
    // Long prompts go layer by layer over chunks of S tokens, so each layer's experts are read from disk once per
    // chunk instead of once per 512 tokens (they do not fit in RAM). Sub-batches: the mixer runs in pieces sized so
    // the attention mask stays small, the MoE in big pieces (the GPU gets the whole expert tensors per piece).
    const int64_t hcd = h.hc * h.n_embd;
    const int     S   = std::getenv("E8_PREFILL_CHUNK") ? std::atoi(std::getenv("E8_PREFILL_CHUNK")) : 65536;
    // MoE pieces: 4096 tokens need ~1.5 GB of GPU scratch next to the copied expert tensors (8192 ran out of VRAM
    // beside a full expert cache)
    const int     um  = std::getenv("E8_MOE_UBATCH") ? std::atoi(std::getenv("E8_MOE_UBATCH")) : 4096;
    const int     ug  = 2048;
    std::vector<float> rr;
    const size_t  rs  = ggml_row_size(tok_embd_->type, h.n_embd);
    const auto *  tt  = ggml_get_type_traits(tok_embd_->type);
    const char *  tb  = (const char *) file_.data(tok_embd_);
    std::vector<float> e((size_t) h.n_embd);
    // touch the next layer's experts in the background while this one computes
    auto prefetch = [&](int64_t il) {
        std::vector<std::pair<void *, size_t>> ranges;
        if (il < h.n_layer) {
            const Qwen4ExpLayer & L = layers_[(size_t) il];
            for (ggml_tensor * t : { L.gate_exps, L.up_exps, L.gate_up_exps, L.down_exps }) {
                if (t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer)) ranges.emplace_back(t->data, ggml_nbytes(t));
            }
        }
        return std::thread([ranges]() {
#if defined(_WIN32)
            std::vector<WIN32_MEMORY_RANGE_ENTRY> w;
            for (auto & r : ranges) w.push_back({ r.first, r.second });
            if (!w.empty()) PrefetchVirtualMemory(GetCurrentProcess(), w.size(), w.data(), 0);
#else
            // read in 16 MB pieces on 8 threads (one madvise reads synchronously at a few hundred MB/s; NVMe wants
            // queue depth), touching one byte per page so the pages are really in before the layer runs
            static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
            std::vector<std::pair<char *, size_t>> pieces;
            for (auto & r : ranges) {
                char * a = (char *) ((uintptr_t) r.first & ~(pg - 1));
                char * e = (char *) r.first + r.second;
                for (; a < e; a += (16u << 20)) pieces.emplace_back(a, std::min<size_t>(16u << 20, (size_t) (e - a)));
            }
            std::atomic<size_t>      next{ 0 };
            std::vector<std::thread> th;
            for (int t = 0; t < 8; t++) {
                th.emplace_back([&]() {
                    volatile char sink = 0;
                    for (size_t i; (i = next++) < pieces.size();) {
                        madvise(pieces[i].first, pieces[i].second, MADV_WILLNEED);
                        for (size_t o = 0; o < pieces[i].second; o += pg) sink = sink + pieces[i].first[o];
                    }
                });
            }
            for (auto & x : th) x.join();
#endif
        });
    };
    for (int c0 = 0; c0 < N; c0 += S) {
        const int cn   = std::min(S, N - c0);
        const int base = n_past_;
        rr.resize((size_t) cn * hcd);
        for (int i = 0; i < cn; i++) {
            const int32_t t = tokens[c0 + i];
            if (t < 0 || t >= h.n_vocab) {
                err = "prefill: token id out of range";
                return false;
            }
            const char * row = tb + rs * (size_t) t;
            if (tok_embd_->type == GGML_TYPE_F32) std::memcpy(e.data(), row, sizeof(float) * h.n_embd);
            else tt->to_float(row, e.data(), h.n_embd);
            for (int64_t j = 0; j < h.hc; j++) std::memcpy(rr.data() + (size_t) i * hcd + j * h.n_embd, e.data(), sizeof(float) * h.n_embd);
        }
        history_.insert(history_.end(), tokens + c0, tokens + c0 + cn);
        std::thread pf = prefetch(0);
        int ua_cap = 1 << 30, um_cur = um;  // lowered for the rest of the call when a step does not fit
        for (int64_t il = 0; il < h.n_layer; il++) {
            traffic::prefill_done = c0 + (int) ((int64_t) cn * il / h.n_layer);  // layer-major: progress by layers done
            int ua = ug;
            if (!h.recurrent[(size_t) il]) {  // mask + tail ~6 bytes per (kv, token): keep them near 256 MB
                const int64_t kv = std::max<int64_t>(kKvPad, base + cn);
                ua = (int) std::clamp<int64_t>(48'000'000 / kv / 32 * 32, 32, 512);
            }
            ua = std::min(ua, ua_cap);
            for (int m0 = 0; m0 < cn;) {
                const int n = std::min(ua, cn - m0);
                n_past_     = base + m0;
                if (!run_part(0, il, tokens + c0 + m0, n, rr.data() + (size_t) m0 * hcd, nullptr, err)) {
                    if (oom_ && n > 32) {
                        ua = ua_cap = prefill_shrink(n, "attention");
                        continue;
                    }
                    return false;
                }
                m0 += n;
            }
            pf.join();
            pf = prefetch(il + 1);
            for (int m0 = 0; m0 < cn;) {
                const int n = std::min(um_cur, cn - m0);
                n_past_     = base + m0;
                if (!run_part(1, il, tokens + c0 + m0, n, rr.data() + (size_t) m0 * hcd, nullptr, err)) {
                    if (oom_ && n > 32) {
                        um_cur = prefill_shrink(n, "expert");
                        continue;
                    }
                    return false;
                }
                m0 += n;
            }
        }
        pf.join();
        n_past_ = base + cn;
        if (mtp_) {  // the chunk's final residuals: MTP rows in pieces (never the whole chunk held twice)
            for (int o = 0; o < cn; o += 4096) {
                const int b = std::min(4096, cn - o);
                mtp_push_h(rr.data() + (size_t) o * hcd, base + o, b);
                if (!mtp_fill(base + o + b, err)) return false;
            }
        }
        if (c0 + cn == N && !run_part(2, 0, nullptr, cn, rr.data(), logits, err)) return false;
    }
    return true;
}

bool Qwen4Exp::eval(const int32_t * tokens, int n, float * logits, std::string & err) {
    const auto & h = hp_;
    if (n <= 0 || n > opt_.n_ubatch) {
        err = "eval: batch size must be 1.." + std::to_string(opt_.n_ubatch);
        return false;
    }
    if (n_past_ + n > n_ctx_) {
        err = "eval: context full (" + std::to_string(n_ctx_) + " tokens)";
        return false;
    }
    const int n_kv = std::min(n_ctx_, (n_past_ + n + kKvPad) / kKvPad * kKvPad);  // a cell past the batch: see in.own
    const bool sparse = sparse_at(n);

    using clk = std::chrono::steady_clock;
    auto  sec = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t0 = clk::now();
    ggml_init_params ip  = { graph_meta_.size(), graph_meta_.data(), true };
    ggml_context *   ctx = ggml_init(ip);
    Inputs           in;
    ggml_tensor *    out = nullptr;
    ggml_cgraph *    gf  = build_graph(ctx, n, n_kv, sparse, in, out);
    const auto t1 = clk::now();

    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, gf)) {
        ggml_free(ctx);
        err = "eval: cannot allocate the compute graph";
        return false;
    }
    const auto t2 = clk::now();
    auto set = [](ggml_tensor * t, const void * d, size_t nb) {
        if (t && t->buffer) ggml_backend_tensor_set(t, d, 0, nb);
    };
    {  // token embeddings from the mapping
        std::vector<float> e;
        if (!embed_rows(tokens, n, e)) {
            ggml_free(ctx);
            err = "eval: token id out of range";
            return false;
        }
        set(in.embd, embd_in_ ? embd_in_ : e.data(), e.size() * sizeof(float));
    }
    if (!set_inputs(in, tokens, n, n_kv, err)) {
        ggml_free(ctx);
        return false;
    }

    if (in.df.row) df_.set_inputs(in.df, n_past_, n);
    const auto t3 = clk::now();
    if (ggml_backend_sched_graph_compute(sched_, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        err = "eval: graph compute failed";
        return false;
    }
    if (logits) ggml_backend_tensor_get(out, logits, 0, ggml_nbytes(out));
    if (feature_sink && !feat_.empty()) {
        std::vector<std::vector<float>> f(feat_.size());
        for (size_t i = 0; i < f.size(); i++) {
            f[i].resize((size_t) ggml_nelements(feat_[i]));
            ggml_backend_tensor_get(feat_[i], f[i].data(), 0, ggml_nbytes(feat_[i]));
        }
        feature_sink(f, n);
    }
    if (h_all_ && h_all_->buffer) {
        std::vector<float> hr((size_t) ggml_nelements(h_all_));
        ggml_backend_tensor_get(h_all_, hr.data(), 0, ggml_nbytes(h_all_));
        mtp_push_h(hr.data(), n_past_, n);
    }
    h_all_ = nullptr;
    const auto t4 = clk::now();
    update_expert_cache(n);
    const auto t5 = clk::now();
    static const bool prof = std::getenv("E8_EVAL_PROF") != nullptr;
    static bool       census = prof;  // once: the kernels one graph launches, by op (views and reshapes cost nothing)
    if (census && n <= 8) {
        census = false;
        std::unordered_map<std::string, int> ops;
        int                                  total = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            const ggml_tensor * t = ggml_graph_node(gf, i);
            if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) continue;
            ops[t->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(t)) : ggml_op_name(t->op)]++;
            total++;
        }
        fprintf(stderr, "ops: %d total:", total);
        for (const auto & [k, v] : ops) fprintf(stderr, " %s %d", k.c_str(), v);
        fprintf(stderr, "\n");
    }
    if (prof) {
        fprintf(stderr, "eval n=%d%s: build %.1f alloc %.1f inputs %.1f compute %.1f update %.1f ms, %d splits\n", n,
                record_ ? " (verify)" : "", 1e3 * sec(t0, t1), 1e3 * sec(t1, t2), 1e3 * sec(t2, t3), 1e3 * sec(t3, t4),
                1e3 * sec(t4, t5), ggml_backend_sched_get_n_splits(sched_));
    }
    if (n == 1) {
        t_build_ += sec(t0, t1);
        t_alloc_ += sec(t1, t2);
        t_inputs_ += sec(t2, t3);
        t_compute_ += sec(t3, t4);
        t_update_ += sec(t4, t5);
        n_timed_++;
    }
    if (dbg_mask_) {
        std::vector<ggml_fp16_t> mk((size_t) ggml_nelements(dbg_mask_));
        ggml_backend_tensor_get(dbg_mask_, mk.data(), 0, ggml_nbytes(dbg_mask_));
        std::vector<float> sc((size_t) ggml_nelements(dbg_scores_));
        ggml_backend_tensor_get(dbg_scores_, sc.data(), 0, ggml_nbytes(dbg_scores_));
        const int64_t nkv = dbg_mask_->ne[0], NB = dbg_scores_->ne[0];
        for (int i = 0; i < n && i < 64; i++) {
            fprintf(stderr, "qsa pos %d scores:", n_past_ + i);
            for (int64_t b = 0; b < NB; b++) fprintf(stderr, " %.4f", sc[(size_t) (i * NB + b)]);
            fprintf(stderr, "\n   selected:");
            for (int64_t j = 0; j < nkv; j++) {
                if (ggml_fp16_to_fp32(mk[(size_t) (i * nkv + j)]) == 0.0f) fprintf(stderr, " %lld", (long long) j);
            }
            fprintf(stderr, "\n");
        }
        dbg_mask_ = dbg_scores_ = nullptr;
    }
    ggml_free(ctx);
    history_.insert(history_.end(), tokens, tokens + n);
    if (!rope_.empty()) {
        for (int p = (int) rope_.size() / 3; p < n_past_ + n; p++) {
            const int32_t t = rope_at(p, 0);
            rope_.insert(rope_.end(), 3, t);
        }
    }
    if (in.df.row) df_.wrote(df_ring_, n_past_, n);
    n_past_ += n;
    // plain decoding (no drafts) still keeps the MTP rows current, in batches
    if (mtp_ && !record_ && (int64_t) mtp_h_.size() / (h.hc * h.n_embd) > 256 && !mtp_fill(n_past_, err)) return false;
    return true;
}

bool Qwen4Exp::set_inputs(const Inputs & in, const int32_t * tokens, int n, int n_kv, std::string & err) {
    (void) err;
    auto set = [](ggml_tensor * t, const void * d, size_t nb) {
        if (t && t->buffer) ggml_backend_tensor_set(t, d, 0, nb);
    };
    std::vector<int32_t> pos((size_t) n * 4, 0);
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) pos[(size_t) (c * n + i)] = rope_at(n_past_ + i, c);
    }
    set(in.pos, pos.data(), pos.size() * sizeof(int32_t));
    // an input the graph does not use has no buffer: skip the work (layer-major prefill, sparse batches)
    auto used = [](const ggml_tensor * t) { return t && t->buffer; };
    if (used(in.mask)) {
        std::vector<ggml_fp16_t> mask((size_t) n_kv * n);
        const ggml_fp16_t        zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int i = 0; i < n; i++) {
            ggml_fp16_t * mr = mask.data() + (size_t) i * n_kv;
            const int     nz = std::min(n_kv, n_past_ + i + 1);
            std::fill(mr, mr + nz, zero);
            std::fill(mr + nz, mr + n_kv, ninf);
        }
        set(in.mask, mask.data(), mask.size() * sizeof(ggml_fp16_t));
    }
    if (used(in.ple) && !no_ple_rows_) {
        std::vector<float> pr;
        ple_rows(tokens, n, pr);
        set(in.ple, pr.data(), pr.size() * sizeof(float));
    }
    {
        std::vector<int64_t> rows((size_t) n);
        for (int i = 0; i < n; i++) rows[(size_t) i] = n_past_ + i;
        set(in.kvidx, rows.data(), rows.size() * sizeof(int64_t));
        if (in.rawidx) {
            for (int64_t & r : rows) r %= raw_ring_;
            set(in.rawidx, rows.data(), rows.size() * sizeof(int64_t));
        }
    }
    if (in.pool_pos) {  // re-pooled blocks: member rows, block ids, rotation to each block's first position
        const int64_t        b0 = n_past_ / kpool_, np = in.pool_blk->ne[0];
        std::vector<int32_t> pp((size_t) (4 * np), 0), pr((size_t) (np * kpool_));
        std::vector<int64_t> pb((size_t) np);
        for (int64_t i = 0; i < np; i++) {
            for (int c = 0; c < 3; c++) pp[(size_t) (c * np + i)] = rope_at((int) ((b0 + i) * kpool_), c);
            pb[(size_t) i] = b0 + i;
            for (int64_t j = 0; j < kpool_; j++) pr[(size_t) (i * kpool_ + j)] = (int32_t) (((b0 + i) * kpool_ + j) % raw_ring_);
        }
        set(in.pool_pos, pp.data(), pp.size() * sizeof(int32_t));
        set(in.pool_rows, pr.data(), pr.size() * sizeof(int32_t));
        set(in.pool_blk, pb.data(), pb.size() * sizeof(int64_t));
    }
    if (used(in.qsa)) {
        std::vector<int32_t> v((size_t) n * 2);
        for (int i = 0; i < n; i++) {
            v[(size_t) (2 * i)]     = (n_past_ + i + 1) / kpool_;
            v[(size_t) (2 * i + 1)] = n_past_ + i;
        }
        set(in.qsa, v.data(), v.size() * sizeof(int32_t));
    }
    if (used(in.bvis)) {
        const int64_t      NB = in.bvis->ne[0];
        std::vector<float>   bv((size_t) (NB * n));
        std::vector<int32_t> own((size_t) n);
        for (int i = 0; i < n; i++) {
            const int64_t p = n_past_ + i, nb = (p + 1) / kpool_;
            // visible blocks get -1e-30*b: ties (typically several blocks whose relu-summed score is exactly 0) go
            // to the lower index, as torch.topk does in the reference; nonzero scores are unaffected (below 1 ulp)
            for (int64_t b = 0; b < NB; b++) bv[(size_t) (i * NB + b)] = b < nb ? -1e-30f * (float) b : -INFINITY;
            // the incomplete block holding p; when p completes its block, the next one, which the causal mask empties
            own[(size_t) i] = (int32_t) std::min<int64_t>(nb, NB - 1);
        }
        set(in.bvis, bv.data(), bv.size() * sizeof(float));
        set(in.own, own.data(), own.size() * sizeof(int32_t));
    }
    return true;
}

// ---- MTP speculation -----------------------------------------------------------------------------------------

bool Qwen4Exp::dflash_ready() const {
    return df_.ready(df_ring_, n_past_, n_ctx_);
}

bool Qwen4Exp::dflash_draft(int32_t next, int k, float cut, std::vector<int32_t> & drafts, std::string & err) {
    drafts.clear();
    if (!dflash_ready() || k <= 0) return true;
    // the MTP block's rows stay current in batches, or its residuals would pile up on the host
    if ((int64_t) mtp_h_.size() / (hp_.hc * hp_.n_embd) > 256 && !mtp_fill(n_past_, err)) return false;
    if (ple_table_ && next >= 0 && next < hp_.n_vocab) {
        std::vector<int64_t> want;
        ple_want(&next, 1, want, true);  // the check's table reads start now
    }
    Dflash::Target t;
    t.sched = sched_;
    t.meta  = &graph_meta_;
    t.head  = [this](ggml_context * ctx, ggml_tensor * x) { return ggml_mul_mat(ctx, output_, x); };
    t.embed = [this](const int32_t * ids, int n, std::vector<float> & e) { return embed_rows(ids, n, e); };
    // the draft ends where a token is too unlikely to be reached: checking it costs more than it is likely to bring
    float sure = 1.0f;
    auto  pick = [&](const float * s, const int32_t * ids, int n) {
        float sum = 0.0f;
        for (int c = 0; c < n; c++) sum += std::exp(s[c] - s[0]);
        sure /= sum;
        return sure < cut ? -1 : ids[0];
    };
    return df_.draft(t, df_ring_, next, n_past_, k, pick, drafts, err);
}

bool Qwen4Exp::embed_rows(const int32_t * tokens, int n, std::vector<float> & out) const {
    const auto & h  = hp_;
    const size_t rs = ggml_row_size(tok_embd_->type, h.n_embd);
    const auto * tt = ggml_get_type_traits(tok_embd_->type);
    const char * tb = (const char *) file_.data(tok_embd_);
    out.resize((size_t) (h.n_embd * n));
    for (int i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= h.n_vocab) return false;
        const char * row = tb + rs * (size_t) tokens[i];
        if (tok_embd_->type == GGML_TYPE_F32) std::memcpy(out.data() + (size_t) i * h.n_embd, row, sizeof(float) * h.n_embd);
        else tt->to_float(row, out.data() + (size_t) i * h.n_embd, h.n_embd);
    }
    return true;
}

bool Qwen4Exp::load_mtp(const std::string & model_path, std::string & err) {
    namespace fs = std::filesystem;
    std::string mp = std::getenv("E8_MTP_PATH") ? std::getenv("E8_MTP_PATH") : "";
    if (mp.empty()) {  // a *MTP*.gguf next to the model
        std::error_code ec;
        for (const auto & de : fs::directory_iterator(fs::path(model_path).parent_path(), ec)) {
            const std::string name = de.path().filename().string();
            if (de.is_regular_file(ec) && name.find("MTP") != std::string::npos && de.path().extension() == ".gguf") {
                mp = de.path().string();
                break;
            }
        }
    }
    if (mp.empty()) {
        err = "no *MTP*.gguf next to the model";
        return false;
    }
    if (!mtp_file_.open(mp, err)) return false;
    const GgufFile & f = mtp_file_.meta();
    if (f.arch() != "qwen4exp" || f.i64(key("nextn_predict_layers"), 0) != 1) {
        err = mp + " is not a qwen4exp MTP block";
        return false;
    }
    const std::string p = "blk." + std::to_string(f.i64(key("block_count"), 0) - 1) + ".";
    ggml_init_params  ip = { ggml_tensor_overhead() * 64, nullptr, true };
    mtp_ctx_             = ggml_init(ip);
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> up;
    bool missing = false;
    auto mk = [&](const std::string & name, bool required = true) -> ggml_tensor * {
        const ggml_tensor * m = mtp_file_.tensor(name);
        if (!m) {
            if (required && !missing) {
                err     = "MTP tensor missing: " + name;
                missing = true;
            }
            return nullptr;
        }
        ggml_tensor * t = ggml_dup_tensor(mtp_ctx_, m);
        ggml_set_name(t, ("mtp." + name).c_str());
        up.emplace_back(t, m);
        return t;
    };
    Qwen4ExpLayer & L = mtp_layer_;
    L.on_gpu          = true;
    L.hca_norm        = mk(p + "hc_attn_norm.weight");
    L.hca_down        = mk(p + "hc_attn_down.weight");
    L.hca_up          = mk(p + "hc_attn_up.weight");
    L.hca_inject      = mk(p + "hc_attn_inject.weight");
    L.hcf_norm        = mk(p + "hc_ffn_norm.weight");
    L.hcf_down        = mk(p + "hc_ffn_down.weight");
    L.hcf_up          = mk(p + "hc_ffn_up.weight");
    L.hcf_inject      = mk(p + "hc_ffn_inject.weight");
    L.wq              = mk(p + "attn_q.weight");
    L.wk              = mk(p + "attn_k.weight");
    L.wv              = mk(p + "attn_v.weight");
    L.wo              = mk(p + "attn_output.weight");
    L.q_norm          = mk(p + "attn_q_norm.weight");
    L.k_norm          = mk(p + "attn_k_norm.weight");
    L.gate_inp        = mk(p + "ffn_gate_inp.weight");
    L.gate_up_exps    = mk(p + "ffn_gate_up_exps.weight", false);
    if (!L.gate_up_exps) {
        L.gate_exps = mk(p + "ffn_gate_exps.weight");
        L.up_exps   = mk(p + "ffn_up_exps.weight");
    }
    L.down_exps      = mk(p + "ffn_down_exps.weight");
    L.gate_inp_shexp = mk(p + "ffn_gate_inp_shexp.weight", false);
    L.gate_shexp     = mk(p + "ffn_gate_shexp.weight", false);
    L.up_shexp       = mk(p + "ffn_up_shexp.weight", false);
    L.down_shexp     = mk(p + "ffn_down_shexp.weight", false);
    mtp_eh_          = mk(p + "nextn.eh_proj.weight");
    mtp_enorm_       = mk(p + "nextn.enorm.weight");
    mtp_hnorm_       = mk(p + "nextn.hnorm.weight");
    mtp_head_norm_   = mk(p + "nextn.hc_head_norm.weight");
    mtp_head_down_   = mk(p + "nextn.hc_head_down.weight");
    mtp_head_up_     = mk(p + "nextn.hc_head_up.weight");
    if (missing) return false;
    mtp_fused_ = fused_;
    for (const ggml_tensor * t : { L.hca_down, L.hca_up, L.hca_inject, L.hcf_down, L.hcf_up, L.hcf_inject, mtp_head_down_, mtp_head_up_ }) {
        mtp_fused_ = mtp_fused_ && t->type == GGML_TYPE_Q8_0;
    }
    mtp_fused_ = mtp_fused_ && (!L.up_shexp || (L.gate_inp_shexp && L.gate_inp_shexp->type == GGML_TYPE_F32));
    if (mtp_fused_) add_packed(mtp_ctx_, { L.hca_down, L.hca_up, L.hca_inject, L.hcf_down, L.hcf_up, L.hcf_inject, mtp_head_down_, mtp_head_up_ });
    // its KV: dense attention over every position
    const auto & h = hp_;
    mtp_k_ = ggml_new_tensor_2d(mtp_ctx_, opt_.kv_type, h.head_dim * h.n_head_kv, n_ctx_);
    mtp_v_ = ggml_new_tensor_2d(mtp_ctx_, opt_.kv_type_v, h.head_dim * h.n_head_kv, n_ctx_);
    mtp_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(mtp_ctx_, ggml_backend_get_default_buffer_type(gpu_));
    if (!mtp_buf_) {
        err = "not enough VRAM for the MTP block";
        return false;
    }
    for (auto & [t, m] : up) upload(t, mtp_file_.data(m));
    ggml_backend_tensor_memset(mtp_k_, 0, 0, ggml_nbytes(mtp_k_));
    ggml_backend_tensor_memset(mtp_v_, 0, 0, ggml_nbytes(mtp_v_));
    mtp_ = true;
    fprintf(stderr, "MTP: %s, %.2f GB in VRAM\n", fs::path(mp).filename().string().c_str(), ggml_backend_buffer_get_size(mtp_buf_) / 1e9);
    return true;
}

void Qwen4Exp::mtp_keep_h(int upto) {
    const int64_t hcd  = hp_.hc * hp_.n_embd;
    const int     rows = (int) ((int64_t) mtp_h_.size() / hcd);
    const int     keep = std::clamp(upto - mtp_h0_, 0, rows);
    mtp_h_.resize((size_t) (keep * hcd));
}

void Qwen4Exp::mtp_push_h(const float * rows, int pos0, int n) {
    const int64_t hcd = hp_.hc * hp_.n_embd;
    mtp_keep_h(pos0);  // a rewind: forget what lay past pos0
    if (mtp_h0_ + (int) ((int64_t) mtp_h_.size() / hcd) != pos0) {
        // a gap (a restored checkpoint): the row needing the missing residual is skipped
        mtp_h_.clear();
        mtp_h0_ = pos0;
        mtp_n_  = std::max(mtp_n_, pos0 + 1);
    }
    mtp_h_.insert(mtp_h_.end(), rows, rows + (size_t) n * hcd);
}

bool Qwen4Exp::mtp_fill(int upto, std::string & err) {
    if (!mtp_) return true;
    const int64_t hcd  = hp_.hc * hp_.n_embd;
    const int     rows = (int) ((int64_t) mtp_h_.size() / hcd);
    upto               = std::min(upto, (int) history_.size());
    mtp_n_             = std::max(mtp_n_, mtp_h0_ + 1);  // rows whose previous residual is gone stay as they are
    while (mtp_n_ < upto && mtp_n_ - 1 < mtp_h0_ + rows) {
        const int j0 = mtp_n_;
        const int b  = std::min({ 512, upto - j0, mtp_h0_ + rows - (j0 - 1) });
        if (!mtp_run(history_.data() + j0, mtp_h_.data() + (size_t) (j0 - 1 - mtp_h0_) * hcd, b, j0, nullptr, nullptr, err)) return false;
        mtp_n_ += b;
    }
    // keep the residual rows from mtp_n_-1 on: the next MTP row's input
    const int drop = std::min(rows, mtp_n_ - 1 - mtp_h0_);
    if (drop > 0) {
        mtp_h_.erase(mtp_h_.begin(), mtp_h_.begin() + (ptrdiff_t) (drop * hcd));
        mtp_h0_ += drop;
    }
    return true;
}

bool Qwen4Exp::mtp_run(const int32_t * tokens, const float * hrows, int n, int pos0, int32_t * argmax, float * h_out,
                       std::string & err) {
    const auto &  h   = hp_;
    const int64_t ne = h.n_embd, hc = h.hc, hcd = hc * ne;
    if (pos0 + n > n_ctx_) {
        err = "MTP: context full";
        return false;
    }
    std::vector<float> e;
    if (!embed_rows(tokens, n, e)) {
        err = "MTP: token id out of range";
        return false;
    }
    const int saved = n_past_;
    fuse_now_       = mtp_fused_ && n <= fuse_max_;
    n_past_         = pos0;  // attn() / set_inputs() place rows at n_past_
    const int n_kv  = std::min(n_ctx_, (pos0 + n + kKvPad - 1) / kKvPad * kKvPad);

    ggml_init_params ip  = { graph_meta_.size(), graph_meta_.data(), true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_cgraph *    gf  = ggml_new_graph_custom(ctx, kGraphSize, false);
    Inputs           in;
    in.embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, n);
    ggml_set_input(in.embd);
    ggml_tensor * hin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hcd, n);
    ggml_set_input(hin);
    new_inputs(ctx, n, n_kv, false, in);

    const Qwen4ExpLayer & L = layers_[(size_t) mtp_il_];
    // [enorm(embedding) | hnorm(residual)] per stream, projected back to n_embd: the block's wide residual
    ggml_tensor * hn = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, hin, ne, hc, n), h.rms_eps), ggml_reshape_2d(ctx, mtp_hnorm_, ne, hc));
    ggml_tensor * en = ggml_mul(ctx, ggml_rms_norm(ctx, in.embd, h.rms_eps), mtp_enorm_);
    en               = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, en, ne, 1, n), ne, hc, n, 1);
    ggml_tensor * res = ggml_mul_mat(ctx, mtp_eh_, ggml_concat(ctx, en, hn, 0));  // [ne, hc, n]

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur    = hc_mix(ctx, res, L.hca_norm, L.hca_down, L.hca_up, L.hca_inject, &inject);
    cur                  = attn(ctx, gf, mtp_il_, cur, n, n_kv, false, in);  // writes this block's KV rows
    ggml_tensor * hout = nullptr, * am = nullptr;
    if (argmax || h_out) {  // filling rows only needs the KV writes above
        res = hc_combine(ctx, res, cur, inject);
        cur = hc_mix(ctx, res, L.hcf_norm, L.hcf_down, L.hcf_up, L.hcf_inject, &inject);
        res = hc_combine(ctx, res, moe(ctx, mtp_il_, cur, n), inject);
        ggml_tensor * last = ggml_view_3d(ctx, res, ne, hc, 1, res->nb[1], res->nb[2], res->nb[2] * (size_t) (n - 1));
        if (h_out) {
            hout = ggml_cont(ctx, last);
            ggml_set_output(hout);
            ggml_build_forward_expand(gf, hout);
        }
        if (argmax) {
            ggml_tensor * lg = ggml_mul_mat(ctx, output_, hc_mix(ctx, last, mtp_head_norm_, mtp_head_down_, mtp_head_up_, nullptr, nullptr));
            am               = ggml_argmax(ctx, ggml_reshape_2d(ctx, lg, lg->ne[0], 1));
            ggml_set_output(am);
            ggml_build_forward_expand(gf, am);
        }
    }
    bool ok = true;
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, gf)) {
        err = "MTP: cannot allocate the compute graph";
        ok  = false;
    }
    if (ok) {
        ggml_backend_tensor_set(in.embd, e.data(), 0, ggml_nbytes(in.embd));
        ggml_backend_tensor_set(hin, hrows, 0, ggml_nbytes(hin));
        no_ple_rows_ = true;
        ok           = set_inputs(in, tokens, n, n_kv, err);
        no_ple_rows_ = false;
    }
    if (ok && ggml_backend_sched_graph_compute(sched_, gf) != GGML_STATUS_SUCCESS) {
        err = "MTP: graph compute failed";
        ok  = false;
    }
    if (ok && hout) ggml_backend_tensor_get(hout, h_out, 0, ggml_nbytes(hout));
    if (ok && am) ggml_backend_tensor_get(am, argmax, 0, sizeof(int32_t));
    ggml_free(ctx);
    n_past_ = saved;
    return ok;
}

bool Qwen4Exp::mtp_draft(int32_t next, int k, std::vector<int32_t> & drafts, std::string & err) {
    drafts.clear();
    if (!mtp_ || k <= 0 || n_past_ < 1 || n_past_ + k + 1 >= n_ctx_) return true;
    if (!mtp_fill(n_past_, err)) return false;
    const int64_t hcd  = hp_.hc * hp_.n_embd;
    const int     rows = (int) ((int64_t) mtp_h_.size() / hcd);
    if (mtp_n_ != n_past_ || n_past_ - 1 < mtp_h0_ || n_past_ - 1 >= mtp_h0_ + rows) return true;  // no residual: no drafts
    std::vector<float> hc((size_t) hcd);
    int32_t            tok = next, d = 0;
    std::vector<int32_t> seq = { next };  // the check to come
    std::vector<int64_t> want;
    if (ple_table_) ple_want(seq.data(), 1, want, true);
    auto more = [&](int32_t t) {  // start its table reads now: they take as long as a draft or two
        drafts.push_back(t);
        seq.push_back(t);
        if (ple_table_) ple_want(seq.data(), (int) seq.size(), want, true);
    };
    // the row for `next` is real (it is evaluated next whatever the drafts): it stays
    if (!mtp_run(&tok, mtp_h_.data() + (size_t) (n_past_ - 1 - mtp_h0_) * hcd, 1, n_past_, &d, hc.data(), err)) return false;
    mtp_n_ = n_past_ + 1;
    more(d);
    for (int i = 1; i < k; i++) {  // chained on its own residual
        tok = d;
        if (!mtp_run(&tok, hc.data(), 1, n_past_ + i, &d, hc.data(), err)) return false;
        more(d);
    }
    return true;
}

// a recurrent state's snapshot or restore: queued on the GPU stream, in order with the graphs, instead of waited for
void Qwen4Exp::state_copy(ggml_tensor * src, ggml_tensor * dst) {
    if (gpu_ && !ggml_backend_buffer_is_host(src->buffer)) ggml_backend_tensor_copy_async(gpu_, gpu_, src, dst);
    else ggml_backend_tensor_copy(src, dst);
}

bool Qwen4Exp::verify(const int32_t * tokens, int n, float * logits, std::string & err) {
    if (n > kRecMax || rec_qkv_.empty()) {
        err = "verify: batch above " + std::to_string(kRecMax) + " or no MTP";
        return false;
    }
    for (size_t l = 0; l < conv_state_.size(); l++) {  // the recurrent state before the batch
        if (sp_conv_[l]) {
            state_copy(conv_state_[l], sp_conv_[l]);
            state_copy(ssm_state_[l], sp_ssm_[l]);
        }
        if (sp_ple_[l]) state_copy(ple_state_[l], sp_ple_[l]);
    }
    sp_n_past_ = n_past_;
    record_    = true;
    rec_n_     = n;
    const auto tv0 = std::chrono::steady_clock::now();
    const bool ok = eval(tokens, n, logits, err);
    static const bool prof = std::getenv("E8_EVAL_PROF") != nullptr;
    if (prof) {
        fprintf(stderr, "verify: eval call %.1f ms\n",
                1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count());
    }
    record_       = false;
    if (!ok) rec_n_ = 0;
    return ok;
}

bool Qwen4Exp::commit(int keep, std::string & err) {
    if (rec_n_ <= 0 || keep < 1 || keep > rec_n_) {
        err = "commit: no verify to keep from";
        return false;
    }
    if (keep == rec_n_) {
        rec_n_ = 0;
        return true;
    }
    const auto & h = hp_;
    for (size_t l = 0; l < conv_state_.size(); l++) {
        if (sp_conv_[l]) {
            state_copy(sp_conv_[l], conv_state_[l]);
            state_copy(sp_ssm_[l], ssm_state_[l]);
        }
        if (sp_ple_[l]) state_copy(sp_ple_[l], ple_state_[l]);
    }
    // replay the kept tokens through the recurrences only (no attention, no experts)
    ggml_init_params ip  = { graph_meta_.size(), graph_meta_.data(), true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_cgraph *    gf  = ggml_new_graph_custom(ctx, kGraphSize, false);
    const int64_t    Hv  = h.ssm_n_v, C = h.conv_channels(), hcd = h.hc * h.n_embd;
    for (size_t l = 0; l < conv_state_.size(); l++) {
        if (rec_qkv_[l]) {
            ggml_tensor * qkv  = ggml_view_2d(ctx, rec_qkv_[l], C, keep, rec_qkv_[l]->nb[1], 0);
            ggml_tensor * g    = ggml_reshape_4d(ctx, ggml_view_2d(ctx, rec_g_[l], Hv, keep, rec_g_[l]->nb[1], 0), 1, Hv, keep, 1);
            ggml_tensor * beta = ggml_reshape_4d(ctx, ggml_view_2d(ctx, rec_beta_[l], Hv, keep, rec_beta_[l]->nb[1], 0), 1, Hv, keep, 1);
            gdn_core(ctx, gf, (int64_t) l, qkv, g, beta, keep);
        }
        if (rec_ple_[l]) {
            const int64_t K = h.ple_conv_kernel, hist = (K - 1) * h.ple_ngram;
            ggml_tensor * st     = ple_state_[l];
            ggml_tensor * normed = ggml_view_2d(ctx, rec_ple_[l], hcd, keep, rec_ple_[l]->nb[1], 0);
            ggml_tensor * padded = ggml_concat(ctx, st, ggml_transpose(ctx, normed), 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_2d(ctx, padded, hist, hcd, padded->nb[1], ggml_row_size(padded->type, keep)), st));
        }
    }
    bool ok = true;
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, gf) || ggml_backend_sched_graph_compute(sched_, gf) != GGML_STATUS_SUCCESS) {
        err = "commit: replay failed";
        ok  = false;
    }
    ggml_free(ctx);
    n_past_ = sp_n_past_ + keep;
    cut_history(n_past_);
    mtp_keep_h(n_past_);
    rec_n_ = 0;
    return ok;
}

// ---- factory -------------------------------------------------------------------------------------------------

std::unique_ptr<CausalLM> load_causal_lm(const std::string & path, const LoadOptions & opt, std::string & err) {
    GgufFile f;
    if (!f.open(path, err)) return nullptr;
    const std::string arch = f.arch();
    if (arch == "qwen35") {
        auto m = std::make_unique<Qwen35>();
        if (!m->load(path, opt, err)) return nullptr;
        return m;
    }
    if (arch == "qwen4exp") {
        auto m = std::make_unique<Qwen4Exp>();
        if (!m->load(path, opt, err)) return nullptr;
        return m;
    }
    if (arch == "glm5-next" || arch == "glm5next") {
        auto m = std::make_unique<Glm5Next>();
        if (!m->load(path, opt, err)) return nullptr;
        return m;
    }
    if (arch == "deepseek41") {
        auto m = std::make_unique<Deepseek41>();
        if (!m->load(path, opt, err)) return nullptr;
        return m;
    }
    if (arch == "nemochonk") {
        auto m = std::make_unique<NemoChonk>();
        if (!m->load(path, opt, err)) return nullptr;
        return m;
    }
    err = "unsupported architecture \"" + arch + "\"";
    return nullptr;
}

} // namespace e8::model
