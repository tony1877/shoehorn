#include "model/nemochonk.h"

#include "util/path.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>

namespace e8::model {

namespace {
constexpr int     kGraphSize = 16384;
constexpr int     kKvPad     = 256;
constexpr int     kMtpRing   = 65536;     // rows the MTP block's cache keeps
constexpr double  kLendGb    = 3.4;       // expert weights that lend() can drop for the vision encoder
constexpr double  kComputeGb = 0.85;      // first guess of the compute buffers, before they are reserved
constexpr double  kMarginGb  = 0.20;      // VRAM left free (graph recordings, small pools)
constexpr int64_t kChunk     = INT64_C(1) << 25;  // tokens x KV rows scored at once
} // namespace

bool NemoChonkHparams::load(const GgufSet & s, std::string & err) {
    const GgufFile & f = s.meta();
    auto             k = [](const char * x) { return std::string("nemochonk.") + x; };
    n_mtp         = f.i64(k("nextn_predict_layers"), 0);
    n_layer       = f.i64(k("block_count"), 0) - n_mtp;
    n_embd        = f.i64(k("embedding_length"), 0);
    n_head        = f.i64(k("attention.head_count"), 0);
    head_dim      = f.i64(k("attention.key_length"), 0);
    rms_eps       = f.f32(k("attention.layer_norm_rms_epsilon"), 1e-5f);
    ln_eps        = f.f32(k("attention.layer_norm_epsilon"), 1e-6f);
    idx_n_head    = f.i64(k("attention.indexer.head_count"), 0);
    idx_dim       = f.i64(k("attention.indexer.key_length"), 0);
    idx_top_k     = f.i64(k("attention.indexer.top_k"), 0);
    d_conv        = f.i64(k("ssm.conv_kernel"), 0);
    d_inner       = f.i64(k("ssm.inner_size"), 0);
    d_state       = f.i64(k("ssm.state_size"), 0);
    n_group       = f.i64(k("ssm.group_count"), 0);
    decay_min     = f.f32(k("ssm.decay_min"), 0.0f);
    hc            = f.i64(k("hyper_connection.count"), 0);
    n_expert      = f.i64(k("expert_count"), 0);
    n_expert_used = f.i64(k("expert_used_count"), 0);
    latent        = f.i64(k("moe_latent_size"), 0);
    expert_scale  = f.f32(k("expert_weights_scale"), 1.0f);
    expert_norm   = f.b(k("expert_weights_norm"), false);
    const std::string space = f.str(k("router_bias_space"), "");
    bias_on_logits          = space == "logit";
    const std::vector<int64_t> kv = f.i64_arr(k("attention.head_count_kv"));
    recurrent.clear();
    for (const int64_t v : kv) recurrent.push_back(v == 0);
    add_bos = f.b("tokenizer.ggml.add_bos_token", false);
    bos     = f.i64("tokenizer.ggml.bos_token_id", -1);
    if (const ggml_tensor * t = s.tensor("token_embd.weight")) n_vocab = t->ne[1];
    bool ok = n_layer > 0 && n_mtp >= 0 && n_mtp <= 1 && n_embd > 0 && n_head > 0 && head_dim > 0 && n_vocab > 0 && idx_n_head > 0 && idx_dim > 0 &&
              idx_top_k > 0 && d_conv == 4 && d_state == 128 && n_group > 0 && d_inner == 64 * n_group && hc == 3 && n_expert > 0 && n_expert_used > 0 &&
              n_expert_used <= n_expert && latent > 0 && f.i64(k("expert_gating_func"), 0) == 2 && (space == "score" || space == "logit") &&
              (int64_t) recurrent.size() == n_layer + n_mtp;
    for (size_t i = 0; ok && i < kv.size(); i++) ok = kv[i] == 0 || kv[i] == 1;
    if (ok && n_mtp) ok = !recurrent.back();
    if (!ok) err = "incomplete or unsupported nemochonk hyperparameters";
    return ok;
}

NemoChonk::~NemoChonk() {
    if (alloc_) ggml_gallocr_free(alloc_);
    if (kbuf_) ggml_backend_buffer_free(kbuf_);
    if (hbuf_) ggml_backend_buffer_free(hbuf_);
    if (lbuf_) ggml_backend_buffer_free(lbuf_);
    if (lhost_) ggml_backend_buffer_free(lhost_);
    if (kctx_) ggml_free(kctx_);
    if (hctx_) ggml_free(hctx_);
    if (lctx_) ggml_free(lctx_);
    if (sbuf_) ggml_backend_buffer_free(sbuf_);
    if (wbuf_) ggml_backend_buffer_free(wbuf_);
    if (sctx_) ggml_free(sctx_);
    if (wctx_) ggml_free(wctx_);
    if (gpu_) ggml_backend_free(gpu_);
    if (cpu_) ggml_backend_free(cpu_);
}

bool NemoChonk::load(const std::string & path, const LoadOptions & opt, std::string & err) {
    opt_ = opt;
    if (!file_.open(path, err) || !hp_.load(file_, err)) return false;
    const auto & h = hp_;
    if (opt_.kv_type_v == GGML_TYPE_COUNT) opt_.kv_type_v = opt_.kv_type;
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev && opt.n_gpu_layers > 0) {
        if (opt.n_gpu_layers < h.n_layer) {
            err = "nemochonk runs wholly in VRAM: --gpu-layers must cover all " + std::to_string(h.n_layer) + " layers";
            return false;
        }
        be_ = gpu_ = ggml_backend_dev_init(dev, nullptr);
    } else {
        be_ = cpu_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (cpu_) ggml_backend_cpu_set_n_threads(cpu_, opt.n_threads > 0 ? opt.n_threads : (int) std::max(1u, std::thread::hardware_concurrency()));
    }
    if (!be_) {
        err = "cannot initialize the backend";
        return false;
    }

    wctx_        = ggml_init({ ggml_tensor_overhead() * (file_.tensors().size() + 8), nullptr, true });
    bool missing = false, side_mtp = false;
    // a tensor of the file, or of the MTP side file
    const std::string mtp_prefix = "blk." + std::to_string(h.n_layer) + ".";
    auto find = [&](const std::string & name) {
        const ggml_tensor * m = side_mtp && name.compare(0, mtp_prefix.size(), mtp_prefix) == 0 ? mtp_file_.tensor(name) : nullptr;
        return m ? m : file_.tensor(name);
    };
    auto bytes = [&](const ggml_tensor * m) { return side_mtp && mtp_file_.tensor(m->name) == m ? mtp_file_.data(m) : file_.data(m); };
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> up;
    lctx_ = ggml_init({ ggml_tensor_overhead() * 256, nullptr, true });
    size_t lendable = 0;
    auto make = [&](const std::string & name, bool required = true) -> ggml_tensor * {
        const ggml_tensor * m = find(name);
        if (!m) {
            if (required && !missing) err = "tensor missing: " + name;
            missing |= required;
            return nullptr;
        }
        const bool lend = gpu_ && name.find("_exps.weight") != std::string::npos && name.compare(0, mtp_prefix.size(), mtp_prefix) != 0 && lendable < (size_t) (kLendGb * 1e9);
        if (lend) lendable += ggml_nbytes(m);
        ggml_tensor * t = ggml_dup_tensor(lend ? lctx_ : wctx_, m);
        ggml_set_name(t, name.c_str());
        up.emplace_back(t, m);
        return t;
    };
    // rows of several matrices over the same input, stacked into one tensor
    std::vector<std::pair<ggml_tensor *, std::vector<const ggml_tensor *>>> stacked;
    auto stack = [&](const std::string & p, std::initializer_list<const char *> names) -> ggml_tensor * {
        std::vector<const ggml_tensor *> parts;
        int64_t rows = 0;
        for (const char * n : names) {
            const ggml_tensor * m = find(p + n);
            if (!m || (!parts.empty() && (m->type != parts[0]->type || m->ne[0] != parts[0]->ne[0]))) {
                if (!missing) err = (m ? "tensor type differs from its neighbours': " : "tensor missing: ") + p + n;
                missing = true;
                return nullptr;
            }
            parts.push_back(m);
            rows += m->ne[1];
        }
        ggml_tensor * t = ggml_new_tensor_2d(wctx_, parts[0]->type, parts[0]->ne[0], rows);
        ggml_set_name(t, (p + "attn_stacked.weight").c_str());
        stacked.emplace_back(t, std::move(parts));
        return t;
    };
    auto make_f32 = [&](const std::string & name) {  // the 3 x 3 stream mixes
        ggml_tensor * t = make(name);
        if (t && t->type == GGML_TYPE_F16) {
            up.back().first = t = ggml_new_tensor(wctx_, GGML_TYPE_F32, GGML_MAX_DIMS, t->ne);
            ggml_set_name(t, name.c_str());
        }
        return t;
    };
    tok_embd_  = file_.tensor("token_embd.weight");
    output_    = make("output.weight");
    out_norm_  = make("output_norm.weight");
    head_read_ = make("hc_head_read.weight");
    mtp_       = opt.mtp && h.n_mtp == 1 && file_.tensor("blk." + std::to_string(h.n_layer) + ".nextn.eh_proj.weight");
    const int64_t nl = h.n_layer + (mtp_ ? 1 : 0);
    if (mtp_ && path.size() > 5) {
        const std::string side = path.substr(0, path.size() - 5) + ".mtp.gguf";
        std::error_code   ec;
        if (std::filesystem::exists(e8::u8path(side), ec)) {
            if (!mtp_file_.open(side, err)) return false;
            side_mtp = true;
            fprintf(stderr, "nemochonk: MTP block from %s\n", side.c_str());
        }
    }
    layers_.resize((size_t) nl);
    for (int64_t il = 0; il < nl; il++) {
        NemoChonkLayer &  L = layers_[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool        trunk = il < h.n_layer;
        L.attn_norm = make(p + "attn_norm.weight");
        if (trunk) {
            L.hca_read  = make(p + "hc_attn_read.weight");
            L.hca_write = make(p + "hc_attn_write.weight");
            L.hca_mix   = make_f32(p + "hc_attn_mix.weight");
        }
        L.wo = make(p + "attn_output.weight");
        if (h.recurrent[(size_t) il]) {
            L.wx       = stack(p, { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight" });
            L.conv1d   = make(p + "ssm_conv1d.weight");
            L.a        = make(p + "ssm_a.weight");
            L.dt_b     = make(p + "ssm_dt.bias");
            L.ssm_norm = make(p + "ssm_norm.weight");
        } else {
            L.wx        = stack(p, { "attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.attn_k.weight", "indexer.proj.weight" });
            L.iq_norm   = make(p + "indexer.q_norm.weight");
            L.iq_norm_b = make(p + "indexer.q_norm.bias");
            L.ik_norm   = make(p + "indexer.k_norm.weight");
            L.ik_norm_b = make(p + "indexer.k_norm.bias");
            L.iq        = make(p + "indexer.attn_q_b.weight");
        }
        L.ffn_norm = make(p + "ffn_norm.weight", false);
        if (!L.ffn_norm) continue;
        if (trunk) {
            L.hcf_read  = make(p + "hc_ffn_read.weight");
            L.hcf_write = make(p + "hc_ffn_write.weight");
            L.hcf_mix   = make_f32(p + "hc_ffn_mix.weight");
        }
        L.up_exps = make(p + "ffn_up_exps.weight", !trunk);
        if (!L.up_exps) {
            L.up   = make(p + "ffn_up.weight");
            L.down = make(p + "ffn_down.weight");
            continue;
        }
        if (trunk) L.hcm_read = make(p + "hc_moe_read.weight");
        L.pre_exp_norm = make(p + "ffn_pre_exp_norm.weight", trunk);
        L.gate_inp     = make(p + "ffn_gate_inp.weight");
        L.probs_b      = make(p + "exp_probs_b.bias");
        L.lat_down     = make(p + "ffn_latent_down.weight");
        L.lat_up       = make(p + "ffn_latent_up.weight");
        L.routed_norm  = make(p + "ffn_routed_norm.weight");
        L.down_exps    = make(p + "ffn_down_exps.weight");
        L.up_sh        = make(p + "ffn_up_shexp.weight");
        L.down_sh      = make(p + "ffn_down_shexp.weight");
    }
    if (mtp_) {
        const std::string p = "blk." + std::to_string(h.n_layer) + ".nextn.";
        eh_        = make(p + "eh_proj.weight");
        enorm_     = make(p + "enorm.weight");
        hnorm_     = make(p + "hnorm.weight");
        head_norm_ = make(p + "shared_head_norm.weight");
    }
    if (missing) return false;
    wbuf_ = ggml_backend_alloc_ctx_tensors_from_buft(wctx_, ggml_backend_get_default_buffer_type(be_));
    if (wbuf_ && lendable) lbuf_ = ggml_backend_alloc_ctx_tensors_from_buft(lctx_, ggml_backend_get_default_buffer_type(be_));
    if (!wbuf_ || (lendable && !lbuf_)) {
        err = "not enough memory for the weights";
        return false;
    }
    ggml_backend_buffer_set_usage(wbuf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    w_bytes_ = ggml_backend_buffer_get_size(wbuf_);
    if (lbuf_) {
        ggml_backend_buffer_set_usage(lbuf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        w_bytes_ += ggml_backend_buffer_get_size(lbuf_);
    }
    for (auto & [t, m] : up) {
        if (t->type == m->type) {
            ggml_backend_tensor_set(t, bytes(m), 0, ggml_nbytes(t));
        } else {
            std::vector<float> f((size_t) ggml_nelements(m));
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) bytes(m), f.data(), (int64_t) f.size());
            ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        }
    }
    for (auto & [t, parts] : stacked) {
        size_t off = 0;
        for (const ggml_tensor * m : parts) {
            ggml_backend_tensor_set(t, bytes(m), off, ggml_nbytes(m));
            off += ggml_nbytes(m);
        }
    }

    // merged kernels
    {
        const char * e = std::getenv("E8_FUSED");
        if (const char * m = std::getenv("E8_FUSED_MAX")) fuse_max_ = std::atoi(m);
        const int32_t D = (int32_t) h.d_state, V = (int32_t) h.v_dim(), H = (int32_t) h.n_group, K = (int32_t) h.n_expert_used;
        fused_ = gpu_ && !(e && std::atoi(e) == 0) && D == 128 && V == 64 && h.d_conv == 4 && h.steps == 3 && h.hc == 3 && h.n_embd <= 4096 &&
                 h.latent <= 4096 && h.n_expert <= 512 && K <= 64 && h.relu_limit == 16.0f && h.decay_min == 0.0f && h.expert_norm &&
                 h.head_dim % 32 == 0 && h.head_dim <= 1024 && h.idx_dim % 16 == 0 && h.idx_dim <= 128 && 16 % h.idx_n_head == 0 && h.idx_top_k < 4096 && h.n_head <= 16 &&
                 (opt_.kv_type == GGML_TYPE_Q8_0 || opt_.kv_type == GGML_TYPE_F16) &&
                 (opt_.kv_type_v == GGML_TYPE_Q5_1 || opt_.kv_type_v == GGML_TYPE_Q8_0 || opt_.kv_type_v == GGML_TYPE_F16) &&
                 !std::strncmp(ggml_backend_name(gpu_), "CUDA", 4);
        auto d = [&](ggml_fused_kind k, int32_t hc, int32_t kk, int32_t S, int32_t qk, float eps) { fdesc_[k] = { GGML_FUSED_MAGIC, k, hc, kk, S, qk, eps }; };
        d(GGML_FUSED_NC_STEP, 0, 0, 0, 0, h.rms_eps);
        d(GGML_FUSED_NC_ACT, 0, 0, 0, 0, 0.0f);
        d(GGML_FUSED_NC_GDN, V, H, D, 4 * H * D, h.rms_eps);
        d(GGML_FUSED_NC_ROUTE, h.bias_on_logits, K, 0, 0, h.expert_scale);
        d(GGML_FUSED_NC_SUM, 0, K, 0, 0, h.rms_eps);
        d(GGML_FUSED_QSA, 1, (int32_t) h.idx_top_k, 1, 0, 0.0f);
    }

    // state
    n_ctx_ = std::max(kKvPad, (opt.n_ctx + kKvPad - 1) / kKvPad * kKvPad);
    ring_  = fused_ ? std::min(n_ctx_, kMtpRing) : n_ctx_;
    pad_   = (std::max(opt_.n_ubatch, kRecMax) + kKvPad - 1) / kKvPad * kKvPad;
    sctx_  = ggml_init({ ggml_tensor_overhead() * (size_t) (nl * 12 + 8), nullptr, true });
    for (auto * v : { &k_, &v_, &ik_, &conv_, &ssm_, &conv_ck_, &ssm_ck_, &conv_sp_, &ssm_sp_, &rec_ }) v->assign((size_t) nl, nullptr);
    const ggml_type it = opt_.kv_type == GGML_TYPE_Q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    for (size_t l = 0; l < (size_t) nl; l++) {
        if (h.recurrent[l]) {
            conv_[l]    = ggml_new_tensor_1d(sctx_, GGML_TYPE_F32, (h.d_conv - 1) * h.channels());
            ssm_[l]     = ggml_new_tensor_1d(sctx_, GGML_TYPE_F32, h.d_state * h.d_state * h.n_group);
            conv_ck_[l] = ggml_dup_tensor(sctx_, conv_[l]);
            ssm_ck_[l]  = ggml_dup_tensor(sctx_, ssm_[l]);
            conv_sp_[l] = ggml_dup_tensor(sctx_, conv_[l]);
            ssm_sp_[l]  = ggml_dup_tensor(sctx_, ssm_[l]);
            rec_[l]     = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, layers_[l].wx->ne[1], kRecMax);
        } else {
            const bool own = (int64_t) l == h.n_layer;  // the MTP block; the trunk's K and V: alloc_kv
            if (own) {
                k_[l] = ggml_new_tensor_2d(sctx_, opt_.kv_type, h.head_dim, ring_);
                v_[l] = ggml_new_tensor_2d(sctx_, opt_.kv_type_v, h.head_dim, ring_);
            }
            ik_[l] = ggml_new_tensor_2d(sctx_, it, h.idx_dim, own ? ring_ : n_ctx_);
        }
    }
    h_last_ = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, h.n_embd, 1);
    h_ck_   = ggml_dup_tensor(sctx_, h_last_);
    h_rec_  = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, h.n_embd, kRecMax);
    sbuf_   = ggml_backend_alloc_ctx_tensors_from_buft(sctx_, ggml_backend_get_default_buffer_type(be_));
    if (!sbuf_) {
        err = "not enough memory for the KV cache / recurrent state (lower --ctx)";
        return false;
    }
    if (!alloc_kv(err)) return false;
    reset();
    fprintf(stderr, "nemochonk: %.1f GB of weights, %.2f GB of KV and state, MTP %s\n", w_bytes_ / 1e9,
            (ggml_backend_buffer_get_size(sbuf_) + ggml_backend_buffer_get_size(kbuf_)) / 1e9, mtp_ ? "on" : "off");
    if (split_) fprintf(stderr, "nemochonk: the first %d of %d tokens' KV in VRAM, the rest in RAM (%.2f GB)\n", split_, n_ctx_, ggml_backend_buffer_get_size(hbuf_) / 1e9);
    return true;
}

// the trunk's K and V: on the device as far as the VRAM goes next to the compute buffers of the longest context, which are
// reserved here, so a chat cannot run out of memory as it grows; the rest in pinned host memory (merged kernels only)
bool NemoChonk::alloc_kv(std::string & err) {
    const auto &       h  = hp_;
    const size_t       nl = k_.size();
    ggml_backend_dev_t dev = gpu_ ? ggml_backend_get_device(gpu_) : nullptr;
    const size_t       rk = ggml_row_size(opt_.kv_type, h.head_dim), rv = ggml_row_size(opt_.kv_type_v, h.head_dim);
    ggml_backend_buffer_type_t host = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    const bool   can = fused_ && host && rk % 16 == 0 && rv % 16 == 0;
    int64_t      n_att = 0;
    for (int64_t l = 0; l < h.n_layer; l++) n_att += !h.recurrent[(size_t) l];
    hk_.assign(nl, nullptr);
    hv_.assign(nl, nullptr);
    auto vram = [&] {
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(dev, &fr, &tot);
        return (double) fr;
    };
    const double row  = (double) n_att * (double) (rk + rv);
    int64_t      rows = n_ctx_;
    if (can) rows = std::min<int64_t>(rows, (int64_t) std::max(0.0, (vram() - (kComputeGb + kMarginGb) * 1e9) / row));
    if (const char * e = std::getenv("E8_NEMO_VRAM_CTX"); e && can) rows = std::min<int64_t>(n_ctx_, std::max(0, std::atoi(e)));
    for (int tries = 0; tries < 8; tries++) {
        split_ = 0;
        if (rows < n_ctx_) {
            split_ = (int) ((rows - pad_) / kKvPad * kKvPad);
            if (split_ < 4 * (int) h.idx_top_k) break;
        }
        const int n_dev = split_ ? split_ + pad_ : n_ctx_;
        kctx_ = ggml_init({ ggml_tensor_overhead() * (nl * 2 + 1), nullptr, true });
        hctx_ = ggml_init({ ggml_tensor_overhead() * (nl * 2 + 1), nullptr, true });
        for (size_t l = 0; l < (size_t) h.n_layer; l++) {
            if (h.recurrent[l]) continue;
            k_[l] = ggml_new_tensor_2d(kctx_, opt_.kv_type, h.head_dim, n_dev);
            v_[l] = ggml_new_tensor_2d(kctx_, opt_.kv_type_v, h.head_dim, n_dev);
            if (!split_) continue;
            hk_[l] = ggml_new_tensor_2d(hctx_, opt_.kv_type, h.head_dim, n_ctx_ - split_ + pad_);
            hv_[l] = ggml_new_tensor_2d(hctx_, opt_.kv_type_v, h.head_dim, n_ctx_ - split_ + pad_);
        }
        kbuf_ = ggml_backend_alloc_ctx_tensors_from_buft(kctx_, ggml_backend_get_default_buffer_type(be_));
        bool ok = kbuf_ != nullptr;
        // (without enough pinned memory the host buffer type falls back to plain RAM, which the kernels cannot read)
        if (ok && split_ && (!(hbuf_ = ggml_backend_alloc_ctx_tensors_from_buft(hctx_, host)) || ggml_backend_buffer_get_type(hbuf_) != host)) {
            err = "not enough RAM for the part of the KV cache that is kept there (lower --ctx)";
            return false;
        }
        if (ok) {
            fdesc_[GGML_FUSED_QSA].n_qk = split_;
            alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be_));
            if (!can) return true;
            // the largest graphs: a prompt batch and a draft check at the end of the context
            float       dummy = 0.0f;
            std::string e2;
            plan_ = true;
            for (int n : { std::min(std::max(1, opt_.n_ubatch), n_ctx_), std::min((int) kRecMax, n_ctx_) }) {
                n_past_ = n_ctx_ - n;
                ok      = ok && forward(nullptr, n, &dummy, n > kRecMax, e2);
            }
            plan_   = false;
            n_past_ = 0;
            if (ok && (!split_ || vram() >= 0.5 * kMarginGb * 1e9)) return true;
        }
        // too tight: fewer rows on the device
        const double less = std::max(0.1e9, kMarginGb * 1e9 - (ok ? vram() : 0.0));
        if (alloc_) ggml_gallocr_free(alloc_);
        if (kbuf_) ggml_backend_buffer_free(kbuf_);
        if (hbuf_) ggml_backend_buffer_free(hbuf_);
        ggml_free(kctx_);
        ggml_free(hctx_);
        alloc_ = nullptr;
        kbuf_ = hbuf_ = nullptr;
        kctx_ = hctx_ = nullptr;
        if (!can) break;
        rows = std::min<int64_t>(rows, n_ctx_) - (int64_t) (less / row) - 1;
    }
    err = "not enough memory for the KV cache (lower --ctx)";
    return false;
}

ggml_context * NemoChonk::graph_ctx(int kind) {
    auto & m = meta_[kind];
    if (m.empty()) m.resize(ggml_tensor_overhead() * kGraphSize + ggml_graph_overhead_custom(kGraphSize, false));
    return ggml_init({ m.size(), m.data(), true });
}

// ---- state ---------------------------------------------------------------------------------------------------------

void NemoChonk::reset() {
    ggml_backend_buffer_clear(sbuf_, 0);
    n_past_ = ck_n_ = rec_n_ = 0;
}

bool NemoChonk::lend(size_t bytes, std::string & err) {
    if (lent_) return true;
    if (!lbuf_ || rec_n_ > 0) {
        err = "no VRAM to lend";
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu_);
    size_t fr = 0, tot = 0;
    ggml_backend_dev_memory(dev, &fr, &tot);
    const size_t size = ggml_backend_buffer_get_size(lbuf_);
    if (fr + size < bytes) {
        err = "not enough VRAM to lend";
        return false;
    }
    ggml_backend_synchronize(be_);
    if (!lhost_) {  // the copy, in pinned memory when there is enough of it
        lhost_ = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), size);
        if (!lhost_) {
            err = "not enough RAM for a copy of the lent weights";
            return false;
        }
        uint8_t * p = (uint8_t *) ggml_backend_buffer_get_base(lhost_);
        for (ggml_tensor * t = ggml_get_first_tensor(lctx_); t; t = ggml_get_next_tensor(lctx_, t)) {
            ggml_backend_tensor_get(t, p, 0, ggml_nbytes(t));
            p += ggml_nbytes(t);
        }
    }
    ggml_backend_buffer_free(lbuf_);
    lbuf_ = nullptr;
    for (ggml_tensor * t = ggml_get_first_tensor(lctx_); t; t = ggml_get_next_tensor(lctx_, t)) t->data = nullptr, t->buffer = nullptr;
    lent_ = true;
    return true;
}

bool NemoChonk::reclaim(std::string & err) {
    if (!lent_) return true;
    for (int i = 0; i < 20 && !lbuf_; i++) {  // (freed VRAM can take a moment to show up)
        if (i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        lbuf_ = ggml_backend_alloc_ctx_tensors_from_buft(lctx_, ggml_backend_get_default_buffer_type(be_));
    }
    if (!lbuf_) {
        err = "cannot take back the lent VRAM";
        return false;
    }
    ggml_backend_buffer_set_usage(lbuf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const uint8_t * p = (const uint8_t *) ggml_backend_buffer_get_base(lhost_);
    for (ggml_tensor * t = ggml_get_first_tensor(lctx_); t; t = ggml_get_next_tensor(lctx_, t)) {
        ggml_backend_tensor_set(t, p, 0, ggml_nbytes(t));
        p += ggml_nbytes(t);
    }
    lent_ = false;
    return true;
}

void NemoChonk::copy(ggml_tensor * a, ggml_tensor * b) {
    if (gpu_) ggml_backend_tensor_copy_async(gpu_, gpu_, a, b);
    else ggml_backend_tensor_copy(a, b);
}

void NemoChonk::checkpoint_save() {
    for (size_t l = 0; l < conv_.size(); l++) {
        if (!conv_[l]) continue;
        copy(conv_[l], conv_ck_[l]);
        copy(ssm_[l], ssm_ck_[l]);
    }
    copy(h_last_, h_ck_);
    ck_n_ = n_past_;
}

void NemoChonk::checkpoint_restore() {
    for (size_t l = 0; l < conv_.size(); l++) {
        if (!conv_[l]) continue;
        copy(conv_ck_[l], conv_[l]);
        copy(ssm_ck_[l], ssm_[l]);
    }
    copy(h_ck_, h_last_);
    n_past_ = ck_n_;
    rec_n_  = 0;
}

size_t NemoChonk::rec_bytes() const {
    size_t b = ggml_nbytes(h_last_);
    for (size_t l = 0; l < conv_.size(); l++) {
        if (conv_[l]) b += ggml_nbytes(conv_[l]) + ggml_nbytes(ssm_[l]);
    }
    return b;
}

bool NemoChonk::save_rec(RecSnap & s, std::string & err) {
    if (rec_n_ > 0) {
        err = "save_rec: an uncommitted verify is pending";
        return false;
    }
    s.n = n_past_;
    s.rec.resize(rec_bytes());
    size_t off = 0;
    auto   get = [&](ggml_tensor * t) {
        ggml_backend_tensor_get(t, s.rec.data() + off, 0, ggml_nbytes(t));
        off += ggml_nbytes(t);
    };
    ggml_backend_synchronize(be_);
    for (size_t l = 0; l < conv_.size(); l++) {
        if (conv_[l]) get(conv_[l]), get(ssm_[l]);
    }
    get(h_last_);
    return true;
}

bool NemoChonk::rewind(const RecSnap & s, std::string & err) {
    if (rec_n_ > 0 || s.n <= 0 || s.n > n_past_ || s.rec.size() != rec_bytes()) {
        err = "rewind: checkpoint does not fit this sequence";
        return false;
    }
    size_t off = 0;
    auto   set = [&](ggml_tensor * t) {
        ggml_backend_tensor_set(t, s.rec.data() + off, 0, ggml_nbytes(t));
        off += ggml_nbytes(t);
    };
    ggml_backend_synchronize(be_);
    for (size_t l = 0; l < conv_.size(); l++) {
        if (conv_[l]) set(conv_[l]), set(ssm_[l]);
    }
    set(h_last_);
    n_past_ = s.n;
    ck_n_   = 0;
    return true;
}

// every state tensor of a sequence of n tokens, with the bytes in use
template <class F> void NemoChonk::for_state(int n, F f) const {
    for (const auto * v : { &k_, &v_, &ik_ }) {
        for (ggml_tensor * t : *v) {
            if (t) f(t, (size_t) std::min<int64_t>(n, t->ne[1]) * t->nb[1]);
        }
    }
    for (const auto * v : { &hk_, &hv_ }) {
        for (ggml_tensor * t : *v) {
            if (t && n > split_) f(t, (size_t) (n - split_ + pad_) * t->nb[1]);
        }
    }
    for (const auto * v : { &conv_, &ssm_, &conv_ck_, &ssm_ck_ }) {
        for (ggml_tensor * t : *v) {
            if (t) f(t, ggml_nbytes(t));
        }
    }
    f(h_last_, ggml_nbytes(h_last_));
    f(h_ck_, ggml_nbytes(h_ck_));
}

bool NemoChonk::save_seq(std::vector<uint8_t> & out) {
    if (rec_n_ > 0) return false;
    ggml_backend_synchronize(be_);
    const int hdr[2] = { n_past_, ck_n_ };
    size_t    need   = sizeof hdr;
    for_state(n_past_, [&](ggml_tensor *, size_t n) { need += n; });
    out.resize(need);
    std::memcpy(out.data(), hdr, sizeof hdr);
    size_t off = sizeof hdr;
    for_state(n_past_, [&](ggml_tensor * t, size_t n) {
        if (n) ggml_backend_tensor_get(t, out.data() + off, 0, n);
        off += n;
    });
    return true;
}

bool NemoChonk::load_seq(const std::vector<uint8_t> & in) {
    int hdr[2];
    if (in.size() < sizeof hdr) return false;
    std::memcpy(hdr, in.data(), sizeof hdr);
    if (hdr[0] < 0 || hdr[0] > n_ctx_) return false;
    size_t need = sizeof hdr;
    for_state(hdr[0], [&](ggml_tensor *, size_t n) { need += n; });
    if (need != in.size()) return false;
    ggml_backend_synchronize(be_);
    size_t off = sizeof hdr;
    for_state(hdr[0], [&](ggml_tensor * t, size_t n) {
        if (n) ggml_backend_tensor_set(t, in.data() + off, 0, n);
        off += n;
    });
    n_past_ = hdr[0];
    ck_n_   = hdr[1];
    rec_n_  = 0;
    return true;
}

// ---- blocks --------------------------------------------------------------------------------------------------------

ggml_tensor * NemoChonk::fuse(ggml_context * c, ggml_fused_kind kind, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2,
                              std::initializer_list<ggml_tensor *> src) {
    ggml_tensor * a[GGML_MAX_SRC] = {};
    std::copy(src.begin(), src.end(), a);
    return ggml_custom_4d(c, type, ne0, ne1, ne2, 1, a, (int) src.size(), ggml_fused_cpu_stub, 1, &fdesc_[kind]);
}

// max(16 tanh(x / 16), 0)^2
ggml_tensor * NemoChonk::act(ggml_context * c, ggml_tensor * x) {
    if (fuse_now_) return fuse(c, GGML_FUSED_NC_ACT, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], { x });
    const float l = hp_.relu_limit;
    return ggml_sqr(c, ggml_relu(c, ggml_scale(c, ggml_tanh(c, ggml_scale(c, x, 1.0f / l)), l)));
}

ggml_tensor * NemoChonk::gdn(Graph & g, int64_t il, ggml_tensor * x, int n) {
    ggml_tensor * m = ggml_mul_mat(g.ctx, layers_[(size_t) il].wx, x);
    if (record_) {  // verify: the inputs, for commit()
        ggml_tensor * r = rec_[(size_t) il];
        ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx, m, ggml_view_2d(g.ctx, r, r->ne[0], n, r->nb[1], 0)));
    }
    return ggml_mul_mat(g.ctx, layers_[(size_t) il].wo, gdn_core(g, il, m, n));
}

ggml_tensor * NemoChonk::gdn_core(Graph & g, int64_t il, ggml_tensor * m, int n) {
    ggml_context *         c = g.ctx;
    const auto &           h = hp_;
    const NemoChonkLayer & L = layers_[(size_t) il];
    const int64_t          H = h.n_group, D = h.d_state, V = h.v_dim(), R = h.steps, C = h.channels(), T = R * n;
    ggml_tensor * cs = conv_[(size_t) il], * ss = ssm_[(size_t) il];
    if (fuse_now_) {  // (writes both states)
        ggml_tensor * o = fuse(c, GGML_FUSED_NC_GDN, GGML_TYPE_F32, GGML_FUSED_NC_GDN_SIZE(H, V, C, n), 1, 1, { m, cs, L.conv1d, L.dt_b, L.a, ss, L.ssm_norm });
        ggml_build_forward_expand(g.gf, o);
        return ggml_view_2d(c, o, H * V, n, sizeof(float) * H * V, 0);
    }
    const size_t f    = sizeof(float);
    auto         cols = [&](int64_t off, int64_t w) { return ggml_view_2d(c, m, w, n, m->nb[1], (size_t) off * f); };
    ggml_tensor * gate = cols(C, H * V);
    ggml_tensor * dec  = ggml_mul(c, ggml_softplus(c, ggml_add(c, cols(C + H * V, H), L.dt_b)), L.a);  // [H, n]
    ggml_tensor * beta = ggml_sigmoid(c, ggml_cont(c, cols(C + H * V + H, H * R)));
    if (h.decay_min < 0.0f) dec = ggml_clamp(c, dec, h.decay_min, 0.0f);

    ggml_tensor * cin  = ggml_concat(c, ggml_reshape_3d(c, cs, h.d_conv - 1, C, 1), ggml_transpose(c, cols(0, C)), 0);
    ggml_tensor * last = ggml_view_3d(c, cin, h.d_conv - 1, C, 1, cin->nb[1], cin->nb[2], ggml_row_size(cin->type, n));
    ggml_build_forward_expand(g.gf, ggml_cpy(c, last, cs));
    ggml_tensor * mix = ggml_silu(c, ggml_ssm_conv(c, cin, L.conv1d));  // [C, n]

    auto part = [&](int64_t off, int64_t w, int64_t steps) { return ggml_view_4d(c, mix, w, H, steps, n, w * f, w * H * f, mix->nb[1], off * f); };
    auto l2   = [&](ggml_tensor * x) { return ggml_scale(c, ggml_rms_norm(c, x, 1e-6f / (float) D), 1.0f / sqrtf((float) D)); };
    // the decay belongs to a token's first step, the query to its last
    ggml_tensor * q = ggml_pad_ext(c, l2(part(0, D, 1)), 0, 0, 0, 0, (int) R - 1, 0, 0, 0);
    ggml_tensor * k = l2(part(H * D, D, R));
    ggml_tensor * v = ggml_pad(c, ggml_cont(c, part(H * D * (1 + R), V, R)), (int) (D - V), 0, 0, 0);  // the kernel's state is square
    ggml_tensor * e = ggml_pad(c, ggml_reshape_3d(c, dec, H, 1, n), 0, (int) R - 1, 0, 0);
    ggml_tensor * r = ggml_gated_delta_net(c, ggml_reshape_4d(c, q, D, H, T, 1), ggml_reshape_4d(c, k, D, H, T, 1), ggml_reshape_4d(c, v, D, H, T, 1),
                                           ggml_reshape_4d(c, e, 1, H, T, 1), ggml_reshape_4d(c, beta, 1, H, T, 1), ggml_reshape_4d(c, ss, D, D, H, 1), 1);
    const int64_t S = D * D * H;
    ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_1d(c, r, S, f * D * H * T), ggml_view_3d(c, ss, S, 1, 1, f * S, f * S, 0)));
    ggml_tensor * o = ggml_cont_2d(c, ggml_view_3d(c, r, V, H, n, f * D, f * D * H * R, f * D * H * (R - 1)), V * H, n);
    o = ggml_mul(c, o, ggml_silu(c, gate));
    o = ggml_rms_norm(c, ggml_reshape_3d(c, o, V, H, n), h.rms_eps);
    return ggml_mul(c, ggml_reshape_2d(c, o, V * H, n), L.ssm_norm);
}

NemoChonk::Shape NemoChonk::shape(int n, bool mtp) const {
    Shape s;
    s.n = n;
    if (mtp && n_past_ + n > ring_) {  // every row of the ring is in use
        s.attn = Attn::fused;
        s.n_kv = ring_;
        s.wrap = true;
        return s;
    }
    s.far = !mtp && split_ && n_past_ + n > split_;
    if (n_past_ + n <= hp_.idx_top_k) s.attn = Attn::dense;
    else if (fused_) s.attn = Attn::fused;
    else s.attn = n <= kRecMax && n_past_ + 1 >= hp_.idx_top_k ? Attn::gather : Attn::masked;
    // masked: no padding, its mask is built on the GPU from the batch's triangle
    s.n_kv = s.attn == Attn::masked ? n_past_ + n : std::min(mtp ? ring_ : n_ctx_, (n_past_ + n + kKvPad - 1) / kKvPad * kKvPad);
    return s;
}

void NemoChonk::new_inputs(Graph & g, const Shape & s) {
    g.rows = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I64, s.n);
    ggml_set_input(g.rows);
    if (s.far) ggml_set_input(g.hrows = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I64, s.n));
    if (s.attn == Attn::fused) ggml_set_input(g.qsa = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 2, s.n));
    else if (s.attn == Attn::masked) ggml_set_input(g.tri = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, s.n, s.n));
    else ggml_set_input(g.mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, s.n_kv, s.n));
}

void NemoChonk::set_inputs(const Graph & g, const Shape & s) {
    if (g.rows->buffer) {
        std::vector<int64_t> r((size_t) s.n);
        for (int i = 0; i < s.n; i++) r[(size_t) i] = s.wrap ? (n_past_ + i) % ring_ : n_past_ + i;
        ggml_backend_tensor_set(g.rows, r.data(), 0, ggml_nbytes(g.rows));
    }
    if (g.hrows && g.hrows->buffer) {
        std::vector<int64_t> r((size_t) s.n);
        for (int i = 0; i < s.n; i++) r[(size_t) i] = n_past_ + i - split_ + pad_;
        ggml_backend_tensor_set(g.hrows, r.data(), 0, ggml_nbytes(g.hrows));
    }
    if (g.mrows && g.mrows->buffer) {
        std::vector<int64_t> r((size_t) s.n);
        for (int i = 0; i < s.n; i++) r[(size_t) i] = (n_past_ + i) % ring_;
        ggml_backend_tensor_set(g.mrows, r.data(), 0, ggml_nbytes(g.mrows));
    }
    if (g.qsa && g.qsa->buffer) {  // rows each token may select from; its position
        std::vector<int32_t> r((size_t) s.n * 2);
        for (int i = 0; i < s.n; i++) {
            const int p = s.wrap ? ring_ - 1 : n_past_ + i;
            r[(size_t) i * 2] = p + 1, r[(size_t) i * 2 + 1] = p;
        }
        ggml_backend_tensor_set(g.qsa, r.data(), 0, ggml_nbytes(g.qsa));
    }
    if (g.mask && g.mask->buffer) {
        std::vector<ggml_fp16_t> m((size_t) s.n_kv * s.n, ggml_fp32_to_fp16(-INFINITY));
        for (int i = 0; i < s.n; i++) std::fill_n(m.data() + (size_t) i * s.n_kv, n_past_ + i + 1, ggml_fp32_to_fp16(0.0f));
        ggml_backend_tensor_set(g.mask, m.data(), 0, ggml_nbytes(g.mask));
    }
    if (g.tri && g.tri->buffer) {
        std::vector<float> m((size_t) s.n * s.n, -INFINITY);
        for (int i = 0; i < s.n; i++) std::fill_n(m.data() + (size_t) i * s.n, i + 1, 0.0f);
        ggml_backend_tensor_set(g.tri, m.data(), 0, ggml_nbytes(g.tri));
    }
}

// multi-query attention; fill_only: just the KV and index rows (the MTP block's, as the trunk goes by)
ggml_tensor * NemoChonk::attn(Graph & g, const Shape & s, int64_t il, ggml_tensor * x, bool fill_only) {
    ggml_context *         c = g.ctx;
    const auto &           h = hp_;
    const NemoChonkLayer & L = layers_[(size_t) il];
    const size_t           l = (size_t) il;
    const int64_t          D = h.head_dim, H = h.n_head, n = s.n, d = h.idx_dim, Hi = h.idx_n_head, K = h.idx_top_k;

    ggml_tensor * px   = ggml_mul_mat(c, L.wx, x);  // q | k | v | index key | index weights
    auto          cols = [&](int64_t off, int64_t w) { return ggml_view_2d(c, px, w, n, px->nb[1], (size_t) off * sizeof(float)); };
    ggml_tensor * ikey = ggml_add(c, ggml_mul(c, ggml_norm(c, cols(D * H + 2 * D, d), h.ln_eps), L.ik_norm), L.ik_norm_b);
    ggml_tensor * rows = il == h.n_layer && g.mrows ? g.mrows : g.rows;
    const bool    far  = s.far && il < h.n_layer, near = !far || n_past_ < split_;  // both: a batch across the border
    ggml_tensor * kc   = near ? ggml_set_rows(c, k_[l], cols(D * H, D), rows) : k_[l];
    ggml_tensor * vc   = near ? ggml_set_rows(c, v_[l], cols(D * H + D, D), rows) : v_[l];
    ggml_tensor * ic   = ggml_set_rows(c, ik_[l], ikey, rows);
    ggml_tensor * hkc  = nullptr, * hvc = nullptr;
    if (far) {
        auto put = [&](ggml_tensor * t, ggml_tensor * x) {
            t = ggml_set_rows(c, t, x, g.hrows);
            ggml_build_forward_expand(g.gf, t);
            return ggml_view_2d(c, t, D, t->ne[1] - pad_, t->nb[1], (size_t) pad_ * t->nb[1]);  // from position split_ on
        };
        hkc = put(hk_[l], cols(D * H, D));
        hvc = put(hv_[l], cols(D * H + D, D));
    }
    ggml_build_forward_expand(g.gf, kc);
    ggml_build_forward_expand(g.gf, vc);
    ggml_build_forward_expand(g.gf, ic);
    if (fill_only) return nullptr;

    const float   scale = 1.0f / sqrtf((float) D);
    ggml_tensor * q     = ggml_view_3d(c, px, D, H, n, D * sizeof(float), px->nb[1], 0);
    auto          all   = [&](ggml_tensor * t) { return ggml_view_3d(c, t, D, s.n_kv, 1, t->nb[1], t->nb[1] * s.n_kv, 0); };
    if (s.attn == Attn::dense) {
        ggml_tensor * a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), all(kc), all(vc), g.mask, scale, 0.0f, 0.0f);
        return ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, a, D * H, n));
    }
    ggml_tensor * iq   = ggml_add(c, ggml_mul(c, ggml_norm(c, x, h.ln_eps), L.iq_norm), L.iq_norm_b);
    iq                 = ggml_reshape_3d(c, ggml_mul_mat(c, L.iq, iq), d, Hi, n);
    ggml_tensor * iw   = ggml_scale(c, ggml_cont(c, cols(D * H + 2 * D + d, Hi)), 1.0f / sqrtf((float) (d * Hi)));  // [Hi, n]
    ggml_tensor * keys = ggml_view_3d(c, ic, d, 1, s.n_kv, ic->nb[1], ic->nb[1], 0);
    if (s.attn == Attn::fused) {
        ggml_tensor * src[] = { ggml_cont(c, q), iq, ggml_view_2d(c, ic, d, s.n_kv, ic->nb[1], 0), kc, vc, g.qsa, iw, hkc, hvc };
        const int64_t size = far ? GGML_FUSED_QSA_FAR_SIZE(D, H, n, s.n_kv, K, d, Hi, (int64_t) kc->nb[1], (int64_t) vc->nb[1]) : GGML_FUSED_QSA_SIZE(D, H, n, s.n_kv, K, 1, d, Hi);
        ggml_tensor * o = ggml_custom_4d(c, GGML_TYPE_F32, size, 1, 1, 1, src, far ? 9 : 7, ggml_fused_cpu_stub, 1, &fdesc_[GGML_FUSED_QSA]);
        return ggml_mul_mat(c, L.wo, ggml_view_2d(c, o, D * H, n, sizeof(float) * D * H, 0));
    }
    if (s.attn == Attn::gather) {  // a few tokens: attention over copies of their selected rows
        ggml_tensor * sc  = ggml_lightning_indexer(c, iq, keys, iw, g.mask);
        ggml_tensor * top = ggml_reshape_1d(c, ggml_cont(c, ggml_top_k(c, sc, (int) K)), K * n);
        auto          sel = [&](ggml_tensor * t) {
            ggml_tensor * r = ggml_get_rows(c, ggml_view_2d(c, t, D, s.n_kv, t->nb[1], 0), top);
            return ggml_reshape_4d(c, ggml_cast(c, r, GGML_TYPE_F16), D, K, 1, n);
        };
        ggml_tensor * a = ggml_flash_attn_ext(c, ggml_view_4d(c, q, D, 1, H, n, q->nb[1], q->nb[1], q->nb[2], 0), sel(kc), sel(vc), nullptr, scale, 0.0f, 0.0f);
        return ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, a, D * H, n));
    }
    // a prompt batch, in chunks that keep [n_kv, chunk] tensors small
    const int64_t step = std::clamp<int64_t>(kChunk / s.n_kv, 1, n);
    ggml_tensor * out  = nullptr;
    for (int64_t t = 0; t < n; t += step) {
        const int64_t m    = std::min(step, n - t);
        ggml_tensor * mask = ggml_view_2d(c, g.tri, n, m, g.tri->nb[1], (size_t) t * g.tri->nb[1]);
        if (s.n_kv > n) mask = ggml_concat(c, ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, s.n_kv - n, m), 0.0f), mask, 0);
        ggml_tensor * m16 = ggml_cast(c, mask, GGML_TYPE_F16);
        ggml_tensor * sc  = ggml_lightning_indexer(c, ggml_view_3d(c, iq, d, Hi, m, iq->nb[1], iq->nb[2], (size_t) t * iq->nb[2]), keys,
                                                   ggml_view_2d(c, iw, Hi, m, iw->nb[1], (size_t) t * iw->nb[1]), m16);
        ggml_tensor * top = ggml_cont(c, ggml_top_k(c, sc, (int) K));
        ggml_tensor * sel = ggml_set_rows(c, ggml_fill(c, ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, s.n_kv, m), -INFINITY),
                                          ggml_fill(c, ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, K, m), 0.0f), ggml_reshape_3d(c, top, K, m, 1));
        ggml_tensor * fm  = ggml_cast(c, ggml_add(c, ggml_reshape_2d(c, sel, s.n_kv, m), mask), GGML_TYPE_F16);
        ggml_tensor * qc  = ggml_view_3d(c, q, D, H, m, q->nb[1], q->nb[2], (size_t) t * q->nb[2]);
        ggml_tensor * a   = ggml_flash_attn_ext(c, ggml_permute(c, qc, 0, 2, 1, 3), all(kc), all(vc), fm, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(a, (int32_t) K);
        a   = ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, a, D * H, m));
        out = out ? ggml_concat(c, out, a, 1) : a;
        ggml_build_forward_expand(g.gf, out);
    }
    return out;
}

ggml_tensor * NemoChonk::moe(Graph & g, int64_t il, ggml_tensor * x, ggml_tensor * routed, int n, ggml_tensor ** experts) {
    ggml_context *         c = g.ctx;
    const auto &           h = hp_;
    const NemoChonkLayer & L = layers_[(size_t) il];
    const int64_t          K = h.n_expert_used;
    ggml_tensor * lg    = ggml_mul_mat(c, L.gate_inp, routed);
    ggml_tensor * lat   = ggml_reshape_3d(c, ggml_mul_mat(c, L.lat_down, routed), h.latent, 1, n);
    if (fuse_now_) {
        ggml_tensor * rt  = fuse(c, GGML_FUSED_NC_ROUTE, GGML_TYPE_I32, 2 * K, n, 1, { lg, L.probs_b });
        ggml_tensor * ids = ggml_view_2d(c, rt, K, n, rt->nb[1], 0);
        ggml_tensor * e   = ggml_mul_mat_id(c, L.down_exps, act(c, ggml_mul_mat_id(c, L.up_exps, lat, ids)), ids);
        *experts = ggml_mul_mat(c, L.lat_up, fuse(c, GGML_FUSED_NC_SUM, GGML_TYPE_F32, h.latent, n, 1, { e, rt, L.routed_norm }));
        return ggml_mul_mat(c, L.down_sh, act(c, ggml_mul_mat(c, L.up_sh, x)));
    }
    ggml_tensor * probs = ggml_sigmoid(c, lg);
    ggml_tensor * ids   = ggml_argsort_top_k(c, ggml_add(c, h.bias_on_logits ? lg : probs, L.probs_b), (int) K);  // [K, n]
    ggml_tensor * w     = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, h.n_expert, n), ids), K, n);
    if (h.expert_norm) w = ggml_div(c, w, ggml_clamp(c, ggml_sum_rows(c, w), 6.103515625e-5f, INFINITY));
    w = ggml_scale(c, w, h.expert_scale);

    ggml_tensor * e   = ggml_mul_mat_id(c, L.down_exps, act(c, ggml_mul_mat_id(c, L.up_exps, lat, ids)), ids);  // [latent, K, n]
    e                 = ggml_mul(c, e, ggml_reshape_3d(c, w, 1, K, n));
    e                 = ggml_sum_rows(c, ggml_cont(c, ggml_permute(c, e, 1, 0, 2, 3)));
    *experts          = ggml_mul_mat(c, L.lat_up, rms(c, ggml_reshape_2d(c, e, h.latent, n), L.routed_norm));
    return ggml_mul_mat(c, L.down_sh, act(c, ggml_mul_mat(c, L.up_sh, x)));
}

ggml_tensor * NemoChonk::mtp_in(Graph & g, ggml_tensor * e, ggml_tensor * h) {
    return ggml_mul_mat(g.ctx, eh_, ggml_concat(g.ctx, rms(g.ctx, e, enorm_), rms(g.ctx, h, hnorm_), 0));
}

// ---- evaluation ----------------------------------------------------------------------------------------------------

bool NemoChonk::embed(const int32_t * tokens, int n, std::vector<float> & out) const {
    const int64_t ne = hp_.n_embd;
    out.resize((size_t) (ne * n));
    const auto *    base = (const uint8_t *) file_.data(tok_embd_);
    const ggml_to_float_t f = ggml_get_type_traits(tok_embd_->type)->to_float;
    for (int i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= hp_.n_vocab) return false;
        const uint8_t * row = base + (size_t) tokens[i] * tok_embd_->nb[1];
        float *         o   = out.data() + (size_t) (ne * i);
        if (tok_embd_->type == GGML_TYPE_F32) std::memcpy(o, row, (size_t) ne * sizeof(float));
        else f(row, o, ne);
    }
    return true;
}

bool NemoChonk::run(Graph & g, std::string & err) {
    if (ggml_gallocr_alloc_graph(alloc_, g.gf)) return true;
    err = "cannot allocate the compute graph";
    return false;
}

bool NemoChonk::forward(const int32_t * tokens, int n, float * logits, bool last, std::string & err) {
    const auto & h = hp_;
    if (n <= 0 || n_past_ + n > n_ctx_) {
        err = "eval: context full (" + std::to_string(n_ctx_) + " tokens)";
        return false;
    }
    if (!reclaim(err)) return false;
    if (split_ && n > pad_) {
        err = "eval: batch above " + std::to_string(pad_);
        return false;
    }
    std::vector<float> emb;
    if (plan_) {
    } else if (embd_in_) {
        emb.assign(embd_in_, embd_in_ + (size_t) n * (size_t) h.n_embd);
    } else if (!embed(tokens, n, emb)) {
        err = "eval: token id out of range";
        return false;
    }
    using clk = std::chrono::steady_clock;
    const auto  t0 = clk::now();
    const Shape s  = shape(n);
    Graph       g;
    ggml_context * c = g.ctx = graph_ctx(n > kRecMax ? 0 : n + (record_ ? 100 : 0) + (s.far ? 1000 : 0));
    g.gf   = ggml_new_graph_custom(c, kGraphSize, false);
    g.embd = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, n);
    ggml_set_input(g.embd);
    new_inputs(g, s);
    if (mtp_ && n_past_ + n > ring_) ggml_set_input(g.mrows = ggml_new_tensor_1d(c, GGML_TYPE_I64, n));

    fuse_now_         = fused_ && n <= fuse_max_;
    const int64_t N   = h.n_embd * n, ne = h.n_embd;
    ggml_tensor * out = nullptr;
    if (fuse_now_) {
        ggml_tensor * res = nullptr, * cur = nullptr, * routed = nullptr;
        // the outputs u + u2 into the streams, then the next block's reads
        auto step = [&](ggml_tensor * u, ggml_tensor * u2, ggml_tensor * mix, ggml_tensor * w, ggml_tensor * ra, ggml_tensor * na, ggml_tensor * rb, ggml_tensor * nb) {
            ggml_tensor * t = fuse(c, GGML_FUSED_NC_STEP, GGML_TYPE_F32, (rb ? 5 : 4) * ne, n, 1, { res ? res : g.embd, u, u2, mix, w, ra, na, rb, nb });
            const size_t  f = sizeof(float);
            res    = ggml_view_2d(c, t, 3 * ne, n, 3 * ne * f, 0);
            cur    = ggml_view_2d(c, t, ne, n, ne * f, 3 * N * f);
            routed = rb ? ggml_view_2d(c, t, ne, n, ne * f, 4 * N * f) : routed;
        };
        step(nullptr, nullptr, nullptr, nullptr, layers_[0].hca_read, layers_[0].attn_norm, layers_[0].hcm_read, layers_[0].pre_exp_norm);
        for (int64_t il = 0; il < h.n_layer; il++) {
            const NemoChonkLayer & L  = layers_[(size_t) il];
            const bool             end = il + 1 == h.n_layer;
            const NemoChonkLayer * X  = end ? nullptr : &layers_[(size_t) il + 1];
            ggml_tensor * na = end ? head_read_ : X->hca_read, * nn = end ? out_norm_ : X->attn_norm;
            ggml_tensor * nb = end ? nullptr : X->hcm_read, * nm = end ? nullptr : X->pre_exp_norm;
            ggml_tensor * rt = L.hcm_read ? routed : nullptr;
            ggml_tensor * u  = h.recurrent[(size_t) il] ? gdn(g, il, cur, n) : attn(g, s, il, cur, false);
            if (!L.ffn_norm) {
                step(u, nullptr, L.hca_mix, L.hca_write, na, nn, nb, nm);
                continue;
            }
            step(u, nullptr, L.hca_mix, L.hca_write, L.hcf_read, L.ffn_norm, nullptr, nullptr);
            ggml_tensor * u2 = nullptr;
            u = rt ? moe(g, il, cur, rt, n, &u2) : ggml_mul_mat(c, L.down, act(c, ggml_mul_mat(c, L.up, cur)));
            step(u, u2, L.hcf_mix, L.hcf_write, na, nn, nb, nm);
        }
        out = cur;
    } else {
        ggml_tensor * res = ggml_repeat_4d(c, ggml_reshape_2d(c, g.embd, 1, N), h.hc, N, 1, 1);  // [streams, n_embd * n]
        auto read  = [&](ggml_tensor * w, ggml_tensor * norm) { return rms(c, ggml_reshape_2d(c, ggml_mul_mat(c, w, res), ne, n), norm); };
        auto write = [&](ggml_tensor * mix, ggml_tensor * w, ggml_tensor * u) {
            res = ggml_add(c, ggml_mul_mat(c, mix, res), ggml_mul_mat(c, ggml_reshape_2d(c, w, 1, h.hc), ggml_reshape_2d(c, u, 1, N)));
        };
        for (int64_t il = 0; il < h.n_layer; il++) {
            const NemoChonkLayer & L = layers_[(size_t) il];
            ggml_tensor * cur    = read(L.hca_read, L.attn_norm);
            ggml_tensor * routed = L.hcm_read ? read(L.hcm_read, L.pre_exp_norm) : nullptr;  // the router reads before the mixer writes
            write(L.hca_mix, L.hca_write, h.recurrent[(size_t) il] ? gdn(g, il, cur, n) : attn(g, s, il, cur, false));
            if (!L.ffn_norm) continue;
            cur = read(L.hcf_read, L.ffn_norm);
            ggml_tensor * u2 = nullptr;
            ggml_tensor * u  = routed ? moe(g, il, cur, routed, n, &u2) : ggml_mul_mat(c, L.down, act(c, ggml_mul_mat(c, L.up, cur)));
            write(L.hcf_mix, L.hcf_write, u2 ? ggml_add(c, u, u2) : u);
        }
        out = read(head_read_, out_norm_);
    }
    if (logits) {
        g.logits = ggml_mul_mat(c, output_, last ? ggml_view_2d(c, out, h.n_embd, 1, out->nb[1], (size_t) (n - 1) * out->nb[1]) : out);
        ggml_set_output(g.logits);
        ggml_build_forward_expand(g.gf, g.logits);
    }
    if (mtp_) {  // the MTP block's KV rows for these tokens: each reads the trunk's output one position back
        ggml_tensor * prev = n > 1 ? ggml_concat(c, h_last_, ggml_view_2d(c, out, h.n_embd, n - 1, out->nb[1], 0), 1) : ggml_cont(c, h_last_);
        attn(g, s, h.n_layer, rms(c, mtp_in(g, g.embd, prev), layers_[(size_t) h.n_layer].attn_norm), true);
        ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_2d(c, out, h.n_embd, 1, out->nb[1], (size_t) (n - 1) * out->nb[1]), h_last_));
        if (record_) ggml_build_forward_expand(g.gf, ggml_cpy(c, out, ggml_view_2d(c, h_rec_, h.n_embd, n, h_rec_->nb[1], 0)));
    } else {
        ggml_build_forward_expand(g.gf, out);
    }
    if (plan_) {
        const bool fits = ggml_gallocr_reserve(alloc_, g.gf);
        ggml_free(c);
        return fits;
    }
    const auto t1 = clk::now();
    bool       ok = run(g, err);
    const auto t2 = clk::now();
    if (ok) {
        ggml_backend_tensor_set(g.embd, emb.data(), 0, ggml_nbytes(g.embd));
        set_inputs(g, s);
    }
    const auto t3 = clk::now();
    if (ok && ggml_backend_graph_compute(be_, g.gf) != GGML_STATUS_SUCCESS) {
        err = "eval: graph compute failed";
        ok  = false;
    }
    if (ok && logits) ggml_backend_tensor_get(g.logits, logits, 0, ggml_nbytes(g.logits));
    static const bool prof = std::getenv("E8_EVAL_PROF") != nullptr;
    if (prof) {
        auto ms = [](clk::time_point a, clk::time_point b) { return 1e3 * std::chrono::duration<double>(b - a).count(); };
        fprintf(stderr, "eval n=%d kv=%d mode=%d: build %.2f alloc %.2f inputs %.2f compute %.2f ms, %d nodes, %.0f MB\n", n, s.n_kv, (int) s.attn, ms(t0, t1), ms(t1, t2),
                ms(t2, t3), ms(t3, clk::now()), ggml_graph_n_nodes(g.gf), ggml_gallocr_get_buffer_size(alloc_, 0) / 1e6);
    }
    ggml_free(c);
    if (ok) n_past_ += n;
    return ok;
}

bool NemoChonk::eval(const int32_t * tokens, int n, float * logits, std::string & err) { return forward(tokens, n, logits, false, err); }

bool NemoChonk::eval_last(const int32_t * tokens, int n, float * logits, std::string & err) { return forward(tokens, n, logits, true, err); }

bool NemoChonk::prefill(const int32_t * tokens, int n, float * logits, std::string & err) {
    for (int i = 0; i < n;) {
        const int m = std::min(n - i, std::max(1, opt_.n_ubatch));
        if (!forward(tokens + i, m, i + m == n ? logits : nullptr, true, err)) return false;
        i += m;
    }
    return true;
}

bool NemoChonk::eval_image(const float * embd, const int32_t * pos, int n, std::string & err) {
    (void) pos;
    bool ok = true;
    for (int i = 0; ok && i < n;) {
        const int m = std::min(n - i, std::max(1, opt_.n_ubatch));
        embd_in_    = embd + (size_t) i * (size_t) hp_.n_embd;
        ok          = forward(nullptr, m, nullptr, true, err);
        i += m;
    }
    embd_in_ = nullptr;
    return ok;
}

// ---- MTP -----------------------------------------------------------------------------------------------------------

// one greedy draft: the token at `pos` and the output before it (null: the trunk's, h_last_)
bool NemoChonk::mtp_step(int32_t token, int pos, const float * hin, int32_t & next, float & p, float * h_out, std::string & err) {
    const auto &           h = hp_;
    const NemoChonkLayer & L = layers_[(size_t) h.n_layer];
    std::vector<float>     emb;
    if (!embed(&token, 1, emb)) {
        err = "MTP: token id out of range";
        return false;
    }
    if (!reclaim(err)) return false;
    const int saved = n_past_;
    n_past_         = pos;
    const Shape s   = shape(1, true);
    Graph       g;
    ggml_context * c = g.ctx = graph_ctx(hin ? 201 : 200);
    g.gf   = ggml_new_graph_custom(c, kGraphSize, false);
    g.embd = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, 1);
    ggml_set_input(g.embd);
    if (hin) ggml_set_input(g.h = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, 1));
    new_inputs(g, s);
    fuse_now_         = fused_;
    ggml_tensor * x   = mtp_in(g, g.embd, hin ? g.h : h_last_);
    ggml_tensor * r   = ggml_add(c, x, attn(g, s, h.n_layer, rms(c, x, L.attn_norm), false));
    ggml_tensor * cur = rms(c, r, L.ffn_norm);
    ggml_tensor * ex = nullptr;
    cur     = ggml_add(c, r, moe(g, h.n_layer, cur, L.pre_exp_norm ? rms(c, x, L.pre_exp_norm) : cur, 1, &ex));
    cur     = ggml_add(c, cur, ex);
    g.h_out = rms(c, cur, head_norm_);
    ggml_set_output(g.h_out);
    ggml_tensor * lg = ggml_mul_mat(c, ggml_view_2d(c, output_, h.n_embd, std::min(draft_vocab_, h.n_vocab), output_->nb[1], 0), g.h_out);
    g.am             = ggml_argmax(c, lg);
    g.pm             = ggml_get_rows(c, ggml_reshape_2d(c, ggml_soft_max(c, lg), 1, lg->ne[0]), g.am);
    ggml_set_output(g.am);
    ggml_set_output(g.pm);
    ggml_build_forward_expand(g.gf, g.am);
    ggml_build_forward_expand(g.gf, g.pm);
    bool ok = run(g, err);
    if (ok) {
        ggml_backend_tensor_set(g.embd, emb.data(), 0, ggml_nbytes(g.embd));
        if (hin) ggml_backend_tensor_set(g.h, hin, 0, ggml_nbytes(g.h));
        set_inputs(g, s);
        ok = ggml_backend_graph_compute(be_, g.gf) == GGML_STATUS_SUCCESS;
        if (!ok) err = "MTP: graph compute failed";
    }
    if (ok) {
        ggml_backend_tensor_get(g.am, &next, 0, sizeof next);
        ggml_backend_tensor_get(g.pm, &p, 0, sizeof p);
        if (h_out) ggml_backend_tensor_get(g.h_out, h_out, 0, ggml_nbytes(g.h_out));
    }
    ggml_free(c);
    n_past_ = saved;
    return ok;
}

bool NemoChonk::mtp_draft(int32_t next, int k, std::vector<int32_t> & drafts, std::string & err) {
    drafts.clear();
    if (!mtp_ || k <= 0 || n_past_ < 1 || n_past_ + k + 1 >= n_ctx_) return true;
    if (const char * e = std::getenv("E8_NEMO_DRAFT_VOCAB")) draft_vocab_ = std::max(1, std::atoi(e));
    if (const char * e = std::getenv("E8_NEMO_DRAFT_CUT")) draft_cut_ = (float) std::atof(e);
    std::vector<float> h((size_t) hp_.n_embd);
    int32_t            tok = next;
    for (int i = 0; i < k; i++) {
        int32_t d = 0;
        float   p = 0.0f;
        if (!mtp_step(tok, n_past_ + i, i ? h.data() : nullptr, d, p, i + 1 < k ? h.data() : nullptr, err)) return false;
        if (p < draft_cut_) break;
        drafts.push_back(tok = d);
    }
    return true;
}

bool NemoChonk::verify(const int32_t * tokens, int n, float * logits, std::string & err) {
    if (n < 1 || n > kRecMax) {
        err = "verify: batch above " + std::to_string(kRecMax);
        return false;
    }
    for (size_t l = 0; l < conv_.size(); l++) {
        if (!conv_[l]) continue;
        copy(conv_[l], conv_sp_[l]);
        copy(ssm_[l], ssm_sp_[l]);
    }
    sp_n_         = n_past_;
    record_       = true;
    const bool ok = forward(tokens, n, logits, false, err);
    record_       = false;
    rec_n_        = ok ? n : 0;
    return ok;
}

bool NemoChonk::commit(int keep, std::string & err) {
    if (rec_n_ <= 0 || keep < 1 || keep > rec_n_) {
        err = "commit: no verify to keep from";
        return false;
    }
    const bool all = keep == rec_n_;
    rec_n_         = 0;
    if (all) return true;
    for (size_t l = 0; l < conv_.size(); l++) {
        if (!conv_[l]) continue;
        copy(conv_sp_[l], conv_[l]);
        copy(ssm_sp_[l], ssm_[l]);
    }
    // the kept tokens again, through the recurrences only
    Graph g;
    ggml_context * c = g.ctx = graph_ctx(300 + keep);
    g.gf = ggml_new_graph_custom(c, kGraphSize, false);
    fuse_now_ = fused_ && keep <= fuse_max_;
    auto rows = [&](ggml_tensor * t) { return ggml_view_2d(c, t, t->ne[0], keep, t->nb[1], 0); };
    for (size_t l = 0; l < conv_.size(); l++) {
        if (conv_[l]) ggml_build_forward_expand(g.gf, gdn_core(g, (int64_t) l, rows(rec_[l]), keep));
    }
    if (mtp_) ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_2d(c, h_rec_, hp_.n_embd, 1, h_rec_->nb[1], (size_t) (keep - 1) * h_rec_->nb[1]), h_last_));
    bool ok = run(g, err);
    if (ok && ggml_backend_graph_compute(be_, g.gf) != GGML_STATUS_SUCCESS) {
        err = "commit: replay failed";
        ok  = false;
    }
    ggml_free(c);
    n_past_ = sp_n_ + keep;
    return ok;
}

} // namespace e8::model
