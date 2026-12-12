// DFlash2 drafting for qwen4exp: a small block drafter (its own *DFlash*.gguf beside the model, llama.cpp's `dflash`
// architecture) that proposes up to block_size - 1 tokens in one pass.
//
// It attends to keys and values made from the trunk's own features: what the attention hyper-connection mixer of five
// layers hands to the token mixer, projected to one vector per position. Those values are part of every trunk graph, so
// encode() adds them to a ring of the last positions as the tokens go by; only the block itself runs per draft. The
// ring is written for every evaluated token, so rejected drafts leave rows that the next evaluation overwrites.

#include "model/qwen4exp.h"

#include "util/path.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

namespace e8::model {

bool Qwen4Exp::load_dflash(const std::string & model_path, std::string & err) {
    std::string path;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(e8::u8path(model_path).parent_path(), ec)) {
        std::string n = e.path().filename().string(), l = n;
        std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        if (l.size() > 5 && l.compare(l.size() - 5, 5, ".gguf") == 0 && l.find("dflash") != std::string::npos) path = e.path().string();
    }
    if (path.empty()) {
        err = "no *DFlash*.gguf next to the model";
        return false;
    }
    if (!df_.file.open(path, err)) return false;
    const GgufFile & f = df_.file.meta();
    const auto &     h = hp_;
    auto             k = [](const char * s) { return std::string("dflash.") + s; };
    df_.block          = (int) f.i64(k("block_size"), 0);
    df_.window         = (int) f.i64(k("attention.sliding_window"), 0);
    df_.n_head         = f.i64(k("attention.head_count"), 0);
    df_.n_kv_head      = f.i64(k("attention.head_count_kv"), df_.n_head);
    df_.head_dim       = f.i64(k("attention.key_length"), 0);
    df_.top_k          = (int) f.i64(k("selector_top_k"), 0);
    df_.rank           = f.i64(k("selector_rank"), 0);
    df_.group          = (int) f.i64(k("conv_group_size"), 0);
    df_.eps            = f.f32(k("attention.layer_norm_rms_epsilon"), 1e-6f);
    df_.rope_base      = f.f32(k("rope.freq_base"), 1e7f);
    df_.causal         = f.b(k("attention.causal"), false);
    df_.mask_id        = (int32_t) f.i64("tokenizer.ggml.mask_token_id", -1);
    df_.taps           = f.i64_arr(k("target_layers"));  // the features are these layers' inputs
    const int64_t nl   = f.i64(k("block_count"), 0);
    if (f.arch() != "dflash" || f.i64(k("embedding_length"), 0) != h.n_embd || nl < 1 || df_.block < 2 || df_.block > kRecMax ||
        df_.window < 64 || df_.n_head < 1 || df_.head_dim < 32 || df_.top_k != 16 || df_.rank < 1 || df_.group < 1 || df_.mask_id < 0 ||
        f.i64(k("conv_kernel_size"), 0) != 2 || df_.taps.empty() || f.f32(k("logit_scale"), 1.0f) != 1.0f) {
        err = path + " is not a DFlash2 drafter this engine runs with this model";
        return false;
    }
    for (const int64_t t : df_.taps) {
        if (t < 0 || t >= h.n_layer) {
            err = "the drafter wants a layer the model does not have";
            return false;
        }
    }
    // the window, the block, and room for a batch written past it
    df_.ring = (df_.window + std::max(opt_.n_ubatch, 512) + 63) / 64 * 64;

    ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (nl * 24 + 16), nullptr, true };
    df_.ctx             = ggml_init(ip);
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> up;
    bool missing = false;
    auto mk = [&](const std::string & name) -> ggml_tensor * {
        const ggml_tensor * m = df_.file.tensor(name);
        if (!m) {
            if (!missing) err = "DFlash tensor missing: " + name;
            missing = true;
            return nullptr;
        }
        ggml_tensor * t = ggml_dup_tensor(df_.ctx, m);
        ggml_set_name(t, ("df." + name).c_str());
        up.emplace_back(t, m);
        return t;
    };
    df_.fc    = mk("fc.weight");
    df_.enorm = mk("enc.output_norm.weight");
    df_.norm  = mk("output_norm.weight");
    df_.sel_h = mk("selector_hidden.weight");
    for (int64_t i = 0; i < nl; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        DflashLayer       L;
        L.an  = mk(p + "attn_norm.weight");
        L.q   = mk(p + "attn_q.weight");
        L.k   = mk(p + "attn_k.weight");
        L.v   = mk(p + "attn_v.weight");
        L.o   = mk(p + "attn_output.weight");
        L.qn  = mk(p + "attn_q_norm.weight");
        L.kn  = mk(p + "attn_k_norm.weight");
        L.acb = mk(p + "attn_conv_base");
        L.acp = mk(p + "attn_conv_proj.weight");
        L.fn  = mk(p + "ffn_norm.weight");
        L.gate = mk(p + "ffn_gate.weight");
        L.up   = mk(p + "ffn_up.weight");
        L.down = mk(p + "ffn_down.weight");
        L.fcb  = mk(p + "ffn_conv_base");
        L.fcp  = mk(p + "ffn_conv_proj.weight");
        df_.layers.push_back(L);
    }
    const ggml_tensor * pt = df_.file.tensor("selector_predecessor.weight"), * st = df_.file.tensor("selector_successor.weight");
    if (!missing && (!pt || !st || pt->ne[0] != df_.rank || pt->ne[1] != h.n_vocab || !ggml_are_same_shape(pt, st))) {
        err     = "DFlash selector tables missing or of the wrong size";
        missing = true;
    }
    if (missing) return false;
    for (int64_t i = 0; i < nl; i++) {  // the active slot's ring; the block's own rows follow it
        df_k_.push_back(ggml_new_tensor_2d(df_.ctx, GGML_TYPE_F16, df_.head_dim * df_.n_kv_head, df_.ring + df_.block));
        df_v_.push_back(ggml_new_tensor_2d(df_.ctx, GGML_TYPE_F16, df_.head_dim * df_.n_kv_head, df_.ring + df_.block));
    }
    df_.buf = ggml_backend_alloc_ctx_tensors_from_buft(df_.ctx, ggml_backend_get_default_buffer_type(gpu_));
    if (!df_.buf) {
        err = "not enough VRAM for the drafter";
        return false;
    }
    ggml_backend_buffer_clear(df_.buf, 0);
    for (auto & [t, m] : up) ggml_backend_tensor_set(t, df_.file.data(m), 0, ggml_nbytes(t));
    // the selector's tables are read a few rows at a time on the host: in memory, never waiting for the disk
    auto table = [&](const ggml_tensor * t, std::vector<uint8_t> & out) {
        const uint8_t * d = (const uint8_t *) df_.file.data(t);
        out.assign(d, d + ggml_nbytes(t));
    };
    table(pt, df_.pred);
    table(st, df_.succ);
    df_.sel_type = pt->type;
    if (st->type != pt->type) {
        err = "DFlash selector tables of different types";
        return false;
    }
    for (int side = 0; side < 2; side++) {
        df_.conv_desc[side] = { GGML_FUSED_MAGIC, GGML_FUSED_DF_CONV, side, df_.group, 0, 0, 0.0f };
    }
    df_.top_desc = { GGML_FUSED_MAGIC, GGML_FUSED_TOP16, 0, df_.top_k, 0, 0, 0.0f };
    df_.on       = true;
    fprintf(stderr, "DFlash: %s, %.2f GB in VRAM, blocks of %d\n", e8::u8path(path).filename().string().c_str(),
            ggml_backend_buffer_get_size(df_.buf) / 1e9, df_.block);
    return true;
}

ggml_tensor * Qwen4Exp::df_rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * norm, ggml_tensor * pos) const {
    return ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, x, df_.eps), norm), pos, nullptr, (int) df_.head_dim, GGML_ROPE_TYPE_NEOX,
                         0, df_.rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
}

// this batch's rows of the ring, from the features its graph computes
void Qwen4Exp::dflash_encode(ggml_context * ctx, ggml_cgraph * gf, int n, Inputs & in) {
    in.dfrow = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
    in.dfpos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_set_input(in.dfrow);
    ggml_set_input(in.dfpos);
    ggml_tensor * x = df_.feat[0];
    for (size_t i = 1; i < df_.feat.size(); i++) x = ggml_concat(ctx, x, df_.feat[i], 0);
    x                 = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_mul_mat(ctx, df_.fc, x), df_.eps), df_.enorm);
    const int64_t row = df_.head_dim * df_.n_kv_head;
    for (size_t l = 0; l < df_.layers.size(); l++) {
        const DflashLayer & L = df_.layers[l];
        ggml_tensor * k = df_rope(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.k, x), df_.head_dim, df_.n_kv_head, n), L.kn, in.dfpos);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, df_k_[l], ggml_reshape_2d(ctx, k, row, n), in.dfrow));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, df_v_[l], ggml_mul_mat(ctx, L.v, x), in.dfrow));
    }
}

void Qwen4Exp::dflash_inputs(const Inputs & in, int n) {
    std::vector<int64_t> r((size_t) n);
    std::vector<int32_t> p((size_t) n);
    for (int i = 0; i < n; i++) {
        p[(size_t) i] = n_past_ + i;
        r[(size_t) i] = (n_past_ + i) % df_.ring;
    }
    ggml_backend_tensor_set(in.dfrow, r.data(), 0, r.size() * sizeof(int64_t));
    ggml_backend_tensor_set(in.dfpos, p.data(), 0, p.size() * sizeof(int32_t));
}

// n rows from position p were just written
void Qwen4Exp::dflash_wrote(int p, int n) {
    if (p > df_hi_ || p < df_lo_) df_lo_ = p;
    df_hi_ = p + n;
    df_lo_ = std::max(df_lo_, df_hi_ - df_.ring);
}

bool Qwen4Exp::dflash_ready() const {
    // rows for the positions right before the next token, and enough of them to draft from
    return df_.on && df_hi_ >= n_past_ && n_past_ - df_lo_ >= 16 && n_past_ + df_.block + 1 < n_ctx_;
}

bool Qwen4Exp::dflash_draft(int32_t next, int k, float cut, std::vector<int32_t> & drafts, std::string & err) {
    drafts.clear();
    if (!dflash_ready() || k <= 0) return true;
    // the MTP block's rows stay current in batches, or its residuals would pile up on the host
    if ((int64_t) mtp_h_.size() / (hp_.hc * hp_.n_embd) > 256 && !mtp_fill(n_past_, err)) return false;
    const int            B = df_.block;
    const int64_t        ne = hp_.n_embd, hd = df_.head_dim, row = hd * df_.n_kv_head, rows = df_.ring + B;
    std::vector<int32_t> toks((size_t) B, df_.mask_id);
    toks[0] = next;
    std::vector<float> e;
    if (!embed_rows(toks.data(), B, e)) {
        err = "DFlash: token id out of range";
        return false;
    }
    if (ple_table_) {
        std::vector<int64_t> want;
        ple_want(&next, 1, want, true);  // the check's table reads start now
    }

    ggml_init_params ip  = { graph_meta_.size(), graph_meta_.data(), true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_cgraph *    gf  = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor * embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, B), * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows, B);
    for (ggml_tensor * t : { embd, pos, mask }) ggml_set_input(t);
    auto conv = [&](int side, ggml_tensor * x, ggml_tensor * dyn, ggml_tensor * base, ggml_tensor * add) {
        ggml_tensor * a[4] = { x, dyn, base, add };
        return ggml_custom_4d(ctx, GGML_TYPE_F32, ne, B, 1, 1, a, add ? 4 : 3, ggml_fused_cpu_stub, 1, &df_.conv_desc[side]);
    };
    auto norm = [&](ggml_tensor * x, ggml_tensor * w) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, df_.eps), w); };
    ggml_tensor * x = embd;
    for (size_t l = 0; l < df_.layers.size(); l++) {
        const DflashLayer & L = df_.layers[l];
        ggml_tensor * xn  = norm(x, L.an);
        ggml_tensor * dyn = ggml_mul_mat(ctx, L.acp, xn);
        ggml_tensor * b   = conv(0, xn, dyn, L.acb, nullptr);
        ggml_tensor * q   = df_rope(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.q, b), hd, df_.n_head, B), L.qn, pos);
        ggml_tensor * kb  = df_rope(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.k, b), hd, df_.n_kv_head, B), L.kn, pos);
        ggml_tensor * vb  = ggml_mul_mat(ctx, L.v, b);
        ggml_tensor * kc = df_k_[l], * vc = df_v_[l];
        const size_t  o = (size_t) df_.ring * kc->nb[1];
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, kb, row, B), ggml_view_2d(ctx, kc, row, B, kc->nb[1], o)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, vb, ggml_view_2d(ctx, vc, row, B, vc->nb[1], o)));
        ggml_tensor * K = ggml_view_3d(ctx, kc, hd, df_.n_kv_head, rows, ggml_row_size(kc->type, hd), kc->nb[1], 0);
        ggml_tensor * V = ggml_view_3d(ctx, vc, hd, df_.n_kv_head, rows, ggml_row_size(vc->type, hd), vc->nb[1], 0);
        ggml_tensor * a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, K, 0, 2, 1, 3),
                                              ggml_permute(ctx, V, 0, 2, 1, 3), mask, 1.0f / sqrtf((float) hd), 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        a  = ggml_mul_mat(ctx, L.o, ggml_reshape_2d(ctx, a, hd * df_.n_head, B));
        x  = conv(1, a, dyn, L.acb, x);
        xn = norm(x, L.fn);
        dyn = ggml_mul_mat(ctx, L.fcp, xn);
        b   = conv(0, xn, dyn, L.fcb, nullptr);
        b   = ggml_mul_mat(ctx, L.down, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, L.gate, b), ggml_mul_mat(ctx, L.up, b)));
        x   = conv(1, b, dyn, L.fcb, x);
    }
    // slots 1 .. B-1 predict; the 16 best tokens of each, and the selector's view of the slot
    const int     m  = B - 1;
    ggml_tensor * xf = norm(ggml_view_2d(ctx, x, ne, m, x->nb[1], x->nb[1]), df_.norm);
    ggml_tensor * lg = ggml_mul_mat(ctx, output_, xf);
    ggml_tensor * ta[1] = { lg };
    ggml_tensor * top   = ggml_custom_4d(ctx, GGML_TYPE_I32, (int64_t) m * 2 * df_.top_k * (1 + GGML_FUSED_TOP16_CHUNKS(lg->ne[0])), 1, 1, 1, ta, 1,
                                         ggml_fused_cpu_stub, 1, &df_.top_desc);
    ggml_tensor * hs = ggml_mul_mat(ctx, df_.sel_h, xf);
    ggml_set_output(top);
    ggml_set_output(hs);
    ggml_build_forward_expand(gf, top);
    ggml_build_forward_expand(gf, hs);

    ggml_backend_sched_reset(sched_);
    bool ok = ggml_backend_sched_alloc_graph(sched_, gf);
    if (ok) {
        std::vector<int32_t> pp((size_t) B);
        for (int i = 0; i < B; i++) pp[(size_t) i] = n_past_ + i;
        std::vector<ggml_fp16_t> mk((size_t) (rows * B), ggml_fp32_to_fp16(-INFINITY));
        const ggml_fp16_t        zero = ggml_fp32_to_fp16(0.0f);
        const int                lo   = std::max(df_lo_, n_past_ + B - df_.window);
        for (int p = lo; p < n_past_; p++) mk[(size_t) (p % df_.ring)] = zero;
        for (int i = 1; i < B; i++) std::copy(mk.begin(), mk.begin() + df_.ring, mk.begin() + (ptrdiff_t) (i * rows));
        for (int i = 0; i < B; i++) {
            for (int j = 0; j < B; j++) {
                if (!df_.causal || j <= i) mk[(size_t) (i * rows + df_.ring + j)] = zero;
            }
        }
        ggml_backend_tensor_set(embd, e.data(), 0, ggml_nbytes(embd));
        ggml_backend_tensor_set(pos, pp.data(), 0, ggml_nbytes(pos));
        ggml_backend_tensor_set(mask, mk.data(), 0, ggml_nbytes(mask));
        ok = ggml_backend_sched_graph_compute(sched_, gf) == GGML_STATUS_SUCCESS;
    }
    const int            K = df_.top_k;
    const int64_t        R = df_.rank;
    std::vector<int32_t> tk((size_t) (m * 2 * K));
    std::vector<float>   h((size_t) (m * R));
    if (ok) {
        ggml_backend_tensor_get(top, tk.data(), 0, tk.size() * sizeof(int32_t));
        ggml_backend_tensor_get(hs, h.data(), 0, h.size() * sizeof(float));
    }
    ggml_free(ctx);
    if (!ok) {
        err = "DFlash: graph compute failed";
        return false;
    }
    // the path through the candidates: a slot's score is its logit plus how well the token follows the one before
    const auto *       tt = ggml_get_type_traits(df_.sel_type);
    const size_t       rs = ggml_row_size(df_.sel_type, R);
    std::vector<float> a((size_t) R), b((size_t) R);
    auto row_of = [&](const std::vector<uint8_t> & t, int32_t id, std::vector<float> & out) {
        const uint8_t * r = t.data() + rs * (size_t) id;
        if (df_.sel_type == GGML_TYPE_F32) std::memcpy(out.data(), r, rs);
        else tt->to_float(r, out.data(), R);
    };
    float   sure = 1.0f;
    int32_t prev = next;
    for (int i = 0; i < std::min(k, m); i++) {
        const int32_t * ids = tk.data() + (size_t) i * 2 * K;
        const float *   hi  = h.data() + (size_t) (i * R);
        row_of(df_.pred, prev, a);
        for (int64_t j = 0; j < R; j++) a[(size_t) j] *= hi[j];
        float sc[64], best = -INFINITY, sum = 0.0f;
        int   bi = 0;
        for (int c = 0; c < K; c++) {
            if (ids[c] < 0 || ids[c] >= hp_.n_vocab) {
                err = "DFlash: bad candidate";
                return false;
            }
            row_of(df_.succ, ids[c], b);
            float v;
            std::memcpy(&v, ids + K + c, sizeof v);
            for (int64_t j = 0; j < R; j++) v += a[(size_t) j] * b[(size_t) j];
            sc[c] = v;
            if (v > best) {
                best = v;
                bi   = c;
            }
        }
        for (int c = 0; c < K; c++) sum += std::exp(sc[c] - best);
        sure /= sum;
        if (sure < cut) break;  // checking a token costs more than it is likely to bring
        prev = ids[bi];
        drafts.push_back(prev);
    }
    return true;
}

} // namespace e8::model
