// DFlash2 block drafter (see dflash.h).

#include "model/dflash.h"

#include "util/path.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

namespace e8::model {

Dflash::~Dflash() {
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
}

bool Dflash::load(const std::string & model_path, int64_t n_embd, int64_t n_vocab, int64_t n_layer, int n_ubatch, ggml_backend_t gpu,
                  int n_rings, std::string & err) {
    std::string path;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(e8::u8path(model_path).parent_path(), ec)) {
        std::string n = e.path().filename().string(), l = n;
        std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        if (l.size() > 5 && l.compare(l.size() - 5, 5, ".gguf") == 0 && l.find("dflash") != std::string::npos) path = e.path().string();
    }
    if (const char * f = std::getenv("E8_DFLASH_FILE")) path = f;  // testing
    if (path.empty()) {
        err = "no *DFlash*.gguf next to the model";
        return false;
    }
    if (!file_.open(path, err)) return false;
    const GgufFile & f = file_.meta();
    auto             k = [](const char * s) { return std::string("dflash.") + s; };
    n_embd_            = n_embd;
    n_vocab_           = n_vocab;
    block_     = (int) f.i64(k("block_size"), 0);
    window_    = (int) f.i64(k("attention.sliding_window"), 0);
    n_head_    = f.i64(k("attention.head_count"), 0);
    n_kv_head_ = f.i64(k("attention.head_count_kv"), n_head_);
    head_dim_  = f.i64(k("attention.key_length"), 0);
    top_k_     = (int) f.i64(k("selector_top_k"), 0);
    rank_      = f.i64(k("selector_rank"), 0);
    group_     = (int) f.i64(k("conv_group_size"), 0);
    eps_       = f.f32(k("attention.layer_norm_rms_epsilon"), 1e-6f);
    rope_base_ = f.f32(k("rope.freq_base"), 1e7f);
    causal_    = f.b(k("attention.causal"), false);
    mask_id_   = (int32_t) f.i64("tokenizer.ggml.mask_token_id", -1);
    taps_      = f.i64_arr(k("target_layers"));  // the features are these layers' inputs
    const int64_t nl   = f.i64(k("block_count"), 0);
    if (f.arch() != "dflash" || f.i64(k("embedding_length"), 0) != n_embd || nl < 1 || block_ < 2 || block_ > 16 ||
        window_ < 64 || n_head_ < 1 || head_dim_ < 32 || top_k_ != 16 || rank_ < 1 || group_ < 1 || mask_id_ < 0 ||
        f.i64(k("conv_kernel_size"), 0) != 2 || taps_.empty() || f.f32(k("logit_scale"), 1.0f) != 1.0f) {
        err = path + " is not a DFlash2 drafter this engine runs with this model";
        return false;
    }
    for (const int64_t t : taps_) {
        if (t < 0 || t >= n_layer) {
            err = "the drafter wants a layer the model does not have";
            return false;
        }
    }
    // the window, the block, and room for a batch written past it
    ring_ = (window_ + std::max(n_ubatch, 512) + 63) / 64 * 64;

    ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (nl * (24 + 2 * n_rings) + 16), nullptr, true };
    ctx_             = ggml_init(ip);
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> up;
    bool missing = false;
    auto mk = [&](const std::string & name) -> ggml_tensor * {
        const ggml_tensor * m = file_.tensor(name);
        if (!m) {
            if (!missing) err = "DFlash tensor missing: " + name;
            missing = true;
            return nullptr;
        }
        ggml_tensor * t = ggml_dup_tensor(ctx_, m);
        ggml_set_name(t, ("df." + name).c_str());
        up.emplace_back(t, m);
        return t;
    };
    fc_    = mk("fc.weight");
    enorm_ = mk("enc.output_norm.weight");
    norm_  = mk("output_norm.weight");
    sel_h_ = mk("selector_hidden.weight");
    for (int64_t i = 0; i < nl; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer             L;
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
        layers_.push_back(L);
    }
    const ggml_tensor * pt = file_.tensor("selector_predecessor.weight"), * st = file_.tensor("selector_successor.weight");
    if (!missing && (!pt || !st || pt->ne[0] != rank_ || pt->ne[1] != n_vocab || !ggml_are_same_shape(pt, st))) {
        err     = "DFlash selector tables missing or of the wrong size";
        missing = true;
    }
    if (missing) return false;
    rings_.assign((size_t) n_rings, Ring{});
    for (Ring & r : rings_) {
        for (int64_t i = 0; i < nl; i++) {
            r.k.push_back(ggml_new_tensor_2d(ctx_, GGML_TYPE_F16, head_dim_ * n_kv_head_, ring_ + block_));
            r.v.push_back(ggml_new_tensor_2d(ctx_, GGML_TYPE_F16, head_dim_ * n_kv_head_, ring_ + block_));
        }
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_get_default_buffer_type(gpu));
    if (!buf_) {
        err = "not enough VRAM for the drafter";
        return false;
    }
    ggml_backend_buffer_clear(buf_, 0);
    for (auto & [t, m] : up) ggml_backend_tensor_set(t, file_.data(m), 0, ggml_nbytes(t));
    // the selector's tables are read a few rows at a time on the host: in memory, never waiting for the disk
    auto table = [&](const ggml_tensor * t, std::vector<uint8_t> & out) {
        const uint8_t * d = (const uint8_t *) file_.data(t);
        out.assign(d, d + ggml_nbytes(t));
    };
    table(pt, pred_);
    table(st, succ_);
    sel_type_ = pt->type;
    if (st->type != pt->type) {
        err = "DFlash selector tables of different types";
        return false;
    }
    for (int side = 0; side < 2; side++) {
        conv_desc_[side] = { GGML_FUSED_MAGIC, GGML_FUSED_DF_CONV, side, group_, 0, 0, 0.0f };
    }
    top_desc_ = { GGML_FUSED_MAGIC, GGML_FUSED_TOP16, 0, top_k_, 0, 0, 0.0f };
    on_       = true;
    fprintf(stderr, "DFlash: %s, %.2f GB in VRAM, blocks of %d\n", e8::u8path(path).filename().string().c_str(),
            ggml_backend_buffer_get_size(buf_) / 1e9, block_);
    return true;
}

ggml_tensor * Dflash::rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * norm, ggml_tensor * pos) const {
    return ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, x, eps_), norm), pos, nullptr, (int) head_dim_, GGML_ROPE_TYPE_NEOX,
                         0, rope_base_, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
}

void Dflash::tap(int64_t il, ggml_tensor * cur, ggml_context * ctx, ggml_cgraph * gf, int n, const Ring & r, In & in) {
    if (!on_ || std::find(taps_.begin(), taps_.end(), il) == taps_.end()) return;
    feat_.push_back(cur);
    if (feat_.size() != taps_.size()) return;
    in.row = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
    in.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_set_input(in.row);
    ggml_set_input(in.pos);
    ggml_tensor * x = feat_[0];
    for (size_t i = 1; i < feat_.size(); i++) x = ggml_concat(ctx, x, feat_[i], 0);
    x                 = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_mul_mat(ctx, fc_, x), eps_), enorm_);
    const int64_t row = head_dim_ * n_kv_head_;
    for (size_t l = 0; l < layers_.size(); l++) {
        const Layer & L = layers_[l];
        ggml_tensor * k = rope(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.k, x), head_dim_, n_kv_head_, n), L.kn, in.pos);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, r.k[l], ggml_reshape_2d(ctx, k, row, n), in.row));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, r.v[l], ggml_mul_mat(ctx, L.v, x), in.row));
    }
}

void Dflash::set_inputs(const In & in, int p0, int n) const {
    std::vector<int64_t> r((size_t) n);
    std::vector<int32_t> p((size_t) n);
    for (int i = 0; i < n; i++) {
        p[(size_t) i] = p0 + i;
        r[(size_t) i] = (p0 + i) % ring_;
    }
    ggml_backend_tensor_set(in.row, r.data(), 0, r.size() * sizeof(int64_t));
    ggml_backend_tensor_set(in.pos, p.data(), 0, p.size() * sizeof(int32_t));
}

void Dflash::wrote(Ring & r, int p, int n) const {
    if (p > r.hi || p < r.lo) r.lo = p;
    r.hi = p + n;
    r.lo = std::max(r.lo, r.hi - ring_);
}

bool Dflash::draft(const Target & t, const Ring & ring, int32_t next, int n_past, int k, const Pick & pick,
                   std::vector<int32_t> & drafts, std::string & err) {
    drafts.clear();
    if (k <= 0) return true;
    const int            B = block_;
    const int64_t        ne = n_embd_, hd = head_dim_, row = hd * n_kv_head_, rows = ring_ + B;
    std::vector<int32_t> toks((size_t) B, mask_id_);
    toks[0] = next;
    std::vector<float> e;
    if (!t.embed(toks.data(), B, e)) {
        err = "DFlash: token id out of range";
        return false;
    }
    ggml_init_params ip  = { t.meta->size(), t.meta->data(), true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_cgraph *    gf  = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor * embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, B), * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows, B);
    for (ggml_tensor * x : { embd, pos, mask }) ggml_set_input(x);
    auto conv = [&](int side, ggml_tensor * x, ggml_tensor * dyn, ggml_tensor * base, ggml_tensor * add) {
        ggml_tensor * a[4] = { x, dyn, base, add };
        return ggml_custom_4d(ctx, GGML_TYPE_F32, ne, B, 1, 1, a, add ? 4 : 3, ggml_fused_cpu_stub, 1, &conv_desc_[side]);
    };
    auto norm = [&](ggml_tensor * x, ggml_tensor * w) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps_), w); };
    ggml_tensor * x = embd;
    for (size_t l = 0; l < layers_.size(); l++) {
        const Layer & L = layers_[l];
        ggml_tensor * xn  = norm(x, L.an);
        ggml_tensor * dyn = ggml_mul_mat(ctx, L.acp, xn);
        ggml_tensor * b   = conv(0, xn, dyn, L.acb, nullptr);
        ggml_tensor * q   = rope(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.q, b), hd, n_head_, B), L.qn, pos);
        ggml_tensor * kb  = rope(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.k, b), hd, n_kv_head_, B), L.kn, pos);
        ggml_tensor * vb  = ggml_mul_mat(ctx, L.v, b);
        ggml_tensor * kc = ring.k[l], * vc = ring.v[l];
        const size_t  o = (size_t) ring_ * kc->nb[1];
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, kb, row, B), ggml_view_2d(ctx, kc, row, B, kc->nb[1], o)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, vb, ggml_view_2d(ctx, vc, row, B, vc->nb[1], o)));
        ggml_tensor * K = ggml_view_3d(ctx, kc, hd, n_kv_head_, rows, ggml_row_size(kc->type, hd), kc->nb[1], 0);
        ggml_tensor * V = ggml_view_3d(ctx, vc, hd, n_kv_head_, rows, ggml_row_size(vc->type, hd), vc->nb[1], 0);
        ggml_tensor * a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, K, 0, 2, 1, 3),
                                              ggml_permute(ctx, V, 0, 2, 1, 3), mask, 1.0f / sqrtf((float) hd), 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        a  = ggml_mul_mat(ctx, L.o, ggml_reshape_2d(ctx, a, hd * n_head_, B));
        x  = conv(1, a, dyn, L.acb, x);
        xn = norm(x, L.fn);
        dyn = ggml_mul_mat(ctx, L.fcp, xn);
        b   = conv(0, xn, dyn, L.fcb, nullptr);
        b   = ggml_mul_mat(ctx, L.down, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, L.gate, b), ggml_mul_mat(ctx, L.up, b)));
        x   = conv(1, b, dyn, L.fcb, x);
    }
    // slots 1 .. B-1 predict; the 16 best tokens of each, and the selector's view of the slot
    const int     m  = B - 1;
    ggml_tensor * xf = norm(ggml_view_2d(ctx, x, ne, m, x->nb[1], x->nb[1]), norm_);
    ggml_tensor * lg = t.head(ctx, xf);
    ggml_tensor * ta[1] = { lg };
    ggml_tensor * top   = ggml_custom_4d(ctx, GGML_TYPE_I32, (int64_t) m * 2 * top_k_ * (1 + GGML_FUSED_TOP16_CHUNKS(lg->ne[0])), 1, 1, 1, ta, 1,
                                         ggml_fused_cpu_stub, 1, &top_desc_);
    ggml_tensor * hs = ggml_mul_mat(ctx, sel_h_, xf);
    ggml_set_output(top);
    ggml_set_output(hs);
    ggml_build_forward_expand(gf, top);
    ggml_build_forward_expand(gf, hs);

    ggml_backend_sched_reset(t.sched);
    bool ok = ggml_backend_sched_alloc_graph(t.sched, gf);
    if (ok) {
        std::vector<int32_t> pp((size_t) B);
        for (int i = 0; i < B; i++) pp[(size_t) i] = n_past + i;
        std::vector<ggml_fp16_t> mk((size_t) (rows * B), ggml_fp32_to_fp16(-INFINITY));
        const ggml_fp16_t        zero = ggml_fp32_to_fp16(0.0f);
        const int                lo   = std::max(ring.lo, n_past + B - window_);
        for (int p = lo; p < n_past; p++) mk[(size_t) (p % ring_)] = zero;
        for (int i = 1; i < B; i++) std::copy(mk.begin(), mk.begin() + ring_, mk.begin() + (ptrdiff_t) (i * rows));
        for (int i = 0; i < B; i++) {
            for (int j = 0; j < B; j++) {
                if (!causal_ || j <= i) mk[(size_t) (i * rows + ring_ + j)] = zero;
            }
        }
        ggml_backend_tensor_set(embd, e.data(), 0, ggml_nbytes(embd));
        ggml_backend_tensor_set(pos, pp.data(), 0, ggml_nbytes(pos));
        ggml_backend_tensor_set(mask, mk.data(), 0, ggml_nbytes(mask));
        ok = ggml_backend_sched_graph_compute(t.sched, gf) == GGML_STATUS_SUCCESS;
    }
    const int            K = top_k_;
    const int64_t        R = rank_;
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
    const auto *       tt = ggml_get_type_traits(sel_type_);
    const size_t       rs = ggml_row_size(sel_type_, R);
    std::vector<float> a((size_t) R), b((size_t) R);
    auto row_of = [&](const std::vector<uint8_t> & t, int32_t id, std::vector<float> & out) {
        const uint8_t * r = t.data() + rs * (size_t) id;
        if (sel_type_ == GGML_TYPE_F32) std::memcpy(out.data(), r, rs);
        else tt->to_float(r, out.data(), R);
    };
    int32_t prev = next;
    std::vector<std::pair<float, int32_t>> sc((size_t) K);
    std::vector<float>                     cs((size_t) K);
    std::vector<int32_t>                   ci((size_t) K);
    for (int i = 0; i < std::min(k, m); i++) {
        const int32_t * ids = tk.data() + (size_t) i * 2 * K;
        const float *   hi  = h.data() + (size_t) (i * R);
        row_of(pred_, prev, a);
        for (int64_t j = 0; j < R; j++) a[(size_t) j] *= hi[j];
        for (int c = 0; c < K; c++) {
            if (ids[c] < 0 || ids[c] >= n_vocab_) {
                err = "DFlash: bad candidate";
                return false;
            }
            row_of(succ_, ids[c], b);
            float v;
            std::memcpy(&v, ids + K + c, sizeof v);
            for (int64_t j = 0; j < R; j++) v += a[(size_t) j] * b[(size_t) j];
            sc[(size_t) c] = { v, ids[c] };
        }
        std::stable_sort(sc.begin(), sc.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
        for (size_t c = 0; c < sc.size(); c++) {
            cs[c] = sc[c].first;
            ci[c] = sc[c].second;
        }
        prev = pick(cs.data(), ci.data(), K);
        if (prev < 0) break;
        drafts.push_back(prev);
    }
    return true;
}

} // namespace e8::model
