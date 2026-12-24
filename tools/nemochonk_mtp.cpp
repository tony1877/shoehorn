// nemochonk_mtp <model.gguf> <out.mtp.gguf> <type: q2_k|q3_k|mxfp4 ...>: the model's MTP block alone, its experts requantized.
// shoehorn takes the block from "<model>.mtp.gguf" when that exists. Its drafts are checked by the whole model, so a
// smaller drafter changes the speed, never the text.

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: nemochonk_mtp <model.gguf> <out.mtp.gguf> <type>\n");
        return 1;
    }
    ggml_type want = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * n = ggml_type_name((ggml_type) t);
        std::string  a = n ? n : "", b = argv[3];
        for (char & ch : a) ch = (char) tolower(ch);
        for (char & ch : b) ch = (char) tolower(ch);
        if (!a.empty() && a == b) want = (ggml_type) t;
    }
    ggml_context * meta = nullptr;
    gguf_context * in   = gguf_init_from_file(argv[1], { true, &meta });
    FILE *         f    = fopen(argv[1], "rb");
    if (want == GGML_TYPE_COUNT || !in || !f) {
        fprintf(stderr, "unknown type or unreadable model\n");
        return 1;
    }
    const int64_t kl = gguf_find_key(in, "nemochonk.block_count"), km = gguf_find_key(in, "nemochonk.nextn_predict_layers");
    if (kl < 0 || km < 0 || gguf_get_val_u32(in, km) != 1) {
        fprintf(stderr, "no MTP block\n");
        return 1;
    }
    const std::string prefix = "blk." + std::to_string(gguf_get_val_u32(in, kl) - 1) + ".";
    gguf_context *    out    = gguf_init_empty();
    gguf_set_val_str(out, "general.architecture", "nemochonk");
    ggml_context * ctx = ggml_init({ (size_t) 8 << 30, nullptr, false });
    for (int64_t i = 0; i < gguf_get_n_tensors(in); i++) {
        const char * name = gguf_get_tensor_name(in, i);
        if (std::strncmp(name, prefix.c_str(), prefix.size())) continue;
        const ggml_tensor *  m = ggml_get_tensor(meta, name);
        std::vector<uint8_t> raw(ggml_nbytes(m));
#if defined(_WIN32)
        _fseeki64(f, (long long) (gguf_get_data_offset(in) + gguf_get_tensor_offset(in, i)), SEEK_SET);
#else
        fseeko(f, (off_t) (gguf_get_data_offset(in) + gguf_get_tensor_offset(in, i)), SEEK_SET);
#endif
        if (fread(raw.data(), 1, raw.size(), f) != raw.size()) return 1;
        const bool    exps = std::strstr(name, "_exps") != nullptr;
        ggml_tensor * t    = ggml_new_tensor(ctx, exps ? want : m->type, GGML_MAX_DIMS, m->ne);
        ggml_set_name(t, name);
        if (t->type == m->type) {
            std::memcpy(t->data, raw.data(), raw.size());
        } else {  // expert by expert
            ggml_quantize_init(want);
            std::atomic<int64_t>     next{ 0 };
            std::vector<std::thread> th;
            for (unsigned k = 0; k < std::max(1u, std::thread::hardware_concurrency()); k++) {
                th.emplace_back([&] {
                    std::vector<float> x((size_t) (m->ne[0] * m->ne[1]));
                    for (int64_t e; (e = next++) < m->ne[2];) {
                        ggml_get_type_traits(m->type)->to_float(raw.data() + (size_t) e * m->nb[2], x.data(), (int64_t) x.size());
                        ggml_quantize_chunk(want, x.data(), (uint8_t *) t->data + (size_t) e * t->nb[2], 0, m->ne[1], m->ne[0], nullptr);
                    }
                });
            }
            for (auto & x : th) x.join();
        }
        gguf_add_tensor(out, t);
        printf("%-44s %s -> %s, %.1f MB\n", name, ggml_type_name(m->type), ggml_type_name(t->type), ggml_nbytes(t) / 1e6);
    }
    return gguf_write_to_file(out, argv[2], false) ? 0 : 1;
}
