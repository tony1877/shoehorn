"""make_vocab_gguf.py <model.gguf> [vocab.gguf]: the tokenizer and chat template of a model whose architecture the pinned
llama.cpp does not know, as a file it can load (architecture "llama", no tensors). shoehorn serve reads vocab.gguf next to
the model when the model itself does not load as a vocabulary. Needs the gguf package (llama.cpp's gguf-py)."""
import os
import sys

from gguf import GGUFReader, GGUFValueType, GGUFWriter

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(src), "vocab.gguf")
r = GGUFReader(src)
arch = r.fields["general.architecture"].contents()
w = GGUFWriter(dst, "llama")
get = lambda k, d: r.fields[f"{arch}.{k}"].contents() if f"{arch}.{k}" in r.fields else d
heads = get("attention.head_count", 16)
w.add_block_count(1)
w.add_context_length(get("context_length", 4096))
w.add_embedding_length(get("embedding_length", 4096))
w.add_feed_forward_length(4)
w.add_head_count(heads if isinstance(heads, int) else max(heads))
w.add_layer_norm_rms_eps(1e-5)
w.add_vocab_size(len(r.fields["tokenizer.ggml.tokens"].data))
for name, f in r.fields.items():
    if not name.startswith("tokenizer.") and name != "general.name":
        continue
    t = f.types[0]
    if t == GGUFValueType.ARRAY:
        w.add_key_value(name, f.contents(), t, f.types[1])
    else:
        w.add_key_value(name, f.contents(), t)
w.write_header_to_file()
w.write_kv_data_to_file()
w.close()
print(dst, os.path.getsize(dst) // 1024, "KB")
