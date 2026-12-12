#!/usr/bin/env python3
"""A DFlash2 drafter (z-lab safetensors, BF16) to the `dflash` GGUF shoehorn loads beside its target model.

Same names and keys as llama.cpp's converter, without a tokenizer (the drafter uses the target's), so the target's
Hugging Face folder is not needed. Usage: dflash2_to_gguf.py DRAFTER_DIR OUT.gguf [--type q8_0|bf16]
For Q6_K: --type bf16, then llama-quantize OUT.gguf OUT-Q6_K.gguf Q6_K.
"""
import json
import struct
import sys

import numpy as np
import gguf

src, out = sys.argv[1:3]
typ = sys.argv[sys.argv.index("--type") + 1] if "--type" in sys.argv else "q8_0"
Q = gguf.GGMLQuantizationType
cfg = json.load(open(f"{src}/config.json"))
d = cfg["dflash_config"]
w = gguf.GGUFWriter(out, "dflash")
p = "dflash."
w.add_name(src.rstrip("/").split("/")[-1])
for k, v in {"block_count": cfg["num_hidden_layers"], "context_length": cfg["max_position_embeddings"],
             "embedding_length": cfg["hidden_size"], "feed_forward_length": cfg["intermediate_size"],
             "attention.head_count": cfg["num_attention_heads"], "attention.head_count_kv": cfg["num_key_value_heads"],
             "attention.key_length": cfg["head_dim"], "attention.value_length": cfg["head_dim"],
             "rope.dimension_count": cfg["head_dim"], "block_size": d["block_size"], "conv_kernel_size": d["conv_kernel_size"],
             "conv_group_size": d["conv_group_size"], "selector_rank": d["selector_rank"], "selector_top_k": d["selector_top_k"],
             "attention.sliding_window": cfg["sliding_window"]}.items():
    w.add_uint32(p + k, v)
w.add_float32(p + "rope.freq_base", cfg["rope_parameters"]["rope_theta"])
w.add_float32(p + "attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
w.add_bool(p + "attention.causal", bool(cfg.get("is_causal", False)))
w.add_array(p + "target_layers", [i + 1 for i in d["target_layer_ids"]])  # inputs of these layers
w.add_array(p + "attention.sliding_window_pattern", [True] * cfg["num_hidden_layers"])
w.add_uint32("tokenizer.ggml.mask_token_id", d["mask_token_id"])
w.add_uint32("general.quantization_version", 2)

top = {"fc.weight": "fc.weight", "hidden_norm.weight": "enc.output_norm.weight", "norm.weight": "output_norm.weight",
       "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
       "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
       "candidate_selector.successor_codebook": "selector_successor.weight"}
lay = {"input_layernorm.weight": "attn_norm.weight", "self_attn.q_proj.weight": "attn_q.weight",
       "self_attn.k_proj.weight": "attn_k.weight", "self_attn.v_proj.weight": "attn_v.weight",
       "self_attn.o_proj.weight": "attn_output.weight", "self_attn.q_norm.weight": "attn_q_norm.weight",
       "self_attn.k_norm.weight": "attn_k_norm.weight", "attention_conv.base_kernel": "attn_conv_base",
       "attention_conv.kernel_projection.weight": "attn_conv_proj.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
       "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight", "mlp.down_proj.weight": "ffn_down.weight",
       "mlp_conv.base_kernel": "ffn_conv_base", "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight"}
f = open(f"{src}/model.safetensors", "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n))
raw = np.memmap(f"{src}/model.safetensors", dtype=np.uint8, mode="r", offset=8 + n)
for name, m in hdr.items():
    if name == "__metadata__":
        continue
    if name.startswith("layers."):
        _, i, rest = name.split(".", 2)
        dst = f"blk.{i}.{lay[rest]}"
    else:
        dst = top[name]
    assert m["dtype"] == "BF16", (name, m["dtype"])
    a, b = m["data_offsets"]
    x = ((np.frombuffer(raw[a:b], np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(m["shape"])
    if len(m["shape"]) == 2:
        t = Q.Q8_0 if typ == "q8_0" else Q.BF16
        w.add_tensor(dst, gguf.quants.quantize(x, t), raw_dtype=t)
    else:
        w.add_tensor(dst, x)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file(progress=False)
w.close()
print("wrote", out)
