#!/usr/bin/env python3
"""Converts a DFlash2 draft model (SGLang/SpecForge layout: config.json and
model.safetensors, such as RadixArk/Qwen4-35B-A3B-Dflash2) to one GGUF file
that Kinetic loads as a RAD-1 drafter. Tensors keep their BF16 bytes; run
`kinetic quantize <out> <out-q8> Q8_0` for a smaller file.

    python scripts/dflash2_to_gguf.py <model dir> <out.gguf>

Needs only the Python standard library.
"""

import json
import struct
import sys
from pathlib import Path

ARCH = "dflash2"
ALIGNMENT = 32

TYPES = {"F32": (0, 4), "F16": (1, 2), "BF16": (30, 2)}

GLOBAL_NAMES = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "fc_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_proj.weight",
    "candidate_selector.predecessor_codebook": "selector_pred.weight",
    "candidate_selector.successor_codebook": "selector_succ.weight",
}

LAYER_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "attention_conv.base_kernel": "attn_conv_base.weight",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.base_kernel": "ffn_conv_base.weight",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
}


def gguf_name(name):
    name = name.removeprefix("model.")
    if name in GLOBAL_NAMES:
        return GLOBAL_NAMES[name]
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "layers" and parts[2] in LAYER_NAMES:
        return f"blk.{parts[1]}.{LAYER_NAMES[parts[2]]}"
    sys.exit(f"unknown tensor {name}")


def require(cond, what):
    if not cond:
        sys.exit(f"unsupported drafter: {what}")


def metadata(config):
    flash = config["dflash_config"]
    require(config.get("architectures") == ["DFlash2DraftModel"], "architectures")
    require(flash.get("attention_mode", "gqa") in ("gqa", "mha"), "attention_mode")
    require(flash.get("projector_type") is None, "projector_type")
    require(not flash.get("attention_sink_bias"), "attention sinks")
    require(flash.get("attention_value_scale") is None, "attention_value_scale")
    require(flash.get("final_logit_softcapping") is None, "final_logit_softcapping")
    require(float(flash.get("output_multiplier", 1.0)) == 1.0, "output_multiplier")
    require(not config.get("use_gemma_norm"), "use_gemma_norm")
    require(config.get("hidden_act", "silu") == "silu", "hidden_act")
    require(not config.get("has_embed_tokens"), "an embedding of its own")
    require(float(config.get("partial_rotary_factor", 1.0)) == 1.0, "partial rotary")
    require(config.get("rope_is_neox_style", True), "rotary layout")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    require(rope.get("rope_type", "default") == "default", "rope scaling")
    layer_types = config["layer_types"]
    require(len(set(layer_types)) == 1, "mixed layer types")
    window = config["sliding_window"] if layer_types[0] == "sliding_attention" else 0
    heads = config["num_attention_heads"]
    head_dim = config.get("head_dim", config["hidden_size"] // heads)
    k = lambda key: f"{ARCH}.{key}"
    return [
        ("general.architecture", "str", ARCH),
        ("general.type", "str", "model"),
        ("general.name", "str", "DFlash2 drafter"),
        ("general.license", "str", "apache-2.0"),
        ("general.alignment", "u32", ALIGNMENT),
        (k("embedding_length"), "u32", config["hidden_size"]),
        (k("block_count"), "u32", config["num_hidden_layers"]),
        (k("feed_forward_length"), "u32", config["intermediate_size"]),
        (k("attention.head_count"), "u32", heads),
        (k("attention.head_count_kv"), "u32", config["num_key_value_heads"]),
        (k("attention.key_length"), "u32", head_dim),
        (k("attention.value_length"), "u32", head_dim),
        (k("attention.layer_norm_rms_epsilon"), "f32", config["rms_norm_eps"]),
        (k("attention.sliding_window"), "u32", window),
        (k("attention.causal"), "bool", bool(config.get("is_causal", False))),
        (k("rope.freq_base"), "f32", rope.get("rope_theta", config["rope_theta"])),
        (k("rope.dimension_count"), "u32", head_dim),
        (k("vocab_size"), "u32", config["vocab_size"]),
        (k("block_size"), "u32", flash.get("block_size", config.get("block_size"))),
        (k("target_layers"), "u32s", flash["target_layer_ids"]),
        (k("mask_token_id"), "u32", flash["mask_token_id"]),
        (k("conv_kernel"), "u32", flash["conv_kernel_size"]),
        (k("conv_group_size"), "u32", flash["conv_group_size"]),
        (k("selector.rank"), "u32", flash["selector_rank"]),
        (k("selector.top_k"), "u32", flash["selector_top_k"]),
    ]


def string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def value(kind, v):
    if kind == "str":
        return struct.pack("<I", 8) + string(v)
    if kind == "u32":
        return struct.pack("<II", 4, int(v))
    if kind == "f32":
        return struct.pack("<If", 6, float(v))
    if kind == "bool":
        return struct.pack("<I?", 7, v)
    if kind == "u32s":
        return struct.pack("<IIQ", 9, 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
    raise ValueError(kind)


def read_safetensors(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    config = json.loads((src / "config.json").read_text())
    meta = metadata(config)
    weights = src / "model.safetensors"
    start, header = read_safetensors(weights)

    tensors = []
    offset = 0
    for name in sorted(header):
        info = header[name]
        require(info["dtype"] in TYPES, f"dtype {info['dtype']}")
        ty, size = TYPES[info["dtype"]]
        begin, end = info["data_offsets"]
        dims = list(reversed(info["shape"]))
        count = 1
        for d in dims:
            count *= d
        require(end - begin == count * size, f"size of {name}")
        tensors.append((gguf_name(name), dims, ty, offset, begin, end))
        offset += (end - begin + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    head = bytearray(b"GGUF")
    head += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, kind, v in meta:
        head += string(key) + value(kind, v)
    for name, dims, ty, off, _, _ in tensors:
        head += string(name) + struct.pack("<I", len(dims))
        head += b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", ty, off)
    head += bytes(-len(head) % ALIGNMENT)

    with open(weights, "rb") as f, open(out, "wb") as o:
        o.write(head)
        for i, (name, _, _, _, begin, end) in enumerate(tensors):
            f.seek(start + begin)
            o.write(f.read(end - begin))
            if i + 1 < len(tensors):
                o.write(bytes(-(end - begin) % ALIGNMENT))
    print(f"wrote {out}: {len(tensors)} tensors")


if __name__ == "__main__":
    main()
