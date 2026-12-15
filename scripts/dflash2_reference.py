#!/usr/bin/env python3
"""A NumPy port of the DFlash2 drafter as SGLang implements it
(python/sglang/srt/models/dflash.py: DFlash2DraftModel, DFlashGroupedConv,
CandidateSelector), for checking Kinetic's drafter on synthetic inputs.

    python scripts/dflash2_reference.py make  <drafter dir> <cases dir> [cases]
    cargo run --release -p kinetic-models --example dflash2_conformance -- <drafter.gguf> <cases dir>/case*
    python scripts/dflash2_reference.py check <drafter dir> <cases dir>

`make` writes random target hidden states and embeddings; `check` drafts
from them here and compares the hidden rows and tokens with Kinetic's. The
head both sides use is a stand-in: the selector's predecessor codes times
its projection of the hidden state. Needs NumPy.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np


def load(path):
    config = json.loads((path / "config.json").read_text())
    with open(path / "model.safetensors", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    header.pop("__metadata__", None)
    weights = {}
    for name, info in header.items():
        assert info["dtype"] == "BF16", name
        begin, end = info["data_offsets"]
        raw = data[begin:end].view(np.uint16).astype(np.uint32) << 16
        weights[name] = raw.view(np.float32).reshape(info["shape"])
    return config, weights


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, positions, base):
    dims = x.shape[-1]
    half = dims // 2
    inv = base ** (-np.arange(half, dtype=np.float64) * 2 / dims)
    angles = positions[:, None].astype(np.float64) * inv[None, :]
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


class Drafter:
    def __init__(self, path):
        self.config, self.w = load(path)
        c, flash = self.config, self.config["dflash_config"]
        self.eps = c["rms_norm_eps"]
        self.heads, self.kv_heads = c["num_attention_heads"], c["num_key_value_heads"]
        self.head_dim = c["head_dim"]
        self.base = c["rope_theta"]
        self.window = c["sliding_window"]
        self.block = flash["block_size"]
        self.taps = flash["conv_kernel_size"]
        self.group = flash["conv_group_size"]
        self.top_k = flash["selector_top_k"]
        self.layers = c["num_hidden_layers"]

    def lw(self, i, name):
        return self.w[f"layers.{i}.{name}"]

    def context(self, features):
        x = features @ self.w["fc.weight"].T
        x = rms(x, self.w["hidden_norm.weight"], self.eps)
        positions = np.arange(len(features))
        kv = []
        for i in range(self.layers):
            k = (x @ self.lw(i, "self_attn.k_proj.weight").T).reshape(len(x), self.kv_heads, -1)
            k = rope(rms(k, self.lw(i, "self_attn.k_norm.weight"), self.eps), positions, self.base)
            v = (x @ self.lw(i, "self_attn.v_proj.weight").T).reshape(len(x), self.kv_heads, -1)
            kv.append((k, v))
        return kv

    def conv(self, i, which, h):
        base = self.lw(i, f"{which}.base_kernel")
        delta = h @ self.lw(i, f"{which}.kernel_projection.weight").T
        groups = h.shape[-1] // self.group
        delta = delta.reshape(len(h), 2, self.taps, groups)
        coefficients = base[None] + np.repeat(delta, self.group, axis=-1)

        def apply(x, side):
            out = coefficients[:, side, 0] * x
            for tap in range(1, self.taps):
                shifted = np.zeros_like(x)
                shifted[tap:] = x[:-tap]
                position = np.arange(len(x)) % self.block
                shifted[position < tap] = 0
                out = out + coefficients[:, side, tap] * shifted
            return out

        return apply

    def attention(self, i, h, positions, kv):
        n = len(h)
        q = (h @ self.lw(i, "self_attn.q_proj.weight").T).reshape(n, self.heads, -1)
        k = (h @ self.lw(i, "self_attn.k_proj.weight").T).reshape(n, self.kv_heads, -1)
        v = (h @ self.lw(i, "self_attn.v_proj.weight").T).reshape(n, self.kv_heads, -1)
        q = rope(rms(q, self.lw(i, "self_attn.q_norm.weight"), self.eps), positions, self.base)
        k = rope(rms(k, self.lw(i, "self_attn.k_norm.weight"), self.eps), positions, self.base)
        ck, cv = kv
        keys = np.concatenate([ck, k])
        values = np.concatenate([cv, v])
        key_pos = np.concatenate([np.arange(len(ck)), positions])
        group = self.heads // self.kv_heads
        out = np.zeros_like(q)
        for t in range(n):
            visible = (key_pos <= positions[t]) & (key_pos > positions[t] - self.window)
            for head in range(self.heads):
                kh = head // group
                s = keys[visible, kh] @ q[t, head] / np.sqrt(self.head_dim)
                p = np.exp(s - s.max())
                out[t, head] = (p / p.sum()) @ values[visible, kh]
        return out.reshape(n, -1) @ self.lw(i, "self_attn.o_proj.weight").T

    def backbone(self, x, start, kv):
        positions = start + np.arange(len(x))
        for i in range(self.layers):
            h = rms(x, self.lw(i, "input_layernorm.weight"), self.eps)
            apply = self.conv(i, "attention_conv", h)
            x = x + apply(self.attention(i, apply(h, 0), positions, kv[i]), 1)
            h = rms(x, self.lw(i, "post_attention_layernorm.weight"), self.eps)
            apply = self.conv(i, "mlp_conv", h)
            hc = apply(h, 0)
            gate = hc @ self.lw(i, "mlp.gate_proj.weight").T
            up = hc @ self.lw(i, "mlp.up_proj.weight").T
            m = (gate * 0.5 * (1 + np.tanh(gate / 2)) * up) @ self.lw(i, "mlp.down_proj.weight").T
            x = x + apply(m, 1)
        return rms(x, self.w["norm.weight"], self.eps)

    def head(self, rows):
        low = rows @ self.w["candidate_selector.hidden_projection.weight"].T
        return low @ self.w["candidate_selector.predecessor_codebook"].T

    def select(self, anchor, rows, logits):
        pred = self.w["candidate_selector.predecessor_codebook"]
        succ = self.w["candidate_selector.successor_codebook"]
        projected = rows @ self.w["candidate_selector.hidden_projection.weight"].T
        prev, path = anchor, []
        for h, row in zip(projected, logits):
            candidates = np.argsort(-row, kind="stable")[: self.top_k]
            scores = row[candidates] + (pred[prev] * h) @ succ[candidates].T
            prev = int(candidates[int(np.argmax(scores))])
            path.append(prev)
        return path

    def draft(self, features, anchor_embedding, mask_embedding, anchor):
        kv = self.context(features)
        x = np.stack([anchor_embedding] + [mask_embedding] * (self.block - 1))
        hidden = self.backbone(x, len(features), kv)[1:]
        return hidden, self.select(anchor, hidden, self.head(hidden))


def make(src, out, cases):
    drafter = Drafter(src)
    d = drafter.config["hidden_size"]
    width = d * len(drafter.config["dflash_config"]["target_layer_ids"])
    for case in range(cases):
        rng = np.random.default_rng(case)
        positions = [37, 300][case % 2]
        directory = out / f"case{case}"
        directory.mkdir(parents=True, exist_ok=True)
        rng.standard_normal((positions, width), dtype=np.float32).tofile(directory / "features.f32")
        (rng.standard_normal(d, dtype=np.float32) * 0.02).tofile(directory / "anchor.f32")
        (rng.standard_normal(d, dtype=np.float32) * 0.02).tofile(directory / "mask.f32")
        (directory / "meta.txt").write_text(str(int(rng.integers(0, 200000))))
    print(f"wrote {cases} cases to {out}")


def check(src, out):
    drafter = Drafter(src)
    d = drafter.config["hidden_size"]
    width = d * len(drafter.config["dflash_config"]["target_layer_ids"])
    ok = True
    for directory in sorted(out.glob("case*")):
        read = lambda name: np.fromfile(directory / name, dtype=np.float32)
        features = read("features.f32").reshape(-1, width)
        anchor = int((directory / "meta.txt").read_text())
        hidden, tokens = drafter.draft(features, read("anchor.f32"), read("mask.f32"), anchor)
        theirs = read("kinetic_hidden.f32").reshape(hidden.shape)
        their_tokens = [int(t) for t in (directory / "kinetic_draft.txt").read_text().split()]
        cos = [float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(hidden, theirs)]
        diff = float(np.abs(hidden - theirs).max())
        same = tokens == their_tokens
        ok &= same and min(cos) > 0.9999
        print(f"{directory.name}: {len(features)} positions, cosine min {min(cos):.7f}, "
              f"max |diff| {diff:.2e}, tokens {'match' if same else 'DIFFER'}")
        print(f"  reference {tokens}\n  kinetic   {their_tokens}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("make", "check"):
        sys.exit(__doc__)
    src, out = Path(sys.argv[2]), Path(sys.argv[3])
    if sys.argv[1] == "make":
        make(src, out, int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    else:
        check(src, out)
