"""Generate a small MXFP4 Ergo checkpoint and independent NumPy reference logits."""

import json
import struct
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(91)
hidden, heads, kv, dim, experts, topk = 128, 16, 8, 128, 16, 4
dense, shared, inner, vocab = 256, 128, 64, 512
window = 12
config = {
    "model_type": "ergo",
    "hidden_size": hidden,
    "vocab_size": vocab,
    "num_hidden_layers": 3,
    "num_attention_heads": heads,
    "num_key_value_heads": kv,
    "head_dim": dim,
    "num_experts": experts,
    "num_experts_per_tok": topk,
    "num_dense_blocks": 1,
    "first_dense_intermediate_size": dense,
    "shared_intermediate_size": shared,
    "moe_intermediate_size": inner,
    "global_attention_every_n_layers": 2,
    "local_attention_window": window,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1e6,
    "moe_routed_scaling_factor": 2.828427,
    "quantization_config": {"quant_method": "mxfp4"},
    "moe_expert_output_rms_norm": True,
    "moe_routing_method": "sigmoid_topk",
    "moe_latent_size": 0,
    "tie_word_embeddings": False,
}
(root / "config.json").write_text(json.dumps(config))
weights, stored, metadata = {}, [], {}
offset = 0


def bf_bits(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf(x):
    return (bf_bits(x).astype(np.uint32) << 16).view(np.float32)


def put(name, x, dtype):
    global offset
    array = (
        bf_bits(x)
        if dtype == "BF16"
        else np.ascontiguousarray(x, dtype=np.float32 if dtype == "F32" else np.uint8)
    )
    weights[name] = bf(x) if dtype == "BF16" else array
    data = array.tobytes()
    stored.append(data)
    metadata[name] = {
        "dtype": dtype,
        "shape": list(array.shape),
        "data_offsets": [offset, offset + len(data)],
    }
    offset += len(data)


def rand(*dims):
    return rng.standard_normal(dims).astype(np.float32)


def matrix(name, *shape):
    put(name, rand(*shape) / np.sqrt(hidden), "BF16")


def norm_weight(name, *shape):
    put(name, 1 + 0.1 * rand(*shape), "F32")


put("tok_embeddings.weight", rand(vocab, hidden), "F32")
matrix("output.weight", vocab, hidden)
norm_weight("norm.weight", hidden)
for i in range(3):
    base = f"layers.{i}."
    for k in (
        "attention_norm.weight",
        "ffn_norm.weight",
        "post_attention_norm.weight",
        "post_ffn_norm.weight",
    ):
        norm_weight(base + k, hidden)
    for k in ("post_attention_residual.scale", "post_ffn_residual.scale"):
        put(base + k, 0.5 * rand(hidden), "F32")
    for k in ("attention.q_norm.weight", "attention.k_norm.weight"):
        norm_weight(base + k, dim)
    matrix(base + "attention.wqkv.weight", (heads + 2 * kv) * dim, hidden)
    matrix(base + "attention.wo.weight", hidden, heads * dim)
    ff = base + "feed_forward."
    if not i:
        matrix(ff + "up.weight", dense, hidden)
        matrix(ff + "down.weight", hidden, dense)
    else:
        matrix(ff + "shared_up_proj", hidden, shared)
        matrix(ff + "shared_down_proj", shared, hidden)
        matrix(ff + "gate_kernel", hidden, experts)
        put(ff + "router_bias", 0.1 * rand(experts), "F32")
        norm_weight(ff + "expert_output_norm.scale", experts, hidden)
        norm_weight(ff + "shared_expert_output_norm.scale", hidden)
        for k, n, m in [("up_proj", inner, hidden), ("down_proj", hidden, inner)]:
            put(
                ff + k, rng.integers(0, 256, (experts, n, m // 2), dtype=np.uint8), "U8"
            )
            put(
                ff + k + "_scale",
                rng.integers(119, 124, (experts, n, m // 32), dtype=np.uint8),
                "U8",
            )
header = json.dumps(metadata, separators=(",", ":")).encode()
header += b" " * (-len(header) % 8)
with (root / "model.safetensors").open("wb") as f:
    f.write(struct.pack("<Q", len(header)) + header)
    for data in stored:
        f.write(data)


def norm(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-12) * w


def boundary(x, branch, w, g):
    mix = 1 / (1 + np.exp(-g))
    return norm(bf(branch), w) * mix + x * np.sqrt(1 - mix * mix)


def relu2(x):
    return bf(np.maximum(bf(x), 0) ** 2)


def mx(x):
    z = x.reshape(*x.shape[:-1], -1, 32)
    peak = np.maximum(np.max(np.abs(z), axis=-1, keepdims=True), np.float32(1e-30))
    scale = np.exp2(np.clip(np.ceil(np.log2(peak / 448)), -127, 127))
    y = z / scale
    step = np.exp2(np.maximum(-9, np.floor(np.log2(np.maximum(np.abs(y), 2**-9))) - 3))
    return (
        np.minimum(448, np.maximum(-448, np.rint(y / step) * step)) * scale
    ).reshape(x.shape)


def unpack(k):
    packed = w[k]
    codes = np.stack([packed & 15, packed >> 4], axis=-1).reshape(
        *packed.shape[:-1], -1
    )
    lut = np.array(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=np.float32,
    )
    return lut[codes] * np.repeat(
        np.exp2(w[k + "_scale"].astype(np.float32) - 127), 32, axis=-1
    )


tokens = (1 + np.arange(141) * 7 % 499).tolist()
x = weights["tok_embeddings.weight"][tokens]
T = len(x)
for i in range(3):
    prefix = f"layers.{i}."
    w = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
    u = bf(norm(x, w["attention_norm.weight"]))
    q, k, v = np.split(
        bf(u @ w["attention.wqkv.weight"].T).reshape(T, -1, dim),
        [heads, heads + kv],
        axis=1,
    )
    q = bf(norm(q, w["attention.q_norm.weight"]))
    k = bf(norm(k, w["attention.k_norm.weight"]))
    if i % 2 == 0:
        angles = np.arange(T, dtype=np.float32)[:, None, None] * np.float32(1e6) ** (
            -np.arange(0, dim, 2, dtype=np.float32) / dim
        )

        def rotate(a, angles):
            l, r = a[:, :, ::2], a[:, :, 1::2]
            return bf(
                np.stack(
                    [
                        l * np.cos(angles) - r * np.sin(angles),
                        l * np.sin(angles) + r * np.cos(angles),
                    ],
                    axis=-1,
                ).reshape(a.shape)
            )

        q, k = rotate(q, angles), rotate(k, angles)
    k, v = np.repeat(k, heads // kv, axis=1), np.repeat(v, heads // kv, axis=1)
    scores = np.einsum("thd,shd->ths", q, k) * np.float32(dim**-0.5)
    dist = np.arange(T)[:, None] - np.arange(T)[None, :]
    valid = dist >= 0
    if i % 2 == 0:
        valid &= dist < window
    scores = np.where(valid[:, None, :], scores, -np.inf)
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attn = bf(
        np.einsum("ths,shd->thd", probs / probs.sum(axis=-1, keepdims=True), v)
    ).reshape(T, -1)
    x = boundary(
        x,
        attn @ w["attention.wo.weight"].T,
        w["post_attention_norm.weight"],
        w["post_attention_residual.scale"],
    )
    u = bf(norm(x, w["ffn_norm.weight"]))
    if not i:
        branch = (
            relu2(u @ w["feed_forward.up.weight"].T) @ w["feed_forward.down.weight"].T
        )
    else:
        shared_result = bf(
            relu2(u @ w["feed_forward.shared_up_proj"])
            @ w["feed_forward.shared_down_proj"]
        )
        shared_result = bf(
            norm(shared_result, w["feed_forward.shared_expert_output_norm.scale"])
        )
        raw = 1 / (1 + np.exp(-(u @ w["feed_forward.gate_kernel"])))
        ranks = np.argsort(-(raw + w["feed_forward.router_bias"]), axis=1)[:, :topk]
        prob = np.take_along_axis(raw, ranks, axis=1)
        prob = (
            prob * config["moe_routed_scaling_factor"] / prob.sum(axis=1, keepdims=True)
        )
        up, down = unpack("feed_forward.up_proj"), unpack("feed_forward.down_proj")
        routed = np.zeros_like(x)
        for e in range(experts):
            t, s = np.where(ranks == e)
            if not len(t):
                continue
            z = mx(relu2(mx(u[t]) @ up[e].T))
            z = bf(
                norm(bf(z @ down[e].T), w["feed_forward.expert_output_norm.scale"][e])
            )
            routed[t] += z * prob[t, s, None]
        branch = bf(routed) + shared_result
    x = boundary(x, branch, w["post_ffn_norm.weight"], w["post_ffn_residual.scale"])
logits = bf(norm(x, weights["norm.weight"])) @ weights["output.weight"].T
(root / "expected.json").write_text(
    json.dumps({"tokens": tokens, "logits": logits[-1].tolist()})
)
