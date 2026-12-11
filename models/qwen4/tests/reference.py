"""Independent NumPy forward pass over three teacher-forced tokens of the official checkpoint."""

import argparse
import json
import math
import mmap
import struct
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument(
    "--output", type=Path, help="save all final logits as a NumPy array"
)
args = parser.parse_args()
root = args.checkpoint
toks = np.array([8678, 198, 24342], dtype=np.int64)
N = len(toks)
idx = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
shards = {}
prefix = "model.language_model."


def tensor(name):
    path = idx[name]
    if path not in shards:
        with (root / path).open("rb") as file:
            size = struct.unpack("<Q", file.read(8))[0]
            header = json.loads(file.read(size))
            mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        shards[path] = (header, mapping, 8 + size)
    hdr, buf, base = shards[path]
    h = hdr[name]
    return np.ndarray(
        h["shape"],
        {"BF16": "<u2", "I64": "<i8", "F32": "<f4"}[h["dtype"]],
        buf,
        base + h["data_offsets"][0],
    )


def f32(x):
    if x.dtype == np.dtype("<u2"):
        return (x.astype("u4") << 16).view("f4")
    return x.astype("f4", copy=False)


def vec(name):
    return f32(tensor(prefix + name))


def unpack(w):
    """Round BF16 weights to affine Q4, then expand into FP32 for NumPy."""
    w = f32(w)
    shape = w.shape
    w = w.reshape(-1, 64)
    lo = w.min(1, keepdims=True)
    scale = (w.max(1, keepdims=True) - lo) / 15
    inv = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale != 0.0)
    q = np.clip(np.rint((w - lo) * inv), 0, 15)
    return (q * scale.astype("f2").astype("f4") + lo.astype("f2").astype("f4")).reshape(
        shape
    )


def linear(name, x):
    return x @ unpack(tensor(prefix + name + ".weight")).T


def rms(x, w):
    return x * (1 / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)) * w


def norm(name, x):
    weight = 1 + vec(name + ".weight")
    if weight.size == np.prod(x.shape[1:]):
        weight = weight.reshape(x.shape[1:])
    return rms(x, weight)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def silu(x):
    return x * sigmoid(x)


def hyper(p, x, inject=True):
    xn = norm(p + ".hc_norm", x).reshape(N, -1)
    low = silu(linear(p + ".input_mix_weight_down", xn) / 4)
    mixed = (
        (xn * sigmoid(linear(p + ".input_mix_weight_up", low)))
        .reshape(N, 4, 2048)
        .mean(1)
    )
    return (
        (mixed, 2 * sigmoid(linear(p + ".block_inject_weight", xn) / 4))
        if inject
        else mixed
    )


def conv(x, w, dilation):
    y = x * w[:, -1]
    for tap in range(1, 4):
        delay = tap * dilation
        if delay < N:
            y[delay:] += x[:-delay] * w[:, -1 - tap]
    return silu(y)


def rope(x):
    freqs = np.outer(
        np.arange(N, dtype="f4"), 1 / (10000000 ** (np.arange(32, dtype="f4") / 32))
    )[:, None, :]
    x = x.copy()
    a = x[:, :, :32].copy()
    b = x[:, :, 32:64].copy()
    x[:, :, :32] = a * np.cos(freqs) - b * np.sin(freqs)
    x[:, :, 32:64] = b * np.cos(freqs) + a * np.sin(freqs)
    return x


base = "model.language_model.layers.1.ple.ple_embedding."
mult = tensor(base + "layer_multipliers")
sizes = tensor(base + "ngram_heads_vocab_sizes")
offset = tensor(base + "ngram_heads_offsets")
tables = [tensor(base + f"ngram_embedding.shard_{i}.weight") for i in range(128)]
ends = np.cumsum([len(w) for w in tables])
lex = []
history = [248044, 248044]
for t in toks:
    b = t * mult[0] ^ history[0] * mult[1]
    g = b ^ history[1] * mult[2]
    rows = []
    for h in range(16):
        row = offset[h] + (b if h < 8 else g) % sizes[h]
        s = np.searchsorted(ends, row, side="right")
        rows.append(f32(tables[s][row - (ends[s - 1] if s else 0)]))
    lex.append(np.concatenate(rows))
    history = [t, history[0]]
lex = np.stack(lex)
x = np.repeat(f32(tensor(prefix + "embed_tokens.weight")[toks])[:, None, :], 4, axis=1)
for layer in range(40):
    prefix = f"model.language_model.layers.{layer}."
    if layer == 1:
        key = norm("ple.norm_key", linear("ple.key_proj", lex).reshape(N, 4, 2048))
        query = norm("ple.norm_query", x)
        d = (key * query).sum(-1, keepdims=True) / math.sqrt(2048)
        v = (
            sigmoid(np.sign(d) * np.sqrt(np.maximum(np.abs(d), 1e-6)))
            * linear("ple.value_proj", lex)[:, None, :]
        )
        x = (
            x
            + v
            + conv(
                norm("ple.norm_conv", v).reshape(N, -1),
                vec("ple.conv1d.weight")[:, 0, :],
                3,
            ).reshape(N, 4, 2048)
        )
    v, inj = hyper("attn_hyper_connection", x)
    if layer % 4 != 3:
        p = "linear_attn."
        qkv = conv(linear(p + "in_proj_qkv", v), vec(p + "conv1d.weight")[:, 0], 1)
        q, k, val = np.split(qkv, [2048, 4096], axis=-1)

        def l2(a):
            a = np.repeat(a.reshape(N, 16, 128), 2, axis=1)
            return a / np.sqrt((a * a).sum(-1, keepdims=True) + 1e-6)

        q = l2(q) / np.sqrt(np.float32(128))
        k = l2(k)
        val = val.reshape(N, 32, 128)
        decay = np.exp(
            -np.exp(vec(p + "A_log"))
            * np.logaddexp(0, linear(p + "in_proj_a", v) + vec(p + "dt_bias"))
        )
        beta = sigmoid(linear(p + "in_proj_b", v))
        state = np.zeros((32, 128, 128), dtype="f4")
        ys = []
        for t in range(N):
            state *= decay[t, :, None, None]
            delta = beta[t, :, None] * (val[t] - np.einsum("hkv,hk->hv", state, k[t]))
            state += k[t, :, :, None] * delta[:, None, :]
            ys.append(np.einsum("hkv,hk->hv", state, q[t]))
        u = rms(np.stack(ys), vec(p + "norm.weight")).reshape(N, -1) * sigmoid(
            linear(p + "in_proj_z", v)
        )
        out = linear(p + "out_proj", u)
    else:
        p = "self_attn."
        q, gate = np.split(linear(p + "q_proj", v).reshape(N, 16, 512), 2, axis=-1)
        q = rope(norm(p + "q_norm", q))
        k = np.repeat(
            rope(norm(p + "k_norm", linear(p + "k_proj", v).reshape(N, 2, 256))),
            8,
            axis=1,
        )
        vv = np.repeat(linear(p + "v_proj", v).reshape(N, 2, 256), 8, axis=1)
        out = []
        for t in range(N):
            score = np.einsum("hd,shd->sh", q[t], k[: t + 1]) / 16
            prob = np.exp(score - score.max(0))
            prob /= prob.sum(0)
            out.append(np.einsum("sh,shd->hd", prob, vv[: t + 1]))
        out = linear(p + "o_proj", (np.stack(out) * sigmoid(gate)).reshape(N, -1))
    x = x + inj[:, :, None] * out[:, None, :]
    v, inj = hyper("mlp_hyper_connection", x)
    router = linear("mlp.gate", v)
    ids = np.argsort(-router, axis=1)[:, :8]
    probs = np.take_along_axis(router, ids, 1)
    probs = np.exp(probs - probs.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    out = linear(
        "mlp.shared_expert.down_proj",
        silu(linear("mlp.shared_expert.gate_proj", v))
        * linear("mlp.shared_expert.up_proj", v),
    ) * sigmoid(linear("mlp.shared_expert_gate", v))
    for t in range(N):
        for j, e in enumerate(ids[t]):
            gu = unpack(tensor(prefix + "mlp.experts.gate_up_proj")[e]) @ v[t]
            gate, up = np.split(gu, 2)
            out[t] += probs[t, j] * (
                unpack(tensor(prefix + "mlp.experts.down_proj")[e]) @ (silu(gate) * up)
            )
    x += inj[:, :, None] * out[:, None, :]

prefix = "model.language_model."
last = hyper("hyper_connection_mixer", x, False)[-1]
w = tensor("lm_head.weight")
logits = np.concatenate([unpack(w[i : i + 512]) @ last for i in range(0, len(w), 512)])
if args.output:
    np.save(args.output, logits)
print(np.argsort(-logits)[:10], np.sort(logits)[-10:][::-1], flush=True)
