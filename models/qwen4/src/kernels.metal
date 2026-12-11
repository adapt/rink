#include <metal_stdlib>
using namespace metal;
#define PARAM constant uint *p [[buffer(9)]]
inline float sigmoid(float x) { return 1.f / (1.f + fast::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float bf(ushort x) { return as_type<float>(uint(x) << 16); }

// A contiguous group of 64 weights occupies 36 bytes. Lane zero stores
// the FP16 affine parameters and eight lanes store eight nibbles each.
kernel void pack4(device uint *out, device const ushort *input, PARAM, uint id [[thread_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32;
    if (g >= p[0])
        return;
    float a = bf(input[g * 64 + lane * 2]), b = bf(input[g * 64 + lane * 2 + 1]);
    float low = simd_min(min(a, b)), high = simd_max(max(a, b)), scale = (high - low) / 15.f;
    if (!lane)
        out[g * 9] = as_type<uint>(half2(scale, low));
    float inv = scale > 0 ? 1.f / scale : 0.f;
    uint pair = uint(clamp(rint((a - low) * inv), 0.f, 15.f)) |
                (uint(clamp(rint((b - low) * inv), 0.f, 15.f)) << 4);
    uint base = lane & ~3u;
    uint word = simd_shuffle(pair, base) | simd_shuffle(pair, base + 1) << 8 |
                simd_shuffle(pair, base + 2) << 16 | simd_shuffle(pair, base + 3) << 24;
    if (lane % 4 == 0)
        out[g * 9 + 1 + lane / 4] = word;
}

// One SIMD group per output row. Routing stays on device, so only the eight
// selected expert matrices are read for each token.
kernel void project(device float *out, device const uint *weight, device const float *input,
                    device const uint *routes, PARAM, uint id [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row = id / 32, cols = p[0], rows = p[1], n = p[2], choices = p[3];
    if (row >= rows * n * choices)
        return;
    uint token = row / (rows * choices), choice = (row / rows) % choices;
    uint expert = choices == 1 ? 0 : routes[token * choices + choice];
    uint stride = cols / 64 * 9;
    weight += (ulong(expert) * rows + row % rows) * stride;
    input += ((token + p[6]) * (p[4] ? choices : 1) + (p[4] ? choice : 0)) * cols;
    float sum = 0;
    for (uint c = lane * 8; c < cols; c += 256) {
        uint g = c / 64 * 9, w = weight[g + 1 + (lane & 7)];
        float2 params = float2(as_type<half2>(weight[g]));
        float4 x0 = *(device const float4 *)(input + c), x1 = *(device const float4 *)(input + c + 4);
        float4 q0 = float4(w & 15, (w >> 4) & 15, (w >> 8) & 15, (w >> 12) & 15);
        float4 q1 = float4((w >> 16) & 15, (w >> 20) & 15, (w >> 24) & 15, w >> 28);
        sum += params.x * (dot(q0, x0) + dot(q1, x1)) + params.y * dot(x0 + x1, float4(1));
    }
    sum = simd_sum(sum);
    if (!lane)
        out[row] = p[5] ? silu(sum * .25f) : sum;
}

kernel void expand(device float *out, device float *ple, device const ushort *embeddings,
                   device const float *features, PARAM, uint i [[thread_position_in_grid]]) {
    if (i >= p[0] * 8192)
        return;
    uint t = i / 8192, j = i % 2048;
    if (p[1]) {
        uint bits = as_type<uint>(features[(p[2] + t) * 2048 + j]);
        out[i] = as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    } else {
        out[i] = bf(embeddings[t * 4096 + j]);
    }
    if (i % 8192 < 2048)
        ple[t * 2048 + j] = bf(embeddings[t * 4096 + 2048 + j]);
}
kernel void norm(device float *out, device const float *input, device const float *weight, PARAM,
                 uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint group = id / 32;
    if (group >= p[0] * 4)
        return;
    float sum = 0;
    for (uint i = lane; i < 2048; i += 32) {
        float x = input[group * 2048 + i];
        sum += x * x;
    }
    float scale = rsqrt(simd_sum(sum) / 2048 + 1e-6f);
    for (uint i = lane; i < 2048; i += 32)
        out[group * 2048 + i] = input[group * 2048 + i] * scale * weight[(group % 4) * 2048 + i];
}
kernel void mix(device float *out, device const float *normed, device const float *weights, PARAM,
                uint i [[thread_position_in_grid]]) {
    if (i >= p[0] * 2048)
        return;
    uint j = (i / 2048) * 8192 + i % 2048;
    float sum = 0;
    for (uint h = 0; h < 4; h++, j += 2048)
        sum += normed[j] * sigmoid(weights[j]);
    out[i] = sum * .25f;
}
// Spread each decode stream over eight SIMD groups. At a single token the
// four streams alone provide too few independent groups to hide load latency.
kernel void norm_decode(device float4 *out, device const float4 *input, device const float4 *weight, PARAM,
                        uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint at = head * 512 + tid, w = head % 4 * 512 + tid;
    float4 x = input[at], y = input[at + 256];
    float sum = simd_sum(dot(x, x) + dot(y, y));
    threadgroup float partial[8];
    if (!lane)
        partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt(simd_sum(lane < 8 ? partial[lane] : 0.f) / 2048 + 1e-6f);
    out[at] = x * scale * weight[w];
    out[at + 256] = y * scale * weight[w + 256];
}
// Rows with few outputs or very long dot products share each row across
// eight SIMD groups, combining their partial sums in threadgroup memory.
kernel void project_split(device float *out, device const uint *weight, device const float *input, PARAM,
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint cols = p[0], rows = p[1];
    weight += ulong(row % rows) * (cols / 64 * 9);
    input += (row / rows + p[6]) * cols;
    float sum = 0;
    for (uint c = tid * 8; c < cols; c += 2048) {
        device const uint *g = weight + c / 64 * 9;
        uint w = g[1 + (tid & 7)], hi = w >> 16;
        float2 sb = float2(as_type<half2>(g[0]));
        float4 x = *(device const float4 *)(input + c), y = *(device const float4 *)(input + c + 4);
        const float4 adjust = float4(1.f, 1.f / 16, 1.f / 256, 1.f / 4096);
        float4 a = float4(w & 15, w & 240, w & 3840, w & 61440);
        float4 b = float4(hi & 15, hi & 240, hi & 3840, hi & 61440);
        sum += sb.x * (dot(a, x * adjust) + dot(b, y * adjust)) + sb.y * dot(x + y, float4(1));
    }
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if (!lane)
        partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        sum = simd_sum(lane < 8 ? partial[lane] : 0.f);
        if (!lane)
            out[row] = p[5] ? silu(sum * .25f) : sum;
    }
}
kernel void inject(device float *streams, device const float *input, device const float *gates, PARAM,
                   uint i [[thread_position_in_grid]]) {
    if (i >= p[0] * 8192)
        return;
    streams[i] += 2.f * sigmoid(gates[i / 2048] * .25f) * input[i / 8192 * 2048 + i % 2048];
}

// Depthwise causal convolution, also used by the dilated PLE filter. The
// ring only contains earlier values; at position zero no old slot is read.
kernel void conv(device float *out, device const float *input, device const float *weight,
                 device float *ring, PARAM, uint c [[thread_position_in_grid]]) {
    uint n = p[0], pos = p[1], dilation = p[2], width = 8192, history = 3 * dilation;
    if (c >= width)
        return;
    for (uint t = 0; t < n; t++) {
        float x = input[t * width + c], sum = weight[4 * c + 3] * x;
        for (uint k = 1; k <= 3; k++)
            if (pos + t >= k * dilation)
                sum += weight[4 * c + 3 - k] * ring[((pos + t - k * dilation) % history) * width + c];
        out[t * width + c] = silu(sum);
        ring[((pos + t) % history) * width + c] = x;
    }
}
// A SIMD group owns one value channel and its 128-element recurrent row.
// Keep that row in registers throughout prefill, with FP32 accumulation.
kernel void delta(device float *out, device const float *qkv, device const float *a, device const float *b,
                  device const float *log_a, device const float *dt, device float4 *state, PARAM,
                  uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint vh = id / (128 * 32), v = id / 32 % 128;
    if (vh >= 32)
        return;
    float4 s = p[1] ? state[id] : float4(0);
    for (uint t = 0; t < p[0]; t++) {
        device const float *row = qkv + t * 8192;
        uint offset = (vh / 2) * 128 + lane * 4;
        float4 q = *(device const float4 *)(row + offset),
               k = *(device const float4 *)(row + 2048 + offset);
        q *= rsqrt(simd_sum(dot(q, q)) + 1e-6f) * 0.08838834765f;
        k *= rsqrt(simd_sum(dot(k, k)) + 1e-6f);
        float x = a[t * 32 + vh] + dt[vh];
        s *= fast::exp(-log_a[vh] *
                       (x < -10.f ? fast::exp(x) : max(x, 0.f) + fast::log(1.f + fast::exp(-abs(x)))));
        float update = (row[4096 + vh * 128 + v] - simd_sum(dot(s, k))) * sigmoid(b[t * 32 + vh]);
        s += k * update;
        float value = simd_sum(dot(s, q));
        if (!lane)
            out[t * 4096 + vh * 128 + v] = value;
    }
    state[id] = s;
}
kernel void gate_norm(device float *io, device const float *z, device const float *weight, PARAM,
                      uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32;
    if (g >= p[0] * 32)
        return;
    uint at = g * 128 + lane * 4;
    float4 x = *(device float4 *)(io + at);
    float scale = rsqrt(simd_sum(dot(x, x)) / 128 + 1e-6f);
    for (uint j = 0; j < 4; j++)
        io[at + j] = x[j] * scale * weight[lane * 4 + j] * sigmoid(z[at + j]);
}
// The entire 256-expert router fits in eight registers per lane. Elect each
// winner with SIMD reductions, keeping both selection and softmax on device.
kernel void route(device uint *ids, device float *probs, device const float *logits, PARAM,
                  uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint t = id / 32;
    if (t >= p[0])
        return;
    float candidates[8], scores[8], total = 0, best = 0;
    for (uint i = 0; i < 8; i++)
        candidates[i] = logits[t * 256 + 32 * i + lane];
    for (uint k = 0; k < 8; k++) {
        uint slot = 0;
        for (uint i = 1; i < 8; i++)
            if (candidates[i] > candidates[slot])
                slot = i;
        float local = candidates[slot], high = simd_max(local);
        uint index = slot * 32 + lane, winner = simd_min(local == high ? index : UINT_MAX);
        if (index == winner)
            candidates[slot] = -INFINITY;
        if (!lane)
            ids[t * 8 + k] = winner;
        if (k == 0)
            best = high;
        scores[k] = fast::exp(high - best);
        total += scores[k];
    }
    if (!lane)
        for (uint i = 0; i < 8; i++)
            probs[t * 8 + i] = scores[i] / total;
}
kernel void swiglu(device float *out, device const float *gate, device const float *up, PARAM,
                   uint i [[thread_position_in_grid]]) {
    if (i >= p[0] * 512)
        return;
    uint j = p[1] ? (i / 512) * 1024 + i % 512 : i;
    out[i] = silu(gate[j]) * up[p[1] ? j + 512 : i];
}
kernel void combine(device float *shared, device const float *routed, device const float *weights,
                    device const float *gate, PARAM, uint i [[thread_position_in_grid]]) {
    if (i >= p[0] * 2048)
        return;
    uint t = i / 2048;
    float sum = shared[i] * sigmoid(gate[t]);
    for (uint k = 0; k < 8; k++)
        sum += routed[(t * 8 + k) * 2048 + i % 2048] * weights[t * 8 + k];
    shared[i] = sum;
}
kernel void ple_gate(device float *out, device const float *k, device const float *q, device const float *v,
                     PARAM, uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32;
    if (g >= p[0] * 4)
        return;
    float d = 0;
    for (uint i = lane; i < 2048; i += 32)
        d += q[g * 2048 + i] * k[g * 2048 + i];
    d = simd_sum(d) * rsqrt(2048.f);
    float gate = sigmoid(sign(d) * sqrt(max(abs(d), 1e-6f)));
    for (uint i = lane; i < 2048; i += 32)
        out[g * 2048 + i] = v[(g / 4) * 2048 + i] * gate;
}
kernel void ple_add(device float *streams, device const float *gate, device const float *conv, PARAM,
                    uint i [[thread_position_in_grid]]) {
    if (i < p[0] * 8192)
        streams[i] += gate[i] + conv[i];
}

// Three interleaved M-RoPE axes, identical for text positions.
inline uint3 position_ids(constant uint *p, uint t) {
    if (!p[3])
        return uint3(p[2] + t);
    uint cell = p[4] + t;
    return uint3(p[2], p[2] + cell / p[3], p[2] + cell % p[3]);
}
inline float rotary(device const float *x, device const float *norm_w, uint i, uint3 pos, float scale) {
    float a = x[i] * norm_w[i] * scale;
    if (i >= 64)
        return a;
    uint j = i ^ 32;
    float b = x[j] * norm_w[j] * scale;
    float angle = float(pos[(i % 32) % 3]) * pow(1e7f, -float(i % 32) / 32.f);
    return a * cos(angle) + (i < 32 ? -b : b) * sin(angle);
}
// The Q projection interleaves each head's query and output gate.
kernel void rope_cache(device float *query, device half *keys, device half *values, device const float *q,
                       device const float *k, device const float *v, device const float *qn,
                       device const float *kn, PARAM, uint id [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32, t = g / 18, h = g % 18;
    if (t >= p[0])
        return;
    uint pos = p[1] + t;
    bool is_q = h < 16;
    device const float *src = is_q ? q + (t * 16 + h) * 512 : k + (t * 2 + h - 16) * 256;
    device const float *w = is_q ? qn : kn;
    float ss = 0;
    for (uint i = lane; i < 256; i += 32)
        ss += src[i] * src[i];
    float scale = rsqrt(simd_sum(ss) / 256 + 1e-6f);
    for (uint i = lane; i < 256; i += 32) {
        float x = rotary(src, w, i, position_ids(p, t), scale);
        if (is_q)
            query[(t * 16 + h) * 256 + i] = x;
        else {
            uint at = (pos * 2 + h - 16) * 256 + i;
            keys[at] = half(x);
            values[at] = half(v[(t * 2 + h - 16) * 256 + i]);
        }
    }
}
kernel void index_cache(device float *query, device half *raw, device const float *qk,
                        device const float *w, device uint4 *starts, PARAM,
                        uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32, t = g / 5, h = g % 5;
    if (t >= p[0])
        return;
    device const float *src = qk + (t * 5 + h) * 128;
    if (h == 4) {
        if (!lane && (p[1] + t) % 4 == 0)
            starts[(p[1] + t) / 4] = uint4(position_ids(p, t), 0);
        for (uint i = lane; i < 128; i += 32)
            raw[(p[1] + t) * 128 + i] = half(src[i]);
        return;
    }
    float ss = 0;
    for (uint i = lane; i < 128; i += 32)
        ss += src[i] * src[i];
    float scale = rsqrt(simd_sum(ss) / 128 + 1e-6f);
    for (uint i = lane; i < 128; i += 32)
        query[(t * 4 + h) * 128 + i] = rotary(src, w, i, position_ids(p, t), scale);
}
kernel void compress(device half *keys, device const half *raw, device const float *w,
                     device const uint4 *starts, PARAM, uint id [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32 + p[0];
    if (g >= p[1])
        return;
    float x[4];
    float ss = 0;
    for (uint j = 0; j < 4; j++) {
        uint i = j * 32 + lane;
        float sum = 0;
        for (uint r = 0; r < 4; r++)
            sum += float(raw[(g * 4 + r) * 128 + i]);
        x[j] = sum * .25f;
        ss += x[j] * x[j];
    }
    float scale = rsqrt(simd_sum(ss) / 128 + 1e-6f);
    for (uint j = 0; j < 4; j++) {
        uint i = j * 32 + lane;
        float a = x[j] * w[i];
        if (j < 2) {
            float angle = float(starts[g][lane % 3]) * pow(1e7f, -float(lane) / 32.f);
            a = a * cos(angle) + (j == 0 ? -1.f : 1.f) * x[j ^ 1] * w[i ^ 32] * sin(angle);
        }
        keys[g * 128 + i] = half(a * scale);
    }
}
kernel void index_score(device float *scores, device const float *query, device const half *keys, PARAM,
                        uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = id / 32, t = row / p[2], g = row % p[2];
    if (t >= p[0] || g >= (p[1] + t + 1) / 4)
        return;
    float4 key = float4(*(device const half4 *)(keys + g * 128 + lane * 4));
    float score = 0;
    for (uint h = 0; h < 4; h++)
        score +=
            max(0.f, simd_sum(dot(key, *(device const float4 *)(query + (t * 4 + h) * 128 + lane * 4))));
    if (!lane)
        scores[row] = score;
}
// Choose exactly 512 completed blocks, including stable handling of tied scores.
// Nonnegative FP32 scores have the same unsigned-integer and numeric order.
kernel void select_blocks(device uint *selected, device const uint *scores, PARAM,
                          uint tid [[thread_index_in_threadgroup]],
                          uint t [[threadgroup_position_in_grid]]) {
    uint groups = (p[1] + t + 1) / 4;
    if (groups <= 512)
        return;
    threadgroup atomic_uint hist[256];
    threadgroup uint prefix, mask, rank, counts[256], ties[256];
    if (!tid) {
        prefix = 0;
        mask = 0;
        rank = 512;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    scores += t * p[2];
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < groups; i += 256) {
            uint s = scores[i];
            if ((s & mask) == prefix)
                atomic_fetch_add_explicit(&hist[(s >> shift) & 255], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!tid) {
            for (int b = 255; b >= 0; b--) {
                uint n = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (rank <= n) {
                    prefix |= uint(b) << shift;
                    mask |= 255u << shift;
                    break;
                }
                rank -= n;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint begin = groups * tid / 256, end = groups * (tid + 1) / 256, better = 0, equal = 0;
    for (uint i = begin; i < end; i++) {
        better += (scores[i] > prefix);
        equal += (scores[i] == prefix);
    }
    counts[tid] = better;
    ties[tid] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        uint total = 0, eq = 0;
        for (uint j = 0; j < 256; j++) {
            uint n = counts[j];
            counts[j] = total;
            total += n;
        }
        for (uint j = 0; j < 256; j++) {
            uint n = ties[j];
            ties[j] = total + eq;
            eq += n;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    better = counts[tid];
    equal = ties[tid];
    for (uint i = begin; i < end; i++) {
        if (scores[i] > prefix)
            selected[t * 512 + better++] = i;
        else if (scores[i] == prefix && equal < 512)
            selected[t * 512 + equal++] = i;
    }
}
kernel void attention(device float *partial, device const float *q, device const half *keys,
                      device const half *values, device const uint *selected, PARAM,
                      uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint tile = id / 32 % p[2], head = id / 32 / p[2] % 16, t = id / 32 / p[2] / 16;
    if (t >= p[0])
        return;
    uint len = p[1] + t + 1, count = min(len / 4, 512u) * 4 + len % 4;
    uint begin = tile * 32, end = min(count, begin + 32);
    float4 q0 = *(device const float4 *)(q + (t * 16 + head) * 256 + lane * 4);
    float4 q1 = *(device const float4 *)(q + (t * 16 + head) * 256 + lane * 4 + 128);
    float high = -INFINITY, total = 0;
    float4 v0 = 0, v1 = 0;
    for (uint j = begin; j < end; j++) {
        uint pos = j;
        if (len / 4 > 512)
            pos = j < 2048 ? selected[t * 512 + j / 4] * 4 + j % 4 : len / 4 * 4 + j - 2048;
        uint at = (pos * 2 + head / 8) * 256 + lane * 4;
        float s = simd_sum(dot(q0, float4(*(device const half4 *)(keys + at))) +
                           dot(q1, float4(*(device const half4 *)(keys + at + 128)))) /
                  16.f;
        float next = max(high, s), a = fast::exp(high - next), b = fast::exp(s - next);
        v0 = v0 * a + b * float4(*(device const half4 *)(values + at));
        v1 = v1 * a + b * float4(*(device const half4 *)(values + at + 128));
        total = total * a + b;
        high = next;
    }
    device float *dst = partial + (id / 32) * 260;
    *(device float4 *)(dst + lane * 4) = v0;
    *(device float4 *)(dst + lane * 4 + 128) = v1;
    if (!lane) {
        dst[256] = high;
        dst[257] = total;
    }
}
kernel void attn_finish(device float *out, device const float *partial, device const float *qgate, PARAM,
                        uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32, t = g / 16;
    if (t >= p[0])
        return;
    uint len = p[1] + t + 1, tiles = (min(512u, len / 4) * 4 + len % 4 + 31) / 32;
    partial += g * p[2] * 260;
    float hi = -INFINITY;
    for (uint j = 0; j < tiles; j++)
        hi = max(hi, partial[j * 260 + 256]);
    float total = 0;
    float4 v0 = 0, v1 = 0;
    for (uint j = 0; j < tiles; j++) {
        device const float *s = partial + j * 260;
        float w = fast::exp(s[256] - hi);
        total += s[257] * w;
        v0 += *(device const float4 *)(s + lane * 4) * w;
        v1 += *(device const float4 *)(s + 128 + lane * 4) * w;
    }
    for (uint j = 0; j < 4; j++) {
        uint i = lane * 4 + j;
        out[g * 256 + i] = v0[j] / total * sigmoid(qgate[g * 512 + 256 + i]);
        out[g * 256 + 128 + i] = v1[j] / total * sigmoid(qgate[g * 512 + 384 + i]);
    }
}
// One SIMD group per 256 logits. Ties select the lowest vocabulary ID.
kernel void argmax_part(device uint2 *out, device const float *logits, PARAM,
                        uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint group = id / 32, first = group * 256;
    if (first >= 248320)
        return;
    float best = -INFINITY;
    uint ix = UINT_MAX;
    bool valid = true;
    for (uint i = first + lane; i < min(first + 256, 248320u); i += 32) {
        float value = logits[i];
        valid = valid && isfinite(value);
        if (value > best) {
            best = value;
            ix = i;
        }
    }
    valid = simd_all(valid);
    float high = simd_max(best);
    ix = simd_min(best == high ? ix : UINT_MAX);
    if (!lane)
        out[group] = uint2(as_type<uint>(high), valid ? ix : UINT_MAX);
}
kernel void argmax(device uint *out, device const uint2 *parts, PARAM,
                   uint lane [[thread_index_in_simdgroup]]) {
    float best = -INFINITY;
    uint ix = UINT_MAX;
    bool valid = true;
    for (uint g = lane; g < (248320 + 255) / 256; g += 32) {
        uint2 candidate = parts[g];
        float value = as_type<float>(candidate.x);
        valid = valid && candidate.y != UINT_MAX;
        if (value > best || (value == best && candidate.y < ix)) {
            best = value;
            ix = candidate.y;
        }
    }
    valid = simd_all(valid);
    float high = simd_max(best);
    ix = simd_min(best == high ? ix : UINT_MAX);
    if (!lane)
        out[0] = valid ? ix : UINT_MAX;
}
// Four adjacent output rows share a register tile of the activation vector.
// Each lane consumes eight consecutive weights from each row's packed group.
kernel void project4(device float *out, device const uint *weight, device const float *input,
                     device const uint *routes, PARAM, uint id [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint cols = p[0], rows = p[1], choices = p[3], sg = id / 32;
    uint row = (sg % (rows / 4)) * 4, slot = sg / (rows / 4);
    if (slot >= p[2] * choices)
        return;
    uint token = slot / choices, choice = slot % choices;
    uint expert = choices == 1 ? 0 : routes[slot];
    uint stride = cols / 64 * 9;
    weight += (ulong(expert) * rows + row) * stride;
    input += ((token + p[6]) * (p[4] ? choices : 1) + (p[4] ? choice : 0)) * cols;
    float4 sums = 0;
    for (uint c = lane * 8; c < cols; c += 256) {
        float4 x0 = *(device const float4 *)(input + c), x1 = *(device const float4 *)(input + c + 4);
        float sx = dot(x0 + x1, float4(1));
        const float4 adjust = float4(1.f, 1.f / 16, 1.f / 256, 1.f / 4096);
        x0 *= adjust;
        x1 *= adjust;
        for (uint r = 0; r < 4; r++) {
            device const uint *g = weight + r * stride + c / 64 * 9;
            uint w = g[1 + (lane & 7)], hi = w >> 16;
            float2 sb = float2(as_type<half2>(g[0]));
            float4 lo_q = float4(w & 15, w & 240, w & 3840, w & 61440);
            float4 hi_q = float4(hi & 15, hi & 240, hi & 3840, hi & 61440);
            sums[r] += sb.x * (dot(lo_q, x0) + dot(hi_q, x1)) + sb.y * sx;
        }
    }
    sums = simd_sum(sums);
    if (!lane) {
        if (p[5])
            for (uint r = 0; r < 4; r++)
                sums[r] = silu(sums[r] * .25f);
        *(device float4 *)(out + slot * rows + row) = sums;
    }
}

#include <metal_simdgroup_matrix>
// One SIMD group per expert compacts its original routing slots in token order.
kernel void expert_groups(device uint *groups, device const uint *ids, PARAM, uint id [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint expert = id / 32, n = p[0], count = 0;
    groups += expert * (n + 1);
    for (uint base = 0; base < n * 8; base += 32) {
        uint slot = base + lane;
        uint match = slot < n * 8 && ids[slot] == expert;
        uint offset = simd_prefix_exclusive_sum(match);
        if (match)
            groups[1 + count + offset] = slot;
        count += simd_sum(match);
    }
    if (!lane)
        groups[0] = count;
}
kernel void expert_tiles(device uint *tiles, device const uint *groups, PARAM, uint lane [[thread_index_in_simdgroup]]) {
    uint total = 0;
    for (uint expert = lane; expert < 256; expert += 32) {
        uint count = (groups[expert * (p[0] + 1)] + 15) / 16;
        uint offset = total + simd_prefix_exclusive_sum(count);
        for (uint i = 0; i < count; i++)
            tiles[1 + offset + i] = expert | ((i * 16) << 8);
        total += simd_sum(count);
    }
    if (!lane)
        tiles[0] = total;
}
// One threadgroup computes 16 prompt tokens by 32 output channels. Unpack
// each affine weight tile once for all sixteen tokens, accumulating in FP32.
kernel void project_mm(device float *out, device const uint *weight, device const float *input,
                       device const uint *groups, device const uint *tiles, PARAM,
                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    uint cols = p[0], rows = p[1], n = p[2], tile = tg / (rows / 32), row = tg % (rows / 32) * 32;
    uint first = tile * 16, count = n;
    bool routed = p[3] != 1;
    if (routed) {
        if (tile >= tiles[0])
            return;
        uint task = tiles[tile + 1], expert = task & 255;
        groups += expert * (n + 1);
        first = task >> 8;
        count = groups[0];
        weight += ulong(expert) * rows * (cols / 64 * 9);
    }
    uint t = tid / 16, c = (tid % 16) * 2, slot = first + t;
    if (routed && slot < count)
        slot = groups[1 + slot];
    uint src = routed && !p[4] ? slot / 8 : slot;
    threadgroup float a[16 * 32], b[32 * 32];
    simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint k = 0; k < cols; k += 32) {
        float2 x = first + t < count ? *(device const float2 *)(input + src * cols + k + c) : float2(0);
        *(threadgroup float2 *)(a + t * 32 + c) = x;
        uint r = tid / 8, j = (tid % 8) * 4;
        device const uint *g = weight + (row + r) * (cols / 64 * 9) + (k / 64) * 9;
        uint w = g[1 + ((k + j) % 64) / 8] >> (j % 8 * 4);
        float2 sb = float2(as_type<half2>(g[0]));
        float4 values = sb.y + sb.x * float4(w & 15, (w >> 4) & 15, (w >> 8) & 15, (w >> 12) & 15);
        for (uint m = 0; m < 4; m++)
            b[(j + m) * 32 + r] = values[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_float8x8 av, bv;
            simdgroup_load(av, a + (sg / 4) * 8 * 32 + j, 32);
            simdgroup_load(bv, b + j * 32 + (sg % 4) * 8, 32);
            simdgroup_multiply_accumulate(sum, av, bv, sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum, a + (sg / 4) * 8 * 32 + (sg % 4) * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * 32; i += 256) {
        uint t = first + i / 32;
        if (t < count) {
            if (routed)
                t = groups[1 + t];
            float v = a[i];
            out[t * rows + row + i % 32] = p[5] ? silu(v * .25f) : v;
        }
    }
}
