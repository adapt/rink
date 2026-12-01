// Compiled by NVRTC. Matrix projections use cuBLAS on the same CUDA stream.
using bf = unsigned short;
using byte = unsigned char;
using u32 = unsigned;
struct Params {
    int rows, hidden, heads, kv, position, window, ring, parts;
    int experts, first_expert, local_experts, topk, input, output, first_vocab, vocab;
    float eps, theta, scale, routed_scale;
    int routed_input, thinking, layer;
};
#define ENTRY extern "C" __global__
#define INLINE __device__ __forceinline__
INLINE bf pack(float x) {
    bf y;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(y) : "f"(x));
    return y;
}
INLINE float unpack(bf x) { return __uint_as_float((u32)x << 16); }
INLINE float rounded(float x) { return unpack(pack(x)); }
INLINE float warp_sum(float x) {
    for (int d = 16; d; d /= 2)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
INLINE float sum_block(float x) {
    __shared__ float sh[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (lane == 0)
        sh[warp] = x;
    __syncthreads();
    if (warp == 0) {
        float s = warp_sum(lane < blockDim.x / 32 ? sh[lane] : 0.f);
        if (lane == 0)
            sh[0] = s;
    }
    __syncthreads();
    x = sh[0];
    __syncthreads();
    return x;
}
// One small all-reduce per rank, with one CTA for each 512 floats. Peers
// signal arrival into local memory. A second barrier protects in-place writes
// until every peer has consumed the same partition of the input.
using counter = unsigned long long;
struct Peer {
    counter *signals;
    float4 *residual, *branch;
};
struct PeerGroup {
    counter rank, size;
    Peer peers[8];
};
INLINE void peer_barrier(const PeerGroup *group, int phase, counter epoch) {
    int lane = threadIdx.x;
    if (lane < group->size) {
        int base = 32 + (blockIdx.x * 2 + phase) * 8;
        counter *send = group->peers[lane].signals + base + group->rank;
        const counter *receive = group->peers[group->rank].signals + base + lane;
        asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(send), "l"(epoch) : "memory");
        counter arrived;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(arrived)
                         : "l"(receive)
                         : "memory");
        } while (arrived != epoch);
    }
    __syncthreads();
}
ENTRY void peer_sum(const PeerGroup *group, Params p) {
    __shared__ counter epoch;
    if (!threadIdx.x)
        epoch = ++group->peers[group->rank].signals[blockIdx.x];
    __syncthreads();
    peer_barrier(group, 0, epoch);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 value = {};
    if (i < p.output / 4) {
        for (int r = 0; r < group->size; r++) {
            const Peer &peer = group->peers[r];
            float4 x = (p.routed_input ? peer.branch : peer.residual)[i];
            value.x += x.x;
            value.y += x.y;
            value.z += x.z;
            value.w += x.w;
        }
    }
    __syncthreads();
    peer_barrier(group, 1, epoch);
    if (i < p.output / 4) {
        const Peer &self = group->peers[group->rank];
        (p.routed_input ? self.branch : self.residual)[i] = value;
    }
}
ENTRY void embed(float *residual, const float *w, const u32 *ids, Params p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.rows * p.hidden)
        return;
    int id = (int)ids[i / p.hidden] - p.first_vocab;
    residual[i] = id >= 0 && id < p.vocab ? w[(long long)id * p.hidden + i % p.hidden] : 0.f;
}
ENTRY void input_norm(bf *dst, const float *x, const float *w, Params p) {
    int base = blockIdx.x * p.hidden;
    float sum = 0;
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x)
        sum = fmaf(x[base + j], x[base + j], sum);
    float inv = rsqrtf(sum_block(sum) / p.hidden + p.eps);
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x)
        dst[base + j] = pack(x[base + j] * inv * w[j]);
}
ENTRY void residual_coefficients(float2 *coeff, const float *gate, Params p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.hidden) {
        float s = gate[i], e = expf(-s), b = 1.f / (1.f + e);
        float a = s < 1 ? sqrtf(1.f - b * b) : b * sqrtf(2.f * e + e * e);
        coeff[i] = make_float2(a, b);
    }
}
ENTRY void boundary(float *residual, bf *next, const float *branch, const float *post,
                    const float2 *coeff, const float *norm_weight, Params p) {
    int base = blockIdx.x * p.hidden;
    float sum = 0;
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x) {
        float x = rounded(branch[base + j]);
        sum = fmaf(x, x, sum);
    }
    float inv = rsqrtf(sum_block(sum) / p.hidden + p.eps);
    sum = 0;
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x) {
        float2 c = coeff[j];
        float x = fmaf(c.y, rounded(branch[base + j]) * inv * post[j], c.x * residual[base + j]);
        residual[base + j] = x;
        sum = fmaf(x, x, sum);
    }
    inv = rsqrtf(sum_block(sum) / p.hidden + p.eps);
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x)
        next[base + j] = pack(residual[base + j] * inv * norm_weight[j]);
}
// Shard single-token RMS reductions across SMs. Each following warp
// combines the (at most 32) partial sums from the preceding graph node.
INLINE float inverse_rms(const float *parts, Params p) {
    int lane = threadIdx.x % 32;
    float sum = warp_sum(lane < gridDim.x ? parts[lane] : 0.f);
    return rsqrtf(__shfl_sync(0xffffffff, sum, 0) / p.hidden + p.eps);
}
ENTRY void branch_stats(float *stats, const float *branch, Params p) {
    float sum = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.hidden; i += blockDim.x * gridDim.x) {
        float x = rounded(branch[i]);
        sum = fmaf(x, x, sum);
    }
    sum = sum_block(sum);
    if (!threadIdx.x)
        stats[blockIdx.x] = sum;
}
ENTRY void add_shared_stats(float *branch, const float *scale, float *stats, Params p) {
    float inv = inverse_rms(stats, p), sum = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.hidden; i += blockDim.x * gridDim.x) {
        float shared = rounded(rounded(branch[p.hidden + i]) * inv * scale[i]);
        float x = rounded(rounded(branch[i]) + shared);
        branch[i] = x;
        sum = fmaf(x, x, sum);
    }
    sum = sum_block(sum);
    if (!threadIdx.x)
        stats[32 + blockIdx.x] = sum;
}
ENTRY void mix_residual(float *residual, const float *branch, const float *post,
                        const float2 *coeff, float *stats, Params p) {
    float inv = inverse_rms(stats + (p.routed_input ? 32 : 0), p), sum = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.hidden; i += blockDim.x * gridDim.x) {
        float2 gate = coeff[i];
        float x = fmaf(gate.y, rounded(branch[i]) * inv * post[i], gate.x * residual[i]);
        residual[i] = x;
        sum = fmaf(x, x, sum);
    }
    sum = sum_block(sum);
    if (!threadIdx.x)
        stats[(p.routed_input ? 0 : 32) + blockIdx.x] = sum;
}
ENTRY void finish_norm(bf *next, const float *residual, const float *weight, const float *stats,
                       Params p) {
    float inv = inverse_rms(stats + (p.routed_input ? 0 : 32), p);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.hidden; i += blockDim.x * gridDim.x)
        next[i] = pack(residual[i] * inv * weight[i]);
}
ENTRY void relu2(bf *dst, const float *src, Params p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.rows * p.output) {
        float x = fmaxf(rounded(src[i]), 0.f);
        dst[i] = pack(x * x);
    }
}
INLINE int physical(int pos, const u32 *pages, const Params &p) {
    return p.window ? pos % p.ring : (int)pages[pos / 128] * 128 + pos % 128;
}
// One block per Q/K/V head. Local layers rotate neighboring dimensions.
INLINE void write_qkv(bf *query, bf *keys, bf *values, const float *src, const float *qw,
                       const float *kw, const u32 *pages, Params p) {
    int d = threadIdx.x, heads = p.heads + 2 * p.kv, row = blockIdx.x / heads,
        h = blockIdx.x % heads;
    int pos = p.position + row;
    float x = rounded(src[(row * heads + h) * 128 + d]);
    if (h >= p.heads + p.kv) {
        values[((long long)physical(pos, pages, p) * p.kv + h - p.heads - p.kv) * 128 + d] =
            pack(x);
        return;
    }
    float inv = rsqrtf(sum_block(x * x) * (1.f / 128) + p.eps);
    x = rounded(x * inv * (h < p.heads ? qw[d] : kw[d]));
    if (p.window) {
        float other = __shfl_xor_sync(0xffffffff, x, 1), s, c;
        sincosf(pos * powf(p.theta, -(float)(d & ~1) / 128.f), &s, &c);
        x = (d & 1) ? fmaf(other, s, x * c) : fmaf(-other, s, x * c);
    }
    if (h < p.heads)
        query[(row * p.heads + h) * 128 + d] = pack(x);
    else
        keys[((long long)physical(pos, pages, p) * p.kv + h - p.heads) * 128 + d] = pack(x);
}
// The descriptor is uploaded with the input token on every decode. All
// captured kernels see the selected slot, including when its page map changes.
struct DecodeState {
    unsigned token, position;
    unsigned long long ring;
    const u32 *pages;
    __device__ bf *const *kv() const { return reinterpret_cast<bf *const *>(this + 1); }
};
static_assert(sizeof(DecodeState) == 24, "invalid decode descriptor header");
ENTRY void prepare_qkv(bf *query, bf *keys, bf *values, const float *src, const float *qw,
                       const float *kw, const u32 *pages, Params p) {
    write_qkv(query, keys, values, src, qw, kw, pages, p);
}
ENTRY void decode_qkv(bf *query, const float *src, const float *qw, const float *kw,
                      const DecodeState *state, Params p) {
    p.position = state->position;
    p.ring = state->ring;
    write_qkv(query, state->kv()[2 * p.layer], state->kv()[2 * p.layer + 1], src, qw, kw, state->pages, p);
}
// Split long contexts over CTAs; a warp owns each 128-wide dot product.
INLINE void attention_partial(float *partial, const bf *query, const bf *keys, const bf *values,
                     const u32 *pages, Params p) {
    int part = blockIdx.x % p.parts, q = blockIdx.x / p.parts, row = q / p.heads, h = q % p.heads;
    int last = p.position + row + 1, first = p.window ? max(0, last - p.window) : 0;
    int span = (last - first + p.parts - 1) / p.parts, lo = first + part * span,
        hi = min(last, lo + span);
    int d = threadIdx.x, lane = d % 32, warp = d / 32, kh = h / (p.heads / p.kv);
    __shared__ float scores[32], probs[32];
    __shared__ long long offsets[32];
    float acc = 0.f, denom = 0.f, mx = -__int_as_float(0x7f800000);
    float qr[4];
    for (int i = 0; i < 4; ++i)
        qr[i] = unpack(query[q * 128 + lane + i * 32]);
    for (int base = lo; base < hi; base += 32) {
        int n = min(32, hi - base);
        if (d < n)
            offsets[d] = ((long long)physical(base + d, pages, p) * p.kv + kh) * 128;
        __syncthreads();
        for (int j = warp; j < n; j += 4) {
            float sum = 0.f;
            for (int i = 0; i < 4; ++i)
                sum = fmaf(qr[i], unpack(keys[offsets[j] + lane + i * 32]), sum);
            sum = warp_sum(sum);
            if (!lane)
                scores[j] = sum * p.scale;
        }
        __syncthreads();
        float top = lane < n ? scores[lane] : -__int_as_float(0x7f800000);
        for (int step = 16; step; step /= 2)
            top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, step));
        float next = fmaxf(mx, top), prior = expf(mx - next);
        float prob = lane < n ? expf(scores[lane] - next) : 0.f;
        if (d < n)
            probs[d] = prob;
        float sum = warp_sum(prob);
        denom = fmaf(denom, prior, __shfl_sync(0xffffffff, sum, 0));
        acc *= prior;
        __syncthreads();
        for (int j = 0; j < n; ++j)
            acc = fmaf(probs[j], unpack(values[offsets[j] + d]), acc);
        mx = next;
        __syncthreads();
    }
    float *out = partial + (long long)blockIdx.x * 130;
    out[d] = acc;
    if (d == 0) {
        out[128] = mx;
        out[129] = denom;
    }
}
ENTRY void attention(float *partial, const bf *query, const bf *keys, const bf *values,
                     const u32 *pages, Params p) {
    attention_partial(partial, query, keys, values, pages, p);
}
INLINE int decode_parts(const DecodeState *state, const Params &p) {
    int length = state->position + 1;
    return min(((p.window ? min(length, p.window) : length) + 31) / 32, 256);
}
ENTRY void decode_attention(float *partial, const bf *query, const DecodeState *state, Params p) {
    p.position = state->position;
    p.ring = state->ring;
    p.parts = decode_parts(state, p);
    if (blockIdx.x < p.heads * p.parts)
        attention_partial(partial, query, state->kv()[2 * p.layer], state->kv()[2 * p.layer + 1], state->pages, p);
}
INLINE void merge_parts(bf *output, const float *partial, Params p) {
    int q = blockIdx.x, d = threadIdx.x;
    const float *rows = partial + (long long)q * p.parts * 130;
    float mx = rows[128];
    for (int a = 1; a < p.parts; a++)
        mx = fmaxf(mx, rows[a * 130 + 128]);
    float sum = 0, denom = 0;
    for (int a = 0; a < p.parts; a++) {
        float scale = expf(rows[a * 130 + 128] - mx);
        denom = fmaf(scale, rows[a * 130 + 129], denom);
        sum = fmaf(scale, rows[a * 130 + d], sum);
    }
    output[q * 128 + d] = pack(sum / denom);
}
ENTRY void merge_attention(bf *output, const float *partial, Params p) {
    merge_parts(output, partial, p);
}
ENTRY void decode_merge(bf *output, const float *partial, const DecodeState *state, Params p) {
    p.parts = decode_parts(state, p);
    if (p.parts <= 4) {
        merge_parts(output, partial, p);
        return;
    }
    const float *rows = partial + (long long)blockIdx.x * p.parts * 130;
    __shared__ float scales[256], warp_max[4], maximum;
    int d = threadIdx.x;
    float mx = -__int_as_float(0x7f800000);
    for (int a = d; a < p.parts; a += 128)
        mx = fmaxf(mx, rows[a * 130 + 128]);
    for (int k = 16; k; k /= 2)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, k));
    if (d % 32 == 0)
        warp_max[d / 32] = mx;
    __syncthreads();
    if (!d)
        maximum = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
    __syncthreads();
    float denom = 0.f;
    for (int a = d; a < p.parts; a += 128) {
        float scale = expf(rows[a * 130 + 128] - maximum);
        scales[a] = scale;
        denom = fmaf(scale, rows[a * 130 + 129], denom);
    }
    denom = sum_block(denom);
    float v = 0.f;
    for (int a = 0; a < p.parts; a++)
        v = fmaf(scales[a], rows[a * 130 + d], v);
    output[blockIdx.x * 128 + d] = pack(v / denom);
}
// A warp selects one token’s experts. Equal scores keep the lower expert id.
ENTRY void route(int *ids, float *weights, const float *logits, const float *bias, Params p) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= p.rows)
        return;
    unsigned scores[8];
    float raw[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int e = j * 32 + lane;
        raw[j] = 0.f;
        scores[j] = 0;
        if (e < p.experts) {
            raw[j] = 1.f / (1.f + expf(-logits[row * p.experts + e]));
            float score = raw[j] + bias[e];
            unsigned bits = __float_as_uint(score == 0.f ? 0.f : score);
            scores[j] = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
        }
    }
    float total = 0.f;
    int local = 0;
    for (int k = 0; k < p.topk; k++) {
        unsigned best = scores[0];
        int index = 0;
#pragma unroll
        for (int j = 1; j < 8; j++) {
            if (scores[j] > best) {
                best = scores[j];
                index = j;
            }
        }
        unsigned top = __reduce_max_sync(0xffffffff, best);
        int e = __reduce_min_sync(0xffffffff, best == top ? 32 * index + lane : 256);
        float value = __shfl_sync(0xffffffff, raw[index], e % 32);
        if (lane == e % 32)
            scores[index] = 0;
        if (!lane) {
            ids[row * p.topk + k] = e - p.first_expert;
            if (p.rows == 1 && e >= p.first_expert && e < p.first_expert + p.local_experts)
                ids[p.topk + 1 + local++] = k;
            weights[row * p.topk + k] = value;
            total += value;
        }
    }
    if (!lane && p.rows == 1)
        ids[p.topk] = local;
    if (!lane)
        for (int k = 0; k < p.topk; k++)
            weights[row * p.topk + k] *= p.routed_scale / total;
}
INLINE float fp4(unsigned n) {
    // E2M1 positive codes: 0, .5, 1, 1.5, 2, 3, 4, 6.
    float value = 0.5f * float((0xc8643210u >> ((n & 7) * 4)) & 15);
    return n & 8 ? -value : value;
}
INLINE float e8m0(byte exponent) {
    return __uint_as_float(exponent == 0     ? 0x00400000u
                           : exponent == 255 ? 0x7fc00000u
                                             : unsigned(exponent) << 23);
}
// Simulate the reference MXFP8 activation round trip (E4M3, groups of 32).
ENTRY void mx_activation(bf *out, const bf *in, const int *ids, Params p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.rows * p.input)
        return;
    if (p.routed_input && (ids[i / p.input] < 0 || ids[i / p.input] >= p.local_experts))
        return;
    float x = unpack(in[i]), peak = fabsf(x);
    for (int j = 16; j; j /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, j));
    if (peak == 0.f) {
        out[i] = 0;
        return;
    }
    int exp = max(-127, ilogbf(peak) - 8);
    exp += peak > ldexpf(448.f, exp);
    float v = ldexpf(x, -exp);
    int quantum = max(-9, ilogbf(fmaxf(fabsf(v), 0x1p-9f)) - 3);
    float r = rintf(ldexpf(v, -quantum));
    out[i] = pack(ldexpf(fminf(448.f, fmaxf(-448.f, ldexpf(r, quantum))), exp));
}
// Each warp reads one [8 outputs, 32 inputs] block. Arrange each lane's
// four FP4 pairs in the operand order of two m16n8k16 tensor-core operations.
ENTRY void pack_experts(unsigned *dst, byte *dst_scales, const unsigned *src,
                        const byte *scales, Params p) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tile = i / 32;
    int groups = p.input / 32;
    if (tile >= (long long)p.local_experts * (p.output / 8) * groups)
        return;
    int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int k = tile % groups;
    long long src_group = ((tile / groups) * 8 + g) * groups + k;
    unsigned word = src[src_group * 4 + t];
    unsigned packed = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned part = __shfl_sync(0xffffffff, word, g * 4 + j);
        unsigned pair = (part >> (8 * t)) & 255u;
        // In each halfword store four successive K fragments. Swap magnitude
        // codes 0 and 1 so every nonzero code needs the same exponent addition.
        pair ^= ((~(pair | (pair >> 1)) >> 1) & 0x11u);
        packed |= (pair & 15u) << (4 * j);
        packed |= (pair >> 4) << (16 + 4 * j);
    }
    dst[i] = packed;
    if (!t)
        dst_scales[tile * 8 + g] = scales[src_group];
}
INLINE unsigned weight_pair(unsigned bits, byte exponent) {
    // Two independent BF16 lanes. The MX exponent is shared by both weights.
    unsigned mag = bits & 0x00070007u;
    unsigned sign = (bits & 0x00080008u) << 12;
    if (exponent > 1 && exponent < 253) {
        unsigned base = unsigned(exponent - 1) * 0x00800080u;
        return sign | ((base + (mag << 6)) & __vcmpne2(mag, 0x00010001u));
    }
    unsigned codes = bits ^ ((~(bits | (bits >> 1)) >> 1) & 0x00010001u);
    float scale = e8m0(exponent);
    return pack(fp4(codes & 15) * scale) | (unsigned(pack(fp4((codes >> 16) & 15) * scale)) << 16);
}
// A CTA computes eight output channels. The warps split K and read adjacent
// words of exactly the same packed tiles used by the grouped prefill path.
template <bool UP>
__device__ void expert_project(bf *out, const bf *in, const byte *w, const byte *scales,
                               const int *ids, Params p) {
    int channel_tiles = p.output / 8;
    int slot = blockIdx.x / channel_tiles;
    int channel = blockIdx.x % channel_tiles;
    int e = ids[slot];
    if (e < 0 || e >= p.local_experts)
        return;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int g = lane / 4, t = lane % 4, groups = p.input / 32;
    auto x = in + (long long)(UP ? slot / p.topk : slot) * p.input;
    long long start = ((long long)e * channel_tiles + channel) * groups;
    const unsigned *words = reinterpret_cast<const unsigned *>(w);
    float sums[4] = {};
    for (int k = warp; k < groups; k += 8) {
        unsigned word = words[(start + k) * 32 + lane];
        byte exponent = scales[(start + k) * 8 + g];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned weights = weight_pair(word >> (j * 4), exponent);
            unsigned pair = *reinterpret_cast<const unsigned *>(x + k * 32 + j * 8 + 2 * t);
            sums[j] = fmaf(unpack(bf(pair)), unpack(bf(weights)), sums[j]);
            sums[j] = fmaf(unpack(bf(pair >> 16)), unpack(bf(weights >> 16)), sums[j]);
        }
    }
    float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    sum += __shfl_down_sync(0xffffffff, sum, 2, 4);
    sum += __shfl_down_sync(0xffffffff, sum, 1, 4);
    __shared__ float partial[8][8];
    if (!t)
        partial[warp][g] = sum;
    __syncthreads();
    if (threadIdx.x < 8) {
        float v = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            v += partial[j][threadIdx.x];
        v = rounded(v);
        if (UP) {
            v = fmaxf(v, 0.f);
            v *= v;
        }
        out[(long long)slot * p.output + channel * 8 + threadIdx.x] = pack(v);
    }
}
// One decode token. Compact routing avoids launching one full output grid
// for every remote expert. Each warp uses MMA on the resident FP4 fragments.
template <bool UP>
__device__ void decode_expert(bf *out, const bf *in, const unsigned *w, const byte *scales,
                              const int *ids, Params p) {
    int chunks = p.output / 8, channel = blockIdx.x % chunks, groups = p.input / 32;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, t = lane % 4;
    __shared__ float partial[4][8];
    for (int local = blockIdx.x / chunks; local < ids[p.topk]; local += gridDim.x / chunks) {
        int slot = ids[p.topk + 1 + local];
        const bf *x = in + (long long)(UP ? 0 : slot) * p.input;
        long long start = ((long long)ids[slot] * chunks + channel) * groups;
        float v[4] = {};
        for (int k = warp; k < groups; k += 4) {
            unsigned word = w[(start + k) * 32 + lane];
            byte exponent = scales[(start + k) * 8 + lane / 4];
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const unsigned *src = reinterpret_cast<const unsigned *>(x + k * 32 + half * 16);
                unsigned a = src[t], b = src[t + 4], bits = word >> (half * 8);
                unsigned w0 = weight_pair(bits, exponent), w1 = weight_pair(bits >> 4, exponent);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%4,%5,%5},{%6,%7},{%0,%1,%2,%3};"
                    : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                    : "r"(a), "r"(b), "r"(w0), "r"(w1));
            }
        }
        if (lane < 4) {
            partial[warp][t * 2] = v[0];
            partial[warp][t * 2 + 1] = v[1];
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            int d = threadIdx.x;
            float value =
                rounded((partial[0][d] + partial[1][d]) + (partial[2][d] + partial[3][d]));
            if (UP) {
                value = fmaxf(value, 0.f);
                value *= value;
            }
            out[(long long)slot * p.output + channel * 8 + d] = pack(value);
        }
        __syncthreads();
    }
}
ENTRY void decode_expert_up(bf *out, const bf *in, const unsigned *w, const byte *scales,
                            const int *ids, Params p) {
    decode_expert<true>(out, in, w, scales, ids, p);
}
ENTRY void decode_expert_down(bf *out, const bf *in, const unsigned *w, const byte *scales,
                              const int *ids, Params p) {
    decode_expert<false>(out, in, w, scales, ids, p);
}
ENTRY void expert_up(bf *out, const bf *in, const byte *w, const byte *scales, const int *ids,
                     Params p) {
    expert_project<true>(out, in, w, scales, ids, p);
}
ENTRY void expert_down(bf *out, const bf *in, const byte *w, const byte *scales, const int *ids,
                       Params p) {
    expert_project<false>(out, in, w, scales, ids, p);
}
ENTRY void expert_norm(bf *values, const float *scales, const int *ids, Params p) {
    int slot = blockIdx.x, e = ids[slot];
    if (e < 0 || e >= p.local_experts)
        return;
    bf *row = values + (long long)slot * p.hidden;
    float sum = 0;
    for (int d = threadIdx.x; d < p.hidden; d += blockDim.x) {
        float x = unpack(row[d]);
        sum = fmaf(x, x, sum);
    }
    float inv = rsqrtf(sum_block(sum) / p.hidden + p.eps);
    for (int d = threadIdx.x; d < p.hidden; d += blockDim.x)
        row[d] = pack(unpack(row[d]) * inv * scales[e * p.hidden + d]);
}
ENTRY void combine(float *out, const bf *values, const float *weights, const int *ids, Params p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.rows * p.hidden)
        return;
    int t = i / p.hidden, d = i % p.hidden;
    float sum = 0;
    for (int k = 0; k < p.topk; k++)
        if (ids[t * p.topk + k] >= 0 && ids[t * p.topk + k] < p.local_experts)
            sum = fmaf(unpack(values[((long long)t * p.topk + k) * p.hidden + d]),
                       weights[t * p.topk + k], sum);
    out[i] = sum;
}
ENTRY void shared_add(float *routed, const float *shared, const float *scale, Params p) {
    int base = blockIdx.x * p.hidden;
    float sum = 0;
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x) {
        float x = rounded(shared[base + j]);
        sum = fmaf(x, x, sum);
    }
    float inv = rsqrtf(sum_block(sum) / p.hidden + p.eps);
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x)
        routed[base + j] =
            rounded(routed[base + j]) + rounded(rounded(shared[base + j]) * inv * scale[j]);
}
ENTRY void argmax(u32 *result, const float *logits, const byte *special, Params p) {
    int tid = threadIdx.x, best = -1;
    float value = -__int_as_float(0x7f800000);
    for (int i = tid; i < p.vocab; i += blockDim.x)
        if ((!p.thinking || !special[i] || (p.thinking == 1 && special[i] == 2)) &&
            logits[i] > value) {
            best = i;
            value = logits[i];
        }
    __shared__ int ids[256];
    __shared__ float vals[256];
    ids[tid] = best;
    vals[tid] = value;
    __syncthreads();
    for (int n = 128; n; n /= 2) {
        if (tid < n && (vals[tid + n] > vals[tid] ||
                        (vals[tid + n] == vals[tid] && ids[tid + n] < ids[tid]))) {
            vals[tid] = vals[tid + n];
            ids[tid] = ids[tid + n];
        }
        __syncthreads();
    }
    if (!tid) {
        result[0] = p.first_vocab + ids[0];
        result[1] = __float_as_uint(vals[0]);
    }
}

// Compact routed slots into tiles. Each token selects an expert at most once.
ENTRY void bucket_routes(int *bins, const int *ids, Params p) {
    int e = blockIdx.x;
    int *bin = bins + e * (p.rows + 1);
    __shared__ int used;
    if (!threadIdx.x)
        used = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < p.rows * p.topk; i += blockDim.x)
        if (ids[i] == e)
            bin[1 + atomicAdd(&used, 1)] = i;
    __syncthreads();
    if (!threadIdx.x)
        bin[0] = used;
}
ENTRY void make_tiles(int *tiles, const int *bins, Params p) {
    int count = 0;
    for (int e = 0; e < p.local_experts; e++) {
        int size = bins[e * (p.rows + 1)];
        for (int row = 0; row < size; row += 64) {
            tiles[1 + 2 * count] = e;
            tiles[2 + 2 * count++] = row;
        }
    }
    tiles[0] = count;
}
INLINE unsigned bf_pair(const bf *row, int k) {
    return *reinterpret_cast<const unsigned *>(row + k);
}
// Assemble each routed activation fragment once. All output-channel warps
// can then load a contiguous vector in the register layout consumed by MMA.
ENTRY void pack_routed(uint4 *packed, const bf *input, const int *bins, const int *tiles,
                       Params p) {
    int groups = p.input / 32;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int g = lane / 4, pair = (lane % 4) * 2;
    for (int job = blockIdx.x; job < tiles[0] * groups; job += gridDim.x) {
        int tile = job / groups, k = (job % groups) * 32 + (warp % 2) * 16 + pair;
        int expert = tiles[1 + tile * 2], start = tiles[2 + tile * 2] + (warp / 2) * 16 + g;
        const int *bin = bins + expert * (p.rows + 1);
        uint4 a = {};
        if (start < bin[0]) {
            int id = bin[start + 1];
            const bf *row = input + (long long)(p.routed_input ? id : id / p.topk) * p.input;
            a.x = bf_pair(row, k);
            a.z = bf_pair(row, k + 8);
        }
        if (start + 8 < bin[0]) {
            int id = bin[start + 9];
            const bf *row = input + (long long)(p.routed_input ? id : id / p.topk) * p.input;
            a.y = bf_pair(row, k);
            a.w = bf_pair(row, k + 8);
        }
        packed[(long long)job * 256 + threadIdx.x] = a;
    }
}
// A warp computes sixteen output channels and up to four 16-token fragments.
// Both matrix operands are reused in registers across the independent MMA tiles.
template <bool UP, int M>
INLINE void expert_tile(bf *out, const uint4 *packed, const unsigned *weights, const byte *scales,
                        const int *slots, int rows, int first, int expert, const Params &p) {
    int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int slot[M][2];
#pragma unroll
    for (int m = 0; m < M; m++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int r = m * 16 + g + j * 8;
            int id = slots[r < rows ? r : 0];
            slot[m][j] = id;
        }
    }
    int groups = p.input / 32;
    long long start = ((long long)expert * (p.output / 8) + first / 8) * groups;
    const unsigned *words = weights + start * 32 + lane;
    const byte *exponents = scales + start * 8 + g;
    float acc[M][2][4] = {};
#pragma unroll 2
    for (int k = 0; k < p.input; k += 32) {
        unsigned bits[2] = {words[k], words[groups * 32 + k]};
        byte exp[2] = {exponents[k / 4], exponents[groups * 8 + k / 4]};
#pragma unroll
        for (int half = 0; half < 2; half++) {
            unsigned w[2][2];
#pragma unroll
            for (int n = 0; n < 2; n++) {
                unsigned pairs = bits[n] >> (half * 8);
                w[n][0] = weight_pair(pairs, exp[n]);
                w[n][1] = weight_pair(pairs >> 4, exp[n]);
            }
#pragma unroll
            for (int m = 0; m < M; m++) {
                uint4 a = packed[(k / 32 * 8 + m * 2 + half) * 32 + lane];
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    float *v = acc[m][n];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(w[n][0]), "r"(w[n][1]));
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
#pragma unroll
        for (int n = 0; n < 2; n++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (16 * m + g + 8 * (j / 2) < rows) {
                    float v = rounded(acc[m][n][j]);
                    if (UP) {
                        v = fmaxf(v, 0.f);
                        v *= v;
                    }
                    int col = first + n * 8 + 2 * t + j % 2;
                    out[(long long)slot[m][j / 2] * p.output + col] = pack(v);
                }
            }
        }
    }
}
template <bool UP>
__device__ void grouped(bf *out, const bf *in, const byte *w, const byte *scales, const int *bins,
                        const int *tiles, Params p) {
    int channels = (p.output + 63) / 64;
    int tasks = tiles[0] * channels;
    for (int job = blockIdx.x; job < tasks; job += gridDim.x) {
        int tile = job / channels, first = (job % channels) * 64 + (threadIdx.x / 32) * 16;
        if (first >= p.output)
            continue;
        int e = tiles[1 + tile * 2], offset = tiles[2 + tile * 2];
        const int *bin = bins + e * (p.rows + 1);
        int rows = min(64, bin[0] - offset);
        const unsigned *weights = reinterpret_cast<const unsigned *>(w);
        const int *slots = bin + 1 + offset;
        const uint4 *packed =
            reinterpret_cast<const uint4 *>(in) + (long long)tile * (p.input / 32) * 256;
        if (rows > 32)
            expert_tile<UP, 4>(out, packed, weights, scales, slots, rows, first, e, p);
        else if (rows > 16)
            expert_tile<UP, 2>(out, packed, weights, scales, slots, rows, first, e, p);
        else
            expert_tile<UP, 1>(out, packed, weights, scales, slots, rows, first, e, p);
    }
}
ENTRY void grouped_up(bf *out, const bf *in, const byte *w, const byte *scales, const int *bins,
                      const int *tiles, Params p) {
    grouped<true>(out, in, w, scales, bins, tiles, p);
}
ENTRY void grouped_down(bf *out, const bf *in, const byte *w, const byte *scales, const int *bins,
                        const int *tiles, Params p) {
    grouped<false>(out, in, w, scales, bins, tiles, p);
}

// Paged FlashAttention prefill. One CTA reuses a 32-key tile for 16 queries,
// and holds its output fragments in registers across online softmax updates.
INLINE void bf_mma(float (&acc)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
ENTRY void attention_tile(float *partial, const bf *q, const bf *keys, const bf *values,
                          const u32 *pages, Params p) {
    int part = blockIdx.x % p.parts, head = blockIdx.x / p.parts % p.heads,
        first_q = (blockIdx.x / (p.parts * p.heads)) * 16;
    int rows = min(16, p.rows - first_q), last = p.position + first_q + rows;
    int first = p.window ? max(0, p.position + first_q + 1 - p.window) : 0;
    int step = (last - first + p.parts - 1) / p.parts, start = first + part * step,
        end = min(last, start + step);
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    int kh = head / (p.heads / p.kv);
    __shared__ __align__(8) bf ks[32][132], vs[32][132], probs[16][36];
    __shared__ float scores[16][36], maxima[16], sums[16], prior[16];
    unsigned queries[8][4];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        for (int j = 0; j < 4; j++) {
            int r = g + 8 * (j % 2), d = k * 16 + 2 * t + 8 * (j / 2);
            queries[k][j] = r < rows ? bf_pair(q + ((first_q + r) * p.heads + head) * 128, d) : 0;
        }
    }
    if (tid < 16) {
        maxima[tid] = -__int_as_float(0x7f800000);
        sums[tid] = 0;
    }
    __syncthreads();
    float product[4][4] = {};
    for (int base = start; base < end; base += 32) {
        // Four BF16 lanes per transaction. All head rows are 256-byte aligned.
        for (int i = tid; i < 32 * 32; i += 128) {
            int key = i / 32, d = (i % 32) * 4;
            unsigned long long kb = 0, vb = 0;
            if (base + key < end) {
                long long off = ((long long)physical(base + key, pages, p) * p.kv + kh) * 128 + d;
                kb = *reinterpret_cast<const unsigned long long *>(keys + off);
                vb = *reinterpret_cast<const unsigned long long *>(values + off);
            }
            *reinterpret_cast<unsigned long long *>(&ks[key][d]) = kb;
            *reinterpret_cast<unsigned long long *>(&vs[key][d]) = vb;
        }
        __syncthreads();
        float dots[4] = {};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const bf *key = ks[warp * 8 + g];
            bf_mma(dots, queries[k], bf_pair(key, k * 16 + 2 * t),
                   bf_pair(key, k * 16 + 2 * t + 8));
        }
        for (int j = 0; j < 4; j++) {
            int r = g + 8 * (j / 2), col = warp * 8 + 2 * t + j % 2,
                query = p.position + first_q + r, key = base + col;
            bool valid =
                r < rows && key < end && key <= query && (!p.window || key > query - p.window);
            scores[r][col] = valid ? dots[j] * p.scale : -__int_as_float(0x7f800000);
        }
        __syncthreads();
        for (int r = warp; r < 16; r += 4) {
            float score = scores[r][lane], m = score;
            for (int d = 16; d; d /= 2)
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
            float old = maxima[r], next = fmaxf(old, m);
            float w = isfinite(score) ? expf(score - next) : 0.f;
            float a = isfinite(old) ? expf(old - next) : 0.f;
            probs[r][lane] = pack(w);
            float sum = warp_sum(w);
            if (!lane) {
                prior[r] = a;
                maxima[r] = next;
                sums[r] = fmaf(sums[r], a, sum);
            }
        }
        __syncthreads();
        for (int n = 0; n < 4; n++)
            for (int j = 0; j < 4; j++)
                product[n][j] *= prior[g + 8 * (j / 2)];
#pragma unroll
        for (int k = 0; k < 32; k += 16) {
            unsigned a[4] = {bf_pair(probs[g], k + 2 * t), bf_pair(probs[g + 8], k + 2 * t),
                             bf_pair(probs[g], k + 2 * t + 8),
                             bf_pair(probs[g + 8], k + 2 * t + 8)};
#pragma unroll
            for (int n = 0; n < 4; n++) {
                int col = warp * 32 + n * 8 + g, i = k + 2 * t;
                unsigned b0 = (unsigned)vs[i][col] | ((unsigned)vs[i + 1][col] << 16);
                unsigned b1 = (unsigned)vs[i + 8][col] | ((unsigned)vs[i + 9][col] << 16);
                bf_mma(product[n], a, b0, b1);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 4; j++) {
        int r = g + 8 * (j / 2);
        if (r >= rows)
            continue;
        auto out = partial + (((long long)(first_q + r) * p.heads + head) * p.parts + part) * 130;
        for (int n = 0; n < 4; n++)
            out[warp * 32 + n * 8 + 2 * t + j % 2] = product[n][j];
        if (warp == 0 && t == 0 && j % 2 == 0) {
            out[128] = maxima[r];
            out[129] = sums[r];
        }
    }
}
