// Compiled by NVRTC. Matrix projections use cuBLAS on the same CUDA stream.
using bf = unsigned short;
using byte = unsigned char;
using u32 = unsigned;
struct Params {
    int rows, hidden, heads, kv, position, window, ring, parts;
    int experts, first_expert, local_experts, topk, input, output, first_vocab, vocab;
    float eps, theta, scale, routed_scale;
    int routed_input, thinking;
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
ENTRY void boundary(float *residual, bf *next, const float *branch, const float *post,
                    const float *gate, const float *norm_weight, Params p) {
    int base = blockIdx.x * p.hidden;
    float sum = 0;
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x) {
        float x = rounded(branch[base + j]);
        sum = fmaf(x, x, sum);
    }
    float inv = rsqrtf(sum_block(sum) / p.hidden + p.eps);
    sum = 0;
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x) {
        float s = gate[j], e = expf(-s), b = 1.f / (1.f + e);
        float a = s < 1 ? sqrtf(1.f - b * b) : b * sqrtf(2.f * e + e * e);
        float x = fmaf(b, rounded(branch[base + j]) * inv * post[j], a * residual[base + j]);
        residual[base + j] = x;
        sum = fmaf(x, x, sum);
    }
    inv = rsqrtf(sum_block(sum) / p.hidden + p.eps);
    for (int j = threadIdx.x; j < p.hidden; j += blockDim.x)
        next[base + j] = pack(residual[base + j] * inv * norm_weight[j]);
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
ENTRY void prepare_qkv(bf *query, bf *keys, bf *values, const float *src, const float *qw,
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
// Split long contexts over CTAs; a warp owns each 128-wide dot product.
ENTRY void attention(float *partial, const bf *query, const bf *keys, const bf *values,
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
ENTRY void merge_attention(bf *output, const float *partial, Params p) {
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
ENTRY void route(int *ids, float *weights, const float *logits, const float *bias, Params p) {
    int row = blockIdx.x, i = threadIdx.x;
    __shared__ float scores[256], raw[256];
    if (i < p.experts) {
        raw[i] = 1.f / (1.f + expf(-logits[row * p.experts + i]));
        scores[i] = raw[i] + bias[i];
    }
    __syncthreads();
    if (i == 0) {
        float total = 0;
        for (int k = 0; k < p.topk; k++) {
            int winner = 0;
            for (int j = 1; j < p.experts; j++)
                if (scores[j] > scores[winner])
                    winner = j;
            scores[winner] = -__int_as_float(0x7f800000);
            ids[row * p.topk + k] = winner - p.first_expert;
            weights[row * p.topk + k] = raw[winner];
            total += raw[winner];
        }
        for (int k = 0; k < p.topk; k++)
            weights[row * p.topk + k] *= p.routed_scale / total;
    }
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
// A warp computes one output row. Each rank reads only its resident expert blocks.
template <bool UP>
__device__ void expert_project(bf *out, const bf *in, const byte *w, const byte *scales,
                               const int *ids, Params p) {
    int lane = threadIdx.x % 32;
    int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int slot = index / p.output, y = index % p.output;
    if (slot >= p.rows * p.topk)
        return;
    int e = ids[slot];
    if (e < 0 || e >= p.local_experts)
        return;
    auto x = in + (long long)(UP ? slot / p.topk : slot) * p.input;
    long long wr = ((long long)e * p.output + y);
    auto bits = w + wr * (p.input / 2);
    auto scale = scales + wr * (p.input / 32);
    float accum[4] = {};
    for (int col = lane * 8; col < p.input; col += 256) {
        unsigned packed = *reinterpret_cast<const unsigned *>(bits + col / 2);
        float f = e8m0(scale[col / 32]);
        uint4 v = *reinterpret_cast<const uint4 *>(x + col);
        unsigned pairs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned nibble = packed >> (j * 8);
            float a = unpack(bf(pairs[j])), b = unpack(bf(pairs[j] >> 16));
            accum[j] = fmaf(a, fp4(nibble & 15) * f, accum[j]);
            accum[j] = fmaf(b, fp4((nibble >> 4) & 15) * f, accum[j]);
        }
    }
    float sum = warp_sum((accum[0] + accum[1]) + (accum[2] + accum[3]));
    if (!lane) {
        float v = rounded(sum);
        if (UP) {
            v = fmaxf(v, 0.f);
            v *= v;
        }
        out[index] = pack(v);
    }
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
        for (int row = 0; row < size; row += 16) {
            tiles[1 + 2 * count] = e;
            tiles[2 + 2 * count++] = row;
        }
    }
    tiles[0] = count;
}
INLINE unsigned bf_pair(const bf *row, int k) {
    return *reinterpret_cast<const unsigned *>(row + k);
}
INLINE unsigned weight_pair(unsigned byte_pair, float scale) {
    return (unsigned)pack(fp4(byte_pair & 15) * scale) |
           ((unsigned)pack(fp4((byte_pair >> 4) & 15) * scale) << 16);
}
// Four warps share a routed 16-token tile. Each warp computes 8 output
// channels, keeping packed FP4 weights until they enter tensor-core registers.
template <bool UP>
__device__ void grouped(bf *out, const bf *in, const byte *w, const byte *scales, const int *bins,
                        const int *tiles, Params p) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int channels = (p.output + 31) / 32;
    int tasks = tiles[0] * channels;
    for (int job = blockIdx.x; job < tasks; job += gridDim.x) {
        int tile = job / channels, first = (job % channels) * 32 + warp * 8;
        if (first >= p.output)
            continue;
        int e = tiles[1 + tile * 2], offset = tiles[2 + tile * 2];
        const int *bin = bins + e * (p.rows + 1);
        int rows = min(16, bin[0] - offset);
        int slot0 = g < rows ? bin[1 + offset + g] : bin[1 + offset];
        int slot1 = g + 8 < rows ? bin[1 + offset + g + 8] : bin[1 + offset];
        auto a0 = in + (long long)(UP ? slot0 / p.topk : slot0) * p.input;
        auto a1 = in + (long long)(UP ? slot1 / p.topk : slot1) * p.input;
        long long wr = (long long)e * p.output + first + g;
        const unsigned *words = reinterpret_cast<const unsigned *>(w + wr * (p.input / 2));
        const byte *scale_row = scales + wr * (p.input / 32);
        float acc[4] = {};
        for (int k = 0; k < p.input; k += 32) {
            unsigned bits = words[k / 8 + t];
            float scale = e8m0(scale_row[k / 32]);
#pragma unroll
            for (int half = 0; half < 2; half++) {
                unsigned b0 = __shfl_sync(0xffffffff, bits, 4 * g + 2 * half) >> (8 * t);
                unsigned b1 = __shfl_sync(0xffffffff, bits, 4 * g + 2 * half + 1) >> (8 * t);
                unsigned a[4] = {
                    bf_pair(a0, k + 16 * half + 2 * t), bf_pair(a1, k + 16 * half + 2 * t),
                    bf_pair(a0, k + 16 * half + 2 * t + 8), bf_pair(a1, k + 16 * half + 2 * t + 8)};
                unsigned x = weight_pair(b0, scale), y = weight_pair(b1, scale);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x), "r"(y));
            }
        }
        for (int j = 0; j < 4; j++) {
            int r = g + 8 * (j / 2), col = first + 2 * t + j % 2;
            if (r < rows) {
                float v = rounded(acc[j]);
                if (UP) {
                    v = fmaxf(v, 0.f);
                    v *= v;
                }
                out[(long long)(j < 2 ? slot0 : slot1) * p.output + col] = pack(v);
            }
        }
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
