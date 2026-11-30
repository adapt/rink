// Ampere consumes two BF16 elements per operand register. The unscaled
// NVFP4 value (E2M1 times E4M3) fits exactly in BF16, as does scaled MXFP8.
// Keep the per-expert FP32 multiplier outside the dot product.
// Each activation is the sum of three BF16 components. Multiply each
// component before combining the completed K=16 tiles in FP32.
DEV float fp8(uchar);
DEV float scale8(uchar);
DEV uint bf_pair(float x, float y) {
    uint pair;
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(pair) : "f"(x), "f"(y));
    return pair;
}
DEV void split_pair(float x, float y, uint& hi, uint& lo, uint& tail) {
    hi = bf_pair(x, y);
    x -= __uint_as_float(hi << 16);
    y -= __uint_as_float(hi & 0xffff0000u);
    lo = bf_pair(x, y);
    tail = bf_pair(x - __uint_as_float(lo << 16), y - __uint_as_float(lo & 0xffff0000u));
}
DEV void bf_product(float (&result)[4], const uint (&a)[4], uint b0, uint b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0f00000000,0f00000000,0f00000000,0f00000000};"
        : "=f"(result[0]), "=f"(result[1]), "=f"(result[2]), "=f"(result[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
struct PromptOperands {
    uint high[32][36], low[32][36], tail[32][36], weight[64][36];
};
template <uint M>
DEV void prompt_matmul(const PromptOperands& operands, float (&sums)[2][2][4]) {
    uint warp = threadIdx.x / 32, g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
#pragma unroll
    for (uint k = 0; k < 32; k += 8) {
        uint high[2][4], low[2][4], tail[2][4];
#pragma unroll
        for (uint m = 0; m < M / 16; m++)
            for (uint j = 0; j < 4; j++) {
                uint r = 16 * m + 8 * (j % 2) + g, c = k + 4 * (j / 2) + t;
                high[m][j] = operands.high[r][c];
                low[m][j] = operands.low[r][c];
                tail[m][j] = operands.tail[r][c];
            }
#pragma unroll
        for (uint n = 0; n < 2; n++) {
            uint r = 16 * warp + 8 * n + g;
            uint b0 = operands.weight[r][k + t], b1 = operands.weight[r][k + 4 + t];
#pragma unroll
            for (uint m = 0; m < M / 16; m++) {
                float main[4], residual[4], tail_product[4];
                bf_product(main, high[m], b0, b1);
                bf_product(residual, low[m], b0, b1);
                bf_product(tail_product, tail[m], b0, b1);
                for (uint j = 0; j < 4; j++)
                    sums[m][n][j] += main[j] + (residual[j] + tail_product[j]);
            }
        }
    }
}
template <uint M, uint Cols, bool Nvfp4, bool Down, class P>
DEV void cuda_routed_tile(float* out, const uchar* w, const uchar* scales, const float* factors,
                          const float* x, const uint* groups, const uint* pairs, const P& p,
                          PromptOperands& operands, uint expert, uint first) {
    constexpr uint Rows = 2304, N = 64;
    uint row0 = blockIdx.x % (Rows / N) * N, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const uint* list = groups + expert * (p.u[5] + 1);
    uint count = min(M, list[0] - first), g = lane / 4, t = lane % 4;
    uint slot[4];
    for (uint i = 0; i < 4; i++)
        slot[i] = 8 * i + g < count ? list[first + 8 * i + g + 1] : 0;
    constexpr uint K = 64;
    const uint tid = threadIdx.x;
    float sums[2][2][4] = {};
    for (uint base = 0; base < Cols; base += K) {
        // Each half-warp reads an entire 64-element activation row.
        for (uint i = tid * 4; i < M * K; i += 128 * 4) {
            uint r = i / K, k = i % K, s = r < count ? list[first + r + 1] : 0;
            const float4 a =
                *reinterpret_cast<const float4*>(x + (Down ? s : s / 8) * Cols + base + k);
            split_pair(a.x, a.y, operands.high[r][k / 2], operands.low[r][k / 2],
                       operands.tail[r][k / 2]);
            split_pair(a.z, a.w, operands.high[r][k / 2 + 1], operands.low[r][k / 2 + 1],
                       operands.tail[r][k / 2 + 1]);
        }
        for (uint i = tid * 8; i < N * K; i += 128 * 8) {
            uint r = i / K, k = i % K, idx = (expert * Rows + row0 + r) * Cols + base + k;
            if (Nvfp4) {
                uint codes = *reinterpret_cast<const uint*>(w + idx / 2);
                const uint* table = pairs + uint(scales[idx / 16]) * 256;
                for (uint j = 0; j < 4; j++)
                    operands.weight[r][k / 2 + j] = table[(codes >> (8 * j)) & 255];
            } else {
                uint2 codes = *reinterpret_cast<const uint2*>(w + idx);
                float scale = scale8(scales[idx / 32]);
                for (uint j = 0; j < 4; j++) {
                    uint bits = codes[j / 2] >> (16 * (j % 2));
                    operands.weight[r][k / 2 + j] =
                        bf_pair(fp8(uchar(bits)) * scale, fp8(uchar(bits >> 8)) * scale);
                }
            }
        }
        __syncthreads();
        prompt_matmul<M>(operands, sums);
        __syncthreads();
    }
    float factor = Nvfp4 ? factors[expert] : 1.f;
    for (uint m = 0; m < M / 16; m++)
        for (uint n = 0; n < 2; n++)
            for (uint j = 0; j < 4; j++) {
                uint i = 2 * m + j / 2;
                if (i * 8 + g < count)
                    out[slot[i] * Rows + row0 + 16 * warp + 8 * n + 2 * t + j % 2] =
                        sums[m][n][j] * factor;
            }
}

template <uint Cols, bool Nvfp4, bool Down, class P>
DEV void cuda_routed_prefill(float* out, const uchar* w, const uchar* scales, const float* factors,
                             const float* x, const uint* groups, const uint* tiles,
                             const uint* pairs, const P& p) {
    __shared__ PromptOperands operands;
    uint tile = blockIdx.x / 36;
    if (tile >= tiles[0])
        return;
    uint expert = tiles[1 + 2 * tile], first = tiles[2 + 2 * tile];
    if (groups[expert * (p.u[5] + 1)] - first <= 16)
        cuda_routed_tile<16, Cols, Nvfp4, Down>(out, w, scales, factors, x, groups, pairs, p,
                                                operands, expert, first);
    else
        cuda_routed_tile<32, Cols, Nvfp4, Down>(out, w, scales, factors, x, groups, pairs, p,
                                                operands, expert, first);
}

// A warp computes 16 query rows by eight keys (or value channels).
// The FP16 KV operand is exact in TF32. Include the query or softmax weight's
// rounding residual and accumulate each completed K tile in FP32.
DEV void attention_product(float (&sum)[4], const uint (&hi)[4], const uint (&lo)[4], uint b0,
                           uint b1) {
    float main[4], correction[4];
#define ATTENTION_MMA(D, A)                                                                        \
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "                                      \
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0f00000000,0f00000000,0f00000000,0f00000000};"       \
        : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])                                           \
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(b0), "r"(b1))
    ATTENTION_MMA(main, hi);
    ATTENTION_MMA(correction, lo);
#undef ATTENTION_MMA
    for (uint i = 0; i < 4; i++)
        sum[i] += main[i] + correction[i];
}

// A block owns 16 consecutive queries for one head and one 128-key
// partition. Sliding windows can shift by 15 keys across that tile. Keep
// their union on chip, and mask back to each query's individual partition.
template <bool Local, class P>
DEV void cuda_prompt_attention(float* out, const float* q, const uchar* keys, const uchar* values,
                               const float* new_keys, const float* new_values, const float* rel,
                               const float* profiles, const uint* pages, const P& p) {
    constexpr uint Q = 16, D = 128, S = 148;
    uint parts = p.u[8], group = blockIdx.x;
    uint part = group % parts, head = (group / parts) % p.u[0],
         first = group / (parts * p.u[0]) * Q;
    uint base = p.u[3], capacity = p.u[4], query0 = base + p.u[11] + first;
    uint rows = min(Q, p.u[9] - first), start = part * 128;
    uint origin = Local ? query0 + 1 - min(query0 + 1, capacity) + start : start;
    uint last = query0 + rows - 1,
         end =
             min(last + 1, Local ? last + 1 - min(last + 1, capacity) + start + 128 : start + 128);
    uint length = end > origin ? end - origin : 0;
    uint tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    uint kh = head / (p.u[0] / p.u[1]), query = (p.u[11] + first) * p.u[0] + head;
    __shared__ uint high[Q][S], low[Q][S], indices[144];
    __shared__ float scores[Q][S], relative[Q][16];
    for (uint i = tid; i < 144; i += 128) {
        uint pos = origin + i;
        if (i < length) {
            uint row = pos >= base
                           ? pos - base
                           : (Local ? pos % capacity : ((pages[pos >> 7] << 7) + (pos & 127)));
            indices[i] = (row * p.u[1] + kh) * D;
        } else
            indices[i] = 0;
    }
    for (uint i = tid; i < Q * D; i += 128) {
        uint r = i / D, k = i % D;
        float a = r < rows ? q[(query + r * p.u[0]) * D + k] : 0.f;
        uint h = tf32(a);
        high[r][k] = h;
        low[r][k] = tf32(a - __uint_as_float(h));
    }
    for (uint i = tid; i < Q * 16; i += 128) {
        uint r = i / 16;
        relative[r][i % 16] = r < rows ? rel[(query + r * p.u[0]) * 16 + i % 16] : 0.f;
    }
    __syncthreads();
    // Q times transposed K, followed by causal masking and relative bias.
    for (uint key = warp * 8; key < length; key += 32) {
        uint off = indices[key + g];
        bool fresh = origin + key + g >= base;
        float products[4] = {};
#pragma unroll
        for (uint k = 0; k < D; k += 8) {
            uint a[4], al[4], bk[2];
#pragma unroll
            for (uint j = 0; j < 4; j++) {
                uint r = g + 8 * (j % 2), col = k + t + 4 * (j / 2);
                a[j] = high[r][col];
                al[j] = low[r][col];
            }
#pragma unroll
            for (uint j = 0; j < 2; j++) {
                uint ix = off + k + t + 4 * j;
                float v = key + g >= length
                              ? 0.f
                              : (fresh ? float(half(new_keys[ix]))
                                       : float(reinterpret_cast<const half*>(keys)[ix]));
                bk[j] = __float_as_uint(v);
            }
            attention_product(products, a, al, bk[0], bk[1]);
        }
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint r = g + (j / 2) * 8, pos = query0 + r, col = key + 2 * t + j % 2,
                 kp = origin + col;
            uint window = Local ? pos + 1 - min(pos + 1, capacity) + start : start;
            float s = -INFINITY;
            if (r < rows && kp <= pos && kp >= window && kp < window + 128) {
                s = products[j] * rsqrtf(128.f);
                uint dist = pos - kp;
                if (dist < p.u[7]) {
                    float bias[8];
#pragma unroll
                    for (uint k = 0; k < 8; k++)
                        bias[k] = relative[r][k] * profiles[k * p.u[7] + dist] +
                                  relative[r][k + 8] * profiles[(k + 8) * p.u[7] + dist];
                    s += ((bias[0] + bias[4]) + (bias[2] + bias[6])) +
                         ((bias[1] + bias[5]) + (bias[3] + bias[7]));
                }
            }
            scores[r][col] = s;
        }
    }
    __syncthreads();
    // Store per-query partition statistics and the softmax operands for PV.
    for (uint r = warp; r < Q; r += 4) {
        float mx = -INFINITY;
        for (uint i = lane; i < length; i += 32)
            mx = fmaxf(mx, scores[r][i]);
        mx = simd_max(mx);
        float den = 0;
        for (uint i = lane; i < 144; i += 32) {
            float w = i < length && mx != -INFINITY ? expf(scores[r][i] - mx) : 0.f;
            uint h = tf32(w);
            high[r][i] = h;
            low[r][i] = tf32(w - __uint_as_float(h));
            den += w;
        }
        den = simd_sum(den);
        if (lane == 0 && r < rows) {
            uint dst = (((first + r) * p.u[0] + head) * parts + part) * 130;
            out[dst] = mx;
            out[dst + 1] = den;
        }
    }
    __syncthreads();
    // Each warp now owns eight adjacent value channels for all queries.
    for (uint col = warp * 8; col < D; col += 32) {
        float products[4] = {};
        for (uint k = 0; k < length; k += 8) {
            uint a[4], al[4], bv[2];
#pragma unroll
            for (uint j = 0; j < 4; j++) {
                uint r = g + 8 * (j % 2), i = k + t + 4 * (j / 2);
                a[j] = high[r][i];
                al[j] = low[r][i];
            }
#pragma unroll
            for (uint j = 0; j < 2; j++) {
                uint i = k + t + 4 * j, ix = indices[i] + col + g;
                float v = i >= length ? 0.f
                                      : (origin + i >= base
                                             ? float(half(new_values[ix]))
                                             : float(reinterpret_cast<const half*>(values)[ix]));
                bv[j] = __float_as_uint(v);
            }
            attention_product(products, a, al, bv[0], bv[1]);
        }
        for (uint j = 0; j < 4; j++) {
            uint r = g + (j / 2) * 8;
            if (r < rows)
                out[(((first + r) * p.u[0] + head) * parts + part) * 130 + 2 + col + 2 * t +
                    j % 2] = products[j];
        }
    }
}
