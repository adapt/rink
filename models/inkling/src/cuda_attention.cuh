// The KV cache is FP16. Pack each FP32 query and softmax weight as an FP16
// value and a scaled rounding residual for the two tensor-core products.
DEV uint attention_half_pair(float x, float y) {
    uint bits;
    asm("cvt.rn.f16x2.f32 %0,%2,%1;" : "=r"(bits) : "f"(x), "f"(y));
    return bits;
}
DEV float attention_unpack(ushort bits) {
    float value;
    asm("cvt.f32.f16 %0,%1;" : "=f"(value) : "h"(bits));
    return value;
}
DEV void attention_split(float x, float y, uint& high, uint& low) {
    high = attention_half_pair(x, y);
    low = attention_half_pair((x - attention_unpack(ushort(high))) * 2048.f,
                              (y - attention_unpack(ushort(high >> 16))) * 2048.f);
}
DEV void attention_mma(float (&sum)[4], const uint (&a)[4], uint b0, uint b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <class P>
DEV void cuda_local_prompt(float* out, const float* q, const uchar* keys, const uchar* values,
                           const float* new_keys, const float* new_values, const float* rel,
                           const float* profiles, const P& p) {
    constexpr uint Q = 16, D = 128, Tiles = 5;
    uint parts = p.u[8], group = blockIdx.x;
    uint part = group % parts, head = (group / parts) % p.u[0];
    uint first = group / (parts * p.u[0]) * Q, base = p.u[3], capacity = p.u[4];
    uint query0 = base + p.u[11] + first, rows = min(Q, p.u[9] - first), start = part * 128;
    uint origin = query0 + 1 - min(query0 + 1, capacity) + start;
    uint last = query0 + rows - 1;
    uint end = min(last + 1, last + 1 - min(last + 1, capacity) + start + 128);
    uint length = end > origin ? end - origin : 0;
    uint tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    uint kh = head / (p.u[0] / p.u[1]), query = (p.u[11] + first) * p.u[0] + head;
    __shared__ uint high[Q][76], low[Q][76], indices[144];
    __shared__ float scores[Q][148], relative[Q][16];
    for (uint i = tid; i < 144; i += 128) {
        uint pos = origin + i;
        if (i < length) {
            uint row = pos >= base ? pos - base : pos % capacity;
            indices[i] = (row * p.u[1] + kh) * D;
        } else
            indices[i] = 0;
    }
    for (uint i = tid; i < Q * D / 2; i += 128) {
        uint r = i / 64, k = i % 64;
        float2 v =
            r < rows ? reinterpret_cast<const float2*>(q + (query + r * p.u[0]) * D)[k] : float2(0);
        attention_split(v.x, v.y, high[r][k], low[r][k]);
    }
    for (uint i = tid; i < Q * 16; i += 128)
        relative[i / 16][i % 16] =
            i / 16 < rows ? rel[(query + i / 16 * p.u[0]) * 16 + i % 16] : 0.f;
    __syncthreads();

    // Keep four output fragments in registers and reuse each query fragment
    // across all of them. Cached keys already have the tensor operand layout.
    float dots[Tiles][4] = {}, corrections[Tiles][4] = {};
#pragma unroll
    for (uint k = 0; k < D; k += 16) {
        uint a[4], al[4];
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint r = g + 8 * (j % 2), c = k / 2 + t + 4 * (j / 2);
            a[j] = high[r][c];
            al[j] = low[r][c];
        }
#pragma unroll
        for (uint n = 0; n < Tiles; n++) {
            uint key = warp * 8 + n * 32;
            if (key >= length)
                continue;
            uint i = key + g, offset = indices[i] + k + 2 * t;
            uint b[2] = {};
            if (i < length) {
                if (origin + i < base) {
                    b[0] = reinterpret_cast<const uint*>(keys)[offset / 2];
                    b[1] = reinterpret_cast<const uint*>(keys)[offset / 2 + 4];
                } else {
                    const float2* fresh = reinterpret_cast<const float2*>(new_keys + offset);
                    b[0] = attention_half_pair(fresh[0].x, fresh[0].y);
                    b[1] = attention_half_pair(fresh[4].x, fresh[4].y);
                }
            }
            attention_mma(dots[n], a, b[0], b[1]);
            attention_mma(corrections[n], al, b[0], b[1]);
        }
    }
#pragma unroll
    for (uint n = 0; n < Tiles; n++) {
        uint key = warp * 8 + n * 32;
        if (key >= length)
            continue;
        for (uint j = 0; j < 4; j++) {
            uint r = g + (j / 2) * 8, pos = query0 + r, col = key + 2 * t + j % 2,
                 kp = origin + col;
            uint window = pos + 1 - min(pos + 1, capacity) + start;
            float s = -INFINITY;
            if (r < rows && kp <= pos && kp >= window && kp < window + 128) {
                s = (dots[n][j] + corrections[n][j] / 2048.f) * rsqrtf(128.f);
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
    for (uint r = warp; r < Q; r += 4) {
        float mx = -INFINITY;
        for (uint i = lane; i < length; i += 32)
            mx = fmaxf(mx, scores[r][i]);
        mx = simd_max(mx);
        float sum = 0;
        for (uint i = 2 * lane; i < 144; i += 64) {
            float x = i < length && mx != -INFINITY ? expf(scores[r][i] - mx) : 0.f;
            float y = i + 1 < length && mx != -INFINITY ? expf(scores[r][i + 1] - mx) : 0.f;
            attention_split(x, y, high[r][i / 2], low[r][i / 2]);
            sum += x + y;
        }
        sum = simd_sum(sum);
        if (lane == 0 && r < rows) {
            uint dst = (((first + r) * p.u[0] + head) * parts + part) * 130;
            out[dst] = mx;
            out[dst + 1] = sum;
        }
    }
    __syncthreads();
    float product[4][4] = {}, residual[4][4] = {};
    for (uint k = 0; k < length; k += 16) {
        uint a[4], al[4];
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint r = g + 8 * (j % 2), c = k / 2 + t + 4 * (j / 2);
            a[j] = high[r][c];
            al[j] = low[r][c];
        }
#pragma unroll
        for (uint n = 0; n < 4; n++) {
            uint col = warp * 8 + n * 32 + g, b[2];
#pragma unroll
            for (uint j = 0; j < 2; j++) {
                uint i = k + 2 * t + 8 * j, offset = indices[i] + col, next = indices[i + 1] + col;
                const ushort* cached = reinterpret_cast<const ushort*>(values);
                ushort v0 = i >= length ? 0
                                        : (origin + i < base ? cached[offset]
                                                             : half(new_values[offset]).bits);
                ushort v1 = i + 1 >= length ? 0
                                            : (origin + i + 1 < base ? cached[next]
                                                                     : half(new_values[next]).bits);
                b[j] = uint(v0) | (uint(v1) << 16);
            }
            attention_mma(product[n], a, b[0], b[1]);
            attention_mma(residual[n], al, b[0], b[1]);
        }
    }
    for (uint n = 0; n < 4; n++)
        for (uint j = 0; j < 4; j++) {
            uint r = g + (j / 2) * 8, col = warp * 8 + n * 32 + 2 * t + j % 2;
            if (r < rows)
                out[(((first + r) * p.u[0] + head) * parts + part) * 130 + 2 + col] =
                    product[n][j] + residual[n][j] / 2048.f;
        }
}

// One CTA shares one physical KV page across 64 queries. Each warp keeps
// 16 queries' scores and softmax weights in tensor-core fragment order.
template <class P>
DEV void cuda_paged_prompt(float* out, const float* q, const uchar* keys, const uchar* values,
                           const float* new_keys, const float* new_values, const float* rel,
                           const float* profiles, const uint* pages, const P& p) {
    constexpr uint D = 128;
    uint parts = p.u[8], heads = p.u[0], kv_heads = p.u[1], count = p.u[9];
    uint blocks = ((count + 63) / 64) * heads;
    if (blockIdx.x >= blocks * parts)
        return;
    // All queries and grouped heads visit the same KV partition together.
    uint tile = blockIdx.x % blocks, part = blockIdx.x / blocks;
    uint head = tile % heads, first = tile / heads * 64;
    uint warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    uint token = first + 16 * warp, origin = 128 * part, base = p.u[3], stride = kv_heads * D;
    uint query0 = base + p.u[11] + token, kh = head / (heads / kv_heads);
    uint valid = min(64u, count - first), last = base + p.u[11] + first + valid - 1;
    uint dest = ((token * heads + head) * parts + part) * 130;
    if (origin > last) {
        for (uint r = 0; r < 16 && token + r < count; r++) {
            float* row = out + dest + r * heads * parts * 130;
            for (uint j = lane; j < 130; j += 32)
                row[j] = j == 0 ? -INFINITY : 0.f;
        }
        return;
    }
    uint phys = origin < base ? pages[part] * 128 : 0;
    __shared__ __align__(16) uint kv[128 * 68];
    // K is row-major. Four-way padding matches the lane groups of the B fragment.
    for (uint i = threadIdx.x * 4; i < 128 * 64; i += 128 * 4) {
        uint row = i / 64, col = i % 64, pos = origin + row;
        uint4 bits = 0;
        if (pos < base) {
            uint offset = (phys + row) * stride + kh * D + col * 2;
            bits = *reinterpret_cast<const uint4*>(reinterpret_cast<const ushort*>(keys) + offset);
        } else if (pos <= last) {
            const float2* x = reinterpret_cast<const float2*>(new_keys + (pos - base) * stride +
                                                              kh * D + col * 2);
            for (uint j = 0; j < 4; j++)
                bits[j] = attention_half_pair(x[j].x, x[j].y);
        }
        *reinterpret_cast<uint4*>(kv + row * 68 + col) = bits;
    }
    __syncthreads();
    float scores[16][4] = {}, residual[16][4] = {};
#pragma unroll
    for (uint k = 0; k < D; k += 16) {
        uint a[4], al[4];
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint r = token + g + 8 * (j % 2), c = k + 2 * t + 8 * (j / 2);
            float2 x =
                r < count
                    ? *reinterpret_cast<const float2*>(q + ((p.u[11] + r) * heads + head) * D + c)
                    : float2(0);
            attention_split(x.x, x.y, a[j], al[j]);
        }
#pragma unroll
        for (uint n = 0; n < 16; n++) {
            const uint* b = kv + (8 * n + g) * 68 + k / 2 + t;
            attention_mma(scores[n], a, b[0], b[4]);
            attention_mma(residual[n], al, b[0], b[4]);
        }
    }
    __syncthreads();
    // V is packed in adjacent token pairs. Lanes read eight consecutive
    // channels across four such pairs, without shared-memory bank conflicts.
    for (uint i = threadIdx.x * 4; i < 64 * D; i += 128 * 4) {
        uint pair = i / D, col = i % D, pos = origin + 2 * pair;
        uint2 packed[2];
        for (uint j = 0; j < 2; j++) {
            uint2 bits = 0;
            if (pos + j < base) {
                uint offset = (phys + 2 * pair + j) * stride + kh * D + col;
                bits = *reinterpret_cast<const uint2*>(reinterpret_cast<const ushort*>(values) +
                                                       offset);
            } else if (pos + j <= last) {
                const float4 v = *reinterpret_cast<const float4*>(
                    new_values + (pos + j - base) * stride + kh * D + col);
                bits[0] = attention_half_pair(v.x, v.y);
                bits[1] = attention_half_pair(v.z, v.w);
            }
            packed[j] = bits;
        }
        uint4 v;
        for (uint j = 0; j < 4; j++) {
            uint a = packed[0][j / 2] >> (16 * (j % 2)), b = packed[1][j / 2] >> (16 * (j % 2));
            v[j] = (a & 65535u) | (b << 16);
        }
        *reinterpret_cast<uint4*>(kv + pair * 136 + col) = v;
    }
    float mx[2] = {-INFINITY, -INFINITY}, den[2] = {};
    bool near = query0 < origin + 127 + p.u[7];
#pragma unroll
    for (uint n = 0; n < 16; n++) {
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            uint r = g + 8 * (j / 2), key = origin + n * 8 + 2 * t + j % 2, pos = query0 + r;
            float val = (scores[n][j] + residual[n][j] / 2048.f) * rsqrtf(128.f);
            if (near) {
                if (key > pos || token + r >= count)
                    val = -INFINITY;
                else if (pos - key < p.u[7]) {
                    const float* relative = rel + ((p.u[11] + token + r) * heads + head) * 16;
                    float bias[8];
#pragma unroll
                    for (uint u = 0; u < 8; u++)
                        bias[u] = relative[u] * profiles[u * p.u[7] + pos - key] +
                                  relative[u + 8] * profiles[(u + 8) * p.u[7] + pos - key];
                    val += ((bias[0] + bias[4]) + (bias[2] + bias[6])) +
                           ((bias[1] + bias[5]) + (bias[3] + bias[7]));
                }
            }
            scores[n][j] = val;
            mx[j / 2] = fmaxf(mx[j / 2], val);
        }
    }
    for (uint j = 0; j < 2; j++) {
        mx[j] = fmaxf(mx[j], __shfl_xor_sync(0xffffffff, mx[j], 2));
        mx[j] = fmaxf(mx[j], __shfl_xor_sync(0xffffffff, mx[j], 1));
    }
    uint wh[8][4], wl[8][4];
#pragma unroll
    for (uint n = 0; n < 16; n++) {
#pragma unroll
        for (uint r = 0; r < 2; r++) {
            float x = mx[r] != -INFINITY ? expf(scores[n][2 * r] - mx[r]) : 0.f;
            float y = mx[r] != -INFINITY ? expf(scores[n][2 * r + 1] - mx[r]) : 0.f;
            den[r] += x + y;
            attention_split(x, y, wh[n / 2][2 * (n % 2) + r], wl[n / 2][2 * (n % 2) + r]);
        }
    }
    for (uint r = 0; r < 2; r++) {
        den[r] += __shfl_xor_sync(0xffffffff, den[r], 2);
        den[r] += __shfl_xor_sync(0xffffffff, den[r], 1);
        if (t == 0 && token + g + 8 * r < count) {
            float* row = out + dest + (g + 8 * r) * heads * parts * 130;
            row[0] = mx[r];
            row[1] = den[r];
        }
    }
    __syncthreads();
#pragma unroll
    for (uint n = 0; n < 16; n++) {
        float v[4] = {}, vl[4] = {};
#pragma unroll
        for (uint k = 0; k < 8; k++) {
            const uint* b = kv + (8 * k + t) * 136 + 8 * n + g;
            attention_mma(v, wh[k], b[0], b[4 * 136]);
            attention_mma(vl, wl[k], b[0], b[4 * 136]);
        }
        for (uint j = 0; j < 4; j++) {
            uint r = g + 8 * (j / 2);
            if (token + r < count)
                out[dest + r * heads * parts * 130 + 2 + 8 * n + 2 * t + j % 2] =
                    v[j] + vl[j] / 2048.f;
        }
    }
}
