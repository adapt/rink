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
struct __align__(16) PromptActivations {
    uint high[32][36], low[32][36], tail[32][36];
};
struct Mxfp8Tile : PromptActivations {
    uint weight[64][36];
};
template <bool Nvfp4> struct PromptTile { using Type = Mxfp8Tile; };
template <> struct PromptTile<true> { using Type = PromptActivations; };
struct Nvfp4Weights {
    uint2 codes[2];
    uint scales[2];
    const uint* pairs;
};
DEV void prompt_load_a(uint (&fragment)[4], const uint* row) {
    uint address = __cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                 : "r"(address)
                 : "memory");
}
DEV void prompt_load_b(uint& first, uint& second, const uint* row) {
    uint address = __cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(first), "=r"(second)
                 : "r"(address)
                 : "memory");
}
DEV void prompt_weight_pair(const Mxfp8Tile& tile, uint n, uint k, uint& b0, uint& b1) {
    uint lane = threadIdx.x % 32, row = 16 * (threadIdx.x / 32) + 8 * n + lane % 8;
    prompt_load_b(b0, b1, &tile.weight[row][k + 4 * ((lane / 8) % 2)]);
}
DEV void prompt_weight_pair(const Nvfp4Weights& weights, uint n, uint k, uint& b0, uint& b1) {
    // Four lanes read consecutive 16-weight groups of one output row.
    // Broadcast the group for this K tile, then unpack each lane's two pairs.
    uint lane = threadIdx.x % 32, owner = (lane & ~3u) + k / 8;
    uint first = __shfl_sync(0xffffffff, weights.codes[n].x, owner);
    uint second = __shfl_sync(0xffffffff, weights.codes[n].y, owner);
    const uint* table = weights.pairs + 256 * __shfl_sync(0xffffffff, weights.scales[n], owner);
    uint shift = 8 * (lane % 4);
    b0 = table[(first >> shift) & 255];
    b1 = table[(second >> shift) & 255];
}
template <uint M, class Weights>
DEV void prompt_matmul(const PromptActivations& operands, const Weights& weights,
                       float (&sums)[2][2][4]) {
    uint lane = threadIdx.x % 32;
#pragma unroll
    for (uint k = 0; k < 32; k += 8) {
        uint high[2][4], low[2][4], tail[2][4];
#pragma unroll
        for (uint m = 0; m < M / 16; m++) {
            uint r = 16 * m + lane % 16, c = k + 4 * (lane / 16);
            prompt_load_a(high[m], &operands.high[r][c]);
            prompt_load_a(low[m], &operands.low[r][c]);
            prompt_load_a(tail[m], &operands.tail[r][c]);
        }
#pragma unroll
        for (uint n = 0; n < 2; n++) {
            uint b0, b1;
            prompt_weight_pair(weights, n, k, b0, b1);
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
template <uint M, uint Cols, bool Nvfp4, bool Down, class P, class Tile>
DEV void cuda_routed_tile(float* out, const uchar* w, const uchar* scales, const float* factors,
                          const uint* x, const uint* groups, const uint* pairs, const P& p,
                          Tile& operands, uint expert, uint first) {
    constexpr uint Rows = 2304, N = 64;
    uint row0 = blockIdx.x % (Rows / N) * N, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const uint* list = groups + expert * (p.u[5] + 1);
    uint count = min(M, list[0] - first), g = lane / 4, t = lane % 4;
    uint slot[4];
    for (uint i = 0; i < 4; i++)
        slot[i] = 8 * i + g < count ? list[first + 8 * i + g + 1] : 0;
    constexpr uint K = 64;
    const uint tid = threadIdx.x;
    // Eight lanes stage one activation row. Its route and plane offsets
    // stay the same across every 64-column tile of the dot product.
    uint source[M / 16];
    for (uint panel = 0; panel < M / 16; panel++) {
        uint row = tid / 8 + 16 * panel;
        uint routed = row < count ? list[first + row + 1] : 0;
        source[panel] = (Down ? routed : routed / 8) * (Cols / 2) + 4 * (tid % 8);
    }
    uint stride = p.u[5] * (Down ? 8 : 1) * (Cols / 2);
    float sums[2][2][4] = {};
    for (uint base = 0; base < Cols; base += K) {
        Nvfp4Weights packed;
        if constexpr (Nvfp4) {
            packed.pairs = pairs;
            for (uint n = 0; n < 2; n++) {
                uint row = expert * Rows + row0 + 16 * warp + 8 * n + g;
                uint offset = row * Cols + base + 16 * t;
                packed.codes[n] = *reinterpret_cast<const uint2*>(w + offset / 2);
                packed.scales[n] = scales[offset / 16];
            }
        }
        for (uint panel = 0; panel < M / 16; panel++) {
            uint r = tid / 8 + 16 * panel, col = 4 * (tid % 8);
            const uint* input = x + source[panel] + base / 2;
            *reinterpret_cast<uint4*>(&operands.high[r][col]) =
                *reinterpret_cast<const uint4*>(input);
            *reinterpret_cast<uint4*>(&operands.low[r][col]) =
                *reinterpret_cast<const uint4*>(input + stride);
            *reinterpret_cast<uint4*>(&operands.tail[r][col]) =
                *reinterpret_cast<const uint4*>(input + 2 * stride);
        }
        if constexpr (!Nvfp4) {
            for (uint i = tid * 8; i < N * K; i += 128 * 8) {
                uint r = i / K, k = i % K, idx = (expert * Rows + row0 + r) * Cols + base + k;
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
        if constexpr (Nvfp4)
            prompt_matmul<M>(operands, packed, sums);
        else
            prompt_matmul<M>(operands, operands, sums);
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
                             const uint* x, const uint* groups, const uint* tiles,
                             const uint* pairs, const P& p) {
    using Tile = typename PromptTile<Nvfp4>::Type;
    __shared__ Tile operands;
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

DEV float weight(const uchar*, uint, uint);
// One warp owns an 8 x 8 tile of tokens and channels. Load both gate
// projections directly in tensor-core operand order.
template <class P>
DEV void cuda_controller(float* out, const float* x, const float* msg, const float* low,
                         const uchar* forget, const uchar* gain, const P& p) {
    uint width = p.u[0], rank = p.u[1], tiles = (width + 7) / 8;
    uint lane = threadIdx.x % 32, row = blockIdx.x % tiles * 8, token = blockIdx.x / tiles * 8;
    uint input_row = token + lane / 4, weight_row = row + lane / 4;
    simdgroup_float8x8 f = {}, g = {};
    for (uint k = 0; k < rank; k += 8) {
        simdgroup_float8x8 a, fw, gw;
        for (uint j = 0; j < 2; j++) {
            uint col = k + lane % 4 + j * 4;
            a.a[j] = input_row < p.u[4] && col < rank ? low[input_row * rank + col] : 0.f;
            bool valid = weight_row < width && col < rank;
            fw.b[j] = valid ? weight(forget, weight_row * rank + col, p.u[2]) : 0.f;
            gw.b[j] = valid ? weight(gain, weight_row * rank + col, p.u[3]) : 0.f;
        }
        simdgroup_multiply_accumulate(f, a, fw, f);
        simdgroup_multiply_accumulate(g, a, gw, g);
    }
    for (uint j = 0; j < 2; j++) {
        uint col = row + 2 * (lane % 4) + j;
        if (input_row < p.u[4] && col < width) {
            uint i = input_row * width + col;
            out[i] = (1.f - tanh(f.c[j])) * x[i] + tanh(g.c[j]) * msg[i];
        }
    }
}
