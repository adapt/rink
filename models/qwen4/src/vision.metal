// BF16 image projections. Partial tiles are masked for the merger and MLP.
kernel void vision_mm(device float *out, device const ushort *weight, device const float *input,
                      device const float *bias, device const float *residual, PARAM,
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    uint cols = p[0], rows = p[1], n = p[2], tiles = (rows + 31) / 32, first = tg / tiles * 16,
         row = tg % tiles * 32;
    threadgroup float a[16 * 32], b[32 * 32];
    simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint k = 0; k < cols; k += 32) {
        for (uint i = tid; i < 16 * 32; i += 256) {
            uint t = first + i / 32, c = k + i % 32;
            a[i] = (t < n && c < cols) ? input[t * cols + c] : 0;
        }
        for (uint i = tid; i < 32 * 32; i += 256) {
            uint r = row + i / 32, c = k + i % 32;
            b[(i % 32) * 32 + i / 32] = (r < rows && c < cols) ? bf(weight[r * cols + c]) : 0;
        }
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
    for (uint i = tid; i < 512; i += 256) {
        uint t = first + i / 32, r = row + i % 32;
        if (t >= n || r >= rows)
            continue;
        float v = a[i] + bias[r];
        if (p[3] == 1)
            v += residual[t * rows + r];
        if (p[3] == 2)
            v = .5f * v * (1.f + tanh(.7978845608f * (v + .044715f * v * v * v)));
        if (p[3] == 3) {
            // Abramowitz and Stegun 7.1.26 for the merger's exact-GELU variant.
            float z = abs(v) * .7071067812f, t = 1.f / (1.f + .3275911f * z);
            float tail = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - .284496736f) * t +
                          .254829592f) *
                         t * exp(-z * z);
            v *= .5f * (v < 0.f ? tail : 2.f - tail);
        }
        out[t * rows + r] = v;
    }
}
inline uint2 patch_xy(uint t, uint width) {
    uint cell = t / 4;
    return uint2((cell % width) * 2 + t % 2, (cell / width) * 2 + (t / 2) % 2);
}
kernel void vision_position(device float *hidden, device const ushort *table, PARAM,
                            uint i [[thread_position_in_grid]]) {
    if (i >= p[0] * 1152)
        return;
    uint2 xy = patch_xy(i / 1152, p[1]);
    float2 f = float2(xy) * 47.f / float2(p[1] * 2 - 1, p[2] * 2 - 1);
    uint2 a = uint2(floor(f)), b = min(a + 1, 47u);
    float2 frac = f - float2(a);
    uint j = i % 1152;
    float up = mix(bf(table[(a.y * 48 + a.x) * 1152 + j]), bf(table[(a.y * 48 + b.x) * 1152 + j]), frac.x);
    float down =
        mix(bf(table[(b.y * 48 + a.x) * 1152 + j]), bf(table[(b.y * 48 + b.x) * 1152 + j]), frac.x);
    hidden[i] += mix(up, down, frac.y);
}
kernel void vision_norm(device float *out, device const float *input, device const float *w,
                        device const float *bias, PARAM, uint id [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint t = id / 32;
    if (t >= p[0])
        return;
    float sum = 0;
    for (uint i = lane; i < 1152; i += 32)
        sum += input[t * 1152 + i];
    float mean = simd_sum(sum) / 1152;
    sum = 0;
    for (uint i = lane; i < 1152; i += 32) {
        float x = input[t * 1152 + i] - mean;
        sum += x * x;
    }
    float scale = rsqrt(simd_sum(sum) / 1152 + 1e-6f);
    for (uint i = lane; i < 1152; i += 32)
        out[t * 1152 + i] = (input[t * 1152 + i] - mean) * scale * w[i] + bias[i];
}
kernel void vision_rope(device float *qkv, PARAM, uint id [[thread_position_in_grid]]) {
    uint t = id / (2 * 16 * 36);
    if (t >= p[0])
        return;
    uint j = id % 36, at = t * 3456 + (id / 36 % (2 * 16)) * 72 + j;
    uint2 xy = patch_xy(t, p[1]);
    float angle = float(j < 18 ? xy.y : xy.x) * pow(10000.f, -float(j % 18) / 18.f);
    float a = qkv[at], b = qkv[at + 36];
    qkv[at] = a * cos(angle) - b * sin(angle);
    qkv[at + 36] = a * sin(angle) + b * cos(angle);
}
kernel void vision_attention(device float *out, device const float *qkv, PARAM,
                             uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = id / 32 + p[1] * 16, t = g / 16, h = g % 16;
    if (t >= p[0])
        return;
    float3 q = 0;
    for (uint j = 0; j < 3; j++)
        if (lane + 32 * j < 72)
            q[j] = qkv[t * 3456 + h * 72 + lane + 32 * j];
    float hi = -INFINITY, total = 0;
    float3 accum = 0;
    for (uint k = 0; k < p[0]; k++) {
        device const float *src = qkv + k * 3456 + 1152 + h * 72 + lane;
        float3 key = 0, v = 0;
        for (uint j = 0; j < 3; j++)
            if (lane + 32 * j < 72) {
                key[j] = src[j * 32];
                v[j] = src[1152 + j * 32];
            }
        float score = simd_sum(dot(q, key)) * rsqrt(72.f), next = max(hi, score), a = fast::exp(hi - next),
              b = fast::exp(score - next);
        accum = accum * a + v * b;
        total = total * a + b;
        hi = next;
    }
    for (uint j = 0; j < 3; j++)
        if (lane + 32 * j < 72)
            out[g * 72 + lane + 32 * j] = accum[j] / total;
}
