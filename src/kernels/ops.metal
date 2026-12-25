// Small kernels: embedding lookup, RMS norm, RoPE, KV store, SwiGLU, add, argmax.

// One thread per output value. Grid: x over E, y over rows.
kernel void embed_q6_K(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    device const uchar *b = weight + ulong(token[row]) * p.row_bytes + ulong(j / 256) * 210;
    uint k = j % 256;
    uint h = k / 128, r = k % 128, quad = r / 32, i = r % 32;
    device const uchar *lo = b + 64 * h;
    device const uchar *hi = b + 128 + 32 * h;
    uchar l = lo[i + (quad & 1) * 32];
    uint low = (quad < 2) ? (l & 15) : (l >> 4);
    uint v = low | (((hi[i] >> (2 * quad)) & 3) << 4);
    float d = float(*(device const half *)(b + 208));
    float sc = float(((device const char *)(b + 192))[k / 16]);
    out[ulong(row) * p.n + j] = d * sc * (float(int(v)) - 32.0f);
}

// One threadgroup of 256 threads per row (float4 vectorized, register-resident up to n_embd=4096).
kernel void rms_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device float *out [[buffer(2)]], constant NormParams &p [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const uint n4 = p.n_embd / 4;
    device const float4 *xr = (device const float4 *)(x + ulong(row) * p.n_embd);
    float4 reg[4];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = xr[i];
        if (k < 4) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    device const float4 *wr = (device const float4 *)w;
    device float4 *o = (device float4 *)(out + ulong(row) * p.n_embd);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 4) ? reg[k] : xr[i];
        o[i] = v * inv * wr[i];
    }
}

// Fused residual add + register-resident RMS norm: x[row] += res[row]; out[row] = rms_norm(x[row]) * w.
// Eliminates one dispatch, one barrier, and two full memory reads of x at every layer transition.
kernel void add_rms_norm(device float *x [[buffer(0)]], device const float *res [[buffer(1)]],
                         device const float *w [[buffer(2)]], device float *out [[buffer(3)]],
                         constant NormParams &p [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const uint n4 = p.n_embd / 4;
    device float4 *xr = (device float4 *)(x + ulong(row) * p.n_embd);
    device const float4 *rr = (device const float4 *)(res + ulong(row) * p.n_embd);
    float4 reg[4];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = xr[i] + rr[i];
        xr[i] = v;
        if (k < 4) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    device const float4 *wr = (device const float4 *)w;
    device float4 *o = (device float4 *)(out + ulong(row) * p.n_embd);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 4) ? reg[k] : xr[i];
        o[i] = v * inv * wr[i];
    }
}

// float32 sin and cos computed the way NumPy 2.3 does (Cody-Waite reduction, then
// polynomials), so rotated K rounds to the same half as the reference. Valid for
// |x| <= 71476; RoPE angles here are at most pos * inv_freq[0] = pos.
static inline float2 np_cos_sin(float x) {
    // NumPy rounds with the 1.5 * 2^23 add-and-subtract trick; fast math would fold that away.
    float q = rint(x * 0x1.45f306p-1f);
    float r = fma(q, -0x1.921fb0p+00f, x);
    r = fma(q, -0x1.5110b4p-22f, r);
    r = fma(q, -0x1.846988p-48f, r);
    float r2 = r * r;
    float cp = fma(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
    cp = fma(cp, r2, 0x1.55553cp-05f);
    cp = fma(cp, r2, -0x1.000000p-01f);
    cp = fma(cp, r2, 0x1.000000p+00f);
    float sp = fma(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
    sp = fma(sp, r2, 0x1.11119ap-07f);
    sp = fma(sp, r2, -0x1.555556p-03f);
    sp = fma(sp, r2, 0.0f);
    sp = fma(sp, r, r);
    int iq = int(rint(q));
    int ic = iq + 1;
    float s = (iq & 1) == 0 ? sp : cp;
    float c = (ic & 1) == 0 ? sp : cp;
    if ((iq & 2) == 2) s = 0.0f - s;
    if ((ic & 2) == 2) c = 0.0f - c;
    return float2(c, s);
}

static inline float2 rot_pair(float a, float b, float f, uint pos) {
    float2 cs = np_cos_sin(float(pos) * f);
    float c = cs.x, s = cs.y;
    // Round each product on its own, as NumPy does; fma(x, y, 0) cannot be fused into the sum.
    float ac = fma(a, c, 0.0f), bs = fma(b, s, 0.0f), as = fma(a, s, 0.0f), bc = fma(b, c, 0.0f);
    return float2(ac - bs, as + bc);
}

// One thread per pair. Grid: x over heads * head_dim / 2, y over rows.
kernel void rope_q(device const float *q_in [[buffer(0)]], device float *q_out [[buffer(1)]],
                   device const float *inv_freq [[buffer(2)]], device const uint *pos [[buffer(3)]],
                   constant RopeParams &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    uint half_d = p.head_dim / 2;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.n_rows) return;
    uint i = gid.x % half_d;
    ulong at = ulong(gid.y) * p.n_heads * p.head_dim + 2 * ulong(gid.x);
    float2 r = rot_pair(q_in[at], q_in[at + 1], inv_freq[i], pos[gid.y]);
    q_out[at] = r.x;
    q_out[at + 1] = r.y;
}

// One thread per pair. Grid: x over G * D / 2, y over rows.
kernel void kv_store(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                     device half *k_cache [[buffer(2)]], device half *v_cache [[buffer(3)]],
                     device const float *inv_freq [[buffer(4)]], device const uint *pos [[buffer(5)]],
                     device const uint *row_base [[buffer(6)]], constant RopeParams &p [[buffer(7)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint half_d = p.head_dim / 2;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.n_rows) return;
    uint g = gid.x / half_d, i = gid.x % half_d, d = 2 * i;
    ulong src = ulong(gid.y) * p.n_heads * p.head_dim + ulong(g) * p.head_dim + d;
    float2 r = rot_pair(k[src], k[src + 1], inv_freq[i], pos[gid.y]);
    ulong dst = ulong(row_base[gid.y]) + ulong(g) * p.head_stride + d;
    k_cache[dst] = half(r.x);
    k_cache[dst + 1] = half(r.y);
    v_cache[dst] = half(v[src]);
    v_cache[dst + 1] = half(v[src + 1]);
}

kernel void swiglu(device const float4 *gate [[buffer(0)]], device const float4 *up [[buffer(1)]],
                   device float4 *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.n / 4) return;
    float4 g = gate[i];
    out[i] = g / (1.0f + precise::exp(-g)) * up[i];
}

kernel void add(device const float4 *a [[buffer(0)]], device const float4 *b [[buffer(1)]], device float4 *out [[buffer(2)]],
                constant VecParams &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n / 4) out[i] = a[i] + b[i];
}

static inline void better(thread float &bv, thread uint &bi, float v, uint i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// One threadgroup of 1024 threads per row (float4 vectorized); ties go to the lower ID.
kernel void argmax(device const float4 *logits [[buffer(0)]], device uint *token [[buffer(1)]],
                   constant VecParams &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                   uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float pv[32];
    threadgroup uint pi[32];
    const uint n4 = p.n / 4;
    device const float4 *z = logits + ulong(row) * n4;
    float bv = -FLT_MAX;
    uint bi = 0xFFFFFFFFu;
    for (uint i = t; i < n4; i += nt) {
        float4 v = z[i];
        uint base = i * 4;
        better(bv, bi, v.x, base);
        better(bv, bi, v.y, base + 1);
        better(bv, bi, v.z, base + 2);
        better(bv, bi, v.w, base + 3);
    }
    for (ushort o = 16; o > 0; o /= 2) better(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
    if (lane == 0) { pv[sg] = bv; pi[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        bool live = lane < (nt + 31) / 32;
        bv = live ? pv[lane] : -FLT_MAX;
        bi = live ? pi[lane] : 0xFFFFFFFFu;
        for (ushort o = 16; o > 0; o /= 2) better(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
        if (lane == 0) token[row] = bi;
    }
}
