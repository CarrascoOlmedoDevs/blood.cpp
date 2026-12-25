// Private-tail attention (attn_tail) and causal prefill attention (attn_prefill).
//
// Both use one threadgroup per (query row, KV head). The threadgroup covers all R query heads
// of that KV head, so each K and V row is read once for R heads. Its ATTN_TAIL_SG simdgroups
// take every ATTN_TAIL_SG-th token and keep their own running softmax (m, z, o); every lane
// holds D / 32 columns. The partial results then merge in threadgroup memory.
//
// Metal compiles with fast math, so the running maximum starts at -FLT_MAX and an empty
// result is recognized by z == 0, as in attn_prefix.metal.

constant uint ATTN_TAIL_SG = 8;     // simdgroups per threadgroup
constant uint ATTN_TAIL_LANES = 32; // threads per simdgroup

// Attends R query heads (q, rows D apart) to tokens 0 to len - 1 of k and v (rows D apart).
// Leaves in o the unnormalized output [R, D] and in mz the (m, z) of each head; z == 0 when
// len == 0. All ATTN_TAIL_SG * 32 threads must call it.
template <uint R, uint D>
static inline void attn_stream(const device float *q, const device half *k, const device half *v,
                               uint len, float scale, threadgroup float *o, threadgroup float2 *mz,
                               uint tid, uint sg, uint lane)
{
    constexpr uint W = D / ATTN_TAIL_LANES;
    float qr[R][W], acc[R][W], m[R], z[R];
    for (uint r = 0; r < R; r++) {
        m[r] = -FLT_MAX;
        z[r] = 0.0f;
        for (uint j = 0; j < W; j++) {
            qr[r][j] = q[r * D + lane + j * ATTN_TAIL_LANES] * scale;
            acc[r][j] = 0.0f;
        }
    }
    for (uint t = sg; t < len; t += ATTN_TAIL_SG) {
        float kk[W], vv[W];
        for (uint j = 0; j < W; j++) {
            kk[j] = float(k[ulong(t) * D + lane + j * ATTN_TAIL_LANES]);
            vv[j] = float(v[ulong(t) * D + lane + j * ATTN_TAIL_LANES]);
        }
        for (uint r = 0; r < R; r++) {
            float s = 0.0f;
            for (uint j = 0; j < W; j++) s += qr[r][j] * kk[j];
            s = simd_sum(s);
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? precise::exp(m[r] - s) : 0.0f;
                z[r] *= f;
                for (uint j = 0; j < W; j++) acc[r][j] *= f;
                m[r] = s;
            }
            const float w = precise::exp(s - m[r]);
            z[r] += w;
            for (uint j = 0; j < W; j++) acc[r][j] += w * vv[j];
        }
    }

    // Partials go to o[sg][r][D] and mz[sg][r]; then thread i merges column i % D of head i / D.
    for (uint r = 0; r < R; r++) {
        for (uint j = 0; j < W; j++) o[(sg * R + r) * D + lane + j * ATTN_TAIL_LANES] = acc[r][j];
        if (lane == 0) mz[sg * R + r] = float2(m[r], z[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // A thread reads only its own column of o, so it can write the merged value in place.
    // mz is read by every thread of a head, so its merged value waits for a barrier.
    constexpr uint STEP = ATTN_TAIL_SG * ATTN_TAIL_LANES;
    float2 res[(R * D + STEP - 1) / STEP];
    for (uint i = tid, n = 0; i < R * D; i += STEP, n++) {
        const uint r = i / D;
        float top = -FLT_MAX;
        for (uint s = 0; s < ATTN_TAIL_SG; s++) {
            const float2 x = mz[s * R + r];
            if (x.y > 0.0f) top = max(top, x.x);
        }
        float x = 0.0f, zz = 0.0f;
        for (uint s = 0; s < ATTN_TAIL_SG; s++) {
            const float2 y = mz[s * R + r];
            if (y.y > 0.0f) {
                const float f = precise::exp(y.x - top);
                x += f * o[s * R * D + i];
                zz += f * y.y;
            }
        }
        o[i] = x;
        res[n] = float2(top, zz);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid, n = 0; i < R * D; i += STEP, n++)
        if (i % D == 0) mz[i / D] = res[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Grid: (KV heads, B). Writes part p.n_prefix_parts of part_o and part_ms.
template <uint B, uint R, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_tail(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    const device uint *tail_len [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float o[ATTN_TAIL_SG * R * D];
    threadgroup float2 mz[ATTN_TAIL_SG * R];
    const uint g = tg.x, a = tg.y;
    const ulong base = ulong(a) * p.agent_stride + ulong(g) * p.tail_cap * D;
    const uint row = a * FC_HEADS + g * R;
    attn_stream<R, D>(q + ulong(row) * D, k + base, v + base, tail_len[a], p.scale, o, mz, tid, sg, lane);
    const ulong out_row = ulong(p.n_prefix_parts) * B * FC_HEADS + row;
    for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = o[i];
    if (tid < R) {
        const float2 x = mz[tid];
        part_ms[out_row + tid] = x.y > 0.0f ? x : float2(as_type<float>(0xFF800000u), 0.0f);
    }
}

// Grid: (KV heads, n). Query row i sees shared positions 0 to p.pos0 + i.
template <uint R, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_prefill(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float o[ATTN_TAIL_SG * R * D];
    threadgroup float2 mz[ATTN_TAIL_SG * R];
    const uint g = tg.x, i = tg.y;
    if (i >= n) return;
    const ulong base = ulong(g) * p.prefix_cap * D;
    const ulong row = ulong(i) * FC_HEADS + g * R;
    attn_stream<R, D>(q + row * D, k + base, v + base, p.pos0 + i + 1, p.scale, o, mz, tid, sg, lane);
    for (uint c = tid; c < R * D; c += ATTN_TAIL_SG * ATTN_TAIL_LANES) {
        const float z = mz[c / D].y;
        out[row * D + c] = z > 0.0f ? o[c] / z : 0.0f;
    }
}

#define ATTN_TAIL(B, R, D) \
    template [[host_name("attn_tail_b" #B "_r" #R "_d" #D)]] \
    kernel void attn_tail<B, R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant AttnParams &, const device uint *, uint2, uint, uint, uint);
ATTN_TAIL(1, 3, 64)
ATTN_TAIL(1, 3, 128)
ATTN_TAIL(1, 4, 64)
ATTN_TAIL(1, 4, 128)
ATTN_TAIL(8, 3, 64)
ATTN_TAIL(8, 3, 128)
ATTN_TAIL(8, 4, 64)
ATTN_TAIL(8, 4, 128)
#undef ATTN_TAIL

#define ATTN_PREFILL(R, D) \
    template [[host_name("attn_prefill_r" #R "_d" #D)]] \
    kernel void attn_prefill<R, D>(const device float *, const device half *, const device half *, \
        device float *, constant AttnParams &, constant uint &, uint2, uint, uint, uint);
ATTN_PREFILL(3, 64)
ATTN_PREFILL(3, 128)
ATTN_PREFILL(4, 64)
ATTN_PREFILL(4, 128)
#undef ATTN_PREFILL
