// Quantized prefill matmul: Y [n_rows, n_out] = X [n_rows, n_in] * W^T, for 1..512 rows.
//
// Neon Sprint v2: 64x64 output tiles (PRE_R=64, PRE_O=64, PRE_K=32, 256 threads / 8 simdgroups).
// Cuts weight memory traffic in half vs 32x64, uses packed 32-bit loads + float4 X loads, and
// pads threadgroup strides (+4) to eliminate shared-memory bank conflicts. Scales and sums stay float.

constant uint PRE_R = 64;       // rows of X per threadgroup
constant uint PRE_O = 64;       // output columns per threadgroup, matches enc_matmul_pre.blood
constant uint PRE_K = 32;       // inputs per step: one Q4 block, an eighth of a Q6_K block
constant uint PRE_KS = 36;      // padded stride for xs (PRE_K + 4) to avoid bank conflicts
constant uint PRE_OS = 68;      // padded stride for ws (PRE_O + 4) to avoid bank conflicts
constant uint PRE_THREADS = 256;

// Blocks are only 2-byte aligned.
static inline float pre_half(const device uchar *p) { return float(*(const device half *)p); }
static inline uint pre_u32(const device uchar *p) { return as_type<uint>(ushort2(*(const device packed_ushort2 *)p)); }

// Writes 8 weights (j0 = 8 * part .. j0 + 7) of the PRE_K-slice starting at k into ws_col[j * PRE_OS].
struct PreQ4_0 {
    static void decode(const device uchar *row, uint k, uint part, threadgroup float *ws_col) {
        const device uchar *b = row + ulong(k / 32) * 18;
        const float d = pre_half(b);
        const uint shift = 4 * (part / 2);
        const uint qoff = 2 + 8 * (part & 1);
        const uint q0 = pre_u32(b + qoff), q1 = pre_u32(b + qoff + 4);
        const float4 v0 = (float4(as_type<uchar4>((q0 >> shift) & 0x0F0F0F0Fu)) - 8.0f) * d;
        const float4 v1 = (float4(as_type<uchar4>((q1 >> shift) & 0x0F0F0F0Fu)) - 8.0f) * d;
        const uint j0 = 8 * part;
        ws_col[(j0 + 0) * PRE_OS] = v0.x; ws_col[(j0 + 1) * PRE_OS] = v0.y;
        ws_col[(j0 + 2) * PRE_OS] = v0.z; ws_col[(j0 + 3) * PRE_OS] = v0.w;
        ws_col[(j0 + 4) * PRE_OS] = v1.x; ws_col[(j0 + 5) * PRE_OS] = v1.y;
        ws_col[(j0 + 6) * PRE_OS] = v1.z; ws_col[(j0 + 7) * PRE_OS] = v1.w;
    }
};

struct PreQ4_1 {
    static void decode(const device uchar *row, uint k, uint part, threadgroup float *ws_col) {
        const device uchar *b = row + ulong(k / 32) * 20;
        const float d = pre_half(b), m = pre_half(b + 2);
        const uint shift = 4 * (part / 2);
        const uint qoff = 4 + 8 * (part & 1);
        const uint q0 = pre_u32(b + qoff), q1 = pre_u32(b + qoff + 4);
        const float4 v0 = float4(as_type<uchar4>((q0 >> shift) & 0x0F0F0F0Fu)) * d + m;
        const float4 v1 = float4(as_type<uchar4>((q1 >> shift) & 0x0F0F0F0Fu)) * d + m;
        const uint j0 = 8 * part;
        ws_col[(j0 + 0) * PRE_OS] = v0.x; ws_col[(j0 + 1) * PRE_OS] = v0.y;
        ws_col[(j0 + 2) * PRE_OS] = v0.z; ws_col[(j0 + 3) * PRE_OS] = v0.w;
        ws_col[(j0 + 4) * PRE_OS] = v1.x; ws_col[(j0 + 5) * PRE_OS] = v1.y;
        ws_col[(j0 + 6) * PRE_OS] = v1.z; ws_col[(j0 + 7) * PRE_OS] = v1.w;
    }
};

struct PreQ6_K {
    static void decode(const device uchar *row, uint k, uint part, threadgroup float *ws_col) {
        const device uchar *b = row + ulong(k / 256) * 210;
        const uint kb = k % 256, h = kb / 128, s = (kb % 128) / 32;
        const device uchar *lo = b + 64 * h + 32 * (s & 1);
        const device uchar *hi = b + 128 + 32 * h;
        const uint lshift = 4 * (s / 2), hshift = 2 * s;
        const device char *sc = (const device char *)(b + 192 + 8 * h + 2 * s);
        const uint j0 = 8 * part;
        const float d = pre_half(b + 208) * float(sc[j0 / 16]);
        const uint l0 = pre_u32(lo + j0), l1 = pre_u32(lo + j0 + 4);
        const uint h0 = pre_u32(hi + j0), h1 = pre_u32(hi + j0 + 4);
        const uint c0 = ((l0 >> lshift) & 0x0F0F0F0Fu) | (((h0 >> hshift) & 0x03030303u) << 4);
        const uint c1 = ((l1 >> lshift) & 0x0F0F0F0Fu) | (((h1 >> hshift) & 0x03030303u) << 4);
        const float4 v0 = (float4(as_type<uchar4>(c0)) - 32.0f) * d;
        const float4 v1 = (float4(as_type<uchar4>(c1)) - 32.0f) * d;
        ws_col[(j0 + 0) * PRE_OS] = v0.x; ws_col[(j0 + 1) * PRE_OS] = v0.y;
        ws_col[(j0 + 2) * PRE_OS] = v0.z; ws_col[(j0 + 3) * PRE_OS] = v0.w;
        ws_col[(j0 + 4) * PRE_OS] = v1.x; ws_col[(j0 + 5) * PRE_OS] = v1.y;
        ws_col[(j0 + 6) * PRE_OS] = v1.z; ws_col[(j0 + 7) * PRE_OS] = v1.w;
    }
};

template <typename Q>
[[max_total_threads_per_threadgroup(PRE_THREADS)]]
kernel void mul_mm_pre(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // 17.9 KB total; output staging reuses the same shared memory after the K loop.
    threadgroup union {
        struct {
            float xs[PRE_R * PRE_KS];
            float ws[PRE_K * PRE_OS];
        } k;
        float out[PRE_R * PRE_O];
    } smem;

    const uint o0 = tg.x * PRE_O, r0 = tg.y * PRE_R;
    // 256 threads: 64 output columns x 4 quarters of 8 weights each.
    const uint wo = tid / 4, part = tid & 3;
    const bool w_ok = o0 + wo < p.n_out;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;
    // 8 simdgroups cover 4x2 blocks of 16x32 each = 64x64 total.
    const uint sr = 16 * (sg / 2), so = 32 * (sg & 1);

    simdgroup_float8x8 acc[2][4];
    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n_in; k += PRE_K) {
        // 512 float4 loads across 256 threads = 2 per thread.
        for (uint e = tid; e < (PRE_R * PRE_K) / 4; e += PRE_THREADS) {
            const uint r = e / (PRE_K / 4), c = (e % (PRE_K / 4)) * 4;
            const float4 xv = (r0 + r < p.n_rows)
                ? float4(*(const device packed_float4 *)(x + ulong(r0 + r) * p.n_in + k + c))
                : float4(0.0f);
            threadgroup float *dst = smem.k.xs + r * PRE_KS + c;
            dst[0] = xv.x; dst[1] = xv.y; dst[2] = xv.z; dst[3] = xv.w;
        }
        if (w_ok) {
            Q::decode(wrow, k, part, smem.k.ws + wo);
        } else {
            const uint j0 = 8 * part;
            for (uint i = 0; i < 8; i++) smem.k.ws[(j0 + i) * PRE_OS + wo] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < PRE_K; kk += 8) {
            simdgroup_float8x8 xa[2], wb[4];
            for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], smem.k.xs + (sr + 8 * a) * PRE_KS + kk, PRE_KS);
            for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + kk * PRE_OS + so + 8 * c, PRE_OS);
            for (uint a = 0; a < 2; a++)
                for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage the 64x64 output tile and write valid rows/columns.
    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++)
            simdgroup_store(acc[a][c], smem.out + (sr + 8 * a) * PRE_O + so + 8 * c, PRE_O);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < PRE_R * PRE_O; e += PRE_THREADS) {
        const uint r = e / PRE_O, c = e % PRE_O;
        if (r0 + r < p.n_rows && o0 + c < p.n_out) y[ulong(r0 + r) * p.n_out + o0 + c] = smem.out[e];
    }
}

#define MM_PRE(NAME, Q)                                                                         \
    template [[host_name("mul_mm_pre_" NAME)]] kernel void mul_mm_pre<Q>(                       \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint2, uint, uint);
MM_PRE("q4_0", PreQ4_0)
MM_PRE("q4_1", PreQ4_1)
MM_PRE("q6_K", PreQ6_K)
#undef MM_PRE
