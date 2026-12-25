// Quantized prefill matmul: Y [n_rows, n_out] = X [n_rows, n_in] * W^T, for any n_rows.
//
// A threadgroup owns a tile of PRE_R rows by PRE_O output columns. Each step covers PRE_K inputs:
// the threads decode that slice of PRE_O weight rows once into threadgroup memory as float, stage
// the matching PRE_R rows of X, and four simdgroups multiply 8x8 float tiles. Every weight is
// decoded once and reused by all PRE_R rows. Scales, weights, and sums stay in float.
// Rows past n_rows and columns past n_out load as zero, and stores skip them.

constant uint PRE_R = 32;       // rows of X per threadgroup
constant uint PRE_O = 64;       // output columns per threadgroup, matches enc_matmul_pre.blood
constant uint PRE_K = 32;       // inputs per step: one Q4 block, an eighth of a Q6_K block
constant uint PRE_THREADS = 128;

// Blocks are only 2-byte aligned.
static inline float pre_half(const device uchar *p) { return float(*(const device half *)p); }

// Writes the 16 weights k = j0 .. j0 + 15 of the PRE_K-slice starting at k of one weight row into
// ws[j * PRE_O], as float.
struct PreQ4_0 {
    static void decode(const device uchar *row, uint k, uint j0, threadgroup float *ws) {
        const device uchar *b = row + k / 32 * 18;
        const float d = pre_half(b);
        // j0 is 0 or 16: low nibbles hold k 0..15, high nibbles hold k 16..31.
        const uint shift = j0 / 4;
        for (uint i = 0; i < 16; i++) ws[(j0 + i) * PRE_O] = d * (float((b[2 + i] >> shift) & 15) - 8.0f);
    }
};

struct PreQ4_1 {
    static void decode(const device uchar *row, uint k, uint j0, threadgroup float *ws) {
        const device uchar *b = row + k / 32 * 20;
        const float d = pre_half(b), m = pre_half(b + 2);
        const uint shift = j0 / 4;
        for (uint i = 0; i < 16; i++) ws[(j0 + i) * PRE_O] = d * float((b[4 + i] >> shift) & 15) + m;
    }
};

struct PreQ6_K {
    static void decode(const device uchar *row, uint k, uint j0, threadgroup float *ws) {
        const device uchar *b = row + k / 256 * 210;
        const uint kb = k % 256, h = kb / 128, s = kb % 128 / 32;
        const device uchar *lo = b + 64 * h + 32 * (s % 2);
        const device uchar *hi = b + 128 + 32 * h;
        const uint lshift = 4 * (s / 2), hshift = 2 * s;
        const device char *sc = (const device char *)(b + 192 + 8 * h + 2 * s);
        const float d = pre_half(b + 208) * float(sc[j0 / 16]);
        for (uint i = j0; i < j0 + 16; i++) {
            const int v = int(((lo[i] >> lshift) & 15) | (((hi[i] >> hshift) & 3) << 4));
            ws[i * PRE_O] = d * float(v - 32);
        }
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
    threadgroup float xs[PRE_R * PRE_K];    // X slice, [row][k]
    threadgroup float ws[PRE_K * PRE_O];    // W^T slice, [k][out]; reused for the output tile

    const uint o0 = tg.x * PRE_O, r0 = tg.y * PRE_R;
    // Decode work: thread tid owns output column tid / 2 and half tid % 2 of the slice.
    const uint wo = tid / 2, j0 = 16 * (tid % 2);
    const bool w_ok = o0 + wo < p.n_out;
    const device uchar *wrow = w + (w_ok ? (o0 + wo) : 0) * p.row_bytes;
    // simdgroup sg computes rows 16 * (sg / 2) .. +16 and columns 32 * (sg % 2) .. +32.
    const uint sr = 16 * (sg / 2), so = 32 * (sg % 2);

    simdgroup_float8x8 acc[2][4];
    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n_in; k += PRE_K) {
        for (uint e = tid; e < PRE_R * PRE_K; e += PRE_THREADS) {
            const uint r = e / PRE_K, c = e % PRE_K;
            xs[e] = r0 + r < p.n_rows ? x[(r0 + r) * p.n_in + k + c] : 0.0f;
        }
        if (w_ok) {
            Q::decode(wrow, k, j0, ws + wo);
        } else {
            for (uint i = 0; i < 16; i++) ws[(j0 + i) * PRE_O + wo] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < PRE_K; kk += 8) {
            simdgroup_float8x8 xa[2], wb[4];
            for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], xs + (sr + 8 * a) * PRE_K + kk, PRE_K);
            for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], ws + kk * PRE_O + so + 8 * c, PRE_O);
            for (uint a = 0; a < 2; a++)
                for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage the PRE_R x PRE_O output tile, then store only the rows and columns that exist.
    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++) simdgroup_store(acc[a][c], ws + (sr + 8 * a) * PRE_O + so + 8 * c, PRE_O);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < PRE_R * PRE_O; e += PRE_THREADS) {
        const uint r = e / PRE_O, c = e % PRE_O;
        if (r0 + r < p.n_rows && o0 + c < p.n_out) y[(r0 + r) * p.n_out + o0 + c] = ws[e];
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
