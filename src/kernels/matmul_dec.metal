// Quantized decode matmul: Y = X * W^T for 1 row (r1) or 8 rows (r8) of X.
//
// Every threadgroup produces MM_OUT output columns. Codes are expanded to small integers, which
// half holds exactly. Scales and sums stay in float, so no weight is ever rounded.
//
// r8: one simdgroup reads each weight block once for all 8 rows. It computes tiles
// Y^T[out 8, row 8] += W[out 8, k 8] * X^T[k 8, row 8] with simdgroup_matrix. Lanes put their
// decoded weights straight into the tile registers, so weights never pass through threadgroup
// memory. n_in is split across the S simdgroups, and their sums are added at the end.
//
// r1: plain multiply-adds. Memory bandwidth is the limit, so lanes only read each byte once.
//
// The order of the 8 columns k of a tile is free as long as W and X agree. Within a run of 16
// weights, a tile holds k = 4 * i + 2 * c + t for i in 0..3, c in 0..1, and tile t in 0..1. Lane
// column i then owns 4 adjacent code bytes, and one mask turns two codes into two halves.

constant uint MM_OUT = 16;      // output columns per threadgroup, matches enc_matmul.blood
constant uint MM_TILES = 2;     // r8: output tiles per simdgroup
constant uint MM_R1_OUT = 4;    // r1: output columns per simdgroup

// Blocks are only 2-byte aligned.
static inline uint mm_u32(const device uchar *p) { return as_type<uint>(ushort2(*(const device packed_ushort2 *)p)); }
static inline float mm_half(const device uchar *p) { return float(*(const device half *)p); }

template <typename T>
static inline simdgroup_matrix<T, 8, 8> mm_tile(vec<T, 2> v) {
    simdgroup_matrix<T, 8, 8> m;
    reinterpret_cast<thread vec<T, 2> &>(m.thread_elements()) = v;
    return m;
}
static inline float2 mm_part(simdgroup_float8x8 m) { return reinterpret_cast<thread float2 &>(m.thread_elements()); }

// Two 4-bit codes n at bits 6..9 and 22..25, plus anything elsewhere, to n + 16 - bias.
static inline half2 mm_code4(uint v, half bias) { return as_type<half2>((v & 0x03C003C0u) | 0x4C004C00u) - (16.0h + bias); }
// Two 6-bit codes v at bits 4..9 and 20..25 to v - 32.
static inline half2 mm_code6(uint v) { return as_type<half2>((v & 0x03F003F0u) | 0x54005400u) - 96.0h; }

// Four words of 6-bit codes, one code per byte, for k offsets 0, 32, 64, and 96. `a` and `b` are
// the words at lo[i] and lo[i + 32], and `hi` is the word at hi[i].
static inline uint4 mm_codes6(uint a, uint b, uint hi) {
    return (uint4(a, b, a >> 4, b >> 4) & 0x0F0F0F0Fu) | (uint4(hi << 4, hi << 2, hi, hi >> 2) & 0x30303030u);
}

// Lane view of X^T for r8. A lane holds one k and two neighboring rows of each tile.
struct MmX8 {
    const device float *a, *b;
    MmX8(const device float *x, uint n_in, uint2 pos) : a(x + 2 * pos.y * n_in + 4 * (pos.x / 2) + 2 * (pos.x % 2)), b(a + n_in) {}
    // Tiles t = 0 and t = 1 of the 16 inputs from k.
    void load(uint k, thread float2 *v) const thread {
        const float2 r0 = *(const device packed_float2 *)(a + k), r1 = *(const device packed_float2 *)(b + k);
        v[0] = float2(r0.x, r1.x);
        v[1] = float2(r0.y, r1.y);
    }
};

// Q4_0 (HAS_MIN false, w = (n - 8) * d) and Q4_1 (HAS_MIN true, w = n * d + m).
template <bool HAS_MIN>
struct MmQ4 {
    static constexpr constant uint SG8 = 16;                    // simdgroups per threadgroup in r8
    static constexpr constant uint HEAD = HAS_MIN ? 4 : 2;      // bytes before the codes
    static constexpr constant uint BLOCK = HEAD + 16;
    static constexpr constant half BIAS = HAS_MIN ? 0.0h : 8.0h;

    // Inputs k0..k1 for 8 rows. pos is (row, column / 2) of this lane in a tile.
    static void r8(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 *acc) {
        constexpr uint U = 2;   // blocks per pass, requested together to hide memory latency
        const MmX8 xt(x, n_in, pos);
        const uint tile_bytes = 8 * row_bytes;
        const device uchar *row = w + pos.x * row_bytes + k0 / 32 * BLOCK;
        for (uint k = k0; k < k1; k += 32 * U, row += U * BLOCK) {
            float2 xv[U][4];
            uint q[MM_TILES][U];
            float d[MM_TILES][U], m[MM_TILES][U];
            for (uint u = 0; u < U; u++) {
                xt.load(k + 32 * u, xv[u]);
                xt.load(k + 32 * u + 16, xv[u] + 2);
            }
            for (uint f = 0; f < MM_TILES; f++) {
                for (uint u = 0; u < U; u++) {
                    const device uchar *b = row + (f * tile_bytes + u * BLOCK);
                    q[f][u] = mm_u32(b + HEAD + 4 * pos.y);
                    d[f][u] = mm_half(b);
                    if (HAS_MIN) m[f][u] = mm_half(b + 2);
                }
            }
            for (uint u = 0; u < U; u++) {
                simdgroup_float8x8 sx;
                if (HAS_MIN) simdgroup_multiply(sx, make_filled_simdgroup_matrix<half, 8, 8>(1.0h), mm_tile<float>(xv[u][0] + xv[u][1] + xv[u][2] + xv[u][3]));
                for (uint f = 0; f < MM_TILES; f++) {
                    const uint v = q[f][u];
                    simdgroup_float8x8 s;
                    simdgroup_multiply(s, mm_tile<half>(mm_code4(v << 6, BIAS)), mm_tile<float>(xv[u][0]));
                    simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(v >> 2, BIAS)), mm_tile<float>(xv[u][1]), s);
                    simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(v << 2, BIAS)), mm_tile<float>(xv[u][2]), s);
                    simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(v >> 6, BIAS)), mm_tile<float>(xv[u][3]), s);
                    acc[f] += d[f][u] * mm_part(s);
                    if (HAS_MIN) acc[f] += m[f][u] * mm_part(sx);
                }
            }
        }
    }

    // One row. A simdgroup covers 8 blocks per pass, and a lane owns 4 code bytes.
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane % 4;
        for (uint b = lane / 4; b < n_in / 32; b += 8) {
            const float4 x0 = float4(*(const device packed_float4 *)(x + 32 * b + 4 * i));
            const float4 x1 = float4(*(const device packed_float4 *)(x + 32 * b + 4 * i + 16));
            const float sx = HAS_MIN ? dot(x0 + x1, float4(1.0f)) : 0.0f;
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                const uint q = mm_u32(p + HEAD + 4 * i);
                const float4 n0 = float4(as_type<uchar4>(q & 0x0F0F0F0Fu)) - float(BIAS);
                const float4 n1 = float4(as_type<uchar4>((q >> 4) & 0x0F0F0F0Fu)) - float(BIAS);
                acc[f] += mm_half(p) * (dot(n0, x0) + dot(n1, x1));
                if (HAS_MIN) acc[f] += mm_half(p + 2) * sx;
            }
        }
    }
};

struct MmQ6 {
    static constexpr constant uint SG8 = 8;
    static constexpr constant uint BLOCK = 210;

    static void r8(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 *acc) {
        const MmX8 xt(x, n_in, pos);
        for (uint k = k0; k < k1; k += 128) {
            const uint h = k / 128 % 2;
            for (uint g = 0; g < 2; g++) {
                float2 xv[4][2];
                for (uint s = 0; s < 4; s++) xt.load(k + 32 * s + 16 * g, xv[s]);
                for (uint f = 0; f < MM_TILES; f++) {
                    const device uchar *b = w + (f * 8 + pos.x) * row_bytes + k / 256 * BLOCK;
                    const device uchar *lo = b + 64 * h + 16 * g + 4 * pos.y;
                    const uint4 v = mm_codes6(mm_u32(lo), mm_u32(lo + 32), mm_u32(b + 128 + 32 * h + 16 * g + 4 * pos.y));
                    const device char *scale = (const device char *)(b + 192 + 8 * h + g);
                    float2 sum = 0.0f;
                    for (uint s = 0; s < 4; s++) {
                        simdgroup_float8x8 t;
                        simdgroup_multiply(t, mm_tile<half>(mm_code6(v[s] << 4)), mm_tile<float>(xv[s][0]));
                        simdgroup_multiply_accumulate(t, mm_tile<half>(mm_code6(v[s] >> 4)), mm_tile<float>(xv[s][1]), t);
                        sum += float(scale[2 * s]) * mm_part(t);
                    }
                    acc[f] += mm_half(b + 208) * sum;
                }
            }
        }
    }

    // One row. A simdgroup covers 2 blocks per pass, and a lane owns 16 weights of one block.
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane % 4, g = lane / 4 % 2, h = lane / 8 % 2;
        for (uint b = lane / 16; b < n_in / 256; b += 2) {
            float4 xv[4];
            for (uint s = 0; s < 4; s++) xv[s] = float4(*(const device packed_float4 *)(x + 256 * b + 128 * h + 32 * s + 16 * g + 4 * i));
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                const device uchar *lo = p + 64 * h + 16 * g + 4 * i;
                const uint4 v = mm_codes6(mm_u32(lo), mm_u32(lo + 32), mm_u32(p + 128 + 32 * h + 16 * g + 4 * i));
                const device char *scale = (const device char *)(p + 192 + 8 * h + g);
                float sum = 0.0f;
                for (uint s = 0; s < 4; s++) sum += float(scale[2 * s]) * dot(float4(as_type<uchar4>(v[s])) - 32.0f, xv[s]);
                acc[f] += mm_half(p + 208) * sum;
            }
        }
    }
};

template <typename Q>
[[max_total_threads_per_threadgroup(Q::SG8 * 32)]]
kernel void mul_mm_dec_r8(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint S = Q::SG8;
    threadgroup half order[64];
    threadgroup float2 part[S][MM_TILES][32];

    // Which two elements of a tile a lane holds is not specified and differs between GPUs, so
    // ask: load a tile whose elements are their own index. The two are neighbors in a row.
    if (tid < 64) order[tid] = half(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 t;
    simdgroup_load(t, order, 8);
    const uint e = uint(reinterpret_cast<thread half2 &>(t.thread_elements()).x);
    const uint2 pos(e / 8, e % 8 / 2);

    float2 acc[MM_TILES] = {};
    const uint span = p.n_in / S;
    Q::r8(w + tg * MM_OUT * p.row_bytes, p.row_bytes, x, p.n_in, sg * span, (sg + 1) * span, pos, acc);

    for (uint f = 0; f < MM_TILES; f++) part[sg][f][lane] = acc[f];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= MM_TILES) return;
    float2 sum = 0.0f;
    for (uint s = 0; s < S; s++) sum += part[s][sg][lane];
    device float *out = y + 2 * pos.y * p.n_out + tg * MM_OUT + sg * 8 + pos.x;
    out[0] = sum.x;
    out[p.n_out] = sum.y;
}

template <typename Q>
[[max_total_threads_per_threadgroup(MM_OUT / MM_R1_OUT * 32)]]
kernel void mul_mm_dec_r1(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float acc[MM_R1_OUT] = {};
    const uint first = tg * MM_OUT + sg * MM_R1_OUT;
    Q::r1(w + first * p.row_bytes, p.row_bytes, x, p.n_in, lane, acc);
    for (uint f = 0; f < MM_R1_OUT; f++) {
        const float s = simd_sum(acc[f]);
        if (lane == 0) y[first + f] = s;
    }
}

#define MM_DEC(NAME, Q)                                                                         \
    template [[host_name("mul_mm_dec_" NAME "_r8")]] kernel void mul_mm_dec_r8<Q>(              \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint, uint);                                                                \
    template [[host_name("mul_mm_dec_" NAME "_r1")]] kernel void mul_mm_dec_r1<Q>(              \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint);
MM_DEC("q4_0", MmQ4<false>)
MM_DEC("q4_1", MmQ4<true>)
MM_DEC("q6_K", MmQ6)
#undef MM_DEC
