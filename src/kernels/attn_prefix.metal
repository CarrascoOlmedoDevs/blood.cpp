// Shared-prefix attention: attn_prefix and attn_merge.
//
// One threadgroup of attn_prefix covers one KV head and one chunk of prefix tokens for all
// M = B * R query rows of that head, so K and V are read once for all agents. It walks the
// chunk in blocks of D tokens with a running softmax. In each block:
//   1. every simdgroup scores its own 32 tokens against all rows,
//   2. scores become exp(score - m), where m is the running maximum of the row,
//   3. every simdgroup sums its own 32 output columns over all tokens of the block.
//
// Rows are ordered by head, then agent. With B = 8, one tile of rows is one head of all 8
// agents, evenly spaced in q and part_o, so tiles go to and from those buffers directly.
// Small threadgroup memory matters here: it lets more threadgroups share a GPU core.
//
// Metal compiles with fast math, which assumes that infinities do not occur. The running
// maximum therefore starts at -FLT_MAX, and an empty part is recognized by z == 0.

constant uint ATTN_TILE = 8;    // rows and columns of a simdgroup_matrix
constant uint ATTN_SIMD = 32;   // threads, tokens, and output columns per simdgroup

// Scores N tiles of tokens: s[MT * 8, N * 8] = q * transpose(k). Query tile i starts at
// q + i * tile_step, and its rows are row_step apart. Rows of s are block apart.
template <uint MT, uint D, uint N, typename Q>
static inline void attn_score(const device half *k, Q q, uint tile_step, uint row_step,
                              threadgroup float *s, uint block) {
    simdgroup_float8x8 acc[MT][N];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < N; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint d = 0; d < D; d += ATTN_TILE) {
        simdgroup_half8x8 kt[N];
        for (uint j = 0; j < N; j++) simdgroup_load(kt[j], k + j * ATTN_TILE * D + d, D, ulong2(0), true);
        for (uint i = 0; i < MT; i++) {
            simdgroup_float8x8 qt;
            simdgroup_load(qt, q + i * tile_step + d, row_step);
            for (uint j = 0; j < N; j++) simdgroup_multiply_accumulate(acc[i][j], qt, kt[j], acc[i][j]);
        }
    }
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < N; j++)
            simdgroup_store(acc[i][j], s + i * ATTN_TILE * block + j * ATTN_TILE, block);
}

// B: agents (1 or 8). R: query heads per KV head. D: head size. Threads per threadgroup: D.
template <uint B, uint R, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefix(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint M = B * R;                              // query rows of this KV head
    constexpr uint MT = (M + ATTN_TILE - 1) / ATTN_TILE;   // the same in tiles
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;             // tiles per simdgroup, tokens or columns
    constexpr uint SG = D / ATTN_SIMD;                     // simdgroups
    constexpr uint BLOCK = SG * ATTN_SIMD;                 // tokens per block
    constexpr bool DIRECT = B == ATTN_TILE;                // tiles use q and part_o directly

    threadgroup float s[MT * ATTN_TILE * BLOCK];           // scores, then weights
    threadgroup float rescale[MT * ATTN_TILE * ATTN_TILE]; // one diagonal matrix per row tile
    threadgroup float sg_top[SG][M], sg_m[SG][M], sg_z[SG][M];
    threadgroup float pad[DIRECT ? 1 : MT * ATTN_TILE * D]; // zero-padded q, then the output

    const uint g = tg.y;
    const uint start = tg.z * FC_CHUNK;
    const uint n = start < p.prefix_len ? min(FC_CHUNK, p.prefix_len - start) : 0;
    const uint agent_step = FC_HEADS * D;
    const uint a0 = tg.x * B;
    q += (a0 * FC_HEADS + g * R) * D;
    part_o += ((tg.z * FC_ROWS + a0) * FC_HEADS + g * R) * D;
    part_ms += (tg.z * FC_ROWS + a0) * FC_HEADS + g * R;
    // Row r is agent r % B and query head r / B of this KV head.
    #define ATTN_ROW(r) (((r) % B) * FC_HEADS + (r) / B)

    if (n == 0) {
        for (uint i = tid; i < M * D; i += D) part_o[ATTN_ROW(i / D) * D + i % D] = 0.0f;
        if (tid < M) part_ms[ATTN_ROW(tid)] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }

    k += (ulong(g) * p.prefix_cap + start) * D;
    v += (ulong(g) * p.prefix_cap + start) * D;

    if (!DIRECT)
        for (uint i = tid; i < MT * ATTN_TILE * D; i += D) pad[i] = i < M * D ? q[i] : 0.0f;
    for (uint i = tid; i < MT * ATTN_TILE * ATTN_TILE; i += D) rescale[i] = 0.0f;
    if (lane < M) {
        sg_m[sg][lane] = -FLT_MAX;
        sg_z[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 o[MT][WT];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < WT; j++) o[i][j] = simdgroup_float8x8(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Up to 7 tokens at the end of the last block do not fill a tile. They take a scalar path,
    // because a tile load would read past the prefix.
    const uint last = (n - 1) / BLOCK * BLOCK;
    const uint odd = n % ATTN_TILE;
    const uint odd_at = n - odd - last;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, n - t0);
        const uint tiles = used / ATTN_TILE;

        // 1. Scores, then each row's maximum over this simdgroup's tokens.
        const uint first = sg * WT;
        threadgroup float *own = s + sg * ATTN_SIMD;
        const uint wide = first + WT <= tiles ? 1 : 0;
        if (wide) {
            const device half *kt = k + (t0 + first * ATTN_TILE) * D;
            if (DIRECT) attn_score<MT, D, WT>(kt, q, D, agent_step, own, BLOCK);
            else attn_score<MT, D, WT>(kt, (const threadgroup float *)pad, ATTN_TILE * D, D, own, BLOCK);
        }
        for (uint t = first; !wide && t < tiles; t++) {
            const device half *kt = k + (t0 + t * ATTN_TILE) * D;
            if (DIRECT) attn_score<MT, D, 1>(kt, q, D, agent_step, s + t * ATTN_TILE, BLOCK);
            else attn_score<MT, D, 1>(kt, (const threadgroup float *)pad, ATTN_TILE * D, D, s + t * ATTN_TILE, BLOCK);
        }
        if (t0 == last && odd > 0) {
            for (uint r = sg; r < M; r += SG) {
                for (uint t = 0; t < odd; t++) {
                    float x = 0.0f;
                    for (uint d = lane; d < D; d += ATTN_SIMD)
                        x += q[ATTN_ROW(r) * D + d] * float(k[(last + odd_at + t) * D + d]);
                    x = simd_sum(x);
                    if (lane == 0) s[r * BLOCK + odd_at + t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool valid = sg * ATTN_SIMD + lane < used;
        for (uint r = 0; r < M; r++) {
            const float top = simd_max(valid ? own[r * BLOCK + lane] * p.scale : -FLT_MAX);
            if (lane == 0) sg_top[sg][r] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. New running maximum, then weights. Every simdgroup keeps its own copy of m.
        if (lane < M) {
            const float old = sg_m[sg][lane];
            float m = old;
            for (uint i = 0; i < SG; i++) m = max(m, sg_top[i][lane]);
            const float f = precise::exp(old - m);
            sg_m[sg][lane] = m;
            sg_z[sg][lane] *= f;
            if (sg == 0) rescale[lane * ATTN_TILE + lane % ATTN_TILE] = f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < M; r++) {
            const float w = valid ? precise::exp(own[r * BLOCK + lane] * p.scale - sg_m[sg][r]) : 0.0f;
            own[r * BLOCK + lane] = w;
            const float sum = simd_sum(w);
            if (lane == 0) sg_z[sg][r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale the output to the new maximum, then add this block.
        if (t0 > 0) {
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 f;
                simdgroup_load(f, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
                for (uint j = 0; j < WT; j++) simdgroup_multiply(o[i][j], f, o[i][j]);
            }
        }
        for (uint t = 0; t < tiles; t++) {
            simdgroup_half8x8 vt[WT];
            for (uint j = 0; j < WT; j++)
                simdgroup_load(vt[j], v + (t0 + t * ATTN_TILE) * D + sg * ATTN_SIMD + j * ATTN_TILE, D);
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 w;
                simdgroup_load(w, s + (i * BLOCK + t) * ATTN_TILE, BLOCK);
                for (uint j = 0; j < WT; j++) simdgroup_multiply_accumulate(o[i][j], w, vt[j], o[i][j]);
            }
        }
        if (t0 < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write the output. The leftover tokens join here, with weights from the last block.
    for (uint i = 0; i < MT; i++) {
        for (uint j = 0; j < WT; j++) {
            const uint c = sg * ATTN_SIMD + j * ATTN_TILE;
            if (DIRECT) simdgroup_store(o[i][j], part_o + i * D + c, agent_step);
            else simdgroup_store(o[i][j], pad + i * ATTN_TILE * D + c, D);
        }
    }
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!DIRECT || odd > 0) {
        const uint c = sg * ATTN_SIMD + lane;
        for (uint r = 0; r < M; r++) {
            const uint at = ATTN_ROW(r) * D + c;
            float x = DIRECT ? part_o[at] : pad[r * D + c];
            for (uint t = 0; t < odd; t++) x += s[r * BLOCK + odd_at + t] * float(v[(last + odd_at + t) * D + c]);
            part_o[at] = x;
        }
    }
    if (sg == 0 && lane < M) {
        float z = 0.0f;
        for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
        part_ms[ATTN_ROW(lane)] = float2(sg_m[0][lane], z);
    }
    #undef ATTN_ROW
}

#define ATTN_PREFIX(B, R, D) \
    template [[host_name("attn_prefix_b" #B "_r" #R "_d" #D)]] \
    kernel void attn_prefix<B, R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant AttnParams &, uint3, uint, uint, uint);
ATTN_PREFIX(1, 3, 64)
ATTN_PREFIX(1, 3, 128)
ATTN_PREFIX(1, 4, 64)
ATTN_PREFIX(1, 4, 128)
ATTN_PREFIX(8, 3, 64)
ATTN_PREFIX(8, 3, 128)
ATTN_PREFIX(8, 4, 64)
ATTN_PREFIX(8, 4, 128)
#undef ATTN_PREFIX

// One threadgroup per query row, one thread per 4 output columns.
kernel void attn_merge(
    const device float4 *part_o [[buffer(0)]],
    const device float2 *part_ms [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant AttnParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint col [[thread_index_in_threadgroup]])
{
    const uint rows = FC_ROWS * FC_HEADS;
    const uint width = FC_HEAD_DIM / 4;
    float top = -FLT_MAX;
    for (uint i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[i * rows + row];
        if (mz.y > 0.0f) top = max(top, mz.x);
    }
    float4 o = 0.0f;
    float z = 0.0f;
    for (uint i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[i * rows + row];
        if (mz.y > 0.0f) {
            const float f = precise::exp(mz.x - top);
            o += f * part_o[(i * rows + row) * width + col];
            z += f * mz.y;
        }
    }
    out[row * width + col] = z > 0.0f ? o / z : float4(0.0f);
}
