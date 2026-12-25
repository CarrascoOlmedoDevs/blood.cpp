#include <metal_stdlib>
using namespace metal;
constant uint FC_ROWS     [[function_constant(0)]];
constant uint FC_HEADS    [[function_constant(1)]];
constant uint FC_KV_HEADS [[function_constant(2)]];
constant uint FC_HEAD_DIM [[function_constant(3)]];
constant uint FC_CHUNK    [[function_constant(4)]];
struct MmParams   { uint n_in, n_out, n_rows, row_bytes; };
struct AttnParams { uint prefix_len, prefix_cap, tail_cap, agent_stride, n_prefix_parts, n_parts; float scale; uint pos0; };
struct NormParams { uint n_rows, n_embd; float eps; };
struct RopeParams { uint n_rows, n_heads, head_dim, head_stride; };
struct VecParams  { uint n, n_rows, row_bytes; };
