# blood.cpp v1 build plan

Target: an LLM engine in Blood 0.0.22 and Metal for one machine class (Apple M4, 16 GB) that reads a prompt shared by 8 agents once per step. Goal: at most 36 ms per step for 8 agents on 3,072 shared tokens with Llama-3.2-3B Q4_0. llama.cpp b13707 measures 67.8 to 75.7 ms by default and 41.8 ms with `LLAMA_KV_ROWS_DISABLE=1`.

Every manifest, signature, and formula below was compiled or run on this machine on 2026-12-25. Items marked "design" are untested choices.

## 1. Rules for every ticket

1. A correct BLOCKED report is a successful outcome. A workaround is a failure. When a stop condition hits, write `docs/blocked/<ticket>.md` with the failing command, its full output, and what you tried. Then stop.
2. Change only the files listed in your ticket. The reviewer runs `git status --short` and rejects anything else.
3. Never edit a file listed in `docs/FROZEN.sha256`, and never edit that list. Only the reviewer adds files to it, after reviewing a test ticket.
4. Never loosen a tolerance, a timing limit, a prompt list, or a token count.
5. Do not write an API name from memory. Copy it from this plan, `src/`, `docs/blood-ref/`, or the output of `blood map --sig 'NAME*'`.
6. Run `bash tests/verify.sh <stage>` from the repo root. Your report quotes the log in `verify-output/`, lists failed runs too, and ends with a "Not done" list.
7. Work on a branch such as `v1-build`. Never merge and never push to `main`.

Roles: Opus 5.5 low writes the code, Gemini 4 Neon (High) reviews and freezes tests, Opus 5.6 low fixes. Tickets G0-3 and G0-4 run at `high`. A test ticket always lands and is frozen before the code it tests.

Before ticket 1, the owner must approve a first commit, because the repo has none and the reviewer needs a base to diff against. Decide then whether `bench/probes/` belongs in git, since it holds compiled binaries.

## 2. Changes to the brief, with evidence

| Brief said | Plan says | Evidence |
|---|---|---|
| 4,096-byte page alignment | 16,384 bytes, read from `getpagesize()` | `blood_cpp selfcheck` prints 16384 |
| F32 tensors run in the matrix kernel | F32 tensors are 1-D norm weights and RoPE factors. `rms_norm` covers them in M3 | 58 F32 tensors, all 1-D, 0.04% of the bytes |
| M1 creates the bridge | Gate 0 creates it, because the gate cannot run without it. M1 adds the loader | build order |
| Exact greedy text match on every prompt | Exact match, plus a narrow tie rule (section 7) | llama.cpp on CPU matches its own Metal output on only 15 of 20 prompts |
| One attention shape | Two shapes: 3B has 24 heads, 8 KV heads, head size 128. 1B has 32 heads, 8 KV heads, head size 64 | GGUF metadata of both files |
| Separate prefill for each agent's private text | Private text goes through the 8-row decode step, one token per step | removes a kernel and a code path (design) |

## 3. Repository and packages

### 3.1 Tree

```text
blood.cpp/
  workspace.blood  package.lock  THIRD_PARTY.md  README.md
  src/
    package.blood
    metal_bridge.h  metal_bridge.m     21 C functions, 191 lines
    metal.blood                        the only file that names a bc_* symbol
    kernel_api.blood                   Shape, At, TensorRef, AttnParams
    enc_matmul.blood  enc_matmul_pre.blood  enc_attn.blood  enc_attn_tail.blood  enc_ops.blood
    kernels/common.metal               the only #include, constants, param structs
    kernels/matmul_dec.metal           G0-4, high effort
    kernels/attn_prefix.metal          G0-3, high effort (attn_prefix, attn_merge)
    kernels/matmul_pre.metal  kernels/attn_tail.metal  kernels/ops.metal
    gguf_loader.blood  model.blood  tokenizer.blood  unicode_tables.blood
    graph.blood  scheduler.blood  demo.blood  main.blood
    *_tests.blood
  gate0/
    package.blood  main.blood          dev harness, never shipped
    make_fixtures.py  check.py
  tests/
    verify.sh  py.sh  requirements.txt  ref_numpy.py  ref_tokenizer.py
    check_*.py  kernel_cases.py  prompts/  expected/
  bench/run_bench.py
  docs/PLAN.md  docs/FROZEN.sha256  docs/design/skeleton/
```

`docs/design/skeleton/` holds a working copy of everything through ticket G0-1. It type-checks, builds, and passes 3 of 3 tests when it sits at the repo root next to `models/`.

### 3.2 `workspace.blood`

```blood
Workspace {
    members: ["src", "gate0"]
    toolchain: "0.0.22"
}
```

### 3.3 `src/package.blood`

```blood
Package {
    name: "bcpp"
    src: "."
    entry: "bcpp.main"
    caps: [.Env, .Fs, .Stdio]
    test_caps: [.Env, .Fs, .Stdio]
    deps: [Dep { name: "gguf", source: .Blood }]
    ffi: Ffi {
        symbols: ["bc_*"]
        macos: Link {
            c_sources: ["metal_bridge.m"]
            include_dirs: ["."]
            c_flags: ["-std=gnu23", "-fobjc-arc", "-O2", "-Wall", "-Wextra", "-Werror"]
            frameworks: ["Metal", "Foundation"]
        }
    }
    batches: [
        Batch { name: "bcpp", include: ["src/*.blood"], exclude: ["src/*_tests.blood"] }
        Batch { name: "tests", marks: [.Test, .Leaf], include: ["src/*_tests.blood"] }
    ]
}
```

### 3.4 `gate0/package.blood`

```blood
Package {
    name: "gate0"
    src: "."
    entry: "gate0.main"
    caps: [.Env, .Fs, .Stdio]
    deps: [
        Dep { name: "bcpp", caps: [.Env, .Fs, .Stdio], allow_ffi: true }
        Dep { name: "gguf", source: .Blood }
    ]
}
```

### 3.5 How the pieces link

- `gguf` comes from Blood's own packages with `source: .Blood`. `blood pkg lock` pins it in `package.lock` to tag `v0.0.22` by content hash. The fetched code is byte-identical to `docs/blood-ref/gguf/`. After the first fetch, builds work with `BLOOD_OFFLINE=1`.
- Shaders stay in `.metal` files. `metal_bridge.m` pulls them into one string with the C23 `#embed` directive, in the order `common, matmul_dec, matmul_pre, attn_prefix, attn_tail, ops`. Editing a `.metal` file rebuilds both tests and release binaries.
- Metal compiles that string at startup with `newLibraryWithSource`, because `xcrun metal` is not installed here.
- All engine code uses `namespace bcpp`. Blood has no imports. `gate0` calls it as `bcpp.Gpu.open()`.

Put this before every command: `export PATH="$HOME/.blood/bin:$PATH"`.

| Task | Command |
|---|---|
| Type-check | `blood check` |
| Test | `blood test src` |
| Build the engine | `blood build bcpp.main --release -o blood_cpp` |
| Build the harness | `blood build gate0.main --release -o gate0_run` |
| Show a shader error | `./blood_cpp selfcheck` |

## 4. Data layouts and contracts

### 4.1 Model file to Metal buffer

`bc_map_file` maps the whole file read-only and shared, rounds the length up to the next multiple of 16,384, and wraps it with `newBufferWithBytesNoCopy`. The buffer's deallocator calls `munmap`. The 3B file is 1,921,909,280 bytes, and the largest buffer this GPU allows is 9,534,832,640 bytes, so one buffer holds the model.

- Tensor position in the buffer: `info.data_offset + tensor.offset`. `data_offset` is 7,837,984 for 3B and 7,831,552 for 1B.
- GGUF aligns tensors to 32 bytes, never to a page. Only the start of the mapping needs page alignment.
- GGUF stores dims in reverse: `dims[0]` is the input width `n_in`, and `dims[1]` is the output width `n_out`. `row_bytes = byte_len / n_out`.
- To parse metadata, copy the first 16 MiB (or the whole file when smaller) with `Buf.read`, then call `gguf.inspect(head, file_len)`. If the status is `NeedMoreBytes`, double the size and retry. The copy takes 0.9 ms and the parse 1.3 ms.
- Read the type of every tensor from the file. The 3B file has 193 Q4_0, 3 Q4_1 (`ffn_down` in blocks 0, 1, 10), 1 Q6_K (`token_embd.weight`), and 58 F32 tensors. Other publishers put Q4_1 in different blocks.
- `token_embd.weight` is also the output matrix when the file has no `output.weight`.

### 4.2 Weight blocks

These formulas match the `gguf` Python library with zero difference on real rows.

| Type (id) | Block | Layout | Weight `j` |
|---|---|---|---|
| Q4_0 (2) | 32 weights, 18 bytes | `half d; uchar q[16]` | `(n - 8) * d` |
| Q4_1 (3) | 32 weights, 20 bytes | `half d; half m; uchar q[16]` | `n * d + m` |
| Q6_K (14) | 256 weights, 210 bytes | `uchar ql[128]; uchar qh[64]; char scales[16]; half d` | `d * scales[j / 16] * (v - 32)` |

For Q4 types, `n` is the low 4 bits of `q[j]` when `j < 16`, and the high 4 bits of `q[j - 16]` otherwise.

For Q6_K, handle each half `h` (0 or 1) with `lo = ql + 64h`, `hi = qh + 32h`, and `i` from 0 to 31. Offsets below are relative to `128h`:

```text
v[i]      = (lo[i]      & 15) | ((hi[i]      & 3) << 4)
v[i + 32] = (lo[i + 32] & 15) | (((hi[i] >> 2) & 3) << 4)
v[i + 64] = (lo[i]      >> 4) | (((hi[i] >> 4) & 3) << 4)
v[i + 96] = (lo[i + 32] >> 4) | (((hi[i] >> 6) & 3) << 4)
```

Blocks are only 2-byte aligned. Read them as `uchar`, `ushort`, or packed types, never as `uint` or `uint4` pointers.

### 4.3 KV cache

All KV data is `half`. K and V are separate buffers. Names: `L` layers, `G` KV heads, `D` head size, `P` prefix capacity in tokens, `T` tail capacity in tokens, `A` agents. Offsets are in elements, so multiply by 2 for bytes.

```text
shared [L, G, P, D]      at(l, g, p, d)    = ((l*G + g)*P + p)*D + d
tail   [A, L, G, T, D]   at(a, l, g, t, d) = (((a*L + l)*G + g)*T + t)*D + d
```

Bind one layer at a time and let the shader add the rest:

```text
shared: bind byte offset 2*l*G*P*D,  index in shader (g*P + p)*D + d
tail:   bind byte offset 2*l*G*T*D,  index in shader a*agent_stride + (g*T + t)*D + d
        agent_stride = L*G*T*D elements
```

| 3B value | Shared, `P` = 3,072 | Tail, `T` = 512 |
|---|---|---|
| One head | 786,432 bytes | 131,072 bytes |
| One layer | 6,291,456 bytes | 1,048,576 bytes |
| One agent | not applicable | 29,360,128 bytes |
| K buffer | 176,160,768 bytes | 234,881,024 bytes |
| K plus V | 352,321,536 bytes | 469,762,048 bytes |

Positions: shared token `p` has position `p`. Tail token `t` has position `prefix_len + t`. Store a row's K and V before its attention runs, so `tail_len[a]` counts the current token. Compute byte offsets in `u64`.

### 4.4 C functions

The full header is `docs/design/skeleton/src/metal_bridge.h`. Each `int32_t` function returns 0 on success. On failure, `bc_last_error` holds the text.

```c
uint64_t bc_last_error(uint8_t *buf, size_t len);
int32_t  bc_device_open(uint64_t *out_dev, uint64_t *out_queue);
uint64_t bc_device_info(uint64_t dev, uint32_t what);
int32_t  bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len);
int32_t  bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf);
int32_t  bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len);
int32_t  bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len);
int32_t  bc_library_new(uint64_t dev, uint64_t *out_lib);
int32_t  bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len, const uint32_t *consts, size_t n_consts, uint64_t *out_pipe);
uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what);
int32_t  bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set);
int32_t  bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc);
int32_t  bc_enc_pipeline(uint64_t enc, uint64_t pipe);
int32_t  bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off);
int32_t  bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n);
int32_t  bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes);
int32_t  bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz);
int32_t  bc_enc_barrier(uint64_t enc);
int32_t  bc_cb_commit(uint64_t cb, uint64_t enc);
int32_t  bc_cb_wait(uint64_t cb, uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns);
void     bc_release(uint64_t handle);
```

- In Blood, `[u8]` and `[u32]` parameters pass a pointer and a length, and `mut x: u64` passes a pointer.
- `bc_cb_begin` opens a concurrent compute encoder. Metal does not order dispatches inside it, so every read of a fresh result needs `Enc.barrier()` first.
- `bc_cb_commit` ends the encoder and frees its handle. `bc_cb_wait` frees the command buffer handle. Call each exactly once.
- Command buffers hold no references to buffers. Keep every buffer alive until the program ends.
- Put the model, KV, and scratch buffers in one residency set at startup with `Gpu.resident`.

### 4.5 Shader constants and parameter structs

Every pipeline receives the five function constants from `Shape.consts()`. Shader function constants cannot size an array, so use templates with `[[host_name("...")]]` for row counts. Every struct field is 4 bytes. Blood sends them with `Enc.params(index, [u32...])`, and floats go through `.to_bits()`.

```metal
constant uint FC_ROWS     [[function_constant(0)]];   // B: 1 or 8
constant uint FC_HEADS    [[function_constant(1)]];   // H
constant uint FC_KV_HEADS [[function_constant(2)]];   // G
constant uint FC_HEAD_DIM [[function_constant(3)]];   // D
constant uint FC_CHUNK    [[function_constant(4)]];   // prefix tokens per part
struct MmParams   { uint n_in, n_out, n_rows, row_bytes; };
struct AttnParams { uint prefix_len, prefix_cap, tail_cap, agent_stride, n_prefix_parts, n_parts; float scale; uint pos0; };
struct NormParams { uint n_rows, n_embd; float eps; };
struct RopeParams { uint n_rows, n_heads, head_dim, head_stride; };
struct VecParams  { uint n, n_rows, row_bytes; };
```

`scale = 1 / sqrt(D)`. `n_prefix_parts = ceil(prefix_len / FC_CHUNK)`. `n_parts = n_prefix_parts + 1`, where the last part is the private tail. Gate 0 has no tail, so it sets `n_parts = n_prefix_parts`.

### 4.6 Buffer bindings

Activations are `float`. `n` is the row count of the call.

| Kernel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `mul_mm_dec_{q4_0,q4_1,q6_K}_r{1,8}` | weight `uchar` | x `[n, n_in]` | y `[n, n_out]` | `MmParams` | | | | |
| `mul_mm_pre_{q4_0,q4_1,q6_K}` | weight `uchar` | x `[n, n_in]` | y `[n, n_out]` | `MmParams` | | | | |
| `attn_prefix` | q `[B, H, D]` | shared K | shared V | part_o | part_ms | `AttnParams` | | |
| `attn_tail` | q `[B, H, D]` | tail K | tail V | part_o | part_ms | `AttnParams` | `uint tail_len[B]` | |
| `attn_merge` | part_o | part_ms | out `[B, H*D]` | `AttnParams` | | | | |
| `attn_prefill` | q `[n, H, D]` | shared K | shared V | out `[n, H*D]` | `AttnParams` | `uint n` | | |
| `embed_q6_K` | `uint token[n]` | weight `uchar` | out `[n, E]` | `VecParams` | | | | |
| `rms_norm` | x `[n, E]` | weight `[E]` | out `[n, E]` | `NormParams` | | | | |
| `rope_q` | q in | q out | `float inv_freq[D/2]` | `uint pos[n]` | `RopeParams` | | | |
| `kv_store` | k `[n, G*D]` | v `[n, G*D]` | K cache | V cache | `inv_freq` | `uint pos[n]` | `uint row_base[n]` | `RopeParams` |
| `swiglu` | gate | up | out | `VecParams` | | | | |
| `add` | a | b | out | `VecParams` | | | | |
| `argmax` | logits `[n, V]` | `uint token[n]` | `VecParams` | | | | | |

- `part_o` is `float [n_parts, B, H, D]`. `part_ms` is `float2 [n_parts, B, H]` holding `(m, z)`.
- For `VecParams`: `embed_q6_K` uses `n = E` and `row_bytes` of the weight, `argmax` uses `n = V`, and `swiglu` and `add` use `n` as the total element count.
- `kv_store` rotates K, converts both to `half`, and writes row `i`, head `g` at element `row_base[i] + g*head_stride`. Shared: `row_base = p*D`, `head_stride = P*D`. Tail: `row_base = a*agent_stride + t*D`, `head_stride = T*D`.

### 4.7 The math

`tests/ref_numpy.py` implements all of this. Against llama.cpp b13707 on Metal, its largest log-probability difference over all 128,256 tokens is 0.0077 on 1B and 0.0041 on 3B.

- RMS norm: `x / sqrt(mean(x^2) + eps) * w`.
- RoPE: `inv_freq[i] = base^(-2i/D) / rope_freqs[i]`. Rotate neighboring pairs `(x[2i], x[2i+1])`. Rotating the first half against the second half, as Hugging Face code does, is wrong for GGUF weights.
- Feed-forward: `down(silu(gate(h)) * up(h))`.
- Attention part `p` over its own token set: `s_j = scale * dot(q, k_j)`, `m = max(s)`, `z = sum(exp(s_j - m))`, `o = sum(exp(s_j - m) * v_j)`. `o` is not normalized. An empty part has `m = -INFINITY` and `z = 0`.
- Merge: `M = max(m_p)`, then `out = sum(exp(m_p - M) * o_p) / sum(exp(m_p - M) * z_p)`. Skip empty parts.
- Q head `h` uses KV head `h / (H / G)`: 3 Q heads per KV head on 3B, 4 on 1B.

## 5. Blood 0.0.22 and Metal traps

| Trap | What to do |
|---|---|
| `blood check` says ok when the Objective-C or shader code is broken | Run the build and `./blood_cpp selfcheck` as well |
| `blood test` shows a shader compile error only as `GpuError (tag 1)` | Read the real message from `./blood_cpp selfcheck` |
| `blood test` can pass while a non-test file fails to type-check | Run `blood check` first, as `verify.sh` does |
| Blood compiles C for macOS 15, so `MTLGPUFamilyMetal4` and other macOS 26 names fail with `-Werror` | Use macOS 15 APIs only |
| Tests run in the folder you call them from | Always run from the repo root |
| `blood test` exits 2 when nothing matches or a test is refused, and 1 when one fails | Check the exit code. Never pipe to `tail` without `pipefail` |
| Only the body of `main` or a test may `provide { bcpp.GpuSys }` in `gate0` | Add subcommands to `main`. Helpers declare `needs { bcpp.GpuSys }` |
| `@budget(max_heap_allocs: 0)` on a `fn` is a runtime trap | Put it on a private test wrapper |
| `blood lint` exits 1 on any warning, including a public function that only tests use | Required from M6 on. Before that, fix all but `unwired_export` |
| `[u8]` slices have no `.to_owned()` | Use `.to_vec()` |
| Integer arithmetic traps on overflow | Correct for offsets. Use `u64` for bytes |
| `"""` strings interpolate `$` | Keep shader code in `.metal` files |
| `#embed` of an empty file breaks the C initializer | Every `.metal` file has at least one comment line. ASCII only |
| `std.text.is_alphabetic` includes combining vowel signs, which `\p{L}` does not | Use generated tables (ticket M2-1) |
| Weights expanded to `half` miss the 1e-3 limit: errors reach 2.1e-3 on real rows | Keep the scale and the sum in `float`. FP16 math gave no speedup on M4 (3.63 against 3.67 TFLOP/s) |

Measured overheads: encoding 500 dispatches takes 0.07 to 0.13 ms. A submit-and-wait round trip adds about 0.3 ms per step. A barrier costs about 3.3 microseconds, so 336 per step cost about 1.1 ms. For v1, use one command buffer per step and wait for it.

## 6. Gate 0

Gate 0 answers one question before anything else is built: can the two hard kernels hit their time limits?

| Test | Work per step | Hardware floor | Pass | Tune once | Stop |
|---|---|---|---|---|---|
| Attention | 28 layers, 8 agents, 3,072 shared tokens, 24 Q and 8 KV heads, `D` = 128 | 3.6 ms (352 MB at 97.5 GB/s) | 7 ms or less | 7 to 12 ms | over 12 ms |
| Matrix | All 197 2-D weights of 3B, 8 rows | 19.6 ms (1.91 GB) | 24 ms or less | 24 to 27 ms | over 27 ms |

Both tests also need `max_abs_err <= 1e-3` against NumPy. A fast kernel with wrong output fails.

If attention stops, drop the speed claim and ask the owner whether to ship "first engine in Blood, at parity". If the matrix kernel stops, stop the build and report the numbers.

### G0-1: Install the skeleton (low)

- Files: copy `docs/design/skeleton/` onto the repo root. Append `gate0/data/`, `gate0/out/`, `verify-output/`, and `tests/fixtures/` to `.gitignore`.
- Check: run each command of `base()` in `tests/verify.sh`. Expected: `selfcheck` prints `page size 16384`, and tests print `passed=3 failed=0`.
- Check: `./gate0_run models/l32-3b-q4_0.gguf` prints `file 1921909280 tensors 255 data_offset 7837984 ok true`. This proves the zero-copy mapping.

### G0-2: Fixtures, harness, and checker (low, then frozen)

- Files: `gate0/make_fixtures.py`, `gate0/check.py`, `gate0/main.blood`.
- `make_fixtures.py OUT_DIR MODEL --seed 7` writes raw little-endian arrays, standard normal, from `numpy.random.default_rng(seed)`:

| File | Type and shape | Bytes |
|---|---|---|
| `attn_q.bin` | f32 `[28, 8, 24, 128]` | 2,752,512 |
| `attn_k.bin`, `attn_v.bin` | f16 `[28, 8, 3072, 128]` | 176,160,768 each |
| `attn_ref.bin` | f32 `[28, 8, 3072]` | 2,752,512 |
| `mm_x_3072.bin`, `mm_x_8192.bin` | f32 `[8, n_in]` | 98,304 and 262,144 |
| `mm_ref.bin` | f32 `[8, n_out]` per 2-D tensor, in GGUF order | 28,876,800 |

- Compute references in f32 from the f16 values, with weights from `Model.weight` in `tests/ref_numpy.py`. Process `token_embd.weight` in slices of 16,384 rows to limit memory.
- `gate0_run attn DIR OUT` maps the inputs with `Gpu.map_file`. Each step is one command buffer: for each layer, `enc_prefix`, barrier, `enc_merge`, barrier. It uses `bcpp.PREFIX_CHUNK`.
- `gate0_run mm MODEL DIR OUT` runs the real dispatch groups with a barrier after each: `{q, k, v}`, `{attn_output}`, `{gate, up}`, `{down}` per layer, then `{token_embd}`.
- Both run 25 steps, fill the output with NaN before the last one, write the last output to `OUT`, and print one line: `median_ms X best_ms Y`. The median covers steps 6 to 25 and uses GPU time from `Enc.wait`.
- `check.py MODEL [--seed N]` does the following, in order:
  1. Builds missing fixtures.
  2. Runs `llama-bench -m MODEL -p 512 -n 64 -r 3 -ngl 99 -fa on -o jsonl`. If prefill is under 495 tok/s or decode is under 46 tok/s, it prints `MACHINE BUSY` and exits 3.
  3. Runs each harness command 5 times with 2 seconds between runs. The score is the lowest of the 5 medians.
  4. Prints `max_abs_err`, score, and `PASS`, `TUNE`, or `STOP` for each test. It exits 0 only when both print `PASS`.
- Check: with stub kernels, `check.py` fails with a missing-kernel error. Then the reviewer adds the three files to `docs/FROZEN.sha256`.

### G0-3: Shared-prefix attention (high)

- Files: `src/kernels/attn_prefix.metal`, `src/enc_attn.blood`.
- Fixed: public signatures in `enc_attn.blood`, bindings, part format, and math. Free: kernel names inside `AttnPipes.open`, threadgroup sizes, threadgroup memory, and `PREFIX_CHUNK` (128, 256, 512, or 1024).
- Design: one threadgroup handles one KV head and one chunk of prefix tokens. All query rows that share a KV head (`B * H / G`, so 24 rows on 3B) form one block. Scores are then a matrix product of `[24, 128]` and `[128, chunk]`, and the output is a product of `[24, chunk]` and `[chunk, 128]`. Use `simdgroup_matrix` 8x8 tiles for both, so K and V are read once for all agents.
- Support 3 and 4 Q heads per KV head, `D` of 64 and 128, `B` of 1 and 8, and a last chunk that is not full.
- Watch: one simdgroup cannot hold 24 x 128 floats of running output plus the queries in registers. Split `D` across simdgroups and share scores through threadgroup memory (32 KB limit).
- Watch: more chunks spread the work better over 10 GPU cores, but every chunk writes 96 KB of partial output across the 8 KV heads. Measure all four sizes.
- Banned: skipping tokens, approximating `exp`, caching results between layers or steps, and special cases for the fixture's size.

### G0-4: 8-row quantized matrix kernel (high)

- Files: `src/kernels/matmul_dec.metal`, `src/enc_matmul.blood`.
- Fixed: public signatures, bindings, kernel names, and formats from section 4.2. Free: threadgroup size and grid.
- Design: `Y = X * W^T`. Decode each weight block once and use it for all 8 rows with 8x8 tiles. Split `n_in` across the simdgroups of a threadgroup, and sum the partial results at the end. Write one body as a template over the decoder and the row count.
- Reference point: llama.cpp's kernel takes 23.4 ms best and 24.5 ms median for the same work.
- Watch: Q6_K is 17% of the bytes and needs its own tuning. `n_out` is 128,256 there, so check grid limits.
- If only `half` weights reach 24 ms, write BLOCKED with both numbers. Only the owner can approve a looser error limit.

### G0-5: Decision (reviewer)

Run `bash tests/verify.sh g0` on AC power with other apps closed, then `check.py` again with a seed the coders have not seen. Record the scores in `docs/GATE0.md`. The owner decides whether to start M1.

## 7. Milestones

`tests/verify.sh` runs every earlier stage first, so a later ticket cannot break an earlier one. Efforts are `low` unless noted.

### Greedy tie rule (M4, M5)

Compare token IDs against `llama-server` running on Metal. On 1B, its Metal settings agree with each other on 20 of 20 prompts, so a mismatch normally means a bug. A prompt passes if all 64 tokens match. It also passes if, at the first difference, the server's top two log-probabilities are less than 0.03 apart and our token is the server's second choice. At most 2 of 20 prompts may use the second path. Every pass through it is printed.

### M1: Loader and config

| Ticket | Files | Work |
|---|---|---|
| M1-1 | `src/gguf_loader.blood`, `src/model.blood`, `src/model_tests.blood`, `src/main.blood` | `Model.open(g, path)` returns config, model buffer, header bytes, and a `TensorRef` per weight. Add `blood_cpp info MODEL` |

- Verify: `bash tests/verify.sh m1`. `info` must print exactly `tests/expected/info_1b.txt` and `info_3b.txt`, which were generated with the `gguf` Python library. For a 1-D tensor, `n_out` is 1.
- Print floats as `to_bits()` integers, as the expected files do.
- Reject with a clear `GpuError`: an architecture other than `llama`, a weight type outside 0, 2, 3, 14, a missing tensor, or a `token_embd` that is not Q6_K. Test one truncated file and one file with a wrong magic number.
- Idioms: `gguf.get_u32(head, "llama.block_count")` returns an `Option`. Unwrap with `if x is .Some(v) { ... }` or `let .Some(v) = x else { ... }`. Iterate with `gguf.TensorIter.new(info)` and `it.next(head)`.

### M2: Reference and tokenizer

`tests/ref_numpy.py`, `tests/ref_tokenizer.py`, and the 20 prompts in `tests/prompts/tokenizer.json` already exist and are frozen. The prompts cover ASCII, code, Hindi, Japanese, Hebrew, Arabic, Thai, emoji, special tokens, digits, and whitespace edge cases.

| Ticket | Files | Work |
|---|---|---|
| M2-T | `tests/check_tokenizer.py` | Runs `blood_cpp tokenize MODEL FILE` and `llama-tokenize -m MODEL -f FILE --ids` on every prompt and on 200 random slices of `docs/blood-ref/references/language.md`. Then frozen |
| M2-1 | `tests/gen_unicode.py`, `src/unicode_tables.blood` | Generates sorted `[u32; 2]` ranges for Unicode categories L and N from Python's `unicodedata` |
| M2-2 | `src/tokenizer.blood`, `src/tokenizer_tests.blood`, `src/main.blood` | Port of `ref_tokenizer.py`, plus decoding of IDs to bytes. Add `blood_cpp tokenize MODEL FILE`, which prints `[1, 2, 3]` |

- Verify: `bash tests/verify.sh m2`. Required: 100% identical IDs.
- No merge list is needed. In this vocabulary a lower token ID is always an earlier merge (checked on all 280,147 merges), so the ID is the merge rank.
- GGUF token text uses the GPT-2 byte alphabet. Convert it to raw bytes before building the map. `Map<Vec<u8>, u32>` with 128,256 entries builds in 3.4 ms.
- Match special tokens (type 3) in the text before splitting it. BOS is 128000 and is always added first.
- When printing a stream, hold back incomplete UTF-8 sequences.

### M3: Remaining kernels

| Ticket | Files | Work |
|---|---|---|
| M3-T | `tests/kernel_cases.py`, `gate0/kernel_run.blood`, `gate0/main.blood` | Writes inputs to `tests/fixtures/`, runs `gate0_run kernel NAME DIR`, compares with NumPy. Then frozen |
| M3-1 | `src/kernels/ops.metal`, `src/enc_ops.blood` | `embed_q6_K`, `rms_norm`, `rope_q`, `kv_store`, `swiglu`, `add`, `argmax` |
| M3-2 | `src/kernels/attn_tail.metal`, `src/enc_attn_tail.blood` | `attn_tail`, `attn_prefill` |
| M3-3 | `src/kernels/matmul_pre.metal`, `src/enc_matmul_pre.blood` | `mul_mm_pre_*` for 1 to 512 rows |

- Verify: `bash tests/verify.sh m3`.
- Shapes: both models. Row counts: 1, 7, 8, 33, 512 for prefill kernels, and 1 and 8 for decode kernels. Tail lengths differ per agent and include 0, 1, and 511. Prefix lengths include 0, 1, 255, 257, and 3,072.
- Limits: `max_abs_err <= 1e-3`. `argmax` and `kv_store` must match exactly, after rounding the reference to `half`.
- One case checks that prefix plus tail plus merge equals plain attention over the joined tokens.
- `argmax` breaks ties toward the lower ID. `attn_prefill` lets query `i` see positions 0 to `pos0 + i`.
- `mul_mm_pre` decides prefill speed. If M4 measures under 400 tok/s on 3B, ask the owner to move M3-3 to `high`.

### M4: One user

| Ticket | Files | Work |
|---|---|---|
| M4-T | `tests/check_logits.py`, `tests/check_greedy.py`, `tests/expected/greedy_*.json`, `gate0/model_run.blood`, `gate0/main.blood` | Checkers, and reference tokens recorded from `llama-server`. Then frozen |
| M4-1 | `src/graph.blood`, `src/graph_tests.blood` | Decode step for `B` rows |
| M4-2 | `src/graph.blood`, `src/main.blood` | Prefill in chunks of 512, and `blood_cpp generate MODEL --file PROMPT -n N [--json]` |

Decode step, with a barrier after each group. Groups 2 to 13 repeat per layer:

```text
 1 embed
 2 rms_norm(attn_norm)          8 add (residual)
 3 q, k, v matmul               9 rms_norm(ffn_norm)
 4 rope_q, kv_store            10 gate, up matmul
 5 attn_prefix, attn_tail      11 swiglu
 6 attn_merge                  12 down matmul
 7 attn_output matmul          13 add (residual)
14 rms_norm(output_norm)       15 lm_head matmul       16 argmax
```

- Prefill processes prompt tokens 0 to n-2 and only fills the shared KV. The last prompt token goes through the decode step as the first tail token. Prefill therefore never needs the output matrix.
- Reference request, tested: start `llama-server -m MODEL --host 127.0.0.1 --port PORT --no-webui -ngl 99 -fa on -c 4096 -np 1`. Then POST `/completion` with `prompt` as an ID array, `temperature: 0, top_k: 1, ignore_eos: true, cache_prompt: false, return_tokens: true, n_probs: 2`. Read `tokens` and `completion_probabilities[i].top_logprobs[j].{id, logprob}`.
- Verify: `bash tests/verify.sh m4`, which requires all of these:
  1. Hidden state after layer 0 against `ref_numpy.py --layers 1`: `max_abs_err <= 5e-3`.
  2. All 128,256 log-probabilities for the last token, on 1B and 3B: `max_abs_err <= 0.03`.
  3. 64 greedy tokens on the 20 prompts in `tests/prompts/greedy.json`, on 1B and 3B, under the tie rule.
- When a check fails, compare hidden states layer by layer and fix the first layer that differs.
- Speed, reported and not gated: 3B decode of at least 46 tok/s and prefill of at least 400 tok/s.

### M5: Eight agents

| Ticket | Files | Work |
|---|---|---|
| M5-T | `tests/check_agents.py`, `tests/prompts/shared_3072.txt`, `tests/prompts/suffixes.json`, `tests/expected/agents_3b.json` | The shared text is exactly 3,072 tokens with BOS. The 8 suffixes have 8 to 32 tokens, each a different length. Then frozen |
| M5-1 | `src/scheduler.blood`, `src/scheduler_tests.blood`, `src/main.blood` | `blood_cpp agents MODEL --prefix FILE --suffixes FILE -n N [--json]` |

- Prefill the shared text once. At step `s`, agent `a` receives `suffix[a][s]` while it has suffix tokens left, and its own last output after that.
- Tokenize the shared text and each suffix separately. Add BOS only to the shared text.
- Stop an agent on token 128001, 128008, or 128009, or at `-n`. A finished row keeps its slot with a frozen `tail_len`, and its output is ignored. With fewer than 8 agents, idle rows copy row 0.
- `T` is the longest suffix plus `-n`, rounded up to a multiple of 64.
- Verify: `bash tests/verify.sh m5`. Each agent's 64 tokens must match `llama-server` running that agent alone on shared plus suffix IDs, under the tie rule, with at most 1 of 8 using the tie path.
- Verify: 8 agents with the same suffix produce 8 identical streams, and swapping two suffixes swaps exactly those two streams.
- Speed: target 36 ms per step or less. Above 41.8 ms there is no win over llama.cpp's switch, so write BLOCKED with a per-kernel time table.

### M6: CLI, demo, benchmark, README

| Ticket | Files | Work |
|---|---|---|
| M6-1 | `src/demo.blood`, `src/main.blood` | `agents --demo`: 8 panes with plain ANSI codes, a live tok/s line, and terminal state restored on exit and on Ctrl-C. Drawing never delays a step by more than 1 ms |
| M6-2 | `bench/run_bench.py` | Benchmark suite, raw JSON in `bench/results/`. `--quick` runs one round and checks only that every engine runs |
| M6-3 | `README.md` | Results, build steps, limits, credits |

Benchmark rules:

- Compare three engines: `blood_cpp`, llama.cpp b13707 by default, and llama.cpp with `LLAMA_KV_ROWS_DISABLE=1`. Run at least 5 rounds, reverse the order each round, and rest 10 seconds between runs.
- 8-agent command for llama.cpp: `llama-batched-bench -m models/l32-3b-q4_0.gguf -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -kvu -pps -npp 3072 -ntg 64 -npl 8 --output-format jsonl`. Milliseconds per step are `1000 * t_tg / tg`.
- Run the `llama-bench` health check from G0-2 before each round. Discard a round whose prefill is more than 5% below the best round, and report how many were discarded. Use AC power and close other apps.
- Report medians and ranges for 8 agents at 1,024, 3,072, and 4,096 shared tokens, 1-user decode, prefill, time from process start to first token (first launch and warm), peak memory, and binary size. A 16-row run is optional and secondary.

README rules:

- Show both llama.cpp modes in the same table, and state that single-user speed is about equal.
- Credit Hydragen (arXiv 2402.05099) and ChunkAttention (arXiv 2402.15220) for the idea, llama.cpp for the kernels studied, and blood-metal for the bridge design.
- Make no energy claim, because energy was not measured. Do not write "first" without a fresh search on release day.

Verify: `bash tests/verify.sh m6`, then the owner watches the demo and one full benchmark run.

## 8. Limits of v1

Greedy output only. Llama architecture only. FP16 KV only. Weights in Q4_0, Q4_1, and Q6_K only. Up to 8 agents with one shared prompt. No server, sampling, speculation, or other GPUs. Anything on this list goes to v2, even if it looks easy.

## 9. The three rules that matter most

1. A correct BLOCKED report is a successful outcome. A workaround is a failure.
2. Never edit a frozen file, a limit, or a prompt list.
3. Report raw output from `verify-output/`, including failures, and end with a "Not done" list.
