# blood.cpp

A native LLM inference engine written in [Blood `0.0.22`](https://github.com/anomalyco/blood) and Apple Metal for Apple Silicon (M4, 16 GB unified memory), designed to run up to **8 concurrent local agents sharing one long prompt** by reading the shared KV cache **once per step** instead of once per agent.

- **Single self-contained binary:** **475 KB** (`486,102` bytes) with all Metal shaders embedded, vs **21.3 MB** (`22,345,648` bytes) for `llama-batched-bench` + its linked `@rpath` dylibs (**46× smaller**; smaller feature set).
- **Unmodified HuggingFace GGUF:** zero-copy `mmap` straight into unified GPU memory via `newBufferWithBytesNoCopy` (`Q4_0`, `Q4_1`, `Q6_K`, `F32` selected per tensor).
- **Compile-time no-network guarantee:** `src/package.blood` declares `caps: [.Env, .Fs, .Process, .Stdio, .Tty]` — **zero `.Net` capability** enforced by the Blood compiler. The Blood core is zero-unsafe; the thin Apple Metal bridge (`src/metal_bridge.m`, 191 lines, 21 C functions) is Objective-C FFI.
- **Verified parity:** 136/136 Metal kernel checks (`<= 1e-3`, typically `1e-7` to `4e-5`), 220/220 exact token-ID matches vs `llama-tokenize --no-escape`, 20/20 greedy prompts on Llama-3.2-1B and 20/20 on Llama-3.2-3B (`0` ties), and 8/8 concurrent agents matching `llama-server b13707` on a 3,072-token shared prompt (1 near-tie within 0.0033 log-prob).

---

## Why shared-prefix decode matters

Even when an engine shares KV cache *memory cells* across concurrent slots (saving RAM and prompt prefill), a per-sequence Metal attention kernel still reads those shared prefix KV bytes from unified memory **8 separate times** on every decode step.

`blood.cpp` stores the shared prefix KV cache once (`[L, G, P, D]`) and runs a custom `simdgroup_matrix` Metal kernel (`src/kernels/attn_prefix.metal`) where one threadgroup processes all `8 × (H / G)` query rows for a KV head together, reading shared K and V **once per step** for all 8 agents while keeping each agent's private reply in a separate tail KV cache (`attn_tail` + `attn_merge`).

---

## Benchmarks (Apple M4, 16 GB, Llama-3.2-3B-Instruct Q4_0)

All comparisons use the exact same unmodified HuggingFace `Llama-3.2-3B-Instruct Q4_0` GGUF file against `llama.cpp b13707` (`-ngl 99 -fa on -kvu -pps`), showing **both** `llama.cpp` default and `LLAMA_KV_ROWS_DISABLE=1` (a flag that disables `kv_rows` batching).

### 1. Paired cool-chip measurement (3,072 shared tokens, 8 agents)

Measured back-to-back on the same M4 MacBook Air (AC power, lock screen active):

| Metric | `blood.cpp` | `llama.cpp` default | `llama.cpp` (`LLAMA_KV_ROWS_DISABLE=1`) |
|---|---:|---:|---:|
| **8-agent decode step** | **30.98 ms** (`30.58 ms` GPU) | 83.10 ms | 48.24 ms |
| **8-agent aggregate throughput** | **258.2 tok/s** (**2.68×** vs default) | 96.3 tok/s | 165.8 tok/s (**1.56×** speedup) |
| **3,072-token prompt prefill** | **8.50 s** (`361.2 tok/s`) | 9.32 s (`329.7 tok/s`) | 9.39 s (`327.3 tok/s`) |
| **Gate 0 attention (28L, 8×3072)** | **4.71 ms** (`3.8e-7` err) | 38–46 ms | ~12 ms |
| **Gate 0 matmuls (197 weights, 8 rows)** | **22.81 ms** (best `22.38 ms`) | 24.5 ms (best `23.4 ms`) | 24.5 ms |
| **Single-user decode (1 agent)** | **~45–48 tok/s** (parity) | ~44–48 tok/s | ~44–48 tok/s |

### 2. Full automated suite (`bench/results/m4_3b_full.json`)

Raw JSON recorded by `bash tests/py.sh bench/run_bench.py --rounds 3 --rest 12 --out bench/results/m4_3b_full.json` (1 of 3 rounds kept after the 5% prefill health filter; note this fanless MacBook Air was locked with macOS Aerial video wallpaper active and thermally throttled across the 28-minute run — re-run unlocked on a cool machine for peak numbers):

| Metric | `blood.cpp` | `llama.cpp` default | `llama.cpp` (`LLAMA_KV_ROWS_DISABLE=1`) |
|---|---:|---:|---:|
| **8 agents @ 1,024 shared (`ms/step` / `tok/s`)** | **55.62 ms** / **143.8 tok/s** | 91.87 ms / 87.1 tok/s | 81.67 ms / 98.0 tok/s |
| **8 agents @ 3,072 shared (`ms/step` / `tok/s`)** | **60.88 ms** / **131.4 tok/s** | 199.7 ms / 40.1 tok/s | 77.29 ms / 103.5 tok/s |
| **8 agents @ 4,096 shared (`ms/step` / `tok/s`)** | **86.70 ms** / **92.3 tok/s** | 227.0 ms / 35.2 tok/s | 75.52 ms / 105.9 tok/s |
| **Warm startup to 1st token (TTFT)** | **268.8 ms** (**5.5× faster**) | 1,472 ms | 2,291 ms |
| **Binary size (exact `otool -L` linked libs)** | **475 KB** (`486,102 B`) | 21.3 MB (`22,345,648 B`) | 21.3 MB (`22,345,648 B`) |

- **Single-user note:** Single-user decode speed is roughly at parity with `llama.cpp` on a cool machine (memory-bandwidth bound at ~98 GB/s on M4).
- **Memory note:** `/usr/bin/time -l` reports 72.4 MB CPU RSS for `blood_cpp` vs 3.06 GB for `llama-batched-bench`, because `blood_cpp` maps the 1.92 GB GGUF directly into Metal GPU buffers (`newBufferWithBytesNoCopy`) outside POSIX `ru_maxrss`. Total Apple Silicon unified memory footprint is comparable (~2.8–3.1 GB).
- **Energy:** Not measured (requires privileged powermetrics), so no energy claims are made.

---

## Build & Run

Requires macOS 15+ on Apple Silicon and [Blood `0.0.22`](https://github.com/anomalyco/blood) (`export PATH="$HOME/.blood/bin:$PATH"`).

```sh
# Type-check, unit tests, lint, and release build
blood check
blood test src
blood lint
blood build bcpp.main --release -o blood_cpp
./blood_cpp selfcheck
```

### Usage

```sh
# Inspect a GGUF model
./blood_cpp info models/l32-3b-q4_0.gguf

# Tokenize a UTF-8 file (matches llama-tokenize --no-escape)
./blood_cpp tokenize models/l32-3b-q4_0.gguf prompt.txt

# Single-user greedy generation
./blood_cpp generate models/l32-3b-q4_0.gguf --file prompt.txt -n 64

# 8 concurrent agents sharing one prompt (live 8-pane ANSI terminal demo)
./blood_cpp agents models/l32-3b-q4_0.gguf \
  --prefix tests/prompts/shared_3072.txt \
  --suffixes tests/prompts/suffixes.json \
  -n 64 --demo

# Run the full verification suite (M1 through M6)
bash tests/verify.sh m6

# Reproducible benchmark suite (run on AC power, unlocked, apps closed)
bash tests/py.sh bench/run_bench.py --rounds 5 --rest 15
```

---

## v1 Limits

- Greedy decoding only (no sampling or speculative decoding).
- Llama architecture only (tested on Llama-3.2-1B and Llama-3.2-3B).
- Weight types `Q4_0`, `Q4_1`, `Q6_K`, and `F32` (norms/RoPE) only.
- FP16 KV cache only; up to 8 concurrent agents sharing one prefilled prefix.
- Apple Silicon Metal only; no HTTP server.

---

## Credits

- **Hydragen** ([arXiv:2402.05099](https://arxiv.org/abs/2402.05099)) and **ChunkAttention** ([arXiv:2402.15220](https://arxiv.org/abs/2402.15220)) for the shared-prefix attention formulation.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (`b13707`) for the Metal reference kernels studied and the baseline harness.
- **[0xZKnw/blood-metal](https://github.com/0xZKnw/blood-metal)** (MIT) for the Objective-C Metal bridge design (`src/metal_bridge.m`; see [THIRD_PARTY.md](THIRD_PARTY.md)).
- **[anomalyco/blood](https://github.com/anomalyco/blood)** (`v0.0.22`) and its `gguf` package.
