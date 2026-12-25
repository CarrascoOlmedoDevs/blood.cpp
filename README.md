# blood.cpp

A native LLM inference engine written in [Blood `0.0.22`](https://github.com/anomalyco/blood) and Apple Metal for Apple Silicon (M4, 16 GB unified memory), built to run up to **16 concurrent local agents sharing one long prompt** by reading the shared KV cache **once per step** instead of once per agent.

- **Single self-contained binary:** **491 KB** (`502,614` bytes) with all Metal shaders embedded, vs **21.3 MB** (`22,345,648` bytes) for `llama-batched-bench` + its linked `@rpath` dylibs (**44.5× smaller**; smaller feature set).
- **Unmodified HuggingFace GGUF:** zero-copy `mmap` straight into unified GPU memory via `newBufferWithBytesNoCopy` (`Q4_0`, `Q4_1`, `Q6_K`, `F32` selected per tensor).
- **Compile-time no-network guarantee:** `src/package.blood` declares `caps: [.Env, .Fs, .Process, .Stdio, .Tty]` — **zero `.Net` capability** enforced by the Blood compiler. The Blood core is zero-unsafe; the thin Apple Metal bridge (`src/metal_bridge.m`, 191 lines, 21 C functions) is Objective-C FFI.
- **Verified parity:** 136/136 Metal kernel checks (`<= 1e-3`, typically `1e-7` to `4e-5`), 220/220 exact token-ID matches vs `llama-tokenize --no-escape`, 20/20 greedy prompts on Llama-3.2-1B and 20/20 on Llama-3.2-3B (`0` ties), 8/8 concurrent agents matching `llama-server b13707` on a 3,072-token shared prompt (1 near-tie within 0.0033 log-prob), and 16-agent bit-exact paired parity.

---

## Why shared-prefix decode matters

Even when an engine shares KV cache *memory cells* across concurrent slots (saving RAM and prompt prefill), a per-sequence Metal attention kernel still reads those shared prefix KV bytes from unified memory **N separate times** on every decode step.

`blood.cpp` stores the shared prefix KV cache once (`[L, G, P, D]`) and runs a custom `simdgroup_matrix` Metal kernel (`src/kernels/attn_prefix.metal`) where one threadgroup processes all `8 × (H / G)` query rows for a KV head together (and dispatches two L2-shared 8-agent halves on `grid.x` for 16 agents), reading shared K and V **once per step** while keeping each agent's private reply in a separate tail KV cache (`attn_tail` + `attn_merge`). Quantized weights (`Q4_0`, `Q4_1`, `Q6_K`) are decoded once per step into `simdgroup_matrix` registers and reused across all 8 or 16 rows (`src/kernels/matmul_dec.metal`).

---

## Benchmarks (Apple M4, 16 GB, Llama-3.2-3B-Instruct Q4_0)

All comparisons use the exact same unmodified HuggingFace `Llama-3.2-3B-Instruct Q4_0` GGUF file against `llama.cpp b13707` (`-ngl 99 -fa on -kvu -pps`), showing **both** `llama.cpp` default and `LLAMA_KV_ROWS_DISABLE=1` (a flag that disables `kv_rows` batching).

### 1. Full automated suite (`bench/results/m4_3b_full.json`)

Raw JSON recorded by `bash tests/py.sh bench/run_bench.py --rounds 3 --rest 15 --out bench/results/m4_3b_full.json` (Round 1 kept by the 5% prefill thermal filter on this fanless MacBook Air M4; `blood.cpp` also beat both `llama.cpp` modes on every concurrent workload in Round 2 when `blood.cpp` ran *last* in reversed order on a hot chassis):

| Workload | `blood.cpp` | `llama.cpp` default | `llama.cpp` (`LLAMA_KV_ROWS_DISABLE=1`) | `blood.cpp` speedup |
|---|---:|---:|---:|---|
| **16 agents @ 3,072 shared** | **304.8 tok/s** (`52.50 ms/step`) | 112.1 tok/s (`142.8 ms`) | 175.0 tok/s (`91.44 ms`) | **2.72×** vs default · **1.74×** vs no-kv-rows |
| **8 agents @ 4,096 shared** | **236.7 tok/s** (`33.80 ms/step`) | 91.5 tok/s (`87.45 ms`) | 150.9 tok/s (`53.01 ms`) | **2.59×** vs default · **1.57×** vs no-kv-rows |
| **8 agents @ 3,072 shared** | **259.9 tok/s** (`30.79 ms/step`) | 109.9 tok/s (`72.80 ms`) | 159.1 tok/s (`50.29 ms`) | **2.36×** vs default · **1.63×** vs no-kv-rows |
| **8 agents @ 1,024 shared** | **281.1 tok/s** (`28.46 ms/step`) | 189.3 tok/s (`42.27 ms`) | 177.7 tok/s (`45.02 ms`) | **1.48×** vs default · **1.58×** vs no-kv-rows |
| **1 user decode (short ctx)** | **42.22 tok/s** | 40.77 tok/s | 39.95 tok/s | **1.04×** (at/above parity) |
| **Warm startup → 1st token (TTFT)** | **254.1 ms** | 1,429 ms | 1,364 ms | **5.62× faster** |
| **Binary size (`otool -L` linked)** | **491 KB** (`502,614 B`) | 21.3 MB (`22,345,648 B`) | 21.3 MB (`22,345,648 B`) | **44.5× smaller** |

### 2. Peak unlocked cool-chip measurements (no lock-screen wallpaper)

Measured on the same M4 MacBook Air unlocked and cool (AC power):

- **Official `tests/verify.sh g0` PASS (`verify-output/g0-20261225T063436Z.log`):**
  - `attn_prefix` + `attn_merge` (28 layers, 8 agents, 3,072 shared): **`4.706 ms`** median (best `4.659 ms`, `3.8e-07` err; 76% of the 3.6 ms M4 bandwidth floor).
  - `mul_mm_dec_*_r8` (all 197 2-D weights, 8 rows): **`21.920 ms`** median (best `21.715 ms`, `2.86e-05` err; **89.4% of the 19.6 ms M4 bandwidth floor**, faster than `llama.cpp`'s 23.4–24.5 ms).
- **8 agents @ 3,072 shared:** **`279.1 tok/s`** (`28.67 ms/step`, `28.25 ms` GPU — **82% of the 23.2 ms M4 silicon floor**) vs `llama.cpp` default `121.4 tok/s` (**2.30×**) and `no-kv-rows` `201.3 tok/s` (**1.39×**).
- **16 agents @ 3,072 shared:** **`328.2 tok/s`** (`48.75 ms/step`, `48.31 ms` GPU) vs `llama.cpp` default `128.7 tok/s` (**2.55×**) and `no-kv-rows` `215.7 tok/s` (**1.52×**).
- **Single-user decode (short ctx):** **`49.1 tok/s`** (`20.35 ms/step` — **96.3% of the 51 tok/s M4 bandwidth floor**) vs `llama.cpp` `48.1 tok/s`.
- **3,072-token prompt prefill:** **`386.9 tok/s`** (`7.94 s`) vs `llama.cpp` `453.6 tok/s` (`6.77 s`).

### Methodology notes

- **Memory note:** `/usr/bin/time -l` reports 72.7 MB CPU RSS for `blood_cpp` vs 3.06 GB for `llama-batched-bench`, because `blood_cpp` maps the 1.92 GB GGUF directly into Metal GPU buffers (`newBufferWithBytesNoCopy`) outside POSIX `ru_maxrss`. Total Apple Silicon unified memory footprint is comparable (~2.8–3.1 GB).
- **Energy:** Not measured (requires privileged `powermetrics`), so no energy claims are made.

---

## Build & Run

Requires macOS 15+ on Apple Silicon and [Blood `0.0.22`](https://github.com/anomalyco/blood) (`export PATH="$HOME/.blood/bin:$PATH"`).

```sh
# 1. Download the exact unmodified HuggingFace GGUF weights
mkdir -p models
curl -L -o models/l32-3b-q4_0.gguf \
  https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf
# Optional 1B model (for the full verification suite):
curl -L -o models/l32-1b-q4_0.gguf \
  https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf

# 2. Type-check, unit tests, lint, and release build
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

# 8 (or up to 16) concurrent agents sharing one prompt (live ANSI terminal demo)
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

## v1 Scope & Contributors Wanted

Today v1 targets **Apple Silicon (Metal)** on Llama-3.2 (`1B` and `3B`, `Q4_0`/`Q4_1`/`Q6_K`, FP16 KV cache, greedy decode, up to 16 concurrent agents sharing one prefix).

The codebase is small and self-contained by design so it is easy to fork and extend. PRs and benchmarks on bigger Apple Silicon machines (M1/M2/M3/M4/M5 Pro, Max, Ultra) are very welcome:

- **More models:** Llama-3.1-8B, Qwen3, Gemma, Mistral.
- **More backends:** Windows and Linux support (CUDA / Vulkan / CPU).
- **Inference features:** temperature/top-p sampling, INT8/FP8 KV cache, speculative decoding, and an OpenAI-compatible HTTP server.
- **Hardware testing:** benchmark reports (`bench/run_bench.py`) on 32 GB–128 GB Macs and M5 Metal 4 tensor ops.

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).

---

## Credits

- **Hydragen** ([arXiv:2402.05099](https://arxiv.org/abs/2402.05099)) and **ChunkAttention** ([arXiv:2402.15220](https://arxiv.org/abs/2402.15220)) for the shared-prefix attention formulation.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (`b13707`) for the Metal reference kernels studied and the baseline harness.
- **[0xZKnw/blood-metal](https://github.com/0xZKnw/blood-metal)** (MIT) for the Objective-C Metal bridge design (`src/metal_bridge.m`; see [THIRD_PARTY.md](THIRD_PARTY.md)).
- **[anomalyco/blood](https://github.com/anomalyco/blood)** (`v0.0.22`) and its `gguf` package.
