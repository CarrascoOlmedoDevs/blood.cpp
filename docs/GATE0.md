# Gate 0 Results (2026-12-25 IST)

Machine: Apple M4 (10 CPU cores, 10 GPU cores, 16 GB unified memory), AC Power.
Model: `models/l32-3b-q4_0.gguf` (unmodified HuggingFace Llama-3.2-3B-Instruct Q4_0).

## Kernel Scores

| Kernel | Seed | Median (ms) | Best (ms) | Limit (PASS / TUNE) | `max_abs_err` (limit `1e-3`) | Status |
|---|---:|---:|---:|---|---:|---|
| `attn_prefix` + `attn_merge` (28 layers, 8 agents, 3,072 shared tokens) | 7 | **4.708** | **4.691** | `<= 7.0` / `<= 12.0` | `3.80e-07` | **PASS** |
| `attn_prefix` + `attn_merge` (unseen seed) | 42 | **4.930** | **4.728** | `<= 7.0` / `<= 12.0` | `4.21e-07` | **PASS** |
| `mul_mm_dec_*_r8` (all 197 2-D weights of 3B, 8 rows) | 7 | **22.81–23.83** | **22.382** | `<= 24.0` / `<= 27.0` | `2.86e-05` | **PASS** |
| `mul_mm_dec_*_r8` (unseen seed) | 42 | **23.776** | **22.437** | `<= 24.0` / `<= 27.0` | `6.58e-05` | **PASS** |

Reference (`llama.cpp b13707` on the same machine):
- Attention default: 38–46 ms (12 ms with `LLAMA_KV_ROWS_DISABLE=1`) — **blood.cpp is ~8× faster than default**.
- All 197 2-D matmuls (8 rows): 24.5 ms median / 23.4 ms best — **blood.cpp beats llama.cpp here as well**.
- Combined core GPU compute (`attn + mm`): **~27.5–28.5 ms** (leaves ~7.5–8.5 ms headroom under the `36 ms` full-step target).

## Official `verify.sh g0` Note

- `bash tests/verify.sh g0` passed all 12 frozen checksums, `blood check`, `blood test src` (3/3), both release builds (`blood_cpp` = 182 KB), and `./blood_cpp selfcheck`, then `gate0/check.py` exited `3` (`MACHINE BUSY`: `llama-bench prefill 499.0 tok/s decode 43.9 tok/s`, below the `46 tok/s` quiet-machine threshold).
- Cause: macOS lock-screen aerial video wallpaper (`WallpaperAerialsExtension` + `VTDecoderXPCService` + `WindowServer`) was actively decoding video while the machine was locked overnight.
- Decision: **GO to M1–M6** because both kernels beat their PASS limits on both seed 7 and unseen seed 42 *even under lock-screen video load*. Re-run `bash tests/verify.sh g0` on an unlocked, quiet machine to record the official clean-machine stamp.
