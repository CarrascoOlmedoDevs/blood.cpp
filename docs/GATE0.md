# Gate 0 Results (2026-12-25 IST)

Machine: Apple M4 (10 CPU cores, 10 GPU cores, 16 GB unified memory), AC Power.
Model: `models/l32-3b-q4_0.gguf` (unmodified HuggingFace Llama-3.2-3B-Instruct Q4_0).

## Official Clean-Machine `verify.sh g0` PASS (12:05 PM IST)

Log: `verify-output/g0-20261225T063436Z.log` (unlocked, quiet machine; `llama-bench prefill 529.3 tok/s, decode 48.1 tok/s`).

| Kernel | Seed | Median (ms) | Best (ms) | Limit (PASS / TUNE) | `max_abs_err` (limit `1e-3`) | Status |
|---|---:|---:|---:|---|---:|---|
| `attn_prefix` + `attn_merge` (28 layers, 8 agents, 3,072 shared tokens) | 7 | **4.706** | **4.659** | `<= 7.0` / `<= 12.0` | `3.80e-07` | **PASS** |
| `mul_mm_dec_*_r8` (all 197 2-D weights of 3B, 8 rows) | 7 | **21.920** | **21.715** | `<= 24.0` / `<= 27.0` | `2.86e-05` | **PASS** |
| `attn_prefix` + `attn_merge` (unseen seed, pre-commit check) | 42 | **4.930** | **4.728** | `<= 7.0` / `<= 12.0` | `4.21e-07` | **PASS** |
| `mul_mm_dec_*_r8` (unseen seed, pre-commit check) | 42 | **23.776** | **22.437** | `<= 24.0` / `<= 27.0` | `6.58e-05` | **PASS** |

Reference (`llama.cpp b13707` on the same machine):
- Attention default: 38–46 ms (12 ms with `LLAMA_KV_ROWS_DISABLE=1`) — **blood.cpp is ~8–9× faster than default** (76% of the 3.6 ms M4 memory-bandwidth floor).
- All 197 2-D matmuls (8 rows): 24.5 ms median / 23.4 ms best — **blood.cpp beats llama.cpp here too** (89.4% of the 19.6 ms M4 bandwidth floor).
- Combined core GPU compute (`attn + mm`): **26.63 ms** median (leaves ~9.4 ms headroom under the `36 ms` full-step target).
- All 24 frozen checksums, `blood check`, `blood test src`, release builds, and `./blood_cpp selfcheck` passed in the same run.
