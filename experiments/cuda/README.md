# Shared-prefix attention on NVIDIA

Standalone CUDA experiment based on upstream cd777a90. No changes to Metal.
This measures one layer's prefix kernel, not token generation, llama.cpp or an integrated Blood backend.

Windows x64, RTX 2060, driver 621.40, Python 3.11.9. Install in a fresh venv:

    python -m pip install cupy-cuda12x==13.6.0 numpy==2.2.6 nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79
    python experiments/cuda/bench.py

The harness uses NVRTC and synthetic inputs with seed 42. Each CTA stages up to eight tokens of K/V in shared memory at a time. Each warp computes one query with FP32 online softmax and FP16 K/V. Each group handles three query heads per agent per KV head. GROUP=1 is the same CUDA code without cross-agent reuse. GROUP=4 processes four agents in one block. Neither is an optimized external baseline. Block size and occupancy also change with GROUP.

Checks compare the unnormalized partial output, maximum and softmax denominator for each 512-token chunk to NumPy FP64 (atol 5e-5, rtol 2e-5). All grouped outputs also matched GROUP=1 exactly on this device. Batch sizes 1, 8 and 16, prefix lengths 1, 7, 513 and 3072. Eight KV heads, 24 query heads, head size 128.

## Measurements at 3072 tokens

Three independent runs. Five warmups per variant, then 31 randomly interleaved rounds per run. Each sample is CUDA event time for five launches divided by five. Median of the three run medians in milliseconds, with raw samples in the JSONL files.

| Agents | GROUP=1 | GROUP=4 | Ratio |
|---:|---:|---:|---:|
| 1 | 0.516 | n/a | n/a |
| 8 | 0.761 | 0.543 | 1.40x |
| 16 | 1.685 | 1.116 | 1.51x |

GPU clocks and other desktop activity were not controlled. Single-agent timings varied from 0.296 to 0.555 ms. GROUP=8 was slower than GROUP=4 at 16 agents in all three runs. No claim about total model throughput or physical DRAM reads. JIT, allocation and host transfers excluded.

Still needed: private-tail attention and merge validation, Blood host integration, model-level correctness and benchmarks against a tuned CUDA baseline. No model weights included.
