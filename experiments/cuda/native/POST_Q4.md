# Where does time go after Q4 interleaving?

These are diagnostic experiments on top of b47f74e, not changes to the engine. Hardware and model match [the Q4 lab](Q4_LAB.md). See the [native setup](README.md) for the Windows toolchain and pinned TinyLlama Q4_0 weights.

## Profile

Run python profile_decode.py MODEL.gguf in the build venv. It adds pairs of CUDA events to a temporary copy of the bridge, builds a disposable binary and records kernel time over 32 decode steps following four warmups. The 268 launches per step include 154 Q4 projections. GPU instrumentation perturbs timing; do not compare profiled throughput against ordinary benchmarks. The remainder includes launch gaps, instrumentation and transfers. It cannot be attributed directly to the host language.

| 16 agents | 5 shared tokens | 512 shared tokens |
|---|---:|---:|
| Total instrumented step | 26.505 ms | 27.960 ms |
| Q4 projections | 17.307 ms | 16.590 ms |
| Q6 output projection | 3.311 ms | 2.882 ms |
| Attention | 0.494 ms | 5.965 ms |

Raw means for all tested cases are in post_q4.json. A 16-agent rate of 1000 aggregate tokens/s requires 16 ms per uninstrumented step. The previous Q4 lab short-prefix median of 781.76 corresponds to 20.47 ms. Closing that gap requires reducing whole-step latency by about 22%. The measurement does not establish that any single kernel change will do so.

## Integer dot products

The [llama.cpp CUDA vector dot implementation](https://github.com/ggml-org/llama.cpp/blob/78ab1ed22/ggml/src/ggml-cuda/vecdotq.cuh#L102-L116) includes a Q4_0 x Q8_1 integer dot path. The [dispatcher](https://github.com/ggml-org/llama.cpp/blob/78ab1ed22/ggml/src/ggml-cuda/mmvq.cu) contains multiple specializations. This does not identify the exact path used for any individual llama.cpp launch.

Run python probe_dp4a.py MODEL.gguf. The standalone experiment converts activations to signed 8-bit values with a per-32-element FP32 scale, uses packed int8 dot products, and accumulates each block result in FP32. This is a separate format, not a byte-compatible Q8_1 implementation. Compared with original first-layer weights and seeded synthetic inputs. Includes quantization of activations, excludes one-time reformatting of weights. The test checks 64 output columns against an independent NumPy integer calculation for each variant. Relative L2 error uses the full output versus the existing FP32 activation path.

| 16 agents, microseconds | Exact | Best DP4A group | DP4A | Speed ratio |
|---|---:|---:|---:|---:|
| Gate | 176.91 | 4 | 143.69 | 1.23x |
| Down | 148.30 | 16 | 115.90 | 1.28x |
| Query | 61.42 | 16 | 40.71 | 1.51x |
| Key | 18.73 | 4 | 9.42 | 1.99x |

Medians of three runs, each with 15 randomized rounds after two warmup rounds and five launches per sample. Raw captures dp4a-1.json through dp4a-3.json are independent runs of the same script, which writes dp4a.json on each invocation. The first gate run was slower than the exact path. Selection and measurement use the same samples. Relative L2 errors ranged from 0.409% to 0.576% across 12 cases. These are activation errors, not token accuracy. Do not infer end-to-end speed from these ratios. The approximate path stays out of the executable.

## Attention groups

Run python probe_attention.py MODEL.gguf after building the unmodified Q4 target. This changes only the number of agents per attention block. All 30 full-model runs used BF_Q4, BF_OUTPUT and BF_PREFILL, 16 agents, 36 generated tokens per agent and four warmup steps. Five shuffled paired rounds per prefix. Greedy IDs matched across groups for each prompt.

| Prefix | Group 1 | Group 2 | Group 4 (control) |
|---|---:|---:|---:|
| 5 | 564.87 | 577.72 | 561.04 |
| 512 | 556.85 | 547.00 | 540.55 |

Median aggregate decode tokens/s. Variability between rounds exceeded the small differences between group medians. Clocks and competing GPU workloads were not controlled. No default change. These measurements do not replicate the absolute throughput from the earlier Q4 sweep. Use same-round comparisons.

## Decision

Keep the exact Q4 implementation. Prioritize a separate experiment on Q4 matrix layout and register pressure, with the Q6 output projection as a second target. Measure spills, achieved bandwidth and cache traffic before attributing the costs to any one hardware bottleneck. A faster long-context attention kernel would need to do more than change block grouping.
