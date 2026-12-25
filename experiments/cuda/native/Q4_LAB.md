# Q4_0 matrix multiplication lab

The target is the existing TinyLlama Windows experiment. The only inference change is the implementation of Q4_0 linear projections. Embeddings, Q6_K output, attention, the model file, the Blood graph and token selection are unchanged. This branch is opt-in. The other branches and production systems do not use the experiment.

## Layout

A Q4_0 block has 32 four-bit values and a half scale. On device startup, interleave reads eight blocks from eight adjacent output rows at the same input offset. Each lane receives one 32-bit word containing the eight four-bit weights for its input column. Sixteen scale bytes follow the 128 packed bytes. The device copy has the original size, and conversion reuses a temporary 6,488,064-byte buffer. The original GGUF is opened read-only. Repacking takes place during initialization and is included in process wall time.

The lane-local accumulator tile reuses both input activations across output rows and unpacked weights across agents. Each dot product visits exactly the original K positions in the original order and uses the same FP32 shuffle reduction. There is no activation requantization or fast-math flag. DP4A with quantized activations and FP16 MMA would change arithmetic, so they are excluded from this exact-output trial.

For 16 agents the main path evaluates eight rows by 16 agents per warp. For eight it uses four by eight. Other batch sizes, including incomplete prompt tiles, use one agent per warp over eight rows. The narrow K/V projections (256 rows) retain native GGUF layout and use a two-row direct kernel on complete groups of eight. Flags BF_TENSOR and BF_TENSOR_PP are incompatible with the new layout and are rejected.

## Reproduce

Use the [native build](README.md) with the pinned GGUF and b12986 test adapter. Start in this directory with the Python environment described there. The build always embeds the four selected kernels. The microbenchmark additionally compiles rejected variants via NVRTC. Use a fresh shell with no BF flags.

    python q4lab.py MODEL.gguf
    python q4_compare.py MODEL.gguf LLAMA_BINARY_DIRECTORY
    python q4_verify.py MODEL.gguf

For manual use in PowerShell, enable the new path for the current process:

    $env:BF_PREFILL="1"
    $env:BF_OUTPUT="1"
    $env:BF_Q4="1"
    ./build/ndcuda.exe $model 16 36 4 split 1 450 7483 310 3444 338

To return to the original projections set BF_Q4 to 0. BF_PREFILL and BF_OUTPUT are the existing BloodFlow features and are set identically on both sides of the comparison.

## Method

The GPU laboratory uses the first layer's attention query, key, gate and down weights with seeded FP32 inputs. Each candidate must match its CUDA control byte for byte with and without a residual. Two warmups precede 11 shuffled rounds of four launches each. CUDA events measure microseconds per launch, excluding repacking. Raw samples are in q4lab.json. Tile choices are fixed across all 22 layers, not selected dynamically for each request.

The full model comparison uses matched inputs, a shared prefix, distinct private seeds, greedy selection, fixed work and 36 generated tokens per agent. It discards the first four steps for throughput only. Short tests have five shuffled paired rounds. The longer repeated-token test has three. Results are medians, aggregate across agents. The wall field includes model loading, repacking, prefill, generation and exit. The reference adapter uses the same model with CUDA, Flash Attention, unified KV and 23/23 layers offloaded. Desktop activity and clocks were not controlled. Compare within a run, not against earlier sessions. Raw results are in q4_compare.json.

## RTX 2060 results

Windows x64, driver 621.40, Blood 0.0.21, TinyLlama 1.1B Q4_0, llama.cpp CUDA b12986. Aggregate greedy decode tokens per second. The last column shows wall seconds including setup for BloodFlow control and packed, respectively.

| Agents | Prefix | Control | Packed | Change | llama.cpp | Wall s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 105.35 | 167.60 | +59.1% | 217.66 | 1.337 / 1.201 |
| 8 | 5 | 337.19 | 530.85 | +57.4% | 831.85 | 1.856 / 1.538 |
| 16 | 5 | 347.88 | 781.76 | +124.7% | 1718.43 | 2.674 / 1.752 |
| 16 | 512 | 324.48 | 632.01 | +94.8% | 1744.41 | 4.036 / 2.358 |

All 148 shape, layout and launch configurations in the sweep passed with and without a residual. All 6,228 greedy IDs across 18 paired trials matched the unmodified BloodFlow path. These counts include repetitions. This does not imply equality with llama.cpp. Per trial the number of differing positions against llama.cpp was 2/36, 2/288, 63/576 and 71/576 in table order, with divergent tokens affecting later context.

The timing build included the unused sweep candidates. The final build omits those unused kernels. It matched the original ID digests in all four cases, and passed seven additional paired fixtures (792 IDs) including partial tiles, an empty prefix and CUDA graph replay. The speedups are specific to this workload. The benchmark does not include tokenizer or web serving costs.
