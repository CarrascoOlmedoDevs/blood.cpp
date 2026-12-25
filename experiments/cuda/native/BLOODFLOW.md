# BloodFlow: CUDA optimization trials

Experimental branch of the TinyLlama [Windows target](README.md). Nothing here changes Metal, NervoDive installations or a production router. The 1.1B Q4_0 weights and the Windows build instructions are unchanged. Set flags in the process running the native executable. A value of 1 enables an experiment. Leave flags unset for the control.

| Flag | Operation |
|---|---|
| BF_PREFILL | Process up to 64 prompt positions together. Apply position-specific RoPE, write consecutive KV slots, and mask future tokens. |
| BF_GRAPH | Capture the first decode step on a nonblocking stream. Replay kernels using the device step counter for positions and tail slots. |
| BF_TENSOR | Use SM75 mma.sync.m16n8k8 FP16 inputs and FP32 accumulators for batches divisible by eight in decode. |
| BF_TENSOR_PP | Enable the same projections for eligible prompt tiles with BF_PREFILL. |
| BF_OUTPUT | Reuse Q6_K output weights across groups of eight. Transfer only one greedy ID per agent. Preserve the lowest index on ties and reject nonfinite logits. |

## Results

RTX 2060, driver 621.40, Windows x64, Blood 0.0.21, TinyLlama GGUF pinned in prepare.py. No clock lock or thermal controls. These are aggregate tokens per second for all agents, not single-stream numbers. Results compare our own configurations, not the speed of a language or of another inference engine.

| Agents | Control | CUDA Graphs | Tensor Cores | Graphs + Tensor |
|---:|---:|---:|---:|---:|
| 1 | 81.86 | 74.73 | n/a | n/a |
| 8 | 240.67 | 228.29 | 196.36 | not tested |
| 16 | 256.39 | 246.34 | 202.10 | 215.73 |

With 16 agents and a 512-token prefix, sequential prefill took 6722.96 ms, tiled prefill 1881.35 ms (3.57x) and tiled FP16 MMA prefill 2355.17 ms. Corresponding median process wall times were 8.51, 3.74 and 4.32 seconds. These include startup, prefill, ten generated IDs per agent and exit. Decode throughput did not improve with parallel prefill. The speedup is specific to prompt processing.

The Tensor Core trial uses a direct Q4 unpack inside a split-K kernel. Conversion, synchronization and memory access costs are included. CUDA Graphs still synchronize with the host for greedy selection and token upload. Neither option won in these trials. Both remain disabled by default. Tensor mode changes arithmetic even when greedy IDs agree.

## Reproduce

From this directory follow README.md to build. Use the same Python environment with NumPy and CuPy to run:

    python validate_flow.py MODEL.gguf
    python bloodflow.py MODEL.gguf
    python output_bench.py MODEL.gguf

The first command checks the output reduction, MMA projections, causal boundaries and graph replay. The remaining two regenerate bloodflow.json and output.json. Five shuffled paired rounds for the short case, three for 512 tokens. The prompt consists of the first P tokens of a deterministic repeated fixture plus one private seed per agent. The timer for prefill begins after loading the model and ends before submitting private seeds. Decode excludes the first four warmup steps. Short cases measure 20 steps after warmup. Long cases measure six. Each variant runs as a new process. Timings use a synchronized high-resolution host clock. Each JSON row includes a digest of generated IDs, the number of differing token positions relative to the control, stage times and total process wall time.

The first sweep used commit 13155ca. The output sweep adds the Q6_K and greedy kernels. In each sweep the reference is the same executable with all experiment flags cleared. Compare only within a sweep. Prior llama.cpp comparisons in README.md use different runs and different token counts.

## GPU output selection

The separate output sweep used five paired rounds per batch size, 24 generated IDs per agent and a five-token prefix. All token IDs matched the host-greedy path. The Q6_K grouping is used only for batches of eight and sixteen. The kernel checks all 32,000 logits for nonfinite values, breaks ties in favor of the lowest ID and returns four bytes per agent instead of 128,000.

| Agents | Control tok/s | BF_OUTPUT tok/s |
|---:|---:|---:|
| 1 | 74.81 | 77.00 |
| 8 | 197.55 | 239.77 |
| 16 | 218.57 | 265.51 |

Across the two internal sweeps, all 84 launches matched the corresponding reference IDs. This is not a guarantee of numerical equivalence. FP16 Tensor Core projections in six fixtures had a maximum absolute error of 0.00007332 relative to FP64 products of the rounded operands. Sixteen greedy vectors covered ties, invalid values and finite inputs. Graph and causal checks used prefixes of 0, 1, 7, 8, 63, 64, 65 and 129 tokens. Each checked 12 steps against sequential execution.

To use the two promising options in an otherwise clean PowerShell session, with the same model variable as in README.md:

    $env:BF_PREFILL="1"
    $env:BF_OUTPUT="1"
    ./build/ndcuda.exe $model 16 24 4 split 1 450 7483 310 3444 338

The optional local_chat.py adapter inherits these variables. Close the shell to clear them. For the matched external run, build the b12986 test adapter per README.md and run python matched.py MODEL.gguf LLAMA_BINARY_DIRECTORY. This uses a fresh process for each variant and three paired rounds. The model, token inputs and greedy generation length match within each pair. A differing greedy token changes the context for later steps. Position counts are not a model-quality score.

## External results with BF_PREFILL and BF_OUTPUT

| Prefix | Agents | BloodFlow tok/s | llama.cpp CUDA tok/s | BloodFlow wall s | llama.cpp wall s | Different IDs |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 100.31 | 161.50 | 1.35 | 1.26 | 0/24 |
| 5 | 8 | 285.93 | 651.01 | 1.74 | 1.37 | 0/192 |
| 5 | 16 | 244.89 | 1359.18 | 2.69 | 1.57 | 37/384 |
| 512 | 16 | 253.76 | 1317.07 | 4.38 | 1.51 | 47/384 |

The optimized path still trails llama.cpp. Longer prefix prefill remains expensive. At 16 agents the numerical differences from the external engine remain unresolved. Keep the experimental switches off for deployments. Raw results are in matched.json.
