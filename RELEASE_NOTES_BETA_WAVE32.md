# llama.cpp `beta-wave32` (AMD RDNA 3 / `gfx1100` Living Beta)

> **Status:** Living Beta (`beta-wave32` / `v0.1-beta-wave32`) â€” actively maintained and updated as Wave32 optimizations progress.

> **Commit hashes:** the benchmarks were measured on commit `e6f4a23` in the original (shallow) checkout. The published history was re-rooted on a single snapshot of upstream `756aea7`, so that same code is `f2f7446` here (release commit `77cb8aa`). Upstream `.github/workflows` are omitted from the snapshot.

## Windows Binaries (optional)
`llama-beta-wave32-win-gfx1100.zip` contains `llama-cli.exe`, `llama-bench.exe`, `llama-server.exe`, `llama-quantize.exe` and the required `.dll` files (`ggml-hip.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `llama.dll`, `llama-common.dll`, `mtmd.dll`, ...).
- `ggml-cpu.dll` was compiled with `-march=native` (built on an Intel i7-13700K, AVX2); CPUs without those instructions may crash.
- `ggml-hip.dll` targets `gfx1100` only and needs the AMD HIP SDK 6.4 runtime (`hipblas.dll`, `amdhip64_6.dll`) on `PATH`; these are not bundled.

## Hardware & Software Stack
- **GPU:** Single AMD Radeon RX 7900 XTX (24 GB VRAM, `gfx1100`, Wave32)
- **OS / Runtime:** Windows 11, AMD ROCm 6.4 HIP (`clang++` `--offload-arch=gfx1100`)
- **Primary Model Tested:** `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf` draft sidecar

## Key Optimizations Included
- **GDN WMMA Register Spill Fix (`ggml/src/ggml-cuda/gated-delta-net-mma.cu`):** Added `#pragma unroll 1` under `GGML_USE_HIP` in `product<K>`, eliminating the 265/266-VGPR register spill during chunked Gated DeltaNet prefill.
- **Q3_K AMD WMMA MMQ `gate+up+GLU` Fusion (`ggml/src/ggml-cuda/mmq.cuh`, `mmq-load-tiles.cuh`, `fusion.cu`):** Fused `Q3_K` `MUL_MAT` / `MUL_MAT_ID` gate + up + SwiGLU passes inside MMQ prompt processing.
- **Paired-Row `K=512` Wave32 Decode & Multi-Token MoE (`ggml/src/ggml-cuda/mmvq.cu`):** Specialized `K=512` `halve_iters` pairing and multi-token `MUL_MAT_ID` paths for MoE down projections and speculative verification batches.
- **2-Stage Argmax, `top_k(1)` Fast Path & Deferred MTP Verify (`ggml/src/ggml-cuda/argmax.cu`, `top-k.cu`, `common/speculative.cpp`, `tools/server/server-context.cpp`):** Two-stage parallel `argmax_f32` for large vocabularies (`ne00 >= 32768`), direct `top_k(1)` routing into argmax, and deferred MTP verify token catch-up.
- **RDNA 3 `small_k`, BF16 128-bit Vectorization & Tuned NT Loads (`ggml/src/ggml-cuda/mmvf.cu`, `mmvq.cu`, `vecdotq.cuh`):** 128-bit (`uint4`) BF16 decode vectorization, `small_k` tile tuning, and Infinity Cache non-temporal (`SLC`) load tuning.

## Verified Benchmarks (`f2f7446` & Clean Release Verification)
All measurements recorded with `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ot "per_layer_token_embd=CPU"`.

| Benchmark | Command / Flags | Verified Result (`f2f7446`) |
| :--- | :--- | :--- |
| **`pp2048` Prefill (`d=0`)** | `llama-bench -p 2048 -n 0 -b 2048 -ub 2048 -lm dio -lzm on -r 5` | **`4,487.68 Â± 23.64 tok/s`** |
| **`pp512` Prefill (`d=0`)** | `llama-bench -p 512 -n 0 -b 2048 -ub 2048 -lm dio -lzm on -r 5` | **`3,186.90 Â± 59.79 tok/s`** |
| **Raw Decode `tg128` (`d=0`)** | `llama-bench -p 0 -n 128 -b 2048 -ub 2048 -lm auto --prio 2 --poll 100 -r 5` | **`137.23 Â± 1.96 tok/s`** *(post-cleanup sanity: `137.96 Â± 0.53 tok/s`)* |
| **Speculative `draft-mtp` (`n_max=2`)** | `llama-cli -md mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf -ctkd f16 -ctvd f16 -c 8192 --ctx-checkpoints 0 -lm auto --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2` (`-n 300`, C++20 prompt) | **`174.1 tok/s`** *(with `--prio 2 --poll 100`: `183.2 tok/s`)* |
| **Backend Fusion Tests** | `test-backend-ops test -o MUL_MAT_FUSION` | **`1955/1955` passed** (`ROCm0: OK`, CPU skipped) |

## Recommended CLI Flags (RX 7900 XTX, Windows HIP)
- **Windows scheduler stability:** Pass `--prio 2 --poll 100` for decode and benchmark runs to avoid Windows WDDM/scheduler drops into the `110â€“128 tok/s` range.
- **Load mode (`-lm`):**
  - Use **`-lm dio`** for isolated `d=0` prompt-ingestion benchmarks (`llama-bench -p ... -n 0`).
  - Use **`-lm auto`** for decode, interactive CLI/server runs, CPU PLE (`-ot per_layer_token_embd=CPU`), and long-context (`>=32K`) workloads (`-lm dio` forces unbuffered I/O on CPU PLE lookups during generation).
- **Batching & KV cache:** `-b 2048 -ub 2048 -fa 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU` (do not use `-ub 4096` on 32 GB system RAM hosts).
- **Speculative `draft-mtp`:** Always pass **`-ctkd f16 -ctvd f16 --ctx-checkpoints 0 --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2`** (avoid `-ctkd q4_0 -ctvd q4_0`, which causes NaN draft probabilities on HIP). Also clear any conflicting `LLAMA_ARG_SPEC_*` environment variables when benchmarking raw vs speculative modes.

```powershell
# Interactive generation with draft-mtp (recommended)
.\build-gfx1100\bin\llama-cli.exe `
  -m <path-to-Qwen4-35B-A3B-Heretic-Q3_K_M.gguf> `
  -md <path-to-mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf> `
  -ot "per_layer_token_embd=CPU" -ngl 99 -ngld 99 `
  -fa 1 -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 `
  -c 8192 --ctx-checkpoints 0 -b 2048 -ub 2048 `
  -lm auto --prio 2 --poll 100 `
  --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 `
  -p "Explain RDNA 3 Wave32 scheduling:"
```

## Known Beta Caveats & Next Roadmap
- **Living Beta:** Expect rapid iteration on the `beta-wave32` branch; check `git log` for per-kernel kill switches (`GGML_HIP_NO_*`).
- **Greedy FP32 Reassociation:** Minor greedy output divergence vs older upstream-era baseline `756aea7` exists on long prompts due to fused FP32 accumulation differences (default `f2f7446` matches `GGML_HIP_NO_MMQ_FUSE=1` on decode).
- **Kernel Test Suite Status:** `test-backend-ops -o MUL_MAT_FUSION` passes (`1955/1955`), while `test-qwen4-hip-kernels` retains pre-existing strict `1e-3` tolerance failures on older quantized/fused/multi-slot checks.
- **Upcoming Optimization Targets:**
  1. Optimize `ctx_dft` `Q6_K` `output.weight` projection + remaining launch/sync gaps to push `draft-mtp` toward **190â€“200+ tok/s**.
  2. Custom decode fusions to push raw `tg128` past **140+ tok/s**.
  3. Custom prefill optimizations toward **4,500â€“5,000 tok/s** (`pp2048`).
  4. Full **64K / 224K** (`-lm auto`, `-ctk q8_0 -ctv q8_0`) long-context prefill/decode & stability re-verification.
