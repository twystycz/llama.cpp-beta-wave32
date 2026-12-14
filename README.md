<div align="center">

![llama.cpp beta-wave32](docs/assets/banner-wave32.svg)

[![Beta Release](https://img.shields.io/badge/release-v0.1--beta--wave32-ef4444?style=flat-square)](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.1-beta-wave32)
[![Target GPU](https://img.shields.io/badge/AMD_RDNA_3-gfx1100_Wave32-f97316?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![ROCm](https://img.shields.io/badge/ROCm-6.4_HIP-0f172a?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square)](LICENSE)

**Custom AMD RDNA 3 (`gfx1100`) Wave32 ROCm/HIP fork of [llama.cpp](https://github.com/ggml-org/llama.cpp)** — tuned for **Qwen4-35B-A3B** (MoE + Gated DeltaNet + QSA) on a single **RX 7900 XTX (24 GB)** under Windows 11.

</div>

---

## Performance Overview

![Verified Benchmarks on RX 7900 XTX](docs/assets/benchmarks-wave32.svg)

| Workload | Configuration | Result |
| :--- | :--- | :--- |
| **Prefill (`pp2048`)** | `-b 2048 -ub 2048 -lm dio -lzm on` | **`4,487.68 ± 23.64 tok/s`** |
| **Prefill (`pp512`)** | `-b 2048 -ub 2048 -lm dio -lzm on` | **`3,186.90 ± 59.79 tok/s`** |
| **Raw Decode (`tg128`)** | `-lm auto --prio 2 --poll 100` | **`137.96 ± 0.53 tok/s`** *(137.23 on `f2f7446`)* |
| **Speculative (`draft-mtp`)** | `n_max=2`, `--backend-sampling -ctkd f16 -ctvd f16 --prio 2 --poll 100` | **`183.2 tok/s`** *(`174.1 tok/s` default prio)* |
| **Kernel Fusion Suite** | `test-backend-ops test -o MUL_MAT_FUSION` | **`1955/1955` passed** (`ROCm0: OK`) |

*Tested with `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf`, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ot "per_layer_token_embd=CPU"`.*

---

## Architecture & Key Changes

```mermaid
flowchart LR
    P["Prompt Prefill (pp2048)"] --> P1["GDN WMMA #pragma unroll 1\n(eliminates 265-VGPR spill)"]
    P --> P2["Q3_K MMQ gate+up+GLU Fusion\n(mmq.cuh / fusion.cu)"]
    D["Token Decode (tg128)"] --> D1["Paired-Row K=512 MMVQ\n& Multi-Token MoE"]
    D --> D2["BF16 128-bit Vec + NT Loads\n(Infinity Cache)"]
    D --> D3["2-Stage Argmax + top_k(1)\nFast Path"]
    S["Speculative (draft-mtp)"] --> S1["Deferred MTP Verify\n(speculative.cpp / server-context)"]
```

| Area | Files | What Changed |
| :--- | :--- | :--- |
| **GDN Prefill** | [gated-delta-net-mma.cu](ggml/src/ggml-cuda/gated-delta-net-mma.cu) | Added `#pragma unroll 1` under `GGML_USE_HIP` in `product<K>` to eliminate the 265-VGPR register spill. |
| **Q3_K MMQ Fusion** | [mmq.cuh](ggml/src/ggml-cuda/mmq.cuh), [mmq-load-tiles.cuh](ggml/src/ggml-cuda/mmq-load-tiles.cuh), [fusion.cu](ggml/src/ggml-cuda/fusion.cu) | Fused `Q3_K` `MUL_MAT` / `MUL_MAT_ID` gate + up + SwiGLU passes inside AMD WMMA MMQ. |
| **Wave32 Decode** | [mmvq.cu](ggml/src/ggml-cuda/mmvq.cu), [mmvf.cu](ggml/src/ggml-cuda/mmvf.cu), [vecdotq.cuh](ggml/src/ggml-cuda/vecdotq.cuh) | Paired-row `K=512` `halve_iters`, 128-bit (`uint4`) BF16 decode, `small_k` tuning, and Infinity Cache NT loads. |
| **Sampling / MTP** | [argmax.cu](ggml/src/ggml-cuda/argmax.cu), [top-k.cu](ggml/src/ggml-cuda/top-k.cu), [common/speculative.cpp](common/speculative.cpp), [tools/server/server-context.cpp](tools/server/server-context.cpp) | 2-stage parallel vocab argmax, `top_k(1)` fast path, and deferred MTP verification catch-up. |

---

## Quick Start (RX 7900 XTX · Windows HIP)

### Option A: Prebuilt Windows Binaries
Download `llama-beta-wave32-win-gfx1100.zip` from the [v0.1-beta-wave32 pre-release](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.1-beta-wave32).
- Requires **AMD HIP SDK 6.4** runtime (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`.
- `ggml-cpu.dll` was built with `-march=native` (AVX2); `ggml-hip.dll` targets `gfx1100` only.

### Option B: Build from Source
```powershell
cmake -B build-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ `
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1100
cmake --build build-gfx1100 --target llama-cli llama-bench llama-server -j 16
```

### Recommended Launch Command (`draft-mtp`)
```powershell
.\build-gfx1100\bin\llama-cli.exe `
  -m <Qwen4-35B-A3B-Heretic-Q3_K_M.gguf> `
  -md <mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf> `
  -ot "per_layer_token_embd=CPU" -ngl 99 -ngld 99 `
  -fa 1 -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 `
  -c 8192 --ctx-checkpoints 0 -b 2048 -ub 2048 `
  -lm auto --prio 2 --poll 100 `
  --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 `
  -p "Explain RDNA 3 Wave32 scheduling:"
```

- **Always use `--prio 2 --poll 100`** on Windows for decode/benchmarks (prevents scheduler/DPM drops to `110–128 tok/s`).
- **Use `-lm auto`** for decode, CPU PLE, and `>=32K` context; reserve **`-lm dio`** for isolated `d=0` prefill benchmarks.
- **Keep `-ctkd f16 -ctvd f16`** for `draft-mtp` (`q4_0` draft KV causes NaN draft probabilities on HIP).

---

## Caveats & Roadmap

- **Living Beta:** Actively iterated fork; see [RELEASE_NOTES_BETA_WAVE32.md](RELEASE_NOTES_BETA_WAVE32.md) for full details and `GGML_HIP_NO_*` runtime kill switches.
- **Test Status:** `test-backend-ops -o MUL_MAT_FUSION` passes (`1955/1955`); `test-qwen4-hip-kernels` still has inherited strict `1e-3` tolerance diffs on older quant/multi-slot checks.
- **Next Targets:** `ctx_dft` `Q6_K` `output.weight` optimization (`190–200+ tok/s` MTP), `140+ tok/s` raw decode, `4,500+ tok/s` prefill, and `64K`/`224K` long-context re-verification.

Upstream documentation: [docs/build.md](docs/build.md) · [tools/server/README.md](tools/server/README.md) · [LICENSE](LICENSE)
