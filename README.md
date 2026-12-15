<div align="center">

![llama.cpp beta-wave32](docs/assets/banner-wave32.svg)

[![Beta Release](https://img.shields.io/badge/release-v0.2--beta--wave32-ef4444?style=flat-square)](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.2-beta-wave32)
[![Target GPU](https://img.shields.io/badge/AMD_RDNA_3-gfx1100_Wave32-f97316?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![ROCm](https://img.shields.io/badge/ROCm-6.4_HIP-0f172a?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square)](LICENSE)

**Custom AMD RDNA 3 (`gfx1100`) Wave32 ROCm/HIP fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (`756aea7`)** — tuned for **Qwen4-35B-A3B** (MoE + Gated DeltaNet + QSA) on a single **RX 7900 XTX (24 GB)** under Windows 11.

</div>

---

## Performance Overview

![Verified Benchmarks on RX 7900 XTX](docs/assets/benchmarks-wave32.svg)

| Workload | Configuration | Result |
| :--- | :--- | :--- |
| **Prefill (`pp2048 @ d=0`)** | `-b 2048 -ub 2048 -lm dio -lzm on -t 8` | **`4,532.91 ± 24.77 tok/s`** *(`4,555.96 ± 17.81` `-r 3`)* |
| **Prefill (`pp2048 @ 64K / 128K`)** | `-b 2048 -ub 2048 -lm auto` *(warmed)* | **`3,521.6`** (`64K`) / **`3,124.23 ± 33.50 tok/s`** (`128K`) |
| **Prefill (`pp512 @ d=0`)** | `-b 2048 -ub 2048 -lm dio -lzm on -t 8` | **`3,207.74 ± 46.18 tok/s`** |
| **Raw Decode (`tg128`)** | `-lm auto --prio 2 --poll 100` | **`140.79 ± 0.77 tok/s`** *(up from `137.96` in `v0.1`)* |
| **Long Context (`64K / 224K`)** | `-lm auto --prio 2 --poll 100` (`q8_0/q8_0`) | **`102.27 ± 3.13`** (`tg32 @ 64K`) / **`81.37 ± 4.62 tok/s`** (`tg16 @ 224K`) |
| **Speculative (`draft-mtp`)** | `n_max=2`, `--backend-sampling -lzm on -ctkd f16 -ctvd f16 --prio 2 --poll 100` | **`183.2 tok/s`** *(`179.5–183.2 tok/s` greedy `-n 300`, 63.5% accept)* |
| **Op Verification** | `test-backend-ops -b ROCm0` (`MUL_MAT`, `MUL_MAT_ID`, `MUL_MAT_FUSION`, `GDN`, `HC`, `CONCAT`, `ROPE`, `RMS_NORM`, `SET_ROWS`, `ARGMAX`) | **All `OK`** (`MUL_MAT_ID` `1518/1518`, `FLASH_ATTN_EXT` `0` `hsk=256` fails) |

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
| **GDN & HC Fusions** | [gated_delta_net.cu](ggml/src/ggml-cuda/gated_delta_net.cu), [dsv4-hc.cu](ggml/src/ggml-cuda/dsv4-hc.cu), [fusion.cu](ggml/src/ggml-cuda/fusion.cu) | Fused GDN prologue + `norm_gated` epilogue; unlocked 1-CTA shared-load `HC_POST+RMS_NORM+MUL` for prefill (`nt <= 8192`); `#pragma unroll 1` WMMA spill fix in `gated-delta-net-mma.cu`. |
| **MMQ & WMMA Tuning** | [mmq.cu](ggml/src/ggml-cuda/mmq.cu), [mmq-config-rdna3.cuh](ggml/src/ggml-cuda/mmq-config-rdna3.cuh), [ggml-cuda.cu](ggml/src/ggml-cuda/ggml-cuda.cu) | `occ=2` RDNA3 MMQ tiles, `J=64` spill-free cap on `Q4_K`/`Q5_K`, `Q3_K` `gate+up+GLU` fusion, and RDNA3 `BF16` WMMA cublas compute for large-batch `F32` projections (`ne[1] > 32`). |
| **Wave32 Decode & Reduce** | [moe-weighted-reduction.cu](ggml/src/ggml-cuda/moe-weighted-reduction.cu), [rope.cu](ggml/src/ggml-cuda/rope.cu), [set-rows.cu](ggml/src/ggml-cuda/set-rows.cu), [vecdotq.cuh](ggml/src/ggml-cuda/vecdotq.cuh), [mmvq.cu](ggml/src/ggml-cuda/mmvq.cu) | 128-bit `float4` MoE weighted reduction, warp-parallel `Q8_0` quant in `rms_norm_mul_rope` & `k_set_rows_q8_0_warp`, paired `K=512` Wave32 decode, NT cache hints, and `Q6_K` NT `scales_local` OOB fix. |
| **Sampling / MTP** | [argmax.cu](ggml/src/ggml-cuda/argmax.cu), [top-k.cu](ggml/src/ggml-cuda/top-k.cu), [common/speculative.cpp](common/speculative.cpp), [tools/server/server-context.cpp](tools/server/server-context.cpp) | GPU greedy `argmax` fast-path, `top_k(1)` bypass, and deferred MTP verification catch-up. |

---

## Quick Start (RX 7900 XTX · Windows HIP)

### Option A: Prebuilt Windows Binaries
Download `llama-beta-wave32-win-gfx1100.zip` from the [v0.2-beta-wave32 pre-release](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.2-beta-wave32).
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
  -lzm on -lm auto --prio 2 --poll 100 `
  --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 `
  -p "Explain RDNA 3 Wave32 scheduling:"
```

- **Always use `--prio 2 --poll 100`** on Windows for decode/benchmarks (prevents scheduler/DPM drops to `110–128 tok/s`).
- **Use `-lm auto`** for decode, CPU PLE, and `>=32K` context; reserve **`-lm dio`** for isolated `d=0` prefill benchmarks.
- **Keep `-ctkd f16 -ctvd f16`** for `draft-mtp` (`q4_0` draft KV causes NaN draft probabilities on HIP).

---

## Caveats & Roadmap

- **Living Beta:** Actively iterated fork; see [RELEASE_NOTES_BETA_WAVE32.md](RELEASE_NOTES_BETA_WAVE32.md) for full details and `GGML_HIP_NO_*` runtime kill switches.
- **Test Status:** `test-backend-ops -b ROCm0` passes on `MUL_MAT_FUSION`, `MUL_MAT`, `MUL_MAT_ID` (`1518/1518`), `GATED_DELTA_NET`, `DSV4_HC_PRE`, `DSV4_HC_POST`, `CONCAT`, `ROPE`, `RMS_NORM`, `ARGMAX`, and `SET_ROWS`, with `0` `hsk=256` failures in `FLASH_ATTN_EXT`; `test-qwen4-hip-kernels` passes all Qwen4 fused kernel checks (`1e-7`–`3.6e-6`) with an inherited `7.85e-3` tolerance diff on the multi-slot `Q4_K` `nt=16` hipGraph bucket test.
- **Next Targets:** `ctx_dft` `Q6_K` `output.weight` / MTP host-sync reduction (`190–205+ tok/s` MTP), pushing `d=0` `pp2048` toward `4,700–5,000 tok/s`, and cutting `128K` QSA/indexer overhead (`FLASH_ATTN_EXT` `122.6 ms`, `LIGHTNING_INDEXER` `72.1 ms`, `TOP_K` + `TOP_K_MASK` `27.0 ms`).

Upstream documentation: [docs/build.md](docs/build.md) · [tools/server/README.md](tools/server/README.md) · [LICENSE](LICENSE)
