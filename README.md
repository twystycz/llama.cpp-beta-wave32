<div align="center">

![llama.cpp beta-wave32](docs/assets/banner-wave32.svg)

[![Beta Release](https://img.shields.io/badge/release-v0.5--beta--wave32-ef4444?style=flat-square)](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.5-beta-wave32)
[![Target GPU](https://img.shields.io/badge/AMD_RDNA_3-gfx1100_Wave32-f97316?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![ROCm](https://img.shields.io/badge/ROCm-6.4_HIP-0f172a?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square)](LICENSE)

Custom AMD RDNA 3 (`gfx1100`) Wave32 ROCm/HIP fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (`756aea7`), tuned for **Qwen4-35B-A3B** (MoE + Gated DeltaNet + QSA) and **Muse Glimmer 1.5 (30B)** + **DFlash-2** on a single **RX 7900 XTX (24 GB)** under Windows 11.

</div>

---

## Baseline vs `v0.5-beta-wave32`

![Baseline vs v0.5-beta-wave32 Benchmarks on RX 7900 XTX](docs/assets/benchmarks-wave32.svg)

### Qwen4-35B-A3B (`Q3_K_M`, `PLE` on CPU, `q8_0/q8_0` KV)

| Workload | Stock `llama.cpp` (`756aea7`) | `v0.5-beta-wave32` (`b0dc427`) | Speedup |
| :--- | ---: | ---: | ---: |
| **Prefill `pp2048` (`d=0`, `-lm dio -ub 2048`)** | `2,356.9 tok/s` | **`4,583.9 ± 56.2 tok/s`** | **`+94.5%`** |
| **Prefill `pp2048` (`64K`, `-lm dio -ub 2048`)** | `1,034.7 tok/s` | **`3,580.3 ± 43.8 tok/s`** | **`+246.0%`** |
| **Raw Decode `tg128` (`d=0`, `-lm auto`)** | `113.6 tok/s` | **`153.0 ± 0.8 tok/s`** | **`+34.7%`** |
| **Long-Context Decode (`64K / 128K`)** | — | **`116.7 / 109.3 tok/s`** | — |
| **Speculative `draft-mtp` (`n_max=1`, `-n 750`)** | `142.5 tok/s`* (`-n 300`) | **`194.2 tok/s`** | **`+36.3%`** |
| **Speculative `draft-mtp` Peak (`n_max=1`, `-n 300`)** | `142.5 tok/s` (`-n 300`) | **`207.2 tok/s`** | **`+45.4%`** |

*\*Peak `-n 300` run on `v0.5` (`b0dc427`): `207.2 tok/s` (`spsc-short`), `204.7 tok/s` (`vec-dot`), `200.3 tok/s` (`quicksort`). Standardized longer `-n 750` runs land around `~194.2 tok/s`.*

### Muse Glimmer 1.5 (`30B UD-Q4_K_XL`, `q8_0/q8_0` KV)

*Stock `756aea7` predates Muse Glimmer 1.5, so this compares `v0.5` against our earliest unoptimized build (`78ef025`).*

| Workload | Pre-`v0.3` Base (`78ef025`) | `v0.5-beta-wave32` (`b0dc427`) | Gain |
| :--- | ---: | ---: | ---: |
| **Raw Decode `tg128` (`-lm dio`)** | `42.72 ± 0.05 tok/s` | **`52.40 ± 0.07 tok/s`** | **`+22.7%`** |
| **Verify Batch `pp8` (`M=8`)** | `297.68 ± 4.81 tok/s` | **`341.96 ± 16.80 tok/s`** | **`+14.9%`** |
| **Verify Batch `pp16` (`M=16`)** | — | **`575.55 ± 5.63 tok/s`** | — |
| **Prefill `pp512 / pp2048` (dense `Q4_K`)** | `1,113.85 ± 3.59 tok/s` | **`1,131.7 / 1,129.2 tok/s`** | **`+1.4%`** |
| **DFlash-2 Code + LoRA `:1.1`** (`8K / 512K`, `n_max=7`) | `52.4 tok/s` (raw) | **`139.1 / 139.0 tok/s`** (`-v`: `137.9`, `32.42 ms/cycle`, `4.48 tok/cycle`) | **`+165.5%` vs raw** |
| **DFlash-2 Prose** (`8K / 512K`, `n_max=7`) | `52.4 tok/s` (raw) | **`90.9 / 91.6 tok/s`** (`-v`: `91.5`, `30.61 ms/cycle`, `2.81 tok/cycle`) | **`+74.8%` vs raw** |
| **DFlash-2 Peak Burst** (`640K`, `1.9K` `-n 64`) | `52.4 tok/s` (raw) | **`193.2 tok/s`** (`-n 512`: `95.0–106.7`) | **`+268.7%` vs raw** |

---

## Long-Context Memory (`v0.4` → `v0.5`)

![Muse Glimmer 1.5 Compute VRAM Reduction in v0.5-beta-wave32](docs/assets/memory-wave32.svg)

### Real-World Desktop-VRAM Context Limits (`q8_0/q8_0` KV, 24 GB RX 7900 XTX)

*Validated with a real `1,887`-token prefill (`-n 64` burst) and live Windows 11 WDDM Dedicated/Shared VRAM sampling (`~1.2–1.3 GiB` desktop baseline, zero spill). On `-n 512` sustained output, the same `1.9K` prompt averages `95.0 tok/s` (`+LoRA`) / `106.7 tok/s` (`-LoRA`).*

| Mode | Context `-c` | `ROCm0` Compute (`v0.4 → v0.5`) | Real `1.9K` Prefill | Gen (`-n 64` burst) | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Muse + DFlash-2 + LoRA** | **`384K`** (`-ub 512`) | `~1,496 → 465.4 MiB` | **`986.5 tok/s`** | **`191.2 tok/s`** | Zero spill (`4,702 MiB` free) |
| **Muse + DFlash-2 + LoRA** | **`512K`** (`-ub 512`) | `~1,678 → 465.4 MiB` | **`989.1 tok/s`** | **`191.9 tok/s`** | Zero spill (`3,818 MiB` free) |
| **Muse + DFlash-2 + LoRA** | **`640K`** (`-ub 512`) | `~1,806 → 465.4 MiB` | **`970.8 tok/s`** | **`193.2 tok/s`** | Zero spill (`2,934 MiB` free) |
| **Muse single + LoRA** | **`768K`** (`-ub 512`) | `1,350.5 → 172.3 MiB` | **`1,028.8 tok/s`** | **`45.8 tok/s`** | Zero spill (`4,478 MiB` free) |
| **Muse single + LoRA** | **`1,048,576` (1M)** | `2,118.5 → 172.3 MiB` | **`1,015.8 tok/s`** | **`45.7 tok/s`** | Zero spill (`2,710 MiB` free) |
| **Muse single + LoRA** | **`512K`** (`-ub 2048`) | `2,848.1 → 692.9 MiB` | **`1,066.0 tok/s`** | **`45.7 tok/s`** | Zero spill (`5,645 MiB` free) |

---

## Release Progression

![Qwen4-35B-A3B Speed Progression Stock to v0.5](docs/assets/progression-qwen4-wave32.svg)

![Muse Glimmer 1.5 Speed Progression Base to v0.5](docs/assets/progression-muse-wave32.svg)

| Release | Code Commit | Headline Wins |
| :--- | :--- | :--- |
| **`v0.5`** | `b0dc427` | **`1M` Muse compute VRAM `-91.9%`** (`2,118.5 → 171.5 MiB`), zero-spill **`640K` DFlash-2+LoRA** (`970.8 / 193.2 t/s`) & **`1M` single** (`1,015.8 t/s`), Qwen4 `tg128` **`153.0 t/s`** (`128K`: **`+10.1%`**). |
| **`v0.4`** | `93e71ce` | Muse `tg128` **`+4.0%`**, `pp8` **`+4.7%`**, `pp16` **`+8.9%`**, DFlash-2 **`-3.1%` / `-3.9%` `ms/cycle`** (4-out `Q+K+V+gate`, `FWHT<128>` fusion, warp stagger, large `lm_head` NT). |
| **`v0.3.1`** | `5e88d8b` | Qwen4 `draft-mtp n_max=1` **`+9.1%`** (`179.8 → 196.1 tok/s`) & Muse `pp2048` **`+4.3%`** (`1,095 → 1,143 tok/s`) via `Q5_K min_ncols=3` and `J=128` MMQ. |
| **`v0.3`** | `b3ecb5e` | Muse Glimmer 1.5 + DFlash-2 support, `Q4_K` `mmvq`/`mmq-few` tuning, fused dense `SwiGLU` (`0` spills), `BF16 vec128_rdna3` (`+35.8%`). |
| **`v0.2`** | `3ad5fed` | Qwen4 `pp2048` **`+93.1%`**, `128K` `pp2048` **`+386.2%`**, `tg128` **`+30.6%`** (GDN WMMA unroll fix, `Q3_K` MMQ GLU fusion, 1-CTA `HC_POST`, `float4` MoE reduce). |

Full per-commit details, `tok/cycle` metrics, and WDDM VRAM logs are in [RELEASE_NOTES_BETA_WAVE32.md](RELEASE_NOTES_BETA_WAVE32.md).

---

## Live Demo — 4,621.7 tok/s Prefill · 151.6 Raw · 204.1 draft-mtp

<div align="center">

![llama-cli 204.1 tok/s draft-mtp and llama-bench 4,621.7 tok/s pp2048 on Windows (v0.5 b0dc427)](docs/assets/demo-wave32-v05.gif)

</div>

*Unedited Windows Terminal capture from `v0.5-beta-wave32` (`b0dc427`): `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M` at **`204.1 tok/s`** (`draft-mtp n_max=1`, `-n 300`, short SPSC prompt), followed by `llama-bench` at **`4,621.7 tok/s` `pp2048`** and **`151.6 tok/s` `tg128`** (`-lm dio`).*

---

## Architecture & Key Changes

![Wave32 Architecture Overview](docs/assets/arch-wave32.svg)

| Area | Files | What Changed |
| :--- | :--- | :--- |
| **Long-Context Memory (`v0.5`)** | [fattn.cu](ggml/src/ggml-cuda/fattn.cu), [fattn-common.cuh](ggml/src/ggml-cuda/fattn-common.cuh), [fattn-mma-f16.cuh](ggml/src/ggml-cuda/fattn-mma-f16.cuh), [llama-kv-cache.cpp](src/llama-kv-cache.cpp), [llama-graph.cpp](src/llama-graph.cpp), [llama-context.cpp](src/llama-context.cpp) | Auto compute-buffer sharing for DFlash-2 (`-583 MiB`), `I32 [1, n_tokens]` implicit causal FlashAttention mask (`-512` to `-4,096 MiB` GPU+Host), `64 MiB` chunked `f16` K/V dequant cap, and `gqa_opt_applies` fix keeping RDNA 3 `MMA_F16` active. |
| **Prefill (MMQ / GDN / HC)** | [mmq.cu](ggml/src/ggml-cuda/mmq.cu), [mmq-config-rdna3.cuh](ggml/src/ggml-cuda/mmq-config-rdna3.cuh), [gated_delta_net.cu](ggml/src/ggml-cuda/gated_delta_net.cu), [dsv4-hc.cu](ggml/src/ggml-cuda/dsv4-hc.cu) | `Q4_K`/`Q5_K` `J=128` tiles, `Q3_K` `gate+up+GLU` fusion, GDN WMMA unroll fix, 1-CTA `HC_POST` for prefill, `BF16` WMMA cublas. |
| **Decode (`mmvq` / `rope` / `set-rows`)** | [mmvq.cu](ggml/src/ggml-cuda/mmvq.cu), [rope.cu](ggml/src/ggml-cuda/rope.cu), [fusion.cu](ggml/src/ggml-cuda/fusion.cu), [vecdotq.cuh](ggml/src/ggml-cuda/vecdotq.cuh), [set-rows.cu](ggml/src/ggml-cuda/set-rows.cu) | 4-out shared-`q8_1` `Q+K+V+gate`, fused `FWHT<128>` in `RMS_NORM+MUL+ROPE`, `NT=1` for large `lm_head`, `BF16 vec128_rdna3`, `float4` MoE reduce. |
| **Speculative (`mmq-few` / MTP)** | [mmq-few.cu](ggml/src/ggml-cuda/mmq-few.cu), [argmax.cu](ggml/src/ggml-cuda/argmax.cu), [common/speculative.cpp](common/speculative.cpp), [tools/server/server-context.cpp](tools/server/server-context.cpp) | Balanced `has_gate` warp stagger, sequential fused `Q4_K` `SwiGLU` (`0` spills), `Q5_K min_ncols=3`, GPU `argmax` fast-path. |

---

## Quick Start (RX 7900 XTX · Windows HIP)

### Prebuilt Binaries
Download **`llama-beta-wave32-v0.5-win-gfx1100.zip`** (`31.67 MiB`) from the [v0.5-beta-wave32 pre-release](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.5-beta-wave32).
- **SHA-256:** `0F4A580CD1F7D9843FB1F75C60A9BAFD521C2BEAD67E5B4978FDD2031ABFDBAC`
- Requires **AMD HIP SDK 6.4** runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`.
- `ggml-cpu.dll` uses `-march=native` (AVX2); `ggml-hip.dll` targets `gfx1100` only.

### Build from Source
```powershell
cmake -B build-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ `
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1100
cmake --build build-gfx1100 --target llama-cli llama-bench llama-server -j 16
```

### Recommended Commands

**Qwen4-35B-A3B (`draft-mtp`)**
```powershell
.\llama-cli.exe `
  -m <Qwen4-35B-A3B-Heretic-Q3_K_M.gguf> `
  -md <mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf> `
  -ot "per_layer_token_embd=CPU" -ngl 99 -ngld 99 `
  -fa 1 -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 `
  -c 8192 --ctx-checkpoints 0 -b 2048 -ub 2048 -t 8 -tb 16 `
  -lm dio --prio 2 --poll 100 `
  --backend-sampling --spec-type draft-mtp --spec-draft-n-max 1 `
  -p "Explain RDNA 3 Wave32 scheduling:"
```

**Muse Glimmer 1.5 (`512K` · `DFlash-2` + `--lora-scaled` on Windows)**
```powershell
.\llama-server.exe `
  -m <Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf> `
  -md <dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf> `
  --lora-scaled \path\to\adapter.gguf:1.1 `
  --spec-type draft-dflash2 --spec-draft-n-max 7 `
  -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 `
  -b 2048 -ub 512 -t 16 -lm dio --prio 2 --poll 100 `
  -c 524288 --ctx-checkpoints 0 --jinja
```

### Key Flags & Environment Toggles
- **`--prio 2 --poll 100`:** Always enable on Windows to avoid scheduler/DPM decode drops.
- **`-b 2048 -ub 2048 -t 16` (`-tb 16` for `llama-cli`):** Required with `per_layer_token_embd=CPU` to keep Qwen4 `pp2048` at `~4,584 tok/s` (`~3,580 tok/s` at `64K` with `-lm dio`).
- **`-ctkd f16 -ctvd f16` for `draft-mtp`:** `q4_0` draft KV produces NaN probabilities on HIP.
- **Windows `--lora-scaled`:** Omit the drive letter (`\path\to\adapter.gguf:1.1`) so `C:` does not collide with `:SCALE`.
- **Automatic in `v0.5`:** Compute buffer sharing is now auto-enabled for DFlash/DFlash-2 (`LLAMA_SHARE_COMPUTE_BUFFERS=0` disables; stays opt-in for Qwen4 `draft-mtp`).
- **Diagnostics / override toggles:** `GGML_HIP_NO_IMPLICIT_CAUSAL=1` (fall back to dense `f16` `kq_mask`), `GGML_HIP_F16_KV_CHUNK=N` (override `65536`-row `f16` K/V dequant cap; `0` disables), and `LLAMA_ATTN_ROT_DISABLE=1` (opt-in Hadamard KV skip).
- **Tests (all 15 `test-backend-ops` runs OK on `ROCm0`):** `MUL_MAT` (`q3_K` `55/55`, `q4_K` `147/147`, `q5_K` `92/92`, `bf16` `241/241`), `MUL_MAT_FUSION` (`1955/1955`), `MUL_MAT_ID` (`1518/1518`), `ROPE` (`714/714`), `RMS_NORM` (`121/121`), `SET_ROWS` (`212/212`), `ARGMAX` (`10/10`), `GATED_DELTA_NET` (`94/94`), `DSV4_HC_PRE` (`18/18`), `DSV4_HC_POST` (`23/23`), `FLASH_ATTN_EXT` (`q8_0/q8_0` `378/378`, `f16/f16 d=128` `853/853`). `test-qwen4-hip-kernels` passes all fused kernel checks (`2.2e-8`–`3.6e-6`) and QSA sparse FAttn (`2.9e-5`–`1.0e-4`) with the known pre-existing multi-slot hipGraph bucket diff (`7.94e-3`).

Upstream docs: [docs/build.md](docs/build.md) · [tools/server/README.md](tools/server/README.md) · [LICENSE](LICENSE)
