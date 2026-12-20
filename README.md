<div align="center">

![llama.cpp beta-wave32](docs/assets/banner-wave32.svg)

[![Beta Release](https://img.shields.io/badge/release-v0.4--beta--wave32-ef4444?style=flat-square)](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.4-beta-wave32)
[![Target GPU](https://img.shields.io/badge/AMD_RDNA_3-gfx1100_Wave32-f97316?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![ROCm](https://img.shields.io/badge/ROCm-6.4_HIP-0f172a?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square)](LICENSE)

**Custom AMD RDNA 3 (`gfx1100`) Wave32 ROCm/HIP fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (`756aea7`)**, tuned for high-throughput **Qwen4-35B-A3B** (MoE + Gated DeltaNet + QSA) and **Muse Glimmer 1.5 (30B dense)** + **DFlash-2** speculative decoding on a single **RX 7900 XTX (24 GB)** under Windows 11.

</div>

---

## Live Demo — `4,520.1 tok/s` Prefill · `146.9` Raw · `201.2` `draft-mtp`

<div align="center">

![llama-cli 201.2 tok/s draft-mtp and llama-bench 4,520.1 tok/s pp2048 on Windows](docs/assets/demo-wave32-v02.gif)

</div>

*Unedited Windows Terminal capture showing `llama-cli.exe` streaming `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) with `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M` at **`201.2 tok/s`** (`n_max=2`, `-t 8 -tb 16 -lzm on -lm dio --prio 2 --poll 100 --backend-sampling -n 750`), followed by `llama-bench.exe` measuring **`pp2048 = 4,520.09 tok/s`** and **`tg128 = 146.90 tok/s`** (`-t 16 -lm dio`). The `llama-cli` segment uses a short 16-token `-p` prompt (`Prompt: 117.8 t/s` reflects first-token hipGraph/context warmup over 16 tokens; on a `1.66K` prompt with `draft-mtp` + `--backend-sampling`, `llama-cli` measures **`2,391.7 tok/s`** prompt ingestion alongside `184.0 tok/s` generation).*

---

## What's New in `v0.4-beta-wave32` (`93e71ce`)

Same-session back-to-back A/B on RX 7900 XTX (`gfx1100`, `q8_0/q8_0`, `-lm dio --prio 2 --poll 100`) vs `v0.3.1-beta-wave32` (`5e88d8b`):

- **Muse Glimmer 1.5 `tg128`:** `49.37 ± 0.08` → **`51.36 ± 0.03 tok/s`** (**`+4.0%`**).
- **Muse Glimmer 1.5 `pp8` / `pp16`:** `pp8` `315.78` → **`330.47 tok/s`** (**`+4.7%`**, reps 1–4 ~`343.8`) · `pp16` `508.17` → **`553.57 tok/s`** (**`+8.9%`**, reps 1–4 ~`564.5`) · `pp2048` flat at **`~1,134 tok/s`** (`1,133.50 ± 6.30` on `9a801f4`).
- **Muse Glimmer 1.5 DFlash-2 (`n_max=7`, `-n 512`):** Code `+LoRA :1.1` **`34.78 → 33.70 ms/cycle` (`-3.1%`)** (`119.8 → 117.4` quiet `tok/s` due to `4.15 → 3.93 tok/cycle` greedy drift) · Prose **`33.22 → 31.93 ms/cycle` (`-3.9%`)** (`76.9 → 84.2` quiet `tok/s`, `2.54 → 2.69 tok/cycle`).
- **Key `v0.4` fusions:** 4-output shared-`q8_1` `Q+K+V+gate` (`mmvq.cu`, `mmq-few.cu`, `muse-glimmer.cpp`), balanced `mmq-few` `has_gate` warp stagger, fused `FWHT<128>` in `RMS_NORM+MUL+ROPE` (`rope.cu`, `fusion.cu`), and `NT=1` for large `Q3_K`/`Q4_K` `lm_head` (`gridDim.x >= 32768`).
- **Qwen4-35B-A3B (`Q3_K_M`, `93e71ce`):** `pp2048` **`4,545.45 ± 58.32 tok/s`**, `tg128` **`148.02 ± 0.60 tok/s`**, `draft-mtp n_max=1` (`-n 750`, 3 reps) **`195.3 tok/s` mean** (`194.9 / 195.4 / 195.7`).
- **Also included from `v0.3` / `v0.3.1`:** `Q5_K min_ncols=3` (`+9.1%` `draft-mtp n_max=1`), `Q4_K`/`Q5_K` `J=128` MMQ (`+4.3%` Muse `pp2048`), sequential fused dense `Q4_K` `gate+up+SwiGLU` in `mmq-few`, and `BF16 vec128_rdna3` (`+35.8%` `BF16 n=8`).

---

## Performance Overview (`v0.2` vs Stock `756aea7`)

![Verified Benchmarks on RX 7900 XTX](docs/assets/benchmarks-wave32.svg)

| Workload | Configuration | Stock `llama.cpp` (`756aea7`) | `v0.2-beta-wave32` | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **Prefill `pp2048 @ d=0`** | `-p 2048 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | `2,356.87 ± 22.31 tok/s` | **`4,551.04 ± 65.29 tok/s`** | **`1.93×`** |
| **Prefill `pp512 @ d=0`** | `-p 512 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | `1,743.04 ± 76.56 tok/s` | **`2,968.58 ± 146.99 tok/s`** | **`1.70×`** |
| **Prefill `pp2048 @ 64K`** | `-p 2048 -d 65536 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | `1,034.69 ± 4.37 tok/s` | **`3,535.86 ± 20.81 tok/s`** | **`3.42×`** |
| **Prefill `pp2048 @ 128K`** | `-p 2048 -d 131072 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | `647.62 ± 1.35 tok/s` | **`3,148.91 ± 46.62 tok/s`** | **`4.86×`** |
| **Raw Decode `tg128 @ d=0`** | `-p 0 -n 128 -t 16 -lzm on -lm auto/dio --prio 2 --poll 100` | `113.55 ± 1.17 tok/s` | **`148.44 ± 0.80`** / **`148.87 ± 0.20 tok/s`** | **`1.31×`** |
| **Long Context Decode (`64K / 128K / 224K`)** | `-lm dio/auto --prio 2 --poll 100` (`q8_0/q8_0`) | — | **`111.27`** (`64K`) / **`99.25`** (`128K`) / **`81.37 tok/s`** (`224K`) | — |
| **Speculative `draft-mtp` (`n_max=2`)** | `-t 8 -tb 16 --backend-sampling -ctkd f16 -ctvd f16 --prio 2 --poll 100` | `142.5 tok/s` (`-n 300 -lm auto`) | **`189.8`** (`-n 300 -lm auto`) / **`198.5–204.7 tok/s`** (`-n 750 -lm dio`) | **`1.33×–1.44×`** |
| **Combined `1.66K` Prompt + MTP (`llama-cli`)** | `-f prompt_1.66k -t 8 -tb 16 -lm dio --prio 2 --poll 100 --backend-sampling -n 1050` | — | **`2,391.7 tok/s` prompt · `184.0 tok/s` gen** | — |
| **Op Verification** | `test-backend-ops -b ROCm0` (`MUL_MAT_FUSION`, `MUL_MAT`, `MUL_MAT_ID`, `GDN`, `HC`, `CONCAT`, `ROPE`, `RMS_NORM`, `SET_ROWS`, `ARGMAX`) | — | **All `OK`** (`MUL_MAT_ID` `1518/1518`, `FLASH_ATTN_EXT` `0` `hsk=256` fails) | — |

*Tested on Windows 11 · ROCm 6.4 HIP with `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf`, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ot "per_layer_token_embd=CPU"`. For `draft-mtp`, `-n 300 -lm auto` (`189.8 tok/s`) vs `-n 750 -lm dio` (`198.5–204.7 tok/s`) vs `1.66K` prompt `-n 1050` (`184.0 tok/s`) differ by generation length (longer C++ code output amortizes initial thinking/warmup), load mode (`-lm dio` avoids mmap paging), and KV depth.*

---

## Architecture & Key Changes

![Wave32 Architecture Overview](docs/assets/arch-wave32.svg)

| Area | Files | What Changed |
| :--- | :--- | :--- |
| **GDN & HC Fusions** | [gated_delta_net.cu](ggml/src/ggml-cuda/gated_delta_net.cu), [dsv4-hc.cu](ggml/src/ggml-cuda/dsv4-hc.cu), [fusion.cu](ggml/src/ggml-cuda/fusion.cu) | Fused GDN prologue + `norm_gated` epilogue; unlocked 1-CTA shared-load `HC_POST+RMS_NORM+MUL` for prefill (`nt <= 8192`); `#pragma unroll 1` WMMA spill fix in `gated-delta-net-mma.cu`. |
| **MMQ & WMMA Tuning** | [mmq.cu](ggml/src/ggml-cuda/mmq.cu), [mmq-config-rdna3.cuh](ggml/src/ggml-cuda/mmq-config-rdna3.cuh), [ggml-cuda.cu](ggml/src/ggml-cuda/ggml-cuda.cu) | `occ=2` RDNA3 MMQ tiles, `J=64` spill-free cap on `Q4_K`/`Q5_K`, `Q3_K` `gate+up+GLU` fusion, and RDNA3 `BF16` WMMA cublas compute for large-batch `F32` projections (`ne[1] > 32`). |
| **Wave32 Decode & Reduce** | [moe-weighted-reduction.cu](ggml/src/ggml-cuda/moe-weighted-reduction.cu), [rope.cu](ggml/src/ggml-cuda/rope.cu), [set-rows.cu](ggml/src/ggml-cuda/set-rows.cu), [vecdotq.cuh](ggml/src/ggml-cuda/vecdotq.cuh), [mmvq.cu](ggml/src/ggml-cuda/mmvq.cu) | 128-bit `float4` MoE weighted reduction, warp-parallel `Q8_0` quant in `rms_norm_mul_rope` & `k_set_rows_q8_0_warp`, paired `K=512` Wave32 decode, NT cache hints, and `Q6_K` NT `scales_local` OOB fix. |
| **Sampling / MTP** | [argmax.cu](ggml/src/ggml-cuda/argmax.cu), [top-k.cu](ggml/src/ggml-cuda/top-k.cu), [common/speculative.cpp](common/speculative.cpp), [tools/server/server-context.cpp](tools/server/server-context.cpp) | GPU greedy `argmax` fast-path, `top_k(1)` bypass, and deferred MTP verification catch-up. |

---

## Quick Start (RX 7900 XTX · Windows HIP)

### Option A: Prebuilt Windows Binaries
Download `llama-beta-wave32-v0.4-win-gfx1100.zip` (`29.27 MiB`) from the [v0.4-beta-wave32 pre-release](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.4-beta-wave32) (SHA-256: `2FE141314F20223C5DB657B3EF6B064E31F8AEF77ABC9E2DCD2D20914B87798B`).
- Requires **AMD HIP SDK 6.4** runtime (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`.
- `ggml-cpu.dll` targets `-march=native` (AVX2); `ggml-hip.dll` targets `gfx1100` only.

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
  -c 8192 --ctx-checkpoints 0 -b 2048 -ub 2048 -t 8 -tb 16 `
  -lm dio --prio 2 --poll 100 `
  --backend-sampling --spec-type draft-mtp --spec-draft-n-max 1 `
  -p "Explain RDNA 3 Wave32 scheduling:"
```

- **Always set `-tb 16` (`-t 16` in `llama-bench`)** when `per_layer_token_embd=CPU` is enabled; omitting it cuts `pp2048` nearly in half (`4,551` → `2,557 tok/s`).
- **Always use `--prio 2 --poll 100`** on Windows for decode and benchmarks to prevent scheduler/DPM drops into the `110–128 tok/s` range.
- **Use `-lm dio` (or `-lm auto --no-mmap`)** and **omit `-lzm on`** when ingesting large prompts at `>=32K` depth (`-lzm on` + mmap throttles `64K`/`128K` `pp2048` down to `~2,200 tok/s`).
- **Keep `-ctkd f16 -ctvd f16`** for `draft-mtp` (`q4_0` draft KV produces NaN draft probabilities on HIP).
- **Windows `--lora-scaled`:** Omit the drive letter prefix so `C:` does not collide with `:SCALE`:
  ```powershell
  .\llama-cli.exe -m <Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf> -md <dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf> --lora-scaled \path\to\adapter.gguf:1.1 --spec-type draft-dflash2 --spec-draft-n-max 7 -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100 -c 8192 --ctx-checkpoints 0 --jinja
  ```
- **Opt-in env toggles (both off by default):** `LLAMA_SHARE_COMPUTE_BUFFERS=1` (saves VRAM on long-context DFlash-2; off by default to keep Qwen4 `draft-mtp` assert-free) and `LLAMA_ATTN_ROT_DISABLE=1` (skips Hadamard KV rotation for slightly faster raw decode at potential `q8_0` KV quality cost).

---

## Caveats & Roadmap

- **Living Beta:** Actively iterated fork; see [RELEASE_NOTES_BETA_WAVE32.md](RELEASE_NOTES_BETA_WAVE32.md) for full details, `v0.4` back-to-back A/B notes, and runtime toggles.
- **Test Status:** `test-backend-ops -b ROCm0` passes on `MUL_MAT_FUSION`, `MUL_MAT`, `MUL_MAT_ID` (`1518/1518`), `GATED_DELTA_NET`, `DSV4_HC_PRE`, `DSV4_HC_POST`, `CONCAT`, `ROPE`, `RMS_NORM`, `ARGMAX`, and `SET_ROWS`, with `0` `hsk=256` failures in `FLASH_ATTN_EXT`; `test-qwen4-hip-kernels` passes all Qwen4 fused kernel checks (`1e-7`–`3.6e-6`) with an inherited `7.85e-3` tolerance diff on the multi-slot `Q4_K` `nt=16` hipGraph bucket test.
- **Next Targets:** Skip uncropped `248K` `lm_head` on `n_outputs == 0` prefill ubatches in `qwen4exp.cpp` (prevents `4,065 MiB` VRAM spike on multi-ubatch `--backend-sampling --spec-type draft-mtp` prompts `>2K`), `ctx_dft` `Q6_K` `output.weight` / MTP host-sync reduction (`210+ tok/s` MTP), pushing `d=0` `pp2048` toward `4,800–5,000 tok/s`, and cutting `128K` QSA/indexer overhead (`FLASH_ATTN_EXT` `122.6 ms`, `LIGHTNING_INDEXER` `72.1 ms`, `TOP_K` + `TOP_K_MASK` `27.0 ms`).

Upstream documentation: [docs/build.md](docs/build.md) · [tools/server/README.md](tools/server/README.md) · [LICENSE](LICENSE)
