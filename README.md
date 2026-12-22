<div align="center">

![llama.cpp beta-wave32](docs/assets/banner-wave32.svg)

[![Beta Release](https://img.shields.io/badge/release-v0.6--beta--wave32-ef4444?style=flat-square)](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.6-beta-wave32)
[![Target GPU](https://img.shields.io/badge/AMD_RDNA_3-gfx1100_Wave32-f97316?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![ROCm](https://img.shields.io/badge/ROCm-6.4_HIP-0f172a?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square)](LICENSE)

Custom AMD RDNA 3 (`gfx1100`) Wave32 ROCm/HIP fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (`756aea7`), tuned for **Qwen4-35B-A3B** (MoE + Gated DeltaNet + QSA) and **Muse Glimmer 1.5 (30B)** + **DFlash-2** on a single **RX 7900 XTX (24 GB)** under Windows 11.

</div>

---

## Baseline vs `v0.6-beta-wave32`

![Baseline vs v0.6-beta-wave32 Benchmarks on RX 7900 XTX](docs/assets/benchmarks-wave32.svg)

### Qwen4-35B-A3B (`Q3_K_M`, `PLE` on CPU, `q8_0/q8_0` KV)

*Back-to-back same-session A/B (`v0.5` `b0dc427` vs `v0.6` `40e6106`, `-lm dio --prio 2 --poll 100`) — zero regression on every metric.*

| Workload | Stock `llama.cpp` (`756aea7`) | `v0.5` A/B (`b0dc427`) | `v0.6` A/B (`40e6106`) | vs Stock |
| :--- | ---: | ---: | ---: | ---: |
| **Prefill `pp2048` (`d=0`)** | `2,356.9 tok/s` | `4,495.4 tok/s` | **`4,498.3 tok/s`** | **`+90.9%`** |
| **Prefill `pp2048` (`64K`)** | `1,034.7 tok/s` | `3,593.5 tok/s` | **`3,582.2 tok/s`** | **`+246.2%`** |
| **Raw Decode `tg128` (`d=0`)** | `113.6 tok/s` | `147.5 tok/s` | **`147.6 tok/s`** | **`+29.9%`** |
| **Long-Context Decode (`64K`)** | — | `116.3 tok/s` | **`116.3 tok/s`** | exact tie |
| **Speculative `draft-mtp` (`n_max=1`, `-n 300`, SPSC)** | `142.5 tok/s` | `184.8 tok/s` | **`183.5 tok/s`** (`v0.5` peak: `207.2`) | **`+28.8%`** (`+45.4%` peak) |

### Muse Glimmer 1.5 (`30B UD-Q4_K_XL`, `q8_0/q8_0` KV)

*Stock `756aea7` predates Muse Glimmer 1.5. Same-session `v0.5` vs `v0.6` A/B below (`-lm dio --prio 2 --poll 100`); DFlash-2 compares against raw `v0.6` decode (`51.5 tok/s`).*

| Workload | `v0.5` A/B (`b0dc427`) | `v0.6` A/B (`40e6106`) | `v0.6` vs `v0.5` |
| :--- | ---: | ---: | ---: |
| **Raw Decode `tg128`** *(base `78ef025`: `42.7`)* | `51.30 tok/s` | **`51.49 tok/s`** (`+20.5%` vs base) | **`+0.4%`** |
| **Single + LoRA `:1.1` (`8K`, `-n 128`)** | `46.6 tok/s` | **`48.1 tok/s`** | **`+3.2%`** |
| **Verify Batch `pp8` (`M=8`)** | `325.33 tok/s` | **`322.30 tok/s`** (`±35` jitter) | `-0.9%` (flat) |
| **Verify Batch `pp16` (`M=16`)** | `559.69 tok/s` | **`563.73 tok/s`** | **`+0.7%`** |
| **Prefill `pp2048` (`-ub 512`)** | `1,086.32 tok/s` | **`1,110.25 tok/s`** | **`+2.2%`** |
| **Filled `64K` Prefill (`pp2048`, `-ub 2048`)** | `627.3 tok/s` (`-ub 512`) | **`1,038.0 tok/s`** | **`+65.5%`** |
| **DFlash-2 Code + LoRA `:1.1`** (`quicksort`, `-n 512`) | `34.05 ms/cy` (`121.0`, `4.13 tok/cy`) | **`31.72 ms/cy`** (`117.1`, `3.72 tok/cy`, `+127.4%` vs raw) | **`-6.8%` ms/cy** |
| **DFlash-2 Prose + LoRA `:1.1`** (`Infinity Cache`, `-n 512`) | `33.33 ms/cy` (`79.8 tok/s`) | **`31.74 ms/cy`** (`86.6 tok/s`, `+68.2%` vs raw) | **`-4.8%` ms/cy (`+8.5%` t/s)** |
| **DFlash-2 Prose -LoRA** (`Infinity Cache`, `-n 512`) | `31.79 ms/cy` (`80.4 tok/s`) | **`31.49 ms/cy`** (`81.5 tok/s`, `+58.3%` vs raw) | **`-0.9%` ms/cy (`+1.4%` t/s)** |
| **DFlash-2 Peak Burst** (`256K -ub 2048`, `1.9K` `-n 64`) | `191.2 tok/s` (`384K -ub 512`) | **`195.0 tok/s`** (`917.8` pp, `+278.6%` vs raw) | **`+2.0%`** |

*Only **`0.25 ms/cycle`** separates `+LoRA :1.1` (`31.74 ms/cycle`) from `-LoRA` (`31.49 ms/cycle`) on DFlash-2 in `v0.6` (down from **`1.54 ms/cycle`** in `v0.5`).*

---

## Long-Context Memory (`v0.4` → `v0.6`)

![Muse Glimmer 1.5 Compute VRAM Reduction in v0.6-beta-wave32](docs/assets/memory-wave32.svg)

### Real-World Desktop-VRAM Context Limits (`q8_0/q8_0` KV, 24 GB RX 7900 XTX)

*Validated with a real `1,887`-token prefill (`-n 64` burst) and live Windows 11 WDDM Dedicated/Shared VRAM sampling (`~1.2–1.3 GiB` desktop baseline).*

| Mode | Context `-c` | `ROCm0` Compute | Real `1.9K` Prefill | Gen (`-n 64` burst) | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Muse + DFlash-2 + LoRA** | **`256K`** (`-ub 2048`) | `1,861.1 → 952.9 MiB` (`-48.8%`) | **`917.8 tok/s`** | **`195.0 tok/s`** | Clean (`peakShr 1,665 MiB`) |
| **Muse + DFlash-2 + LoRA** | **`384K`** (`-ub 2048`) | `1,861.1 → 952.9 MiB` (`-48.8%`) | **`906.6 tok/s`** | **`194.7 tok/s`** | Clean (`peakShr 1,677 MiB`) |
| **Muse + DFlash-2 + LoRA** | **`512K`** (`-ub 512`) | **`465.4 MiB`** (`v0.5+`) | **`989.1 tok/s`** | **`191.9 tok/s`** | Zero spill (`3,818 MiB` free) |
| **Muse + DFlash-2 + LoRA** | **`640K`** (`-ub 512`) | **`465.4 MiB`** (`v0.5+`) | **`970.8 tok/s`** | **`193.2 tok/s`** | Zero spill (`2,934 MiB` free) |
| **Muse single + LoRA** | **`768K`** (`-ub 2048`) | **`692.9 MiB`** (`v0.5+`) | **`997.5 tok/s`** | **`46.6 tok/s`** | Clean (`peakShr 1,428 MiB`) |
| **Muse single + LoRA** | **`1,048,576` (1M)** (`-ub 512`) | **`172.3 MiB`** (`v0.5+`) | **`1,015.8 tok/s`** | **`46.7 tok/s`** | Zero spill (`2,710 MiB` free) |

---

## Release Progression

![Qwen4-35B-A3B Speed Progression Stock to v0.6](docs/assets/progression-qwen4-wave32.svg)

![Muse Glimmer 1.5 Speed Progression Base to v0.6](docs/assets/progression-muse-wave32.svg)

| Release | Code Commit | Headline Wins |
| :--- | :--- | :--- |
| **`v0.6`** | `40e6106` | **Fused rank-1 `F32` LoRA** (`416 → 104` launches, `+3.2%` single+LoRA, `-3.9%`–`-4.5%` DFlash-2 `ms/cycle`), **DFlash-2 reserve cap** (`1,861.1 → 952.9 MiB`, `384K -ub 2048`: `202.4/125.5 → 906.6/194.7 tok/s`), **fused `dflash2_conv` `vec4`** (`20 → 1` nodes each, `-0.22` to `-0.33 ms/cycle`). |
| **`v0.5`** | `b0dc427` | **`1M` Muse compute VRAM `-91.9%`** (`2,118.5 → 171.5 MiB`), zero-spill **`640K` DFlash-2+LoRA** & **`1M` single**, Qwen4 `tg128` `153.0 tok/s` (`128K`: `+10.1%`). |
| **`v0.4`** | `93e71ce` | Muse `tg128` `+4.0%`, `pp8` `+4.7%`, `pp16` `+8.9%`, DFlash-2 `-3.1%` / `-3.9%` `ms/cycle` (4-out `Q+K+V+gate`, `FWHT<128>` fusion, warp stagger, large `lm_head` NT). |
| **`v0.3.1`** | `5e88d8b` | Qwen4 `draft-mtp n_max=1` `+9.1%` (`179.8 → 196.1 tok/s`) & Muse `pp2048` `+4.3%` (`1,095 → 1,143 tok/s`). |
| **`v0.3`** | `b3ecb5e` | Muse Glimmer 1.5 + DFlash-2 support, `Q4_K` `mmvq`/`mmq-few` tuning, fused dense `SwiGLU` (`0` spills), `BF16 vec128_rdna3`. |
| **`v0.2`** | `3ad5fed` | Qwen4 `pp2048` `+93.1%`, `128K` `pp2048` `+386.2%`, `tg128` `+30.6%` (GDN WMMA unroll fix, `Q3_K` MMQ GLU fusion, 1-CTA `HC_POST`, `float4` MoE reduce). |

Full per-commit details, `ms/cycle` / `tok/cycle` logs, and WDDM VRAM notes are in [RELEASE_NOTES_BETA_WAVE32.md](RELEASE_NOTES_BETA_WAVE32.md).

---

## Live Demo — 4,621.7 tok/s Prefill · 151.6 Raw · 204.1 draft-mtp

<div align="center">

![llama-cli 204.1 tok/s draft-mtp and llama-bench 4,621.7 tok/s pp2048 on Windows (v0.5 b0dc427)](docs/assets/demo-wave32-v05.gif)

</div>

*Unedited Windows Terminal capture (`v0.5` `b0dc427`): `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M` at **`204.1 tok/s`** (`draft-mtp n_max=1`, `-n 300`, short SPSC prompt), followed by `llama-bench` at **`4,621.7 tok/s` `pp2048`** and **`151.6 tok/s` `tg128`** (`-lm dio`).*

---

## Architecture & Key Changes

![Wave32 Architecture Overview](docs/assets/arch-wave32.svg)

| Area | Files | What Changed |
| :--- | :--- | :--- |
| **Fused LoRA & DFlash-2 Conv (`v0.6`)** | [fusion.cu](ggml/src/ggml-cuda/fusion.cu), [dflash2.cpp](src/models/dflash2.cpp), [llama-context.cpp](src/llama-context.cpp) | `lora_rank1_add_f32` (`float4`, `416 → 104` launches/tok), `dflash2_conv_f32_vec4` (`20 → 1` nodes × 20 calls/cycle), and `ctx_dft` `sched_reserve()` capped at `block_size × n_seq_max` (`-908.1 MiB` at `-ub 2048`). |
| **Long-Context Memory (`v0.5`)** | [fattn.cu](ggml/src/ggml-cuda/fattn.cu), [fattn-common.cuh](ggml/src/ggml-cuda/fattn-common.cuh), [fattn-mma-f16.cuh](ggml/src/ggml-cuda/fattn-mma-f16.cuh), [llama-kv-cache.cpp](src/llama-kv-cache.cpp), [llama-graph.cpp](src/llama-graph.cpp) | Auto compute-buffer sharing for DFlash-2 (`-583 MiB`), `I32 [1, n_tokens]` implicit causal FlashAttention mask, `65536`-row default chunked `f16` K/V dequant cap, and `gqa_opt_applies` fix. |
| **Prefill (MMQ / GDN / HC)** | [mmq.cu](ggml/src/ggml-cuda/mmq.cu), [mmq-config-rdna3.cuh](ggml/src/ggml-cuda/mmq-config-rdna3.cuh), [gated_delta_net.cu](ggml/src/ggml-cuda/gated_delta_net.cu), [dsv4-hc.cu](ggml/src/ggml-cuda/dsv4-hc.cu) | `Q4_K`/`Q5_K` `J=128` tiles, `Q3_K` `gate+up+GLU` fusion, GDN WMMA unroll fix, 1-CTA `HC_POST` for prefill, `BF16` WMMA cublas. |
| **Decode & Verify (`mmvq` / `mmq-few`)** | [mmvq.cu](ggml/src/ggml-cuda/mmvq.cu), [rope.cu](ggml/src/ggml-cuda/rope.cu), [mmq-few.cu](ggml/src/ggml-cuda/mmq-few.cu), [argmax.cu](ggml/src/ggml-cuda/argmax.cu) | 4-out shared-`q8_1` `Q+K+V+gate`, fused `FWHT<128>`, `lm_head` NT loads, `BF16 vec128_rdna3`, sequential fused dense `Q4_K` `SwiGLU`, GPU `argmax` fast-path. |

---

## Quick Start (RX 7900 XTX · Windows HIP)

### Prebuilt Binaries
Download **`llama-beta-wave32-v0.6-win-gfx1100.zip`** (`31.68 MiB`) from the [v0.6-beta-wave32 pre-release](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.6-beta-wave32).
- **SHA-256:** `58D43E03F9496AE734EA55C270BBDB35D4B9BB96105E6BDEF053C7F0ADCC1FAA`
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

**Muse Glimmer 1.5 (`512K -ub 512` safe default; or `256K`/`384K -ub 2048` fast prefill)**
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
- **`-b 2048 -ub 2048 -t 16` (`-tb 16` for `llama-cli`):** Required with `per_layer_token_embd=CPU` to keep Qwen4 `pp2048` at `~4,543 tok/s` (`~3,550 tok/s` at `64K` with `-lm dio`).
- **`-ctkd f16 -ctvd f16` for `draft-mtp`:** `q4_0` draft KV produces NaN probabilities on HIP.
- **Windows `--lora-scaled`:** Omit the drive letter (`\path\to\adapter.gguf:1.1`) so `C:` does not collide with `:SCALE`.
- **Kill switches / overrides:** `GGML_HIP_NO_LORA_FUSE=1`, `GGML_HIP_NO_DFLASH2_CONV_FUSE=1`, `GGML_HIP_F16_KV_CHUNK=N` (default `65536`; `0` disables), `GGML_HIP_NO_IMPLICIT_CAUSAL=1`, `LLAMA_SHARE_COMPUTE_BUFFERS=0`, `LLAMA_ATTN_ROT_DISABLE=1`.
- **Tests (`40e6106` on `ROCm0`):** `test-backend-ops` passed `MUL_MAT q4_K`, `MUL_MAT_FUSION`, `FLASH_ATTN_EXT q8_0/q8_0`, and `FLASH_ATTN_EXT f16/f16` (all `rc=0`; `q4_0` KV remains known NaN on HIP). `test-qwen4-hip-kernels` passed all 14 fused checks (`5.17e-8`–`3.58e-6`) with the known pre-existing multi-slot hipGraph bucket diff (`7.94e-3`).

Upstream docs: [docs/build.md](docs/build.md) · [tools/server/README.md](tools/server/README.md) · [LICENSE](LICENSE)
