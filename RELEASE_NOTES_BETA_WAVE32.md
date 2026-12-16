```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ██╗    ██╗  █████╗  ██╗   ██╗ ███████╗ ██████╗  ██████╗
  ██║    ██║ ██╔══██╗ ██║   ██║ ██╔════╝ ╚════██╗ ╚════██╗
  ██║ █╗ ██║ ███████║ ██║   ██║ █████╗    █████╔╝  █████╔╝
  ██║███╗██║ ██╔══██║ ╚██╗ ██╔╝ ██╔══╝    ╚═══██╗ ██╔═══╝
  ╚███╔███╔╝ ██║  ██║  ╚████╔╝  ███████╗ ██████╔╝ ███████╗
   ╚══╝╚══╝  ╚═╝  ╚═╝   ╚═══╝   ╚══════╝ ╚═════╝  ╚══════╝
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  llama.cpp · AMD RDNA 3 (gfx1100) · v0.2-beta-wave32
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

![Status](https://img.shields.io/badge/status-living_beta-orange)
![Arch](https://img.shields.io/badge/AMD-gfx1100_%7C_Wave32-ED1C24)
![Runtime](https://img.shields.io/badge/Windows_11-ROCm_6.4_HIP-0078D6)
![Tests](https://img.shields.io/badge/MUL__MAT__FUSION-1955%2F1955_PASS-brightgreen)

Custom RDNA 3 (`gfx1100`) Wave32 fork of `llama.cpp` (`756aea7`), tuned for high-throughput MoE inference and speculative decoding on a single **24 GB RX 7900 XTX** under Windows 11 ROCm 6.4 HIP.

---

## Performance Snapshot (`v0.2` vs Stock `756aea7`)

> **Hardware:** AMD Radeon RX 7900 XTX 24 GB · Intel i7-13700K · Windows 11 · ROCm 6.4 HIP  
> **Model:** `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf`  
> **Common Flags:** `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ot "per_layer_token_embd=CPU"`

```text
PREFILL (-b 2048 -ub 2048)
pp2048 (d=0, -lm dio)        █████████████████████████████████████░░░  4,556.0 tok/s  (vs 2,356.9 stock · 1.93x)
pp2048 @ 64K (-lm auto)      ████████████████████████████░░░░░░░░░░░░  3,521.6 tok/s  (vs 1,034.7 stock · 3.40x)
pp2048 @ 128K (-lm auto)     █████████████████████████░░░░░░░░░░░░░░░  3,124.2 tok/s  (vs   647.6 stock · 4.82x)
pp512 (d=0, -lm dio)         ██████████████████████████░░░░░░░░░░░░░░  3,207.7 tok/s  (vs 1,743.0 stock · 1.84x)

DECODE (--prio 2 --poll 100 · q8_0/q8_0 KV)
MTP n=2 (-lm dio, n=750)     ███████████████████████████████████████░    198.8 tok/s  (vs 142.5 stock · 1.40x)
Raw tg128 (d=0, -lm auto)    ████████████████████████████░░░░░░░░░░░░    140.3 tok/s  (vs 113.6 stock · 1.24x)
Deep Context (64K / 224K)    █████████████████████░░░░░░░░░░░░░░░░░░░    108.4 / 81.4 tok/s
```

| Workload | Flags | Stock (`756aea7`) | `v0.2-beta-wave32` | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **Prefill `pp2048 @ d=0`** | `-p 2048 -n 0 -b 2048 -ub 2048 -lm dio --prio 2 --poll 100` | `2,356.87 ± 22.31` | **`4,555.96 ± 17.81 tok/s`** | **`1.93×`** |
| **Prefill `pp512 @ d=0`** | `-p 512 -n 0 -b 2048 -ub 2048 -lm dio --prio 2 --poll 100` | `1,743.04 ± 76.56` | **`3,207.74 ± 46.18 tok/s`** | **`1.84×`** |
| **Prefill `pp2048 @ 64K`** | `-p 2048 -n 0 -d 65536 -b 2048 -ub 2048 -lm auto` *(warmed)* | `1,034.69 ± 4.37` | **`3,521.63 tok/s`** | **`3.40×`** |
| **Prefill `pp2048 @ 128K`** | `-p 2048 -n 0 -d 131072 -b 2048 -ub 2048 -lm auto` *(warmed)* | `647.62 ± 1.35` | **`3,124.23 ± 33.50 tok/s`** | **`4.82×`** |
| **Raw Decode `tg128 @ d=0`** | `-p 0 -n 128 -lm auto --prio 2 --poll 100` | `113.55 ± 1.17` | **`140.31 ± 1.23 tok/s`** | **`1.24×`** |
| **Deep Context Decode (`64K`)** | `-n 32 -d 65536 -b 2048 -ub 2048 -lm auto --prio 2 --poll 100` | — | **`108.36 ± 3.46 tok/s`** | — |
| **Deep Context Decode (`224K`)** | `-p 0 -n 16 -d 229248 -b 2048 -ub 2048 -lm auto --prio 2 --poll 100` | — | **`81.37 ± 4.62 tok/s`** | — |
| **Speculative `draft-mtp` (`n_max=2`)** | `-lzm on -ctkd f16 -ctvd f16 -c 8192 --ctx-checkpoints 0 --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 --temp 0 --seed 42 --prio 2 --poll 100` | `142.5 tok/s` (`-n 300`) | **`177.1`** (`-n 300 -lm auto`) / **`198.8 tok/s`** (`-n 750 -lm dio`) | **`1.24×–1.40×`** |
| **Op Verification** | `test-backend-ops -b ROCm0` (`MUL_MAT_FUSION`, `MUL_MAT`, `MUL_MAT_ID`, `GDN`, `HC`, `CONCAT`, `ROPE`, `RMS_NORM`, `SET_ROWS`, `ARGMAX`) | — | **All `OK`** (`MUL_MAT_ID` `1518/1518`, `FLASH_ATTN_EXT` `0` `hsk=256` fails) | — |

---

## Key Optimizations

| Optimization | Files | Impact |
| :--- | :--- | :--- |
| **1-CTA Prefill `HC_POST+RMS_NORM` & GDN Fusion** | `fusion.cu`, `dsv4-hc.cu`, `gated_delta_net.cu` | Relaxed `residual->ne[2] <= 8192` for 1-CTA `HC_POST+RMS_NORM+MUL` and fused GDN prologue + `norm_gated` epilogue |
| **RDNA 3 MMQ & BF16 WMMA Tuning** | `mmq.cu`, `mmq-config-rdna3.cuh`, `ggml-cuda.cu` | Raised MMQ `occ=2`, capped `Q4_K`/`Q5_K` `J <= 64` (0 spills), and enabled BF16 WMMA compute for `F32` cublas (`ne[1] > 32`) |
| **Vectorized MoE Reduce & Warp `Q8_0` Quant** | `moe-weighted-reduction.cu`, `rope.cu`, `set-rows.cu` | Added `float4` MoE weighted reduction (`-45%` op time) and warp-parallel `Q8_0` quant in `rms_norm_mul_rope` & `set-rows` |
| **GDN WMMA Spill Fix & Q6_K NT Fix** | `gated-delta-net-mma.cu`, `vecdotq.cuh` | `#pragma unroll 1` eliminates 266-VGPR GDN spill; fixed `scales_local[8]` in `vec_dot_q6_K_q8_1_nt` (`1518/1518` `MUL_MAT_ID`) |
| **Q3_K MMQ Fusion, K=512 Decode & Sampling** | `mmq.cuh`, `mmvq.cu`, `argmax.cu`, `speculative.cpp` | Fused `Q3_K` `gate+up+GLU` MMQ, paired `K=512` decode, 2-stage GPU argmax, `top_k(1)` bypass, and deferred MTP verify |

---

## Quick Start & Windows Binaries

Prebuilt binaries are attached as **`llama-beta-wave32-win-gfx1100.zip`** (`llama-cli`, `llama-bench`, `llama-server`, `llama-quantize`, and core DLLs).
- **SHA-256:** `AC5B37900C5A06DBF383D206106A46D924FF522EB463160E9105C6FD77B3BB72`

> **Requirements:**
> - **GPU:** `gfx1100` (RX 7900 series) with **AMD HIP SDK 6.4** runtime (`hipblas.dll`, `amdhip64_6.dll`) on `PATH` *(not bundled)*.
> - **CPU:** `ggml-cpu.dll` targets `-march=native` (AVX2). Older CPUs without AVX2 should build from source.

### Recommended Launch (`draft-mtp`)

```powershell
.\llama-cli.exe `
  -m <Qwen4-35B-A3B-Heretic-Q3_K_M.gguf> `
  -md <mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf> `
  -ot "per_layer_token_embd=CPU" -ngl 99 -ngld 99 `
  -fa 1 -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 `
  -c 8192 --ctx-checkpoints 0 -b 2048 -ub 2048 `
  -lzm on -lm auto --prio 2 --poll 100 `
  --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 `
  -p "Explain RDNA 3 Wave32 scheduling:"
```

### Flag Cheat Sheet

| Flag | Rule |
| :--- | :--- |
| `--prio 2 --poll 100` | Prevents Windows WDDM/scheduler drops into the `110–128 tok/s` range |
| `-lm auto` vs `-lm dio` | Use `-lm auto` for interactive chat and `>=32K` context; use `-lm dio` for isolated `d=0` prefill benchmarks or short-context `draft-mtp` |
| `-ctkd f16 -ctvd f16` | Required for MTP stability on HIP (avoid `q4_0` draft KV, which produces NaN probabilities) |
| `-b 2048 -ub 2048` | Sweet spot for 24 GB VRAM / 32 GB RAM hosts (avoid `-ub 4096` on 32 GB RAM) |

---

## Roadmap

| Track | Current (`v0.2`) | Target | Next Focus |
| :--- | :---: | :---: | :--- |
| **Speculative `draft-mtp`** | `177.1–198.8 tok/s` | **`205+ tok/s`** | Optimize `ctx_dft` `Q6_K` `output.weight` & host/device sync gaps |
| **Raw Decode (`tg128`)** | **`140.31 tok/s`** | `145+ tok/s` | Custom multi-op decode graph fusions |
| **Prefill (`pp2048 @ d=0`)** | **`4,555.96 tok/s`** | `4,700–5,000 tok/s` | Remaining prefill kernel & launch bottlenecks (`ple_conv1d`, `CONCAT`) |
| **Long Context (`64K / 128K / 224K`)** | **`3,521.6 / 3,124.2`** (`pp2048`) · **`108.4 / 81.4`** (`tg`) | `90+ tok/s` (`224K tg`) | Cut 128K QSA sinks (`FLASH_ATTN_EXT` `122.6 ms`, `LIGHTNING_INDEXER` `72.1 ms`, `TOP_K`+`TOP_K_MASK` `27.0 ms`) |

> **Beta Notes:** Per-kernel kill switches (`GGML_HIP_NO_*`) are documented in `git log`. Minor greedy output differences vs. upstream may occur on long generations due to fused FP32 reassociation.
