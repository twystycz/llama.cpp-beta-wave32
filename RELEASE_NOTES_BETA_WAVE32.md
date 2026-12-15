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
```

![Status](https://img.shields.io/badge/status-living_beta-orange)
![Arch](https://img.shields.io/badge/AMD-gfx1100_%7C_Wave32-ED1C24)
![Runtime](https://img.shields.io/badge/Windows_11-ROCm_6.4_HIP-0078D6)
![Tests](https://img.shields.io/badge/MUL__MAT__FUSION-1955%2F1955_PASS-brightgreen)

Custom RDNA 3 (`gfx1100`) Wave32 fork of `llama.cpp` tuned for high-throughput MoE inference on a single **24 GB RX 7900 XTX** under Windows HIP. Actively updated as new kernel and pipeline optimizations land.

---

## Performance Snapshot

> **Hardware:** RX 7900 XTX 24 GB · Windows 11 · ROCm 6.4 HIP  
> **Model:** `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf`  
> **Common Flags:** `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ot "per_layer_token_embd=CPU"`

```text
PREFILL (d=0 -> 128K, -b 2048 -ub 2048)
pp2048 d=0   ████████████████████████████████████░░░░  4,532.9 tok/s  (4,556.0 @ -r 3)
pp2048 @ 64K ████████████████████████████░░░░░░░░░░░░  3,521.6 tok/s  (-lm auto, warmed)
pp2048 @128K █████████████████████████░░░░░░░░░░░░░░░  3,124.2 tok/s  (-lm auto, warmed)
pp512  d=0   ██████████████████████████░░░░░░░░░░░░░░  3,207.7 tok/s  (-lm dio -t 8)

DECODE (d=0 & 224K, -lm auto --prio 2 --poll 100)
MTP n=2 █████████████████████████████████████░░░    183.2 tok/s  (-lzm on greedy n=300, 63.5% accept)
Raw tg  ████████████████████████████░░░░░░░░░░░░    140.8 tok/s  (+2.8 vs v0.1)
224K tg ████████████████░░░░░░░░░░░░░░░░░░░░░░░░     81.4 tok/s  (q8_0/q8_0 @ 229,248)
```

| Workload | Flags | Throughput |
| :--- | :--- | ---: |
| **Prefill `pp2048 @ d=0`** | `-p 2048 -n 0 -b 2048 -ub 2048 -lm dio -lzm on -t 8 -r 5` | **`4,532.91 ± 24.77 tok/s`** *(`4,555.96 ± 17.81` `-r 3`)* |
| **Prefill `pp2048 @ 64K / 128K`** | `-p 2048 -n 0 -d 65536 / 131072 -b 2048 -ub 2048 -lm auto` *(warmed)* | **`3,521.6`** (`64K`) / **`3,124.23 ± 33.50 tok/s`** (`128K`) |
| **Prefill `pp512`** | `-p 512 -n 0 -b 2048 -ub 2048 -lm dio -lzm on -t 8 -r 5` | **`3,207.74 ± 46.18 tok/s`** |
| **Raw Decode `tg128`** | `-p 0 -n 128 -b 2048 -ub 2048 -lm auto --prio 2 --poll 100 -r 5` | **`140.79 ± 0.77 tok/s`** *(`140.31 ± 1.23` `-r 3`)* |
| **Long Context `64K`** | `-p 512 -n 32 -d 65536 -b 2048 -ub 2048 -lm auto --prio 2 --poll 100` | **`1,485.04`** / **`102.27 ± 3.13 tok/s`** |
| **Long Context `224K`** | `-p 0 -n 16 -d 229248 -b 2048 -ub 2048 -lm auto --prio 2 --poll 100` | **`81.37 ± 4.62 tok/s`** |
| **Speculative `draft-mtp`** | `-lzm on -ctkd f16 -ctvd f16 -c 8192 --ctx-checkpoints 0 -lm auto --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 --temp 0 --seed 42 --prio 2 --poll 100` (`-n 300`) | **`183.2 tok/s`** (`179.5–183.2`, `63.5%` accept) |
| **Op Verification** | `test-backend-ops -b ROCm0` (`MUL_MAT_FUSION`, `MUL_MAT`, `MUL_MAT_ID`, `GDN`, `HC`, `CONCAT`, `ROPE`, `RMS_NORM`, `SET_ROWS`, `ARGMAX`) | **All `OK`** (`MUL_MAT_ID` `1518/1518`, `FLASH_ATTN_EXT` `0` `hsk=256` fails) |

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
> - **CPU:** `ggml-cpu.dll` is compiled with `-march=native` (AVX2). Older CPUs without AVX2 should build from source.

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
| `-lm auto` vs `-lm dio` | Use `-lm auto` for generation, interactive use, and `>=32K` context; use `-lm dio` only for isolated `d=0` prefill benchmarks |
| `-ctkd f16 -ctvd f16` | Required for MTP stability on HIP (avoid `q4_0` draft KV, which produces NaN probabilities) |
| `-b 2048 -ub 2048` | Sweet spot for 24 GB VRAM / 32 GB RAM hosts (avoid `-ub 4096` on 32 GB RAM) |

---

## Roadmap

| Track | Current (`v0.2`) | Target | Next Focus |
| :--- | :---: | :---: | :--- |
| **Speculative `draft-mtp`** | `183.2 tok/s` *(greedy `-lzm on`)* | **`195–205+ tok/s`** | Optimize `ctx_dft` `Q6_K` `output.weight` & host/device sync gaps |
| **Raw Decode (`tg128`)** | **`140.79 tok/s`** | `145+ tok/s` | Custom multi-op decode graph fusions |
| **Prefill (`pp2048`)** | **`4,532.91 tok/s`** | `4,700–5,000 tok/s` | Remaining prefill kernel & launch bottlenecks (`ple_conv1d`, `CONCAT`) |
| **Long Context (`64K / 128K / 224K`)** | **`3,521.6 / 3,124.2`** (`pp2048`) · **`102.3 / 81.4`** (`tg`) | `90+ tok/s` (`224K tg`) | Cut 128K QSA sinks (`FLASH_ATTN_EXT` `122.6 ms`, `LIGHTNING_INDEXER` `72.1 ms`, `TOP_K`+`TOP_K_MASK` `27.0 ms`) |

> **Beta Notes:** Per-kernel kill switches (`GGML_HIP_NO_*`) are documented in `git log`. Minor greedy output differences vs. upstream may occur on long generations due to fused FP32 reassociation.
