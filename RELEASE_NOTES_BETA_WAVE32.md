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

<div align="center">

![llama-cli 201.2 tok/s draft-mtp and llama-bench 4,520.1 tok/s pp2048 on Windows](https://raw.githubusercontent.com/twystycz/llama.cpp-beta-wave32/beta-wave32/docs/assets/demo-wave32-v02.gif)

</div>

*Unedited Windows Terminal capture: `llama-cli` streaming `draft-mtp` at **`201.2 tok/s`** + `llama-bench` measuring **`pp2048 = 4,520.09 tok/s`** and **`tg128 = 146.90 tok/s`**. The `llama-cli` segment uses a short 16-token `-p` prompt (`Prompt: 117.8 t/s` reflects first-token warmup over 16 tokens; on a `1.66K` prompt with `draft-mtp` + `--backend-sampling`, `llama-cli` measures **`2,391.7 tok/s`** prompt ingestion + `184.0 tok/s` generation).*

---

## Performance Snapshot (`v0.2` vs Stock `756aea7`)

> **Hardware:** AMD Radeon RX 7900 XTX 24 GB · Intel i7-13700K · Windows 11 · ROCm 6.4 HIP  
> **Model:** `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf`  
> **Common Flags:** `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ot "per_layer_token_embd=CPU"`

```text
PREFILL (-b 2048 -ub 2048 -t 16 -lm dio)
pp2048 (d=0)                 █████████████████████████████████████░░░  4,551.0 tok/s  (vs 2,356.9 stock · 1.93x)
pp2048 @ 64K                 ████████████████████████████░░░░░░░░░░░░  3,535.9 tok/s  (vs 1,034.7 stock · 3.42x)
pp2048 @ 128K                █████████████████████████░░░░░░░░░░░░░░░  3,148.9 tok/s  (vs   647.6 stock · 4.86x)
pp512 (d=0)                  ████████████████████████░░░░░░░░░░░░░░░░  2,968.6 tok/s  (vs 1,743.0 stock · 1.70x)

DECODE (--prio 2 --poll 100 · q8_0/q8_0 KV)
MTP n=2 (-lm dio, n=750)     ███████████████████████████████████████░    204.7 tok/s  (vs 142.5 stock · 1.44x)
Raw tg128 (d=0, -lm dio)     █████████████████████████████░░░░░░░░░░░    148.9 tok/s  (vs 113.6 stock · 1.31x)
Deep Context (64K/128K/224K) █████████████████████░░░░░░░░░░░░░░░░░░░    111.3 / 99.3 / 81.4 tok/s
```

| Workload | Flags | Stock (`756aea7`) | `v0.2-beta-wave32` | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **Prefill `pp2048 @ d=0`** | `-p 2048 -n 0 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | `2,356.87 ± 22.31` | **`4,551.04 ± 65.29 tok/s`** | **`1.93×`** |
| **Prefill `pp512 @ d=0`** | `-p 512 -n 0 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | `1,743.04 ± 76.56` | **`2,968.58 ± 146.99 tok/s`** | **`1.70×`** |
| **Prefill `pp2048 @ 64K`** | `-p 2048 -n 0 -d 65536 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | `1,034.69 ± 4.37` | **`3,535.86 ± 20.81 tok/s`** | **`3.42×`** |
| **Prefill `pp2048 @ 128K`** | `-p 2048 -n 0 -d 131072 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | `647.62 ± 1.35` | **`3,148.91 ± 46.62 tok/s`** | **`4.86×`** |
| **Raw Decode `tg128 @ d=0`** | `-p 0 -n 128 -t 16 -lzm on -lm auto/dio --prio 2 --poll 100` | `113.55 ± 1.17` | **`148.44 ± 0.80`** / **`148.87 ± 0.20 tok/s`** | **`1.31×`** |
| **Deep Context Decode (`64K`)** | `-p 0 -n 32 -d 65536 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100` | — | **`111.27 ± 2.41 tok/s`** | — |
| **Deep Context Decode (`128K`)** | `-p 0 -n 32 -d 131072 -b 2048 -ub 2048 -t 16 -lzm on -lm auto --prio 2 --poll 100` | — | **`99.25 ± 2.40 tok/s`** | — |
| **Deep Context Decode (`224K`)** | `-p 0 -n 16 -d 229248 -b 2048 -ub 2048 -lm auto --prio 2 --poll 100` | — | **`81.37 ± 4.62 tok/s`** | — |
| **Speculative `draft-mtp` (`n_max=2`)** | `-t 8 -tb 16 -ctkd f16 -ctvd f16 -c 8192 --ctx-checkpoints 0 --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 --temp 0 --seed 42 --prio 2 --poll 100` | `142.5 tok/s` (`-n 300`) | **`189.8`** (`-n 300 -lm auto`) / **`198.5–204.7 tok/s`** (`-n 750 -lm dio`) | **`1.33×–1.44×`** |
| **Combined `1.66K` Prompt + MTP (`llama-cli`)** | `-f prompt_1.66k -t 8 -tb 16 -lm dio --prio 2 --poll 100 --backend-sampling -n 1050` | — | **`2,391.7 tok/s` prompt · `184.0 tok/s` gen** | — |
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
  -c 8192 --ctx-checkpoints 0 -b 2048 -ub 2048 -t 8 -tb 16 `
  -lm dio --prio 2 --poll 100 `
  --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 `
  -p "Explain RDNA 3 Wave32 scheduling:"
```

### Flag Cheat Sheet

| Flag | Rule |
| :--- | :--- |
| `-t 8 -tb 16` (`-t 16` in `llama-bench`) | Required for CPU-offloaded `per_layer_token_embd` prefill (`4,551` vs `2,557 tok/s` without `-t 16`) |
| `--prio 2 --poll 100` | Prevents Windows WDDM/scheduler drops into the `110–128 tok/s` range |
| `-lm dio` / `--no-mmap` vs `-lzm on` | Omit `-lzm on` and use `-lm dio` (or `-lm auto --no-mmap`) for `>=32K` prompt ingestion; `-lzm on` + mmap drops `64K`/`128K` `pp2048` to `~2,200 tok/s` |
| `-ctkd f16 -ctvd f16` | Required for MTP stability on HIP (avoid `q4_0` draft KV, which produces NaN probabilities) |
| `-b 2048 -ub 2048` | Sweet spot for 24 GB VRAM / 32 GB RAM hosts (avoid `-ub 4096` on 32 GB RAM; in `v0.2`, single-ubatch `--backend-sampling --spec-type draft-mtp` prompts `<=2,048` tokens avoid multi-ubatch `lm_head` VRAM spill) |

---

## Roadmap

| Track | Current (`v0.2`) | Target | Next Focus |
| :--- | :---: | :---: | :--- |
| **Speculative `draft-mtp`** | `189.8–204.7 tok/s` | **`210+ tok/s`** | Skip uncropped `248K` `lm_head` when `n_outputs == 0` in `qwen4exp.cpp`; optimize `ctx_dft` `Q6_K` `output.weight` & sync gaps |
| **Raw Decode (`tg128`)** | **`148.87 tok/s`** | `155+ tok/s` | Custom multi-op decode graph fusions |
| **Prefill (`pp2048 @ d=0`)** | **`4,551.04 tok/s`** | `4,700–5,000 tok/s` | Remaining prefill kernel & launch bottlenecks (`ple_conv1d`, `CONCAT`) |
| **Long Context (`64K / 128K / 224K`)** | **`3,535.9 / 3,148.9`** (`pp2048`) · **`111.3 / 99.3 / 81.4`** (`tg`) | `90+ tok/s` (`224K tg`) | Cut 128K QSA sinks (`FLASH_ATTN_EXT` `122.6 ms`, `LIGHTNING_INDEXER` `72.1 ms`, `TOP_K`+`TOP_K_MASK` `27.0 ms`) |

> **Next Update (`v0.3`):** Switching speculative decoding to **D2Flash + Bucketed HIP graphs**.  
> **Beta Notes:** Per-kernel kill switches (`GGML_HIP_NO_*`) are documented in `git log`. Minor greedy output differences vs. upstream may occur on long generations due to fused FP32 reassociation.
