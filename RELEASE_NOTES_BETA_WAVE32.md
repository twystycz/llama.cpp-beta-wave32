```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ██╗    ██╗  █████╗  ██╗   ██╗ ███████╗ ██████╗  ██████╗
  ██║    ██║ ██╔══██╗ ██║   ██║ ██╔════╝ ╚════██╗ ╚════██╗
  ██║ █╗ ██║ ███████║ ██║   ██║ █████╗    █████╔╝  █████╔╝
  ██║███╗██║ ██╔══██║ ╚██╗ ██╔╝ ██╔══╝    ╚═══██╗ ██╔═══╝
  ╚███╔███╔╝ ██║  ██║  ╚████╔╝  ███████╗ ██████╔╝ ███████╗
   ╚══╝╚══╝  ╚═╝  ╚═╝   ╚═══╝   ╚══════╝ ╚═════╝  ╚══════╝
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  llama.cpp · AMD RDNA 3 (gfx1100) · v0.1-beta-wave32 · f2f7446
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
PREFILL (d=0, -lm dio)
pp2048  ████████████████████████████████████░░░░  4,487.7 tok/s  (goal: 5,000)
pp512   █████████████████████████░░░░░░░░░░░░░░░  3,186.9 tok/s

DECODE (d=0, -lm auto --prio 2 --poll 100)
MTP n=2 █████████████████████████████████████░░░    183.2 tok/s  (goal: 200+)
Raw tg  ████████████████████████████░░░░░░░░░░░░    138.0 tok/s  (goal: 140+)
```

| Workload | Flags | Throughput |
| :--- | :--- | ---: |
| **Prefill `pp2048`** | `-p 2048 -n 0 -b 2048 -ub 2048 -lm dio -lzm on -r 5` | **`4,487.68 ± 23.64 tok/s`** |
| **Prefill `pp512`** | `-p 512 -n 0 -b 2048 -ub 2048 -lm dio -lzm on -r 5` | **`3,186.90 ± 59.79 tok/s`** |
| **Raw Decode `tg128`** | `-p 0 -n 128 -b 2048 -ub 2048 -lm auto --prio 2 --poll 100 -r 5` | **`137.96 ± 0.53 tok/s`** |
| **Speculative `draft-mtp`** | `-ctkd f16 -ctvd f16 -c 8192 --ctx-checkpoints 0 -lm auto --backend-sampling --spec-type draft-mtp --spec-draft-n-max 2 --prio 2 --poll 100` (`-n 300`) | **`183.2 tok/s`** |
| **Op Verification** | `test-backend-ops test -o MUL_MAT_FUSION` | **`1955 / 1955` PASS** |

---

## Key Optimizations

| Optimization | Files | Impact |
| :--- | :--- | :--- |
| **GDN WMMA Spill Fix** | `gated-delta-net-mma.cu` | `#pragma unroll 1` in `product<K>` eliminates 266-VGPR register spills during chunked prefill |
| **Q3_K MMQ `gate+up+GLU` Fusion** | `mmq.cuh`, `mmq-load-tiles.cuh`, `fusion.cu` | Fuses `MUL_MAT` / `MUL_MAT_ID` gate, up, and SwiGLU inside AMD WMMA prompt processing |
| **Paired-Row `K=512` Wave32** | `mmvq.cu` | Eliminates 50% idle half-warp lanes on MoE down projections and multi-token verify batches |
| **2-Stage Argmax & Deferred MTP** | `argmax.cu`, `top-k.cu`, `speculative.cpp`, `server-context.cpp` | Parallel `argmax_f32` (`ne00 >= 32768`), direct `top_k(1)` bypass, and deferred MTP verify catch-up |
| **RDNA 3 Vector & Cache Tuning** | `mmvf.cu`, `mmvq.cu`, `vecdotq.cuh` | 128-bit (`uint4`) BF16 decode loads, `small_k` tiling, and Infinity Cache (`SLC`) NT load tuning |

---

## Quick Start & Windows Binaries

Prebuilt binaries are attached as **`llama-beta-wave32-win-gfx1100.zip`** (`llama-cli`, `llama-bench`, `llama-server`, `llama-quantize`, and core DLLs).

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
  -lm auto --prio 2 --poll 100 `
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

| Track | Current (`v0.1`) | Target | Next Focus |
| :--- | :---: | :---: | :--- |
| **Speculative `draft-mtp`** | `183.2 tok/s` | **`200+ tok/s`** | Optimize `ctx_dft` `Q6_K` `output.weight` & host/device sync gaps |
| **Raw Decode (`tg128`)** | `137.96 tok/s` | **`140+ tok/s`** | Custom multi-op decode graph fusions |
| **Prefill (`pp2048`)** | `4,487.7 tok/s` | **`4,500–5,000 tok/s`** | Remaining prefill kernel & launch bottlenecks |
| **Long Context** | — | **`64K / 224K`** | Full `-lm auto` `q8_0/q8_0` throughput & stability pass |

> **Beta Notes:** Per-kernel kill switches (`GGML_HIP_NO_*`) are documented in `git log`. Minor greedy output differences vs. upstream may occur on long generations due to fused FP32 reassociation.
