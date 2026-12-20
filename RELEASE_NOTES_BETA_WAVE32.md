Targeted RDNA 3 (`gfx1100`) Wave32 fusions and scheduling wins for **Muse Glimmer 1.5 (30B, `UD-Q4_K_XL`)**, while preserving **Qwen4-35B-A3B (`Q3_K_M`)** throughput.

*Code commit: `93e71ce` (identical source tree to pre-rewrite `61de689`, which appears in `--version`). Tag `v0.4-beta-wave32` points to docs commit `6aea2be`.*

## Benchmarks

### Muse Glimmer 1.5 (`UD-Q4_K_XL`, `q8_0/q8_0`, `-lm dio --prio 2 --poll 100`)

| Test | `v0.3.1` (`5e88d8b`) | `v0.4` (`93e71ce`) | Delta |
| :--- | ---: | ---: | ---: |
| **`tg128`** (`-r 5`) | `49.37 ± 0.08 tok/s` | **`51.36 ± 0.03 tok/s`** | **`+4.03%`** |
| **`pp8`** *(reps 1–4 `~343.8`)* | `315.78 ± 19.94 tok/s` | **`330.47 ± 20.76 tok/s`** | **`+4.65%`** |
| **`pp16`** *(reps 1–4 `~564.5`)* | `508.17 ± 25.49 tok/s` | **`553.57 ± 30.74 tok/s`** | **`+8.93%`** |
| **`pp2048`** *(flat; `9a801f4`)* | `1,142.63 ± 15.16 tok/s` | **`1,133.50 ± 6.30 tok/s`** | flat (`-0.8%`) |

### Muse Glimmer 1.5 DFlash-2 (`n_max=7`, `--jinja -st --temp 0 --seed 0 -n 512`)

| Workload | `v0.3.1` (`ms/cycle` · `tok/cycle` · quiet) | `v0.4` (`ms/cycle` · `tok/cycle` · quiet) | Cycle Delta |
| :--- | :--- | :--- | ---: |
| **Code + LoRA `:1.1`** (`quicksort`) | `34.78 ms` · `4.15` · `119.8 tok/s` | **`33.70 ms`** · `3.93` · `117.4 tok/s` | **`-3.11%`** |
| **Prose** (`Infinity Cache`) | `33.22 ms` · `2.54` · `76.9 tok/s` | **`31.93 ms`** · `2.69` · **`84.2 tok/s`** | **`-3.88%`** |

*`tok/cycle` (`1 + accepted_drafts`) and `ms/cycle` come from separate `--verbose` runs. On Code + LoRA, the small quiet `tok/s` shift (`119.8 → 117.4`) reflects greedy `--temp 0` acceptance drift (`4.15 → 3.93 tok/cycle`), not slower execution.*

### Qwen4-35B-A3B (`Q3_K_M`, `PLE` on CPU, `93e71ce`)

| Test | Throughput |
| :--- | ---: |
| **`pp2048`** (`-lm dio -r 3`) | **`4,545.45 ± 58.32 tok/s`** |
| **`tg128`** (`-lm auto -r 3`) | **`148.02 ± 0.60 tok/s`** |
| **`draft-mtp` `n_max=1`** (`-n 750`, 3 reps) | **`195.3 tok/s`** (`194.9 / 195.4 / 195.7`) |

### Max Context Limits on Muse Glimmer 1.5 (`q8_0/q8_0` KV, 24 GB RX 7900 XTX)

| Mode | Max Full-Speed `-c` | Key Flags | VRAM / Decode |
| :--- | ---: | :--- | :--- |
| **Single model** | **`1,048,576` (1M MAX)** | `-ub 512` | `848 MiB` free · `49.0 tok/s` (`~6.74 MiB/1K` KV) |
| **Single model** | **`786,432` (768K)** | `-ub 2048` | `576 MiB` free · `49.4 tok/s` |
| **With DFlash-2** | **`393,216` (384K)** | default (`-ub 2048`) | `901 MiB` free · `71.5 tok/s` |
| **With DFlash-2** | **`655,360` (640K)** | `LLAMA_SHARE_COMPUTE_BUFFERS=1 -ub 512` | `2,257 MiB` free · `67.9 tok/s` (`512K`: `71.3 tok/s`) |

*Verification (all 13 `test-backend-ops` suites `rc=0` on `ROCm0`): `MUL_MAT` (`q3_K` `55/55`, `q4_K` `147/147`, `q5_K` `92/92`, `bf16` `241/241`), `MUL_MAT_FUSION` (`1955/1955`), `MUL_MAT_ID` (`1518/1518`), `ROPE` (`714/714`), `RMS_NORM` (`121/121`), `SET_ROWS` (`212/212`), `ARGMAX` (`10/10`), `GATED_DELTA_NET` (`94/94`), `DSV4_HC_PRE` (`18/18`), `DSV4_HC_POST` (`23/23`). `test-qwen4-hip-kernels` passes all fused kernel checks (`2.1e-8`–`3.6e-6`) with the known pre-existing multi-slot hipGraph bucket diff (`7.94e-3`).*

## Key Changes

- **`32ee257`** — Balanced `mmq-few` `has_gate` warp stagger (`max 8 → 7` units) and fused shared-`q8_1` `Q+K+V` (`mmvq.cu`, `mmq-few.cu`, `muse-glimmer.cpp`).
- **`9a801f4`** — Extended shared-`q8_1` fusion to 4-output `Q+K+V+gate` (exact 48-wave `mmvq` / 3-wave `mmq-few` fit on 96 CUs) and enabled `NT=1` (`gridDim.x >= 32768`) for large `Q3_K`/`Q4_K` `lm_head`.
- **`93e71ce`** — Fused `FWHT<128>` into `RMS_NORM+MUL+ROPE` for Hadamard-rotated Q heads (`rope.cu`, `fusion.cu`).
- **Included from `v0.3` / `v0.3.1`:** `Q4_K` `mmvq`/`mmq-few` tuning (`+9.5%` `tg128`, `+5.6%` `pp8`, `+13.0%` `pp16`), `BF16 vec128_rdna3` (`+35.8%`), sequential fused dense `Q4_K` `SwiGLU` (`0` spills), `Q5_K min_ncols=3` (`+9.1%` Qwen4 `draft-mtp n_max=1`), `J=128` MMQ (`+4.3%` Muse `pp2048`), and opt-in `LLAMA_SHARE_COMPUTE_BUFFERS=1`.

## Notes & Flags

- **Qwen4 `draft-mtp`:** Standardized `-n 750` runs land around `~195–197 tok/s` at `n_max=1` (`Q4_K_M` sidecar, `Q6_K` `output.weight`). Earlier `v0.2` numbers (`204.7 tok/s`) used a shorter, higher-acceptance prompt.
- **Windows `--lora-scaled`:** Omit `C:` so it does not collide with `:SCALE` (e.g. `--lora-scaled \path\to\adapter.gguf:1.1`).
- **Opt-in toggles (off by default):** `LLAMA_SHARE_COMPUTE_BUFFERS=1` (saves VRAM on long-context DFlash-2; off for Qwen4 `draft-mtp` compatibility) and `LLAMA_ATTN_ROT_DISABLE=1` (skips Hadamard KV rotation for slightly faster decode at potential `q8_0` KV quality cost).

## Windows Archive

- **File:** `llama-beta-wave32-v0.4-win-gfx1100.zip` (`29.27 MiB`)
- **SHA-256:** `2FE141314F20223C5DB657B3EF6B064E31F8AEF77ABC9E2DCD2D20914B87798B`
- **Requirements:** AMD HIP SDK 6.4 runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`; `ggml-cpu.dll` targets `-march=native` (AVX2). Smoke-tested on clean extraction (`llama-cli`, `llama-bench`, `llama-server` `--version` exit `0`).
