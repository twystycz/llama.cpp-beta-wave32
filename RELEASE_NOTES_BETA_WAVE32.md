# `v0.4-beta-wave32` (code commit `93e71ce`)

Targeted RDNA 3 (`gfx1100`) Wave32 fusions and scheduling wins for **Muse Glimmer 1.5 (30B, `UD-Q4_K_XL`)**, while preserving **Qwen4-35B-A3B (`Q3_K_M`)** throughput.

*(Note: local author cleanup rewrote the 14 custom commits to `twystycz <twystycz@users.noreply.github.com>` without altering source trees; the prebuilt zip's `--version` prints pre-rewrite commit `61de689`, which has an identical tree to `93e71ce`. The `v0.4-beta-wave32` tag points to the docs/SVGs tip commit on top of `93e71ce`.)*

## Key Changes (`v0.3.1` `5e88d8b` → `v0.4` `93e71ce`)
- **`32ee257`** — `mmq-few.cu` / `mmvq.cu` / `muse-glimmer.cpp`: balance `mmq-few` `has_gate` warp stagger (`max 8 → 7` units when `nunits % nwarps != 0`) and fuse shared-`q8_1` `Q+K+V` into one quantization and launch.
- **`9a801f4`** — `mmvq.cu` / `mmq-few.cu` / `fusion.cu` / `muse-glimmer.cpp`: extend shared-`q8_1` fusion to 4-output `Q+K+V+gate` (exact 48-wave `mmvq` / 3-wave `mmq-few` fit on 96 CUs) and enable `NT=1` (`gridDim.x >= 32768`) for large `Q3_K`/`Q4_K` `lm_head`.
- **`93e71ce`** — `rope.cu` / `rope.cuh` / `fusion.cu`: fuse `FWHT<128>` into `RMS_NORM+MUL+ROPE` for Hadamard-rotated Q heads in a single pass.

## Same-Session Back-to-Back A/B (RX 7900 XTX, `q8_0/q8_0`, `-lm dio --prio 2 --poll 100`)

### Muse Glimmer 1.5 (`UD-Q4_K_XL`) — `llama-bench` (`-r 5`)
| Test | `v0.3.1` (`5e88d8b` / `5a0f4d1`) | `v0.4` (`93e71ce` / `61de689`) | Delta |
| :--- | ---: | ---: | ---: |
| **`tg128`** | `49.37 ± 0.08 tok/s` | **`51.36 ± 0.03 tok/s`** | **`+4.03%`** |
| **`pp8`** *(reps 1–4 ~`343.8`)* | `315.78 ± 19.94 tok/s` | **`330.47 ± 20.76 tok/s`** | **`+4.65%`** |
| **`pp16`** *(reps 1–4 ~`564.5`)* | `508.17 ± 25.49 tok/s` | **`553.57 ± 30.74 tok/s`** | **`+8.93%`** |
| **`pp2048`** *(flat; `9a801f4` / `bd81057`)* | `1,142.63 ± 15.16 tok/s` | **`1,133.50 ± 6.30 tok/s`** | flat (`-0.8%`) |

*(Per-rep JSON samples confirm the `±20`/`±31` std dev on `pp8`/`pp16` is rep-0 cold warmup: `pp8` `294.54, 347.28, 341.39, 344.21, 342.48`; `pp16` `499.22, 563.43, 566.03, 565.52, 562.93`.)*

### Muse Glimmer 1.5 DFlash-2 (`n_max=7`, `--jinja -st --temp 0 --seed 0 -n 512`)
| Workload | `v0.3.1` (`ms/cycle` / `tok/cycle` / quiet `tok/s`) | `v0.4` (`ms/cycle` / `tok/cycle` / quiet `tok/s`) | Cycle Delta |
| :--- | :--- | :--- | ---: |
| **Code + LoRA `:1.1`** (`quicksort`) | `34.78 ms` / `4.15` / `119.8 tok/s` | **`33.70 ms`** / `3.93` / `117.4 tok/s` | **`-3.11%`** |
| **Prose** (`Infinity Cache`) | `33.22 ms` / `2.54` / `76.9 tok/s` | **`31.93 ms`** / `2.69` / **`84.2 tok/s`** | **`-3.88%`** |

*Verbose diagnostics (`ms/cycle`, `tok/cycle` = `1 + accepted_drafts` emitted per cycle) were measured separately from quiet `tok/s`. On Code + LoRA, the small quiet `tok/s` shift (`119.8 → 117.4`) reflects greedy `--temp 0` acceptance drift (`4.15 → 3.93 tok/cycle`) from FP32 reassociation rather than slower execution.*

### Qwen4-35B-A3B (`Q3_K_M`, `93e71ce` / `61de689`)
- **`pp2048`** (`-ot per_layer_token_embd=CPU -lm dio -r 3`): **`4,545.45 ± 58.32 tok/s`**
- **`tg128`** (`-ot per_layer_token_embd=CPU -lm auto -r 3`): **`148.02 ± 0.60 tok/s`**
- **`draft-mtp` `n_max=1`** (`-n 750`, 3 reps): **`194.9 / 195.4 / 195.7 tok/s`** (mean **`195.3 tok/s`**)

*Verification: `test-backend-ops test -b ROCm0 -o MUL_MAT` passed `q3_K` (`55/55`), `q4_K` (`147/147`), and `q5_K` (`92/92`).*

## Also Included from `v0.3` / `v0.3.1` (`78ef025..5e88d8b`)
- **`c4d26a0` (`v0.3`)** — `Q4_K` Wave32 `mmvq` (`nwarps=2, rpb=1`) and `mmq-few` crossover (`min_ncols=3`): `+9.5%` `tg128`, `+4.8%` `pp2`.
- **`14877ff` (`v0.3`)** — `mmq-few` RDNA 3 WMMA tuning (`MMQ_FEW_NWARPS=8`, `nv`-trimmed LDS, `int4` `qs` loads): `+5.6%` `pp8`, `+13.0%` `pp16`.
- **`b02145a` + `09cfaa0` (`v0.3`)** — `BF16` `vec128_rdna3` up to `n=8`: `+35.8%` `BF16 [14336×4096]` `n=8`.
- **`d627b22` (`v0.3`)** — Sequential fused dense `Q4_K` `gate + up + SwiGLU` in `mmq-few.cu` (`168 VGPR / 9 waves/SIMD / 0 spills`).
- **`b3ecb5e` (`v0.3`)** — `LLAMA_SHARE_COMPUTE_BUFFERS=1` opt-in (default off) for assert-free Qwen4 `draft-mtp` alongside `-c 262144` Muse Glimmer 1.5 + DFlash-2.
- **`79fdba4` + `653c632` + `5e88d8b` (`v0.3.1`)** — `Q5_K min_ncols=3` (`+9.1%` Qwen4 `draft-mtp n_max=1`) and `Q4_K`/`Q5_K max_J=128` (`256, 2, 128, 128` tile, `+4.3%` Muse `pp2048`).

## Notes & Recommended Flags
- **Qwen4 `draft-mtp` prompt note:** Standardized `-n 750` runs (`"Explain RDNA 3 Wave32 scheduling:"`) land around `~195–197 tok/s` with `n_max=1` (`Q4_K_M` sidecar, `Q6_K` `output.weight`). Earlier `v0.2` numbers (`204.7 tok/s`) came from a shorter, higher-acceptance prompt. On very repetitive/structured prompts at `n_max=2`, an optional requantized `Q3_K` `output.weight` sidecar can slightly edge out `n_max=2` while trading a small amount of acceptance.
- **Windows `--lora-scaled` drive-letter workaround:** Omit `C:` so it does not collide with `:SCALE`:
  ```powershell
  .\llama-cli.exe -m <Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf> -md <dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf> --lora-scaled \path\to\adapter.gguf:1.1 --spec-type draft-dflash2 --spec-draft-n-max 7 -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100 -c 8192 --ctx-checkpoints 0 --jinja
  ```
- **`LLAMA_SHARE_COMPUTE_BUFFERS=1` (opt-in, off by default):** Reduces VRAM peak on long-context single-model / DFlash-2 runs, disabled by default to preserve Qwen4 `draft-mtp` compatibility.
- **`LLAMA_ATTN_ROT_DISABLE=1` (opt-in, off by default):** Disables Hadamard KV rotation for slightly higher raw decode speed at potential `q8_0` KV quantization quality cost (verified clean exit and coherent greedy output).

## Windows Archive
- **File:** `llama-beta-wave32-v0.4-win-gfx1100.zip` (`30,696,275` bytes / `29.27 MiB`)
- **SHA-256:** `2FE141314F20223C5DB657B3EF6B064E31F8AEF77ABC9E2DCD2D20914B87798B`
- Requires **AMD HIP SDK 6.4** runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`; `ggml-cpu.dll` targets `-march=native` (AVX2).
- Smoke-tested from clean extraction (`llama-cli.exe`, `llama-bench.exe`, `llama-server.exe` `--version` all exit `0`).
