Wave32 WMMA `TK=64` single-KV-read `q8_0` FlashAttention, non-temporal `vec128` `f32`/`bf16` row-per-block GEMV + `hc_up` prefetch, and `256`-thread `128×128` `Q3_K`/`Q5_K` MMQ tiles on **RX 7900 XTX (`gfx1100`)** under Windows 11.

*Code commit: `0113576` (tag `v0.8-beta-wave32`).*

## Headline Improvements (`v0.7` → `v0.8`)

| Optimization | Impact | Notes |
| :--- | :--- | :--- |
| **Wave32 WMMA `TK=64` `q8_0` FlashAttention (`b31225a`, `5836356`)** | Muse `pp8` (`-b 2048 -ub 2048 -lm dio`): `64K` **`+27.0%`** (`-8.12 ms`), `128K` **`+28.0%`** (`+58.6%` vs `v0.6`), `256K` **`+42.2%`** (`+98.3%` vs `v0.6`); `64K` DFlash-2 **`-19.6% ms/cy`** (`-8.95 ms/cy`, `+20.2%` tok/s) | Cooperative-LDS single-KV-read Wave32 WMMA kernel (`D=128`, `gqa%16==0`, `K>=1024`, `Q>=5`). `8` warps cooperatively load `TK=64` `q8_0` K/V rows into LDS once (eliminating redundant GDDR6 reads across query tokens) and run native `int8` WMMA (`Q@K^T`) + FP16 WMMA with FP32 accum (`P@V`) + hardware `exp2f` softmax. Staging `Q_i8` in LDS (exact `65,536 B` LDS) cut register spills from `72 B` to `12 B` (`VGPR=256`, `SGPR=46`; `TK=32` fallback is `246` VGPR, `27,648 B` LDS, `0` spills). Toggles: `GGML_HIP_NO_FATTN_GQA_Q8=1`, `GGML_HIP_FATTN_GQA_COOP=0`, `GGML_HIP_FATTN_GQA_TK=32\|64`, `GGML_HIP_FATTN_GQA_MIN_K=N`, `GGML_HIP_FATTN_GQA_PB=N`. |
| **Wave32 NT `vec128` `f32`/`bf16` GEMV + `hc_up` prefetch (`0ef2df6`)** | Qwen4 `tg128` **`+1.88%`** (`148.25 → 151.04 tok/s`), `draft-mtp n_max=1` (`-n 750` LRU) **`+1.1%–1.7%`** (`175.7 → 178.7 tok/s`) | Adds 1-row-per-block non-temporal `vec128` GEMV kernels in `mmvf.cu` for large-`K`, small-`N` shapes (`mul_mat_vec_bf16_rpb_vec128_rdna3` with `out_scale`/`out_silu` epilogue for Qwen4 `hc_*_down_inject` `[8192×260]` and `mul_mat_vec_f32_rpb_vec128_rdna3` for `ffn_gate_inp` `[2048×256]`) plus upfront non-temporal 4-way weight prefetch in `mul_mat_vec_bf16_hc_pre_gated_rdna3`. |
| **256-thread `128×128` `Q3_K`/`Q5_K` MMQ tiles (`0113576`)** | Qwen4 `pp2048` **`+0.19%–0.84%`** (`4,605.7 → 4,644.4` / `4,586.9 → 4,595.7 tok/s`); isolated `Q5_K` `qkv`/`q` **`+3.4%–3.7%`** | Updates `mmq-config-rdna3.cuh` `J=128` (`fallback=false`) for `Q3_K` and `Q5_K` from `128`-thread `I=64` to `256`-thread `I=128, J=128`, matching RDNA 3.5 / RDNA 4. |

## Benchmarks (`v0.7` `2e4016f` vs `v0.8` `0113576`, same-session)

### Muse Glimmer 1.5 (`30B UD-Q4_K_XL`, `q8_0/q8_0` KV, `-b 2048 -ub 2048 -lm dio --prio 2 --poll 100`)

| Workload | `v0.6` (`40e6106`) | `v0.7` (`2e4016f`) | `v0.8` (`0113576`) | `v0.8` vs `v0.7` |
| :--- | ---: | ---: | ---: | :--- |
| **Raw Decode `tg128`** (`d=0`) | `51.5 tok/s` | `51.20 ± 0.01 tok/s` | **`51.07–51.36 tok/s`** | flat (`+20.4%` vs base `42.7`) |
| **Prefill `pp2048`** (`d=0`, `-r 3`) | — | `1,165.14 ± 1.27 tok/s` | **`1,171.22 ± 0.98 tok/s`** | `+0.5%` |
| **Verify `pp8 @ d=64K`** (`-ub 2048`, `-r 3`) | — | `209.51 ± 5.50 tok/s` (`38.18 ms`) | **`266.08 ± 1.49 tok/s`** (`30.07 ms`) | **`+27.0%` (`-8.12 ms`)** |
| **Verify `pp8 @ d=128K`** (`-ub 2048`, `-r 3`) | `141.81 ± 6.65` | `175.69 ± 10.59 tok/s` (`45.53 ms`) | **`224.92 ± 14.37 tok/s`** (`35.57 ms`) | **`+28.0%`** (`+58.6%` vs `v0.6`) |
| **Verify `pp8 @ d=256K`** (`-ub 2048`, `-r 3`) | `95.69 ± 2.00` | `133.45 ± 5.22 tok/s` (`59.95 ms`) | **`189.73 ± 10.66 tok/s`** (`42.17 ms`) | **`+42.2%`** (`+98.3%` vs `v0.6`) |
| **DFlash-2 Code + LoRA `:1.1`** (`quicksort`, `-n 512`) | `32.27 ms/cy` | `31.83 ms/cy` (`139.58 tok/s`, `4.43 tok/cy`) | **`31.74 ms/cy`** (`141.24 tok/s`, `4.47 tok/cy`) | **`-0.3%` ms/cy** (`+1.2%` t/s) |
| **DFlash-2 Prose + LoRA `:1.1`** (`Infinity Cache`, `-n 512`) | `31.57 ms/cy` | `31.42 ms/cy` (`93.48 tok/s`, `2.93 tok/cy`) | **`31.36 ms/cy`** (`82.72 tok/s`, `2.59 tok/cy`) | **`-0.2%` ms/cy** *(acc drift)* |
| **DFlash-2 Code + LoRA @ `d≈64K`** (`-c 131072 -ub 2048 -n 256`) | — | `45.57 ms/cy` (`81.61 tok/s`, `3.64 tok/cy`) | **`36.62 ms/cy`** (`98.07 tok/s`, `3.58 tok/cy`) | **`-19.6%` ms/cy (`-8.95 ms/cy`, `+20.2%` t/s)** |

*Standalone 13-layer `FLASH_ATTN_EXT q8_0/q8_0` micro-benchmark (`nh=32, nkv=2, d=128, q=8, implicit_causal`, `PB=48`):*
- `2048` (`SWA-2048`): `v0.7` `1.84 ms` → **`v0.8` `1.35 ms`** (`-26.6%`)
- `64K`: `v0.6` `13.26` → `v0.7` `9.78` → **`v0.8` `6.08 ms`** (`-37.8%` vs `v0.7`, `-54.1%` vs `v0.6`)
- `128K`: `v0.6` `24.60` → `v0.7` `16.33` → **`v0.8` `7.49 ms`** (`-54.1%` vs `v0.7`, `-69.6%` vs `v0.6`)
- `256K`: `v0.6` `48.41` → `v0.7` `31.97` → **`v0.8` `11.62 ms`** (`-63.7%` vs `v0.7`, `-76.0%` vs `v0.6`)
- `512K`: `v0.6` `97.91` → `v0.7` `63.71` → **`v0.8` `21.24 ms`** (`-66.7%` vs `v0.7`, `-78.3%` vs `v0.6`)

*Note on short-context `Prose+LoRA`:* That prompt finishes at `668` total tokens (`< 1024`), so WMMA FA does not run; cycle time stayed flat/slightly faster (`31.42 → 31.36 ms/cy`, `-0.2%`), while a `--temp 0` 1-ULP tie-break shifted acceptance from `2.93` to `2.59 tok/cycle` (`93.48 → 82.72 tok/s`).

### Qwen4-35B-A3B (`Q3_K_M`, `PLE` on CPU, `q8_0/q8_0` KV, `-b 2048 -ub 2048 -lm dio --prio 2 --poll 100`)

| Workload | `v0.7` (`2e4016f`) | `v0.8` (`0113576`) | Delta |
| :--- | ---: | ---: | :--- |
| **Prefill `pp2048` (`d=0`, run 1 / run 2)** | `4,605.65 ± 48.77` / `4,586.93 ± 38.21` | **`4,644.40 ± 20.83`** / **`4,595.72 ± 18.76 tok/s`** | **`+0.84%`** / `+0.19%` |
| **Prefill `pp2048` (`d=64K`, `-r 1`)** | `3,581.31 tok/s` | **`3,604.89 tok/s`** | **`+0.66%`** |
| **Raw Decode `tg128` (`d=0`, `-r 5`)** | `148.25 ± 1.42 tok/s` | **`151.04 ± 0.73 tok/s`** | **`+1.88%`** |
| **Long-Context Decode `tg128` (`d=64K`, `-r 1`)** | `118.60 tok/s` | **`118.48 tok/s`** | `-0.10%` *(flat)* |
| **`draft-mtp n_max=1` (`-n 300`, LRU)** | `177.5 tok/s` | **`178.0 tok/s`** | `+0.3%` |
| **`draft-mtp n_max=1` (`-n 750`, LRU)** | `175.7 tok/s` *(ABAB: `168.0` / `174.5`)* | **`178.7 tok/s`** *(ABAB: `169.8` / `176.5`)* | **`+1.7%`** *(ABAB: `+1.1%`)* |

## Verification

- `test-backend-ops` (`ROCm0`): **`3,194 / 3,194` passed** across 7 suites:
  - `FLASH_ATTN_EXT` (`q8_0/q8_0`): **`378/378`**, plus standalone `256K` vs `OFF`: `max_abs = 5.270e-05`, `rmse = 9.332e-06`
  - `MUL_MAT`: `q4_K` **`147/147`**, `q3_K` **`55/55`**, `q5_K` **`92/92`**, `f32` **`326/326`**, `bf16` **`241/241`**
  - `MUL_MAT_FUSION`: **`1,955/1,955`**
- `test-qwen4-hip-kernels`: all `hc_up+DSV4_HC_PRE_GATED` (`max_abs_err = 4.47e-08`), `HC_POST+RMS_NORM+MUL`, and `moe_router_topk_256` checks passed.

## Tested & Reverted

- Scalar `dp4a`/`half2` cooperative `q8_0` FA (`230` VGPR, `50.55 ms` at `512K` vs WMMA `21.24 ms`).
- `#pragma unroll 1` on `ib`/`dt` in WMMA FA (regressed `512K` `27.99 → 42.39 ms`).
- `mmq-few.cu` `NW=13` / `NW=16` (lost to `NW=8`) and `__launch_bounds__(256, 3)` on fused `Q4_K` `M=5..8` (compiler held `132` VGPRs, flat).
- `GGML_HIP_NT_DENSE=1` on Muse `tg128` (`51.36 → 50.60 tok/s`).

## Notes

- **Windows `--lora-scaled`:** Omit `C:` so it does not collide with `:SCALE` (e.g. `--lora-scaled \path\to\adapter.gguf:1.1`).
- **Toggles:** `GGML_HIP_NO_FATTN_GQA_Q8=1`, `GGML_HIP_FATTN_GQA_COOP=0`, `GGML_HIP_FATTN_GQA_TK=32|64`, `GGML_HIP_FATTN_GQA_MIN_K=N` (default `1024`), `GGML_HIP_FATTN_GQA_PB=N`, `GGML_HIP_NO_HOST_STAGE=1`, `GGML_HIP_NO_LORA_FUSE=1`, `GGML_HIP_NO_DFLASH2_CONV_FUSE=1`, `GGML_HIP_F16_KV_CHUNK=N` (default `65536`; `0` disables), `GGML_HIP_NO_IMPLICIT_CAUSAL=1`, `LLAMA_SHARE_COMPUTE_BUFFERS=0`, `LLAMA_ATTN_ROT_DISABLE=1`.

## Windows Archive

- **File:** `llama-beta-wave32-v0.8-win-gfx1100.zip` (`31.80 MiB`, 23 files, smoke-tested `commit 0113576`)
- **SHA-256:** `8BE5CE01FA981B8392A9D9B1112B075915B447D3A549D0281C359DAB5C9187C0`
- **Requirements:** AMD HIP SDK 6.4 runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`; `ggml-cpu.dll` targets `-march=native` (AVX2).
