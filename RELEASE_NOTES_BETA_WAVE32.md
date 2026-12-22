Wave32 GQA-shared `q8_0` FlashAttention for long KV caches (`K >= 16384`) and a 4-slot pinned host staging ring removing blocking H2D input syncs on **RX 7900 XTX (`gfx1100`)** under Windows 11.

*Code commit: `2e4016f` (tag `v0.7-beta-wave32`).*

## Headline Improvements (`v0.6` → `v0.7`)

| Optimization | Impact | Notes |
| :--- | :--- | :--- |
| **GQA-shared `q8_0` FlashAttention (`01d7439`)** | Muse `pp8` (`-b 2048 -ub 2048 -lm dio`): `128K` **`+23.9%`** (`-10.88 ms`), `256K` **`+39.5%`** (`-23.66 ms`); `-ub 512`: `32K` **`+2.4%`**, `64K` **`+3.6%`**, `128K` **`+5.0%`**; `64K` DFlash-2 **`-1.68 ms/cy`** | `<4, 4, 8>` Wave32 kernel (`234` VGPR, `0` spills, `6` waves/SIMD, `288` blocks = exact 1-wave fill on 96 CUs). Shares each `q8_0` K/V row across `16` `(q_tok, head)` pairs (`8` times fewer redundant KV reads vs `2x1`) with `128 B` K coalescing. Guarded to `K->ne[1] >= 16384` and `Q->ne[1] >= 5` so all 39 `SWA-2048` layers, `pp4`, and short contexts stay on `fattn-vec`. Kill switch: `GGML_HIP_NO_FATTN_GQA_Q8=1`. |
| **4-slot pinned host H2D staging ring (`2e4016f`)** | Isolated `h2d`: `0.40–0.73 → 0.24–0.30 ms`; DFlash-2 ABBA: `Code+LoRA` **`-0.63 ms/cy` (`+2.0%`)**, `Prose+LoRA` **`-0.34 ms/cy` (`+1.1%`)** | Stages small host inputs (`<= 256 KiB`) into `4 * 1 MiB` pinned host slabs per scheduler with event recording right after the copy loop, removing the blocking `ggml_backend_synchronize(split_backend)` before graph launch. Overflow past `1 MiB` falls back cleanly to direct async copy + sync. `0 MiB` GPU VRAM added. Kill switch: `GGML_HIP_NO_HOST_STAGE=1`. |

## Benchmarks (`v0.6` `40e6106` vs `v0.7` `2e4016f`, same-session)

### Muse Glimmer 1.5 (`30B UD-Q4_K_XL`, `q8_0/q8_0` KV, `-fa 1`)

| Workload | `v0.6` (`40e6106`) | `v0.7` (`2e4016f`) | Delta |
| :--- | ---: | ---: | :--- |
| **Verify `pp8 @ d=32K`** (`-ub 512`, `-r 3`) | `238.34 ± 10.12 tok/s` (`33.57 ms`) | **`243.94 ± 9.27 tok/s`** (`32.79 ms`) | **`+2.4%` (`-0.77 ms`)** |
| **Verify `pp8 @ d=64K`** (`-ub 512`, `-r 3`) | `199.57 ± 3.69 tok/s` (`40.09 ms`) | **`206.78 ± 2.85 tok/s`** (`38.69 ms`) | **`+3.6%` (`-1.40 ms`)** |
| **Verify `pp8 @ d=128K`** (`-ub 512` default, `-r 5`) | `142.50 ± 10.22 tok/s` (`56.14 ms`) | **`149.66 ± 8.15 tok/s`** (`53.45 ms`) | **`+5.0%` (`-2.69 ms`)** |
| **Verify `pp8 @ d=128K`** (`-b 2048 -ub 2048 -lm dio`, `-r 3`) | `141.81 ± 6.65 tok/s` (`56.41 ms`) | **`175.69 ± 10.59 tok/s`** (`45.53 ms`) | **`+23.9%` (`-10.88 ms`)** |
| **Verify `pp8 @ d=256K`** (`-b 2048 -ub 2048 -lm dio`, `-r 5`) | `95.69 ± 2.00 tok/s` (`83.60 ms`) | **`133.45 ± 5.22 tok/s`** (`59.95 ms`) | **`+39.5%` (`-23.66 ms`)** |
| **DFlash-2 Code + LoRA `:1.1`** (`quicksort`, `-n 512`, `372/963`) | `32.27 ms/cy` (`113.9 tok/s`) | **`31.81 ms/cy`** (`115.6 tok/s`) | **`-1.4%` ms/cy (`+1.4%` t/s)** |
| **DFlash-2 Prose + LoRA `:1.1`** (`Infinity Cache`, `-n 512`, `323/1301`) | `31.57 ms/cy` (`86.1 tok/s`) | `31.67 ms/cy` (`85.8 tok/s`) | flat *(ABBA: `-1.1%` ms/cy)* |
| **DFlash-2 Code + LoRA @ `d≈34K`** (`-ub 2048 -n 128`, `651/651`) | `161.9 tok/s` (`986.1` pp) | **`167.6 tok/s`** (`992.2` pp) | **`+3.5%`** |
| **DFlash-2 Code + LoRA @ `d≈64K`** (`-c 131072 -ub 2048 -n 256`) | `45.44 ms/cy` (`93.5 tok/s`, `195/407`) | **`43.76 ms/cy`** (`121.4 tok/s`, `207/332`) | **`-3.7%` ms/cy (`-1.68 ms/cy`)** |

*Note 1 — `128K` flag check (`PB=18`, `d=131072`, `-r 3`, `2e4016f`):* Both `-ub 2048` and `-lm dio` are required to unlock the full `+23.9%` / `+39.5%` speedup on Windows 11 (`OFF` is `GGML_HIP_NO_FATTN_GQA_Q8=1` in the `2e4016f` binary, matching `v0.6`):
- `-b 512 -ub 512 -lm dio`: **`151.36 ± 11.81 tok/s`** (`52.85 ms`, `+6.7%` vs `141.81`)
- `-b 2048 -ub 2048 -lm mmap`: **`152.03 ± 9.68 tok/s`** (`52.62 ms`, `+7.2%` vs `141.81`)
- `-b 2048 -ub 2048 -lm dio`: **`175.69 ± 10.59 tok/s`** (`45.53 ms`, **`+23.9%`** vs `141.81`)

*Note 2 — `parallel_blocks` sweep & `512K` micro-bench:* Optional `GGML_HIP_FATTN_GQA_PB=108` reached `186.46 ± 13.05 tok/s` (`+31.5%` vs `OFF`, `+6.1%` vs `PB=18`) at `128K` and `134.15 ± 5.50 tok/s` (`+0.5%`, flat) at `256K` in `llama-bench`. In the standalone 13-layer `q8_0` micro-benchmark (`nh=32, nkv=2, d=128, implicit_causal`), `PB=18` cut attention latency by **`-30.9%` at `128K`**, **`-34.3%` at `256K`** (`48.44 → 31.84 ms`), and **`-37.1%` at `512K`** (`98.49 → 61.95 ms`; `PB=72`: `58.42 ms`, `-40.7%`). Avoid `PB=24` (`384` blocks causes a `3+1` tail wave).

*Note 3 — `d≈64K` acceptance:* On the `d≈64K` run, `93.5 → 121.4 tok/s` includes a 1-ULP tie-break acceptance shift after `109` shared chars (`195/407 → 207/332`); **`ms/cycle` (`45.44 → 43.76`, `-1.68 ms/cy`)** isolates the real kernel speedup. Both `OFF=1` and `OFF=0` finished cleanly.*

### Isolated `2e4016f` Pinned H2D Staging ABBA (`NO_HOST_STAGE=1` vs `0`, identical acceptance)

| Prompt | Unstaged `ms/cy` (`tok/s`) | Staged `ms/cy` (`tok/s`) | Delta |
| :--- | ---: | ---: | :--- |
| Code + LoRA `:1.1` (`372/963`) | `32.34 ms/cy` (`113.7 tok/s`) | **`31.71 ms/cy`** (`116.0 tok/s`) | **`-0.63 ms/cy` (`+2.0%`)** |
| Prose + LoRA `:1.1` (`323/1301`) | `32.07 ms/cy` (`84.8 tok/s`) | **`31.73 ms/cy`** (`85.7 tok/s`) | **`-0.34 ms/cy` (`+1.1%`)** |

### Qwen4-35B-A3B (`Q3_K_M`, `PLE` on CPU, `q8_0/q8_0` KV)

*Verified flat vs `v0.6` (`-ub 512 -r 3` warm ABBA, `NO_HOST_STAGE=1` vs `0`): `pp2048` `3,127.89 ± 24.77` vs `3,112.79` (`-0.5%`), `tg128` `147.36 ± 0.92` vs `146.89` (`-0.3%`). `draft-mtp n_max=1`: `169.8 → 175.7 tok/s` mean (warm `178.8 → 178.9`).*

## Verification

- `test-backend-ops test -o FLASH_ATTN_EXT -p "type_K=q8_0,type_V=q8_0"`: **`378/378` passed**.
- Greedy parity (`NO_HOST_STAGE=1` vs `0`, short prompt `-n 128`): **`671/671` chars bitwise exact**.
- Greedy parity (`GQA <4,4,8>` `01d7439` at `d≈34K`, `-ub 2048 -n 128`): **`651/651` chars bitwise exact**.
- Greedy parity (`GQA <4,4,8>` at `d≈64K`, `-ub 2048 -n 256`, 34-repeat prompt): `109` shared chars before a harmless 1-ULP tie-break (`OFF=0` produced cleaner `#include <vector>` code).

## Tested & Reverted

- `flash_attn_ext_vec_q8_0_gqa_rdna3`: `PREFETCH_V` (`244` VGPR → `5` waves/SIMD, slower), `KQ_IN_LDS` (`2.79` vs `2.63 ms`), `NTHREADS_KQ=16` (`3.17–3.25 ms`), and `K->ne[1] < 16384` (short ctx / `SWA-2048` layers prefer `2x1`).
- `mmq-few.cu`: `NWARPS=4` (`2.41 ms`) and `NWARPS=2` (`1.68 ms`) vs `NWARPS=8` (`1.57–1.77 ms`) on isolated `52` `attn_output [4096, 6656]` calls.

## Notes & Deferred to `v0.8-dev`

- **Windows `--lora-scaled`:** Omit `C:` so it does not collide with `:SCALE` (e.g. `--lora-scaled \path\to\adapter.gguf:1.1`).
- **Toggles:** `GGML_HIP_NO_FATTN_GQA_Q8=1`, `GGML_HIP_FATTN_GQA_PB=N`, `GGML_HIP_NO_HOST_STAGE=1`, `GGML_HIP_NO_LORA_FUSE=1`, `GGML_HIP_NO_DFLASH2_CONV_FUSE=1`, `GGML_HIP_F16_KV_CHUNK=N` (default `65536`; `0` disables), `GGML_HIP_NO_IMPLICIT_CAUSAL=1`, `LLAMA_SHARE_COMPUTE_BUFFERS=0`, `LLAMA_ATTN_ROT_DISABLE=1`.
- **Deferred to `v0.8-dev`:** `mmq-few.cu` `416`-block tail balancing (`4.33` waves on `attn_output` and `ffn_down`) and `attn_q/k/v/gate` `26%8=2` warp-balance tuning (`544` blocks = `5.67` waves).

## Windows Archive

- **File:** `llama-beta-wave32-v0.7-win-gfx1100.zip` (`31.69 MiB`, 23 files, smoke-tested `commit 2e4016f`)
- **SHA-256:** `DD6608FC670272511520C70D04162ADB30E4BD342DB87034B40AC826E2FC08B9`
- **Requirements:** AMD HIP SDK 6.4 runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`; `ggml-cpu.dll` targets `-march=native` (AVX2).
