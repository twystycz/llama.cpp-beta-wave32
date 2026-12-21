Long-context memory audit and FlashAttention compute-buffer overhaul for **Muse Glimmer 1.5 (30B, `UD-Q4_K_XL`)** on 24 GB **RX 7900 XTX (`gfx1100`)**, unlocking zero-spill **`512K–640K` DFlash-2 + LoRA** and **`1M` single-model** inference under real Windows 11 desktop VRAM while pushing **Qwen4-35B-A3B (`Q3_K_M`)** decode to a new high.

*Code commit: `b0dc427` (exact commit reported by `--version` in all 23 binaries).*

## Memory Overhaul (`v0.4` → `v0.5`, Muse Glimmer 1.5 `q8_0/q8_0`)

| Configuration | `v0.4` `ROCm0` Compute | `v0.5` `ROCm0` Compute | GPU Saved | `Host` Compute (`v0.4 → v0.5`) |
| :--- | ---: | ---: | ---: | ---: |
| **`512K` · `-ub 512`** | `1,094.52 MiB` | **`171.52 MiB`** | **`-84.3%`** (`-923 MiB`) | `566.53 → 54.53 MiB` (`-90.4%`) |
| **`640K` · `-ub 512`** | `1,222.52 MiB` | **`171.52 MiB`** | **`-86.0%`** (`-1,051 MiB`) | `694.53 → 54.53 MiB` (`-92.1%`) |
| **`768K` · `-ub 512`** | `1,350.52 MiB` | **`171.52 MiB`** | **`-87.3%`** (`-1,179 MiB`) | `822.53 → 54.53 MiB` (`-93.4%`) |
| **`1M` · `-ub 512`** | `2,118.52 MiB` | **`171.52 MiB`** | **`-91.9%`** (`-1,947 MiB`) | `1,078.53 → 54.53 MiB` (`-94.9%`) |
| **`1M` · `-ub 2048`** | `5,408.09 MiB` (OOM) | **`692.09 MiB`** | **`-87.2%`** (`-4,716 MiB`) | `4,320.10 → 224.11 MiB` (`-94.8%`) |

*DFlash-2 additionally saves **`-583 MiB`** automatically via `4874ff6` (compute-buffer sharing enabled by default for `LLM_ARCH_DFLASH`).*

## Benchmarks

### Muse Glimmer 1.5 Real-World Desktop-VRAM Matrix (`1,887`-token prefill, `-ub 512`)

*Sampled live on Windows 11 with `~1.2–1.3 GiB` desktop VRAM baseline (`peakShr` flat = zero WDDM spill). Gen speed is the `-n 64` burst; on `-n 512` sustained output, the same `1.9K` prompt runs at `95.0 tok/s` (`+LoRA`) / `106.7 tok/s` (`-LoRA`).*

| Mode | Context `-c` | `ROCm0` Free | Real `1.9K` Prefill | Gen (`-n 64` burst) | `peakDed / peakShr` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **DFlash-2 + LoRA `:1.1`** | **`384K`** | `4,702 MiB` | **`986.5 tok/s`** | **`191.2 tok/s`** | `21,980 / 1,291 MiB` |
| **DFlash-2 + LoRA `:1.1`** | **`512K`** | `3,818 MiB` | **`989.1 tok/s`** | **`191.9 tok/s`** | `22,865 / 1,291 MiB` |
| **DFlash-2 + LoRA `:1.1`** | **`640K`** | `2,934 MiB` | **`970.8 tok/s`** | **`193.2 tok/s`** | `23,803 / 1,297 MiB` |
| **DFlash-2 + LoRA `:1.1`** | `768K` | `2,050 MiB` | `201.6 tok/s` (spill) | `147.8 tok/s` | `24,172 / 1,756 MiB` |
| **Single + LoRA `:1.1`** | **`768K`** | `4,478 MiB` | **`1,028.8 tok/s`** | **`45.8 tok/s`** | `22,038 / 1,224 MiB` |
| **Single + LoRA `:1.1`** | **`1M`** | `2,710 MiB` | **`1,015.8 tok/s`** | **`45.7 tok/s`** | `23,810 / 1,224 MiB` |
| **Single + LoRA `:1.1`** | **`512K`** (`-ub 2048`) | `5,645 MiB` | **`1,066.0 tok/s`** | **`45.7 tok/s`** | `21,446 / 1,448 MiB` |

### Muse Glimmer 1.5 (`llama-bench` `-lm dio --prio 2 --poll 100` & DFlash-2 `-n 512`)

| Test | `v0.4` (`93e71ce`) | `v0.5` (`b0dc427`) | Note |
| :--- | ---: | ---: | :--- |
| **`pp8` (`M=8`)** | `330.47 ± 20.76 tok/s` | **`341.96 ± 16.80 tok/s`** | `+3.5%` |
| **`pp16` (`M=16`)** | `553.57 ± 30.74 tok/s` | **`575.55 ± 5.63 tok/s`** | `+4.0%` |
| **`pp512` / `pp2048`** | `— / 1,133.50 ± 6.30` | **`1,131.73 / 1,129.23 tok/s`** | flat |
| **`tg128`** | `51.36 ± 0.03 tok/s` | **`52.40 ± 0.07 tok/s`** | **`+2.0%`** (first run `51.87 ± 0.38`) |
| **DFlash-2 Code + LoRA `:1.1`** (`8K / 512K`) | `117.4 tok/s` (`33.70 ms/cy`) | **`139.1 / 139.0 tok/s`** (`-v`: `137.9`, `32.42 ms/cy`, `4.48 tok/cy`) | **`+18.5%` / `-3.8%` ms** |
| **DFlash-2 Prose** (`8K / 512K`) | `84.2 tok/s` (`31.93 ms/cy`) | **`90.9 / 91.6 tok/s`** (`-v`: `91.5`, `30.61 ms/cy`, `2.81 tok/cy`) | **`+8.8%` / `-4.1%` ms** |

*Quiet `tok/s` and `-v` diagnostics (`ms/cycle`, `tok/cycle = 512 / (draft_n / 7)`) are from separate runs; minor rounding accounts for the `~0.3 tok/s` difference between `tok/cycle ÷ ms/cycle` and reported `-v` `tok/s`.*

### Qwen4-35B-A3B (`Q3_K_M`, `PLE` on CPU, `b0dc427`)

| Test | `v0.4` / `v0.2` Ref | `v0.5` (`b0dc427`) | Delta |
| :--- | ---: | ---: | ---: |
| **`pp2048` (`d=0`, `-lm dio -ub 2048`)** | `4,545.5 ± 58.3 tok/s` | **`4,583.9 ± 56.2 tok/s`** | ABAB: `4,583.9` ON vs `4,578.0` OFF |
| **`pp2048` (`64K`, `-lm dio -ub 2048`)** | `3,535.9 tok/s` (`v0.2`) | **`3,580.3 ± 43.8 tok/s`** | **`+1.3%`** (`+246.0%` vs stock) |
| **`tg128` (`d=0`, `-lm auto`)** | `148.02 ± 0.60 tok/s` | **`152.96 ± 0.79 tok/s`** | **`+3.34%`** |
| **`tg128` (`64K`, `-lm auto`)** | `111.3 tok/s` (`v0.2`) | **`116.69 ± 1.35 tok/s`** | **`+4.84%`** |
| **`tg128` (`128K`, `-lm auto`)** | `99.3 tok/s` (`v0.2`) | **`109.30 ± 0.60 tok/s`** | **`+10.07%`** |
| **`draft-mtp` `n_max=1`** (`-n 750`) | `195.3 tok/s` | **`194.2 tok/s`** (`-b/-ub 2048 -tb 16`) | 3-rep default: `182.4 / 192.4 / 193.8` |
| **`draft-mtp` `n_max=1` peak** (`-n 300`) | `204.7 tok/s` (`v0.2`) | **`207.2 tok/s`** (`spsc-short`) | **`+45.4%`** vs stock (`vec-dot`: `204.7`) |

*Verification (all 15 `test-backend-ops` runs `rc=0` on `ROCm0`): `MUL_MAT` (`q3_K` `55/55`, `q4_K` `147/147`, `q5_K` `92/92`, `bf16` `241/241`), `MUL_MAT_FUSION` (`1955/1955`), `MUL_MAT_ID` (`1518/1518`), `ROPE` (`714/714`), `RMS_NORM` (`121/121`), `SET_ROWS` (`212/212`), `ARGMAX` (`10/10`), `GATED_DELTA_NET` (`94/94`), `DSV4_HC_PRE` (`18/18`), `DSV4_HC_POST` (`23/23`), `FLASH_ATTN_EXT` (`q8_0/q8_0` `378/378`, `f16/f16 d=128` `853/853`). Greedy parity passed for both implicit causal (`PARITY_MATCH=True`) and 4-chunk `GGML_HIP_F16_KV_CHUNK=512` (`PARITY_MATCH=True`). `test-qwen4-hip-kernels` passes all fused checks (`2.2e-8`–`3.6e-6`) and QSA sparse FAttn (`2.9e-5`–`1.0e-4`) with the known pre-existing multi-slot hipGraph bucket diff (`7.94e-3`).*

## Key Changes

- **`4874ff6`** — Auto-enable compute-buffer sharing for `LLM_ARCH_DFLASH` drafts (`-583 MiB` VRAM, zero env vars required; honors explicit `=0`/`=1`, keeps Qwen4 `draft-mtp` assert-free).
- **`0a069b3`** — Implicit causal FlashAttention mask: replaces dense `[n_kv, n_tokens]` `f16` `attn_inp_kq_mask` with a 4-byte/token `I32 [1, n_tokens]` position limit when single-stream contiguous causal prefix holds (`-512` to `-4,096 MiB` GPU + Host; `GGML_HIP_NO_IMPLICIT_CAUSAL=1` fallback).
- **`b0dc427`** — Chunked `f16` K/V dequant scratch (`CHUNK_KV=65536`, `64 MiB` fixed cap on Muse `q8_0` K+V) with online-softmax chunk combine, plus skipping 16-byte stride alignment check on the `I32` implicit causal mask so RDNA 3 `MMA_F16` stays active instead of falling back to `TILE` (`GGML_HIP_F16_KV_CHUNK=N` override, `0` disables).

## Notes & Flags

- **Windows `--lora-scaled`:** Omit `C:` so it does not collide with `:SCALE` (e.g. `--lora-scaled \path\to\adapter.gguf:1.1`).
- **Qwen4 `pp2048` @ `64K`+:** Pass `-b 2048 -ub 2048 -t 16 -lm dio` to avoid mmap page-cache variance on the `28.77 GiB` CPU-PLE model.
- **Toggles:** `LLAMA_SHARE_COMPUTE_BUFFERS=0` (opt out of auto DFlash-2 buffer sharing), `GGML_HIP_NO_IMPLICIT_CAUSAL=1`, `GGML_HIP_F16_KV_CHUNK=N`, `LLAMA_ATTN_ROT_DISABLE=1` (opt-in Hadamard KV skip).

## Windows Archive

- **File:** `llama-beta-wave32-v0.5-win-gfx1100.zip` (`31.67 MiB`, 23 files freshly built from `b0dc427`)
- **SHA-256:** `0F4A580CD1F7D9843FB1F75C60A9BAFD521C2BEAD67E5B4978FDD2031ABFDBAC`
- **Requirements:** AMD HIP SDK 6.4 runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`; `ggml-cpu.dll` targets `-march=native` (AVX2). Smoke-tested on clean extraction (`llama-cli` & `llama-server` `--version` exit `0`, commit `b0dc427`).
