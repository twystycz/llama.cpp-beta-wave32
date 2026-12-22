Fused rank-1 `F32` LoRA, fused `DFlash-2` depthwise convolution, and `-908.1 MiB` DFlash-2 `-ub 2048` compute-buffer reduction for **Muse Glimmer 1.5 (30B, `UD-Q4_K_XL`)** on 24 GB **RX 7900 XTX (`gfx1100`)** under Windows 11, with **Qwen4-35B-A3B (`Q3_K_M`)** `64K` prefill restored cleanly to **`3,550 tok/s`**.

*Code commit: `40e6106` (exact commit reported by `--version` in all 23 binaries).*

## Headline Improvements (`v0.5` → `v0.6`)

| Optimization | Impact | Notes |
| :--- | :--- | :--- |
| **`lora_rank1_add_f32` (`30716bc`)** | Single `+LoRA` `46.6 → 48.1 tok/s` (**`+3.2%`**); DFlash-2 `+LoRA` **`-3.9%` to `-4.5%` `ms/cycle`** | `float4` Wave32 kernel fuses `ADD(res, SCALE(MUL_MAT(b, MUL_MAT(a, x)), s))` (`416 → 104` launches/tok); cuts LoRA tax to **`0.27 ms/cycle`**. |
| **`ctx_dft` reserve cap (`ccb809e`)** | `ROCm0` compute **`1,861.1 → 952.9 MiB`** (**`-48.8%`**, `-908.1 MiB`; `ctx_dft` `692.9 MiB`); `384K -ub 2048` **`202.4/125.5 → 906.6/194.7 tok/s`** | Caps `ctx_dft` `sched_reserve()` at `block_size × n_seq_max` (larger ubatches only execute `build_inject()`). Leaves `layer_inp_dev` (`260 MiB`) untouched. `0` reallocs. |
| **`dflash2_conv_f32_vec4` (`3e73a57`)** | **`-0.22` to `-0.33 ms/cycle`** (`+0.7%` to `+1.0%` graphed, HIP graphs ON) | Fuses all `20/20` DFlash-2 conv calls (`20` nodes → `1` kernel each); bitwise greedy parity `match=True` across all 3 test prompts. |
| **`65536` default KV chunk (`40e6106`)** | Qwen4 `pp2048 @ d=65536` **`3,038.0 ± 764.8 → 3,550.0 ± 29.7 tok/s`** | Restored `65536` default after catching `-32%` variance with `8192` prefill chunk on Qwen4 (`GGML_HIP_F16_KV_CHUNK=N` override preserved). |

## Benchmarks

### Muse Glimmer 1.5 Desktop-VRAM Matrix (`q8_0/q8_0` KV, `1,887`-token prefill, `-n 64` burst)

| Mode | Context `-c` | `ROCm0` Compute | Real `1.9K` Prefill | Gen (`-n 64` burst) | `peakDed / peakShr` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **DFlash-2 + LoRA `:1.1`** | **`256K`** (`-ub 2048`) | **`952.9 MiB`** | **`917.8 tok/s`** | **`195.0 tok/s`** | `22,603 / 1,665 MiB` (clean) |
| **DFlash-2 + LoRA `:1.1`** | **`384K`** (`-ub 2048`) | **`952.9 MiB`** | **`906.6 tok/s`** | **`194.7 tok/s`** | `23,486 / 1,677 MiB` (clean) |
| **DFlash-2 + LoRA `:1.1`** | **`512K`** (`-ub 512`) | **`465.4 MiB`** (`v0.5+`) | **`989.1 tok/s`** | **`191.9 tok/s`** | `22,865 / 1,291 MiB` (safe default) |
| **DFlash-2 + LoRA `:1.1`** | **`640K`** (`-ub 512`) | **`465.4 MiB`** (`v0.5+`) | **`970.8 tok/s`** | **`193.2 tok/s`** | `23,803 / 1,297 MiB` (zero spill) |
| **Single + LoRA `:1.1`** | **`768K`** (`-ub 2048`) | **`692.9 MiB`** (`v0.5+`) | **`997.5 tok/s`** | **`46.6 tok/s`** | `23,100 / 1,428 MiB` (clean) |
| **Single + LoRA `:1.1`** | **`1M`** (`-ub 512`) | **`172.3 MiB`** (`v0.5+`) | **`1,015.8 tok/s`** | **`46.7 tok/s`** | `23,810 / 1,224 MiB` (zero spill) |

*`512K`/`640K` DFlash-2 at `-ub 2048` still hit Windows WDDM spill (`peakShr 1,781` / `2,669 MiB`), so `-ub 512` remains the recommended preset for `512K–640K`.*

### Same-Session Back-to-Back A/B (`v0.5` `b0dc427` vs `v0.6` `40e6106`, `-lm dio --prio 2 --poll 100`)

*Measured alternating `v0.5 -> v0.6 -> v0.5 -> v0.6` in the same shell session with identical flags — confirms zero code regression on Qwen4 and clear speedups across Muse Glimmer 1.5. (Earlier draft tables mixed peak-clock `v0.5` logs from a different session with lower-clock `v0.6` runs.)*

| Workload | `v0.5` (`b0dc427`) | `v0.6` (`40e6106`) | `v0.6` vs `v0.5` |
| :--- | ---: | ---: | :--- |
| **Muse `pp2048` (`d=0`, `-ub 512`)** | `1,086.32 tok/s` | **`1,110.25 tok/s`** | **`+2.2%`** |
| **Muse `pp16` (`M=16`)** | `559.69 tok/s` | **`563.73 tok/s`** | **`+0.7%`** |
| **Muse `pp8` (`M=8`)** | `325.33 tok/s` | `322.30 tok/s` (`±35` jitter) | `-0.9%` (flat) |
| **Muse `tg128` (`d=0`)** | `51.30 tok/s` | **`51.49 tok/s`** | **`+0.4%`** (`+20.5%` vs base `42.7`) |
| **Muse DFlash-2 Code + LoRA** (`quicksort`) | `34.05 ms/cy` (`4.13 tok/cy`) | **`31.72 ms/cy`** (`3.72 tok/cy`, `117.1 tok/s`) | **`-2.33 ms/cy` (`-6.8%`)** |
| **Muse DFlash-2 Prose + LoRA** (`Infinity Cache`) | `33.33 ms/cy` (`79.8 tok/s`) | **`31.74 ms/cy`** (`86.6 tok/s`) | **`-1.59 ms/cy` (`-4.8%`, `+8.5%` t/s)** |
| **Muse DFlash-2 Prose -LoRA** (`Infinity Cache`) | `31.79 ms/cy` (`80.4 tok/s`) | **`31.49 ms/cy`** (`81.5 tok/s`) | **`-0.30 ms/cy` (`-0.9%`, `+1.4%` t/s)** |
| **Qwen4 `pp2048` (`d=0`)** | `4,495.37 tok/s` | **`4,498.35 tok/s`** | **`+0.1%`** (`+90.9%` vs stock) |
| **Qwen4 `tg128` (`d=0`)** | `147.49 tok/s` | **`147.55 tok/s`** | **`+0.0%`** (`+29.9%` vs stock) |
| **Qwen4 `pp2048` (`64K`)** | `3,593.46 tok/s` | **`3,582.20 tok/s`** | **`-0.3%`** (`+246.2%` vs stock) |
| **Qwen4 `tg128` (`64K`)** | `116.28 tok/s` | **`116.28 tok/s`** | **`0.00%`** (exact tie) |
| **Qwen4 `draft-mtp` `n_max=1`** (`-n 300`, SPSC) | `184.8 tok/s` | `183.5 tok/s` (`v0.5` peak: `207.2`) | `-0.7%` (flat) |

### Fused `dflash2_conv` ABAB (`HIP` graphs ON, `-n 512 --temp 0 --seed 0`)

| Prompt | `tok/cycle` | Unfused `ms/cycle` (`tok/s`) | Fused `ms/cycle` (`tok/s`) | Delta | Bitwise Parity |
| :--- | ---: | ---: | ---: | :--- | :--- |
| Code + LoRA (`quicksort` C++20) | `2.83` (`329/1262`) | `32.09` (`88.35`) | **`31.76`** (`89.25`) | **`-0.33 ms` (`+1.02%`)** | `2999/2999` |
| Prose (`Infinity Cache`) | `2.83` (`329/1268`) | `31.88` (`88.50`) | **`31.66`** (`89.10`) | **`-0.22 ms` (`+0.68%`)** | `2671/2671` |
| `qs_dec20.txt` + LoRA | `3.46` (`362/1029`) | `32.57` (`106.75`) | **`32.30`** (`107.65`) | **`-0.27 ms` (`+0.84%`)** | `3241/3241` |

*Verification (`40e6106` on `ROCm0`): `test-backend-ops` passed `MUL_MAT q4_K`, `MUL_MAT_FUSION`, `FLASH_ATTN_EXT q8_0/q8_0`, and `FLASH_ATTN_EXT f16/f16` (all `rc=0`; `q4_0` KV remains known NaN on HIP). `test-qwen4-hip-kernels` passed all 14 fused checks (`5.17e-8`–`3.58e-6`) with the known pre-existing multi-slot hipGraph bucket diff (`7.94e-3`). `>5K`-token `SWA-2048` wrap-around greedy parity passed `1,850/1,850` for both `+LoRA` (`+3.1%` gen) and `-LoRA`.*

## Notes & Flags

- **Windows `--lora-scaled`:** Omit `C:` so it does not collide with `:SCALE` (e.g. `--lora-scaled \path\to\adapter.gguf:1.1`).
- **Toggles:** `GGML_HIP_NO_LORA_FUSE=1`, `GGML_HIP_NO_DFLASH2_CONV_FUSE=1`, `GGML_HIP_LOG_DFLASH2_CONV=1`, `GGML_HIP_F16_KV_CHUNK=N` (default `65536`; `0` disables), `GGML_HIP_NO_IMPLICIT_CAUSAL=1`, `LLAMA_SHARE_COMPUTE_BUFFERS=0`, `LLAMA_ATTN_ROT_DISABLE=1`.
- **Deferred to `v0.7-dev`:** `6× H2D_COPIES` (`0.427 ms` / `~64.2 KiB`) in `ctx_dft` hit the synchronous `GGML_TENSOR_FLAG_INPUT` branch in `ggml-backend.cpp:2258-2267` despite `fast_async_host_input=true`.

## Windows Archive

- **File:** `llama-beta-wave32-v0.6-win-gfx1100.zip` (`31.68 MiB`, 23 files freshly built from `40e6106`)
- **SHA-256:** `58D43E03F9496AE734EA55C270BBDB35D4B9BB96105E6BDEF053C7F0ADCC1FAA`
- **Requirements:** AMD HIP SDK 6.4 runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`; `ggml-cpu.dll` targets `-march=native` (AVX2). Smoke-tested on clean extraction (`llama-cli`, `llama-server`, and `llama-bench` `--version` exit `0`, commit `40e6106`).
