# `v0.3.1-beta-wave32` (commit `5a0f4d1`)

Targeted RDNA 3 (`gfx1100`) follow-up to `v0.3-beta-wave32` (`b2e4b41`) with two verified 1-line wins (`3 insertions, 3 deletions` across `mmq.cu`, `mmq-config-rdna3.cuh`, and `mmq-few.cu`), building on the Muse Glimmer 1.5 + DFlash-2 release in `v0.3`.

## Verified Back-to-Back A/B Wins (`b2e4b41` → `5a0f4d1`, same session)

| Workload | `b2e4b41` (`v0.3`) | **`5a0f4d1` (`v0.3.1`)** | Code Delta |
| :--- | ---: | ---: | ---: |
| **Qwen4 `draft-mtp` `n_max=1` (`-n 750`, 3-run mean)** | `179.8 tok/s` | **`196.1 tok/s`** *(peak `197.5`)* | **`+9.1%`** |
| **Muse Glimmer 1.5 `pp2048` (`-b 2048 -ub 2048 -lm dio`)** | `1,095.30 ± 3.27 tok/s` | **`1,142.63 ± 15.16 tok/s`** | **`+4.3%`** |
| **Qwen4 `pp2048` (`-ot per_layer_token_embd=CPU -lm dio`)** | `4,477.95 ± 67.28 tok/s` | **`4,519.26 ± 116.87 tok/s`** | flat (`+0.9%`) |

*(Muse Glimmer 1.5 `tg128` measured `49.4 tok/s` and quiet DFlash-2 Code `+LoRA :1.1` measured `103.3 tok/s` identically on both `b2e4b41` and `5a0f4d1` in the same session — listed here as current throughput rather than a `5a0f4d1` code delta.)*

## Changes (`b2e4b41..5a0f4d1`)
- **`7f3f6ca`** — `mmq-few.cu`: raise `RDNA3_0` `Q5_K` `min_ncols` from `2` to **`3`** (matches `RDNA4`/`RDNA3.5`, keeps `M=2` on fused `mmvq`).
- **`d7e10f2` + `5a0f4d1`** — `mmq.cu` / `mmq-config-rdna3.cuh`: allow `Q4_K`/`Q5_K` `max_J=128` for `ncols >= 1024` and switch `Q4_K` `J=128` tile to `256, 2, 128, 128` (`147/147` `Q4_K` `MUL_MAT` tests passed).

## Also Included from `v0.3-beta-wave32` (`78ef025..b2e4b41`)
- **`598be6c`** — `Q4_K` Wave32 `mmvq` (`nwarps=2, rpb=1`) and `mmq-few` crossover (`min_ncols=3`): **`+9.5%` `tg128`**, `+4.8%` `pp2`.
- **`f7612ea`** — `mmq-few` RDNA 3 WMMA tuning (`MMQ_FEW_NWARPS=8`, `nv`-trimmed LDS, `#pragma unroll (half ? 4 : 1)`, 128-bit `int4` `qs` loads): **`+5.6%` `pp8`**, **`+13.0%` `pp16`** (`239/239` `Q4_K`/`Q5_K` tests passed).
- **`ddfa4c7` + `6a58e1c`** — Route `BF16` up to `n=8` to `MMVF` on RDNA 3 and extend `vec128_rdna3` to `n<=8` (`K<=1024`) and `n=6..8` (`K<=14336`): **`+35.8%` `BF16 [14336×4096]` `n=8`** (`241/241` `BF16` tests passed).
- **`6bdc4d9`** — Sequential fused dense `Q4_K` `gate + up + SwiGLU` in `mmq-few.cu` (`168 VGPR / 9 waves/SIMD / 0 spills` on `half=true`; `147/147` `Q4_K` parity passed, exact greedy parity).
- **`b2e4b41`** — Make `LLAMA_SHARE_COMPUTE_BUFFERS=1` opt-in (default off) so Qwen4 `draft-mtp` runs assert-free while Muse Glimmer 1.5 + DFlash-2 fits `-c 262144` (`~19.9 GiB`, `~4.5 GiB` free on 24 GB RX 7900 XTX).

## Recommended Flags
- **Qwen4 `draft-mtp`:** Use **`--spec-draft-n-max 1`** (won decisively at `196.1` vs `179.8 tok/s` 3-run mean on `-n 750`; on very repetitive/structured code where acceptance stays high past token 1, `n_max=2` can occasionally tie or pull slightly ahead). Pair with `-ctkd f16 -ctvd f16 --ctx-checkpoints 0 --backend-sampling -lm dio --prio 2 --poll 100 -t 8 -tb 16`.
- **Windows `--lora-scaled`:** Omit the drive letter prefix (e.g., `\path\to\adapter.gguf:1.1`) so `C:` does not collide with `:SCALE`.
- **Compute buffer sharing:** `LLAMA_SHARE_COMPUTE_BUFFERS=1` remains opt-in (default off).

## Windows Archive
- **File:** `llama-beta-wave32-v0.3.1-win-gfx1100.zip` (`29.26 MiB`)
- **SHA-256:** `5F4B76C8B99D51D533B8DAD94E5543CCFD076584691F0436C1AD8E17FE6E42FD`
- Requires **AMD HIP SDK 6.4** runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`; `ggml-cpu.dll` targets `-march=native` (AVX2).
