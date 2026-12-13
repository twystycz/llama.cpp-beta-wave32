# Qwen4-35B-A3B (Heretic Q3_K_M) - RX 7900 XTX (gfx1100) Session Summary

Commit: bc3516f on master
Patches:
- patches/verified-4files-2026-12-14.patch
- patches/verified-full-stack-2026-12-14.patch

Final Verified Benchmarks (q8_0/q8_0 KV, fa=1, lzm=on, per_layer_token_embd=CPU, LLAMA_ARG_* cleared):
- pp512 @ d=0 (-b 2048 -ub 2048 -r 5): 3154.70 +/- 66.43 tok/s (baseline 2668.53 +/- 120.81)
- pp2048 @ d=0 (-b 2048 -ub 2048 -r 5): 4389.03 +/- 17.42 tok/s (baseline ~3710)
- tg128 @ d=0 (-p 0 -n 128 -r 7): 135.31 +/- 0.76 tok/s (135.94 +/- 0.35 on G2 -r 7; baseline 134.97 +/- 0.33)
- draft-mtp n_max=2 (--backend-sampling): 142.7, 142.8, 143.2 tok/s (mean 142.9 vs 134.4 baseline)
- draft-mtp n_max=2 (quiet, no --backend-sampling): 136.5 tok/s (vs 127.1 baseline)
- Greedy Parity (--temp 0 --seed 42 -n 128): PARITY_MATCH=True
- test-qwen4-hip-kernels.exe: 84 PASS / 61 FAIL (all GDN, FAttn, and router/fusion tests PASS; 61 pre-existing quant/graph tolerance diffs)

Verified Kept Changes:
1. ggml/src/ggml-cuda/gated-delta-net-mma.cu: #pragma unroll 1 under GGML_USE_HIP in product<K> (eliminated 265-VGPR spill)
2. ggml/src/ggml-cuda/argmax.cu: 2-stage 128-block x 256-thread argmax_f32 for ne00 >= 32768 && nrows <= 16
3. ggml/src/ggml-cuda/topk-moe.cu: 128 blocks x 2 warps/block in fused_moe_router_topk_256_f32
4. ggml/src/ggml-cuda/unary.cu: float4 unary_gated_op_f32_vec4_kernel fast path

Next Tomorrow:
1. Run 32K/64K/128K/224K long-context verification (-p 2048 -n 0 and -p 0 -n 64 separately).
2. Graph fusions for raw tg128 (QSA sigmoid*cur -> Q8_1, GDN ADD/RMS_NORM+MUL) and rs_replay reduction on draft-mtp.
