#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}

bool ggml_cuda_flash_attn_ext_vec_shall_use_sparse(const int cc, const ggml_tensor * dst, const int D) {
    static const bool disabled = [] {
        const char * env = getenv("GGML_HIP_NO_SPARSE_VEC");
        return env != nullptr && std::atoi(env) != 0;
    }();
    if (disabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_RDNA3(cc) || (D != 128 && D != 256)) {
        return false;
    }
    if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, D, D)) {
        return true;
    }
    // Sparse VEC always runs with cols_per_block == 1 (per-query compacted index list, no union blowup),
    // so for small verify batches (Q->ne[1] <= 8) it outperforms dense VEC whenever <= 50% of KV is kept.
    if (D == 256) {
        const ggml_tensor * Q    = dst->src[0];
        const ggml_tensor * K    = dst->src[1];
        const ggml_tensor * mask = dst->src[3];
        const int32_t n_kv_max   = ggml_get_op_params_i32(dst, 4);
        const int64_t n_kv       = K->ne[1];
        float max_bias = 0.0f;
        memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
        if (mask && mask->ne[0] == n_kv && mask->ne[1] >= Q->ne[1] &&
                mask->ne[2] == 1 && !dst->src[5] && n_kv_max > 0 && max_bias == 0.0f &&
                Q->ne[1] <= 8 && n_kv >= 4096 && n_kv_max <= n_kv / 2) {
            return true;
        }
    }
    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    const bool arch_ok = (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc) ||
        (amd_wmma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), ncols1, ncols2) &&
         n_kv_max <= K->ne[1] / 4);

    return arch_ok && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type) || (t == mask && t->type == GGML_TYPE_I32 && t->ne[0] == 1)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

#ifdef GGML_USE_HIP
// RDNA3 Wave32 GQA-shared FlashAttention vec kernel for D=128, Q8_0 K/V (4 query tokens x 4 Q-heads per block).
// Shares each loaded K/V row across 16 (q_tok, head) pairs (8x less redundant KV reads vs fattn-vec 2x1)
// and widens K sub-warp coalescing from 2 -> 8 threads (128 B contiguous loads). Zero VGPR spills (234 VGPR, 6 waves/SIMD).
template <int NC_Q, int NC_G, int NTHREADS_KQ>
__launch_bounds__(128, 1)
static __global__ void flash_attn_ext_vec_q8_0_gqa_rdna3(
        const float * __restrict__ Q_ptr,
        const char  * __restrict__ K_ptr,
        const char  * __restrict__ V_ptr,
        const half  * __restrict__ mask_ptr,
        const int   * __restrict__ KV_max_ptr,
        float       * __restrict__ dst_ptr,
        float2      * __restrict__ dst_meta_ptr,
        const float scale,
        const int32_t ne01, const int32_t ne02,
        const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne11, const int32_t ne12,
        const int32_t s11,  const int32_t s12,  const int64_t s13,
        const int32_t s21,  const int32_t s22,  const int64_t s23,
        const int32_t s31,  const int64_t s33) {
    constexpr int D = 128;
    constexpr int NC = NC_Q * NC_G;
    constexpr int nwarps = 4;
    constexpr int nthreads = 128;
    constexpr int NQ_I32 = (D / 4) / NTHREADS_KQ;
    static_assert(D == 128 && NTHREADS_KQ == 8, "tuned for D=128, NTHREADS_KQ=8");

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * WARP_SIZE + lane;
    const int ic0  = blockIdx.x * NC_Q;

    const int gqa_ratio = ne02 / ne12;
    const int ntiles_g  = gqa_ratio / NC_G;
    const int g_tile    = blockIdx.z % ntiles_g;
    const int kv_rem    = blockIdx.z / ntiles_g;
    const int kv_head   = kv_rem % ne12;
    const int sequence  = kv_rem / ne12;
    const int head0     = kv_head * gqa_ratio + g_tile * NC_G;

    const float * Q = Q_ptr + int64_t(sequence) * s03 + int64_t(head0) * s02 + int64_t(ic0) * s01;
    const char  * K = K_ptr + int64_t(sequence) * s13 + int64_t(kv_head) * s12;
    const char  * V = V_ptr + int64_t(sequence) * s23 + int64_t(kv_head) * s22;

    const bool implicit_causal = mask_ptr && s31 < 0;
    const half * maskh = (mask_ptr && !implicit_causal) ? (mask_ptr + int64_t(sequence) * s33 + int64_t(ic0) * s31) : nullptr;
    const int32_t * lim_ptr = implicit_causal ? ((const int32_t *) mask_ptr + ic0) : nullptr;

    __shared__ int    Q_smem_i32[NC][D / 4];
    __shared__ float2 Q_smem_ds[NC][D / QK8_1];
    __shared__ half   KQ_s[NC * nthreads];

    // Quantize all NC = NC_Q * NC_G query vectors to q8_1 in shared memory.
#pragma unroll
    for (int j0 = 0; j0 < NC; j0 += nwarps) {
        const int j = j0 + warp;
        if (j0 + nwarps > NC && j >= NC) {
            break;
        }
        const int c = j / NC_G;
        const int g = j % NC_G;
        if (ic0 + c >= ne01) {
            Q_smem_i32[j][lane] = 0;
            if (lane < D / QK8_1) {
                Q_smem_ds[j][lane] = make_float2(0.0f, 0.0f);
            }
        } else {
            const float * Q_f = Q + int64_t(c) * s01 + int64_t(g) * s02;
            quantize_q8_1_to_shared<float2, 32>(Q_f, scale, Q_smem_i32[j], Q_smem_ds[j]);
        }
    }
    __syncthreads();

    const int k_lane = lane % NTHREADS_KQ;
    const int k_row_in_warp = lane / NTHREADS_KQ;
    const int ib_k = k_lane / (NTHREADS_KQ / 4);
    const int iqs0_k = (k_lane % (NTHREADS_KQ / 4)) * NQ_I32;

    int   Q_i32[NC][NQ_I32];
    float Q_d[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int m = 0; m < NQ_I32; ++m) {
            Q_i32[j][m] = Q_smem_i32[j][ib_k * 8 + iqs0_k + m];
        }
        Q_d[j] = Q_smem_ds[j][ib_k].x;
    }

    int32_t lim_reg[NC_Q];
#pragma unroll
    for (int c = 0; c < NC_Q; ++c) {
        lim_reg[c] = (implicit_causal && ic0 + c < ne01) ? lim_ptr[c] : -1;
    }

    half2 VKQ[NC][2];
    float KQ_max[NC];
    float KQ_sum[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        VKQ[j][0] = make_half2(0.0f, 0.0f);
        VKQ[j][1] = make_half2(0.0f, 0.0f);
        KQ_max[j] = -FLT_MAX / 2.0f;
        KQ_sum[j] = 0.0f;
    }

    const int k_VKQ_max = KV_max_ptr ? KV_max_ptr[sequence * gridDim.x + blockIdx.x] : ne11;
    const int ib_v  = lane / 8;
    const int iqs_v = (lane % 8) * 4;

    __syncthreads();

    for (int k_VKQ_0 = blockIdx.y * nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y * nthreads) {
        float KQ_reg[NC];
        float KQ_max_new[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

#pragma unroll 1
        for (int r = 0; r < NTHREADS_KQ; ++r) {
            const int i_KQ = warp * WARP_SIZE + k_row_in_warp * NTHREADS_KQ + r;
            const int k_abs = k_VKQ_0 + i_KQ;
            const block_q8_0 * K_q8 = (const block_q8_0 *) (K + int64_t(k_abs) * s11);

            int K_i32[NQ_I32];
#pragma unroll
            for (int m = 0; m < NQ_I32; ++m) {
                ggml_cuda_memcpy_1<4, 2>(&K_i32[m], K_q8[ib_k].qs + 4 * (iqs0_k + m));
            }
            const float K_d = __half2float(K_q8[ib_k].d);

            float mask_c[NC_Q];
#pragma unroll
            for (int c = 0; c < NC_Q; ++c) {
                if (implicit_causal) {
                    mask_c[c] = (ic0 + c < ne01 && k_abs <= lim_reg[c]) ? 0.0f : (ic0 + c < ne01 ? -INFINITY : 0.0f);
                } else if (maskh && ic0 + c < ne01) {
                    mask_c[c] = __half2float(maskh[int64_t(c) * s31 + k_abs]);
                } else {
                    mask_c[c] = 0.0f;
                }
            }

#pragma unroll
            for (int c = 0; c < NC_Q; ++c) {
#pragma unroll
                for (int g = 0; g < NC_G; ++g) {
                    const int j = c * NC_G + g;
                    int sumi = 0;
#pragma unroll
                    for (int m = 0; m < NQ_I32; ++m) {
                        sumi = ggml_cuda_dp4a(K_i32[m], Q_i32[j][m], sumi);
                    }
                    float sum = K_d * Q_d[j] * float(sumi);
                    sum = warp_reduce_sum<NTHREADS_KQ>(sum);
                    sum += mask_c[c];
                    KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);
                    if (k_lane == r) {
                        KQ_reg[j] = sum;
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int offset = NTHREADS_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[j] = fmaxf(KQ_max_new[j], ggml_cuda_shfl_xor(KQ_max_new[j], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];

            KQ_reg[j] = expf(KQ_reg[j] - KQ_max[j]);
            KQ_sum[j] = KQ_sum[j] * KQ_max_scale + KQ_reg[j];
            KQ_s[j * nthreads + tid] = __float2half(KQ_reg[j]);

            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
            VKQ[j][0] *= KQ_max_scale_h2;
            VKQ[j][1] *= KQ_max_scale_h2;
        }

        ggml_cuda_syncwarp();

#pragma unroll 1
        for (int k0 = 0; k0 < WARP_SIZE; ++k0) {
            const int k = warp * WARP_SIZE + k0;
            const block_q8_0 * V_q8 = (const block_q8_0 *) (V + int64_t(k_VKQ_0 + k) * s21);
            int8_t qs[4];
            ggml_cuda_memcpy_1<4, 2>(qs, V_q8[ib_v].qs + iqs_v);
            const half2 vd = __half2half2(V_q8[ib_v].d);
            const half2 v0 = vd * make_half2(qs[0], qs[1]);
            const half2 v1 = vd * make_half2(qs[2], qs[3]);

#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const half2 KQ_k = __half2half2(KQ_s[j * nthreads + k]);
                VKQ[j][0] += v0 * KQ_k;
                VKQ[j][1] += v1 * KQ_k;
            }
        }

        ggml_cuda_syncwarp();
    }

    __shared__ float KQ_max_s[NC][nwarps];
    __shared__ float KQ_sum_s[NC][nwarps];
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            KQ_max_s[j][warp] = KQ_max[j];
        }
    }
    __syncthreads();

    half2 * VKQ_s2 = (half2 *) KQ_s;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int c = j / NC_G;
        const int g = j % NC_G;
        if (ic0 + c >= ne01) {
            break;
        }

        float kqmax_new = fmaxf(fmaxf(KQ_max_s[j][0], KQ_max_s[j][1]), fmaxf(KQ_max_s[j][2], KQ_max_s[j][3]));
        const float kqmax_scale = expf(KQ_max[j] - kqmax_new);
        const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
        VKQ[j][0] *= kqmax_scale_h2;
        VKQ[j][1] *= kqmax_scale_h2;

        VKQ_s2[warp * (D / 2) + lane * 2 + 0] = VKQ[j][0];
        VKQ_s2[warp * (D / 2) + lane * 2 + 1] = VKQ[j][1];

        const float kqsum_w = warp_reduce_sum<WARP_SIZE, true>(KQ_sum[j] * kqmax_scale);
        if (lane == 0) {
            KQ_sum_s[j][warp] = kqsum_w;
        }
        __syncthreads();

        const float kqsum_total = KQ_sum_s[j][0] + KQ_sum_s[j][1] + KQ_sum_s[j][2] + KQ_sum_s[j][3];
        const half * VKQ_sh = (const half *) KQ_s;
        float dst_val = float(VKQ_sh[0 * D + tid]) + float(VKQ_sh[1 * D + tid])
                      + float(VKQ_sh[2 * D + tid]) + float(VKQ_sh[3 * D + tid]);
        if (gridDim.y == 1) {
            dst_val = fattn_normalize(dst_val, kqsum_total);
        }
        const int64_t row_idx = ((int64_t(sequence) * ne01 + ic0 + c) * ne02 + head0 + g);
        dst_ptr[(row_idx * gridDim.y + blockIdx.y) * D + tid] = dst_val;
        if (gridDim.y > 1 && tid == 0) {
            dst_meta_ptr[row_idx * gridDim.y + blockIdx.y] = make_float2(kqmax_new, kqsum_total);
        }
        if (j < NC - 1) {
            __syncthreads();
        }
    }
}

// WMMA-accelerated cooperative-LDS 1x-KV-read Wave32 GQA q8_0 FlashAttention (gfx1100, D=128, gqa%16==0).
// NW=8 warps load TK=32 K+V rows into LDS once; each warp handles 1 q_tok x 16 heads via:
//   Q@K^T: 16x __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 (native int8 q8_0/q8_1)
//   P@V:   16x __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 (dequantized V transposed once in LDS, FP32 accum)
template <int TK = 32, int MIN_BLOCKS = 1>
__launch_bounds__(256, MIN_BLOCKS)
static __global__ void flash_attn_ext_vec_q8_0_gqa_wmma_rdna3(
        const float * __restrict__ Q_ptr,
        const char  * __restrict__ K_ptr,
        const char  * __restrict__ V_ptr,
        const half  * __restrict__ mask_ptr,
        const int   * __restrict__ KV_max_ptr,
        float       * __restrict__ dst_ptr,
        float2      * __restrict__ dst_meta_ptr,
        const float scale,
        const int32_t ne01, const int32_t ne02,
        const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne11, const int32_t ne12,
        const int32_t s11,  const int32_t s12,  const int64_t s13,
        const int32_t s21,  const int32_t s22,  const int64_t s23,
        const int32_t s31,  const int64_t s33) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
    using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int32_t)))) int32_t;
    using halfx16_t = __attribute__((ext_vector_type(16))) _Float16;
    using floatx8_t = __attribute__((ext_vector_type(8))) float;

    constexpr int D  = 128;
    constexpr int NW = 8;
    constexpr int NC_G = 16;
    constexpr int NT = TK / 16;
    constexpr int LR = TK / 32;
    static_assert(TK == 32 || TK == 64, "supported TK values: 32, 64");

    const int lane   = threadIdx.x; // 0..31
    const int warp   = threadIdx.y; // 0..7
    const int l16    = lane & 15;   // 0..15 (M/N index in WMMA)
    const int lhi    = lane >> 4;   // 0 or 1 (odd/even row pair in WMMA C/D)
    const int ic0    = blockIdx.x * NW;
    const int q_tok  = ic0 + warp;
    const bool q_active = (q_tok < ne01);

    const int gqa_ratio = ne02 / ne12;
    const int ntiles_g  = gqa_ratio / NC_G;
    const int g_tile    = blockIdx.z % ntiles_g;
    const int kv_rem    = blockIdx.z / ntiles_g;
    const int kv_head   = kv_rem % ne12;
    const int sequence  = kv_rem / ne12;
    const int head0     = kv_head * gqa_ratio + g_tile * NC_G;

    const float * Q = Q_ptr + int64_t(sequence) * s03 + int64_t(head0) * s02 + int64_t(q_tok) * s01;
    const char  * K = K_ptr + int64_t(sequence) * s13 + int64_t(kv_head) * s12;
    const char  * V = V_ptr + int64_t(sequence) * s23 + int64_t(kv_head) * s22;

    const bool implicit_causal = mask_ptr && s31 < 0;
    const half * maskh = (mask_ptr && !implicit_causal && q_active) ? (mask_ptr + int64_t(sequence) * s33 + int64_t(q_tok) * s31) : nullptr;
    const int32_t lim_reg = (implicit_causal && q_active) ? ((const int32_t *) mask_ptr)[q_tok] : ne11;

    // 16B-aligned padded strides enable ds_read_b128 (8x fewer LDS ops than u16!)
    __shared__ __align__(16) int32_t  K_qs_s[TK][D / 4 + 4];
    __shared__ __align__(16) float    K_d_s[TK][D / QK8_0];
    __shared__ __align__(16) _Float16 V_f16_s[D][TK + 8];
    __shared__ __align__(16) float    Q_d_s[NW][NC_G][D / QK8_0];
    __shared__ __align__(16) _Float16 P_s[NW][NC_G][TK + 8];
    // For TK=64, stage Q_i8 in LDS (exact 64 KiB total) to eliminate the 72B VGPR spill with zero unroll loss.
    __shared__ __align__(16) int32_t  Q_i8_s[TK == 64 ? NW : 1][TK == 64 ? NC_G : 1][TK == 64 ? (D / 4) : 1];

    // Quantize Q (16 heads x D=128) to q8_1 once; fold log2(e) into scale for hardware exp2f.
    constexpr float LOG2E = 1.44269504088896340736f;
    int32_t * Q_tmp_i32 = (int32_t *) &P_s[warp][0][0];
    float2  * Q_tmp_ds  = (float2 *)  (Q_tmp_i32 + D / 4);
    int32x4_t Q_i8[TK == 64 ? 1 : 4][2];
    for (int g = 0; g < NC_G; ++g) {
        if (q_active) {
            quantize_q8_1_to_shared<float2, 32>(Q + int64_t(g) * s02, scale, Q_tmp_i32, Q_tmp_ds);
        }
        ggml_cuda_syncwarp();
        if (q_active && lane < 4) {
            Q_d_s[warp][g][lane] = Q_tmp_ds[lane].x * LOG2E;
        }
        if constexpr (TK == 64) {
            Q_i8_s[warp][g][lane] = q_active ? Q_tmp_i32[lane] : 0;
        } else {
            if (l16 == g) {
#pragma unroll
                for (int ib = 0; ib < 4; ++ib) {
                    if (q_active) {
                        Q_i8[ib][0] = { Q_tmp_i32[ib * 8 + 0], Q_tmp_i32[ib * 8 + 1], Q_tmp_i32[ib * 8 + 2], Q_tmp_i32[ib * 8 + 3] };
                        Q_i8[ib][1] = { Q_tmp_i32[ib * 8 + 4], Q_tmp_i32[ib * 8 + 5], Q_tmp_i32[ib * 8 + 6], Q_tmp_i32[ib * 8 + 7] };
                    } else {
                        Q_i8[ib][0] = { 0, 0, 0, 0 };
                        Q_i8[ib][1] = { 0, 0, 0, 0 };
                    }
                }
            }
        }
        ggml_cuda_syncwarp();
    }
    __syncthreads();

    // Hoist Q_d in LDS Q_d_s (broadcast read) and use uniform per-warp q8_0 loads below.

    floatx8_t VKQ[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        VKQ[dt] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    }
    float KQ_max[8];
    float KQ_sum[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        KQ_max[r] = -FLT_MAX / 2.0f;
        KQ_sum[r] = 0.0f;
    }

    // Uniform per-warp q8_0 block mapping: eliminates 50/50 warp divergence in global K/V loads!
    // warps 0..3 load rows 0..15 (ib = 0..3); warps 4..7 load rows 16..31 (ib = 0..3).
    // Warps with ib=1,3 issue pure aligned int4 global_load_b128; warps with ib=0,2 issue uniform 5x dword.
    const int ld_ib   = warp & 3;               // 0..3 (UNIFORM across warp!)
    const int ld_row  = (warp >> 2) * 16 + (lane >> 1); // 0..31
    const int ld_half = lane & 1;               // 0..1
    const int ld_col0 = ld_ib * 8 + ld_half * 4;
    const int ld_d0   = ld_ib * 32 + ld_half * 16;

    const int k_VKQ_max = KV_max_ptr ? KV_max_ptr[sequence * gridDim.x + blockIdx.x] : ne11;
    constexpr float KQ_MAX_OFFSET_LOG2 = FATTN_KQ_MAX_OFFSET * LOG2E;
    const int stride_k_step = gridDim.y * TK;

    auto load_q8_uniform = [&](const char * src, int ib, int32_t (&out)[4]) {
        if (ib & 1) {
            // ib=1,3: qs offsets +36, +104 (4B-aligned; check 16B)
            const uint32_t * p = (const uint32_t *) src;
            out[0] = (int32_t) p[0];
            out[1] = (int32_t) p[1];
            out[2] = (int32_t) p[2];
            out[3] = (int32_t) p[3];
        } else {
            // ib=0,2: qs offsets +2, +70 (2B-aligned; uniform 5x dword + funnel shift)
            const uint32_t * p = (const uint32_t *) (src - 2);
            const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            out[0] = (int32_t) ((w0 >> 16) | (w1 << 16));
            out[1] = (int32_t) ((w1 >> 16) | (w2 << 16));
            out[2] = (int32_t) ((w2 >> 16) | (w3 << 16));
            out[3] = (int32_t) ((w3 >> 16) | (w4 << 16));
        }
    };

    // Pre-issue global load for the first tile (software pipelining!)
    int32_t ktmp_next[LR][4], vtmp_next[LR][4];
    float   kd_next[LR], vd_next[LR];
#pragma unroll
    for (int lr = 0; lr < LR; ++lr) { kd_next[lr] = 0.0f; vd_next[lr] = 0.0f; }
    int k_VKQ_0 = blockIdx.y * TK;
    if (k_VKQ_0 < k_VKQ_max) {
#pragma unroll
        for (int lr = 0; lr < LR; ++lr) {
            const int k_row = k_VKQ_0 + lr * 32 + ld_row;
            const block_q8_0 * K_q8 = (const block_q8_0 *) (K + int64_t(k_row) * s11);
            const block_q8_0 * V_q8 = (const block_q8_0 *) (V + int64_t(k_row) * s21);
            load_q8_uniform((const char *) (K_q8[ld_ib].qs + ld_half * 16), ld_ib, ktmp_next[lr]);
            load_q8_uniform((const char *) (V_q8[ld_ib].qs + ld_half * 16), ld_ib, vtmp_next[lr]);
            if (ld_half == 0) {
                kd_next[lr] = __half2float(K_q8[ld_ib].d);
            }
            vd_next[lr] = __half2float(V_q8[ld_ib].d);
        }
    }

    for (; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += stride_k_step) {
        // Store prefetched tile into LDS (16B ds_write_b128 for K!)
#pragma unroll
        for (int lr = 0; lr < LR; ++lr) {
            const int row_s = lr * 32 + ld_row;
            *(int4 *) &K_qs_s[row_s][ld_col0] = make_int4(ktmp_next[lr][0], ktmp_next[lr][1], ktmp_next[lr][2], ktmp_next[lr][3]);
            if (ld_half == 0) {
                K_d_s[row_s][ld_ib] = kd_next[lr];
            }
            {
                const int8_t * vb = (const int8_t *) vtmp_next[lr];
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    V_f16_s[ld_d0 + d][row_s] = (_Float16) (vd_next[lr] * float(vb[d]));
                }
            }
        }
        __syncthreads();

        // Issue global load for NEXT tile while WMMA runs on CURRENT tile!
        const int k_next = k_VKQ_0 + stride_k_step;
        if (k_next < k_VKQ_max) {
#pragma unroll
            for (int lr = 0; lr < LR; ++lr) {
                const int k_row = k_next + lr * 32 + ld_row;
                const block_q8_0 * K_q8 = (const block_q8_0 *) (K + int64_t(k_row) * s11);
                const block_q8_0 * V_q8 = (const block_q8_0 *) (V + int64_t(k_row) * s21);
                load_q8_uniform((const char *) (K_q8[ld_ib].qs + ld_half * 16), ld_ib, ktmp_next[lr]);
                load_q8_uniform((const char *) (V_q8[ld_ib].qs + ld_half * 16), ld_ib, vtmp_next[lr]);
                if (ld_half == 0) {
                    kd_next[lr] = __half2float(K_q8[ld_ib].d);
                }
                vd_next[lr] = __half2float(V_q8[ld_ib].d);
            }
        }

        const bool skip_warp = !q_active || (implicit_causal && k_VKQ_0 > lim_reg);
        if (!skip_warp) {
            const bool need_mask = !implicit_causal ? (maskh != nullptr) : (k_VKQ_0 + TK > lim_reg);

            // 1) Q @ K^T via wmma_i32_16x16x16_iu8_w32
            float KQ[NT][8];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    KQ[nt][r] = 0.0f;
                }
            }
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                int32x4_t qa0, qa1;
                if constexpr (TK == 64) {
                    qa0 = *(const int32x4_t *) &Q_i8_s[warp][l16][ib * 8 + 0];
                    qa1 = *(const int32x4_t *) &Q_i8_s[warp][l16][ib * 8 + 4];
                } else {
                    qa0 = Q_i8[ib][0];
                    qa1 = Q_i8[ib][1];
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int krow = nt * 16 + l16;
                    const float kd = K_d_s[krow][ib];
                    const int32x4_t k0 = *(const int32x4_t *) &K_qs_s[krow][ib * 8 + 0];
                    const int32x4_t k1 = *(const int32x4_t *) &K_qs_s[krow][ib * 8 + 4];
                    int32x8_t dot = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, qa0, true, k0, dot, false);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, qa1, true, k1, dot, false);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float qd = Q_d_s[warp][2 * r + lhi][ib];
                        KQ[nt][r] += float(dot[r]) * (kd * qd);
                    }
                }
            }
            if (need_mask) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int k_abs = k_VKQ_0 + nt * 16 + l16;
                    const float mv = implicit_causal ? ((k_abs <= lim_reg) ? 0.0f : -INFINITY) : (__half2float(maskh[k_abs]) * LOG2E);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        KQ[nt][r] += mv;
                    }
                }
            }

            // 2) Online softmax using native exp2f (v_exp_f32!)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float m_tile = KQ[0][r];
#pragma unroll
                for (int nt = 1; nt < NT; ++nt) {
                    m_tile = fmaxf(m_tile, KQ[nt][r]);
                }
                float m_new = fmaxf(KQ_max[r], m_tile + KQ_MAX_OFFSET_LOG2);
#pragma unroll
                for (int offset = 8; offset >= 1; offset >>= 1) {
                    m_new = fmaxf(m_new, ggml_cuda_shfl_xor(m_new, offset, WARP_SIZE));
                }
                const float m_scale = exp2f(KQ_max[r] - m_new);
                KQ_max[r] = m_new;
                const int m_head = 2 * r + lhi;
                float p_sum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const float p = exp2f(KQ[nt][r] - m_new);
                    p_sum += p;
                    P_s[warp][m_head][nt * 16 + l16] = (_Float16) p;
                }
                KQ_sum[r] = KQ_sum[r] * m_scale + p_sum;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    VKQ[dt][r] *= m_scale;
                }
            }
            ggml_cuda_syncwarp();

            // 3) P @ V via wmma_f32_16x16x16_f16_w32
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int4 * P_row = (const int4 *) &P_s[warp][l16][nt * 16];
                halfx16_t A_p;
                const int4 a0 = P_row[0], a1 = P_row[1];
                memcpy(&A_p, &a0, 16); memcpy(((char *) &A_p) + 16, &a1, 16);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int d_col = dt * 16 + l16;
                    const int4 * V_row = (const int4 *) &V_f16_s[d_col][nt * 16];
                    halfx16_t B_v;
                    const int4 v0 = V_row[0], v1 = V_row[1];
                    memcpy(&B_v, &v0, 16); memcpy(((char *) &B_v) + 16, &v1, 16);
                    VKQ[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A_p, B_v, VKQ[dt]);
                }
            }
        }
        __syncthreads();
    }

    if (!q_active) {
        return;
    }

    // Direct coalesced writeout — zero cross-warp reduction!
    // Note combine kernel expects natural-log max in dst_meta_ptr.x!
    constexpr float LN2 = 0.69314718055994530942f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float kqsum = KQ_sum[r];
#pragma unroll
        for (int offset = 8; offset >= 1; offset >>= 1) {
            kqsum += ggml_cuda_shfl_xor(kqsum, offset, WARP_SIZE);
        }
        const int m_head = 2 * r + lhi;
        const int64_t row_idx = (int64_t(sequence) * ne01 + q_tok) * ne02 + head0 + m_head;
        float * out_row = dst_ptr + (row_idx * gridDim.y + blockIdx.y) * D;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            float val = VKQ[dt][r];
            if (gridDim.y == 1) {
                val = fattn_normalize(val, kqsum);
            }
            out_row[dt * 16 + l16] = val;
        }
        if (gridDim.y > 1 && l16 == 0) {
            dst_meta_ptr[row_idx * gridDim.y + blockIdx.y] = make_float2(KQ_max[r] * LN2, kqsum);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr, scale,
        ne01, ne02, s01, s02, s03, ne11, ne12, s11, s12, s13, s21, s22, s23, s31, s33);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

static void launch_flash_attn_ext_vec_q8_0_gqa_wmma_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int pb_override) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const bool implicit_causal = mask && mask->type == GGML_TYPE_I32 && mask->ne[0] == 1;
    const int ntiles_x   = (Q->ne[1] + 8 - 1) / 8;
    const int gqa_ratio  = Q->ne[2] / K->ne[2];
    const int ntiles_g   = gqa_ratio / 16;
    const int ntiles_dst = ntiles_x * ntiles_g * K->ne[2] * Q->ne[3];
    const int n_kv       = K->ne[1];
    const char * tk_env = getenv("GGML_HIP_FATTN_GQA_TK");
    const int tk_mode = tk_env ? atoi(tk_env) : 64;
    const int tk = (tk_mode == 32 || tk_mode == 33) ? 32 : 64;
    const int ntiles_KV  = n_kv / tk;

    cudaStream_t main_stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    if (implicit_causal && n_kv % FATTN_KQ_STRIDE == 0) {
        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(WARP_SIZE, 1, 1);
        KV_max.alloc(blocks_num_KV_max.x * blocks_num_KV_max.y);
        ggml_cuda_kernel_launch(flash_attn_implicit_causal_to_KV_max<8>,
            ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream),
            (const int32_t *) mask->data, KV_max.ptr, (int) Q->ne[1], n_kv);
        CUDA_CHECK(cudaGetLastError());
    }

    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int target_blocks = nsm;
    int parallel_blocks = pb_override > 0 ? pb_override : std::max(1, (target_blocks + ntiles_dst - 1) / std::max(1, ntiles_dst));
    parallel_blocks = std::min(parallel_blocks, ntiles_KV);
    if (parallel_blocks < 1) {
        parallel_blocks = 1;
    }

    if (parallel_blocks > 1) {
        dst_tmp.alloc(parallel_blocks * ggml_nelements(dst));
        dst_tmp_meta.alloc(parallel_blocks * ggml_nrows(dst));
    }

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const dim3 blocks_num(ntiles_x, parallel_blocks, ntiles_g * K->ne[2] * Q->ne[3]);
    const dim3 block_dim(WARP_SIZE, 8, 1);
    auto k_fn = (tk_mode == 64) ? flash_attn_ext_vec_q8_0_gqa_wmma_rdna3<64, 1>
              : (tk_mode == 33) ? flash_attn_ext_vec_q8_0_gqa_wmma_rdna3<32, 2>
                                : flash_attn_ext_vec_q8_0_gqa_wmma_rdna3<32, 1>;
    ggml_cuda_kernel_launch(k_fn,
        ggml_cuda_kernel_launch_params(blocks_num, block_dim, 0, main_stream),
        (const float *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        mask ? (const half *) mask->data : nullptr,
        KV_max.ptr,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *) dst->data,
        dst_tmp_meta.ptr,
        scale,
        (int32_t) Q->ne[1], (int32_t) Q->ne[2],
        int32_t(Q->nb[1] / sizeof(float)), int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
        (int32_t) K->ne[1], (int32_t) K->ne[2],
        int32_t(K->nb[1]), int32_t(K->nb[2]), int64_t(K->nb[3]),
        int32_t(V->nb[1]), int32_t(V->nb[2]), int64_t(V->nb[3]),
        mask ? (implicit_causal ? -1 : int32_t(mask->nb[1] / sizeof(half))) : 0,
        mask ? (implicit_causal ?  0 : int64_t(mask->nb[3] / sizeof(half))) : 0
    );
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        const dim3 block_dim_combine(128, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks * sizeof(float2);
        ggml_cuda_kernel_launch(flash_attn_combine_results<128>,
            ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream),
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int NC_Q, int NC_G, int NTHREADS_KQ>
static void launch_flash_attn_ext_vec_q8_0_gqa_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int pb_override) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const bool implicit_causal = mask && mask->type == GGML_TYPE_I32 && mask->ne[0] == 1;
    const int ntiles_x   = (Q->ne[1] + NC_Q - 1) / NC_Q;
    const int gqa_ratio  = Q->ne[2] / K->ne[2];
    const int ntiles_g   = gqa_ratio / NC_G;
    const int ntiles_dst = ntiles_x * ntiles_g * K->ne[2] * Q->ne[3];
    const int n_kv       = K->ne[1];
    const int ntiles_KV  = n_kv / 128;

    cudaStream_t main_stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    if (implicit_causal && n_kv % FATTN_KQ_STRIDE == 0) {
        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(WARP_SIZE, 1, 1);
        KV_max.alloc(blocks_num_KV_max.x * blocks_num_KV_max.y);
        ggml_cuda_kernel_launch(flash_attn_implicit_causal_to_KV_max<NC_Q>,
            ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream),
            (const int32_t *) mask->data, KV_max.ptr, (int) Q->ne[1], n_kv);
        CUDA_CHECK(cudaGetLastError());
    }

    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    // Target 1 exact full wave at 6 waves/SIMD (3 blocks/CU for 234-VGPR kernel -> 288 blocks on 96 CUs).
    const int target_blocks = nsm * 3;
    int parallel_blocks = pb_override > 0 ? pb_override : std::max(1, (target_blocks + ntiles_dst - 1) / std::max(1, ntiles_dst));
    parallel_blocks = std::min(parallel_blocks, ntiles_KV);
    if (parallel_blocks < 1) {
        parallel_blocks = 1;
    }

    if (parallel_blocks > 1) {
        dst_tmp.alloc(parallel_blocks * ggml_nelements(dst));
        dst_tmp_meta.alloc(parallel_blocks * ggml_nrows(dst));
    }

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const dim3 blocks_num(ntiles_x, parallel_blocks, ntiles_g * K->ne[2] * Q->ne[3]);
    const dim3 block_dim(WARP_SIZE, 4, 1);
    ggml_cuda_kernel_launch(flash_attn_ext_vec_q8_0_gqa_rdna3<NC_Q, NC_G, NTHREADS_KQ>,
        ggml_cuda_kernel_launch_params(blocks_num, block_dim, 0, main_stream),
        (const float *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        mask ? (const half *) mask->data : nullptr,
        KV_max.ptr,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *) dst->data,
        dst_tmp_meta.ptr,
        scale,
        (int32_t) Q->ne[1], (int32_t) Q->ne[2],
        int32_t(Q->nb[1] / sizeof(float)), int32_t(Q->nb[2] / sizeof(float)), int32_t(Q->nb[3] / sizeof(float)),
        (int32_t) K->ne[1], (int32_t) K->ne[2],
        int32_t(K->nb[1]), int32_t(K->nb[2]), int64_t(K->nb[3]),
        int32_t(V->nb[1]), int32_t(V->nb[2]), int64_t(V->nb[3]),
        mask ? (implicit_causal ? -1 : int32_t(mask->nb[1] / sizeof(half))) : 0,
        mask ? (implicit_causal ?  0 : int64_t(mask->nb[3] / sizeof(half))) : 0
    );
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        const dim3 block_dim_combine(128, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks * sizeof(float2);
        ggml_cuda_kernel_launch(flash_attn_combine_results<128>,
            ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream),
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks);
        CUDA_CHECK(cudaGetLastError());
    }
}

static bool ggml_cuda_flash_attn_ext_vec_try_q8_0_gqa_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool disabled = [] {
        const char * env = getenv("GGML_HIP_NO_FATTN_GQA_Q8");
        return env != nullptr && std::atoi(env) != 0;
    }();
    static const int pb_override = [] {
        const char * env = getenv("GGML_HIP_FATTN_GQA_PB");
        return env != nullptr ? std::atoi(env) : 0;
    }();
    if (disabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (Q->ne[0] != 128 || V->ne[0] != 128 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) || Q->ne[1] < 5) {
        return false;
    }
    if (dst->src[4] || dst->src[5] || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // Use GQA-shared <4,4,8> kernel only for long KV caches (K->ne[1] >= 16384) where 8x lower KV reads
    // beat fattn-vec (2x1)'s higher wave occupancy; SWA-2048 layers and short contexts stay on fattn-vec.
    static const int min_k = [] {
        const char * env = getenv("GGML_HIP_FATTN_GQA_MIN_K");
        return env != nullptr ? std::atoi(env) : 1024;
    }();
    if (K->ne[1] < min_k || K->ne[1] % 128 != 0) {
        return false;
    }
    if (mask && !(mask->type == GGML_TYPE_F16 || (mask->type == GGML_TYPE_I32 && mask->ne[0] == 1))) {
        return false;
    }
    if (mask && mask->ne[2] != 1) {
        return false;
    }
    const int gqa_ratio = Q->ne[2] / K->ne[2];
    if (Q->ne[2] % K->ne[2] != 0 || gqa_ratio % 4 != 0) {
        return false;
    }
    static const int coop_mode = [] {
        const char * env = getenv("GGML_HIP_FATTN_GQA_COOP");
        return env != nullptr ? std::atoi(env) : 3;
    }();
    if (coop_mode == 3 && gqa_ratio % 16 == 0) {
        launch_flash_attn_ext_vec_q8_0_gqa_wmma_rdna3(ctx, dst, pb_override);
        return true;
    }
    if (K->ne[1] < 16384) {
        return false;
    }
    launch_flash_attn_ext_vec_q8_0_gqa_rdna3<4, 4, 8>(ctx, dst, pb_override);
    return true;
}
#endif // GGML_USE_HIP

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    if (ggml_cuda_flash_attn_ext_vec_try_q8_0_gqa_rdna3(ctx, dst)) {
        return;
    }
#endif
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type) || (t == mask && t->type == GGML_TYPE_I32 && t->ne[0] == 1)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile and vec kernels implement the indexed bias, the mma kernel does not
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

#ifdef GGML_USE_HIP
    // On RDNA3 (gfx1100), run sparse QSA directly in VEC for quantized KV (zero F16 KV scratch);
    // fall back to sparse TILE for F16 KV or larger batches when selective row dequant is available.
    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (GGML_CUDA_CC_IS_RDNA3(cc) && logit_softcap == 0.0f && !dst->src[5]) {
        const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
        if (can_use_vector_kernel && (Q->ne[0] == 128 || Q->ne[0] == 256) &&
                (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) &&
                K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr &&
                ggml_cuda_flash_attn_ext_vec_shall_use_sparse(cc, dst, Q->ne[0]) &&
                (Q->ne[1] <= 16 || !(ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type)))) {
            return BEST_FATTN_KERNEL_VEC;
        }
        static const bool use_sparse_mma = [] {
            const char * env = getenv("GGML_HIP_USE_SPARSE_MMA");
            return env != nullptr && std::atoi(env) != 0;
        }();
        // On gfx1100 (RDNA3), flash_attn_ext_f16<256,256,8,8> spills 5231 VGPRs (2192 B/lane);
        // sparse TILE is significantly faster at 32K-64K+ context.
        if (use_sparse_mma && amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] == 256 && V->ne[0] == 256 && ncols2 == 8 &&
                Q->ne[1] > 16 && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 8, 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (tile_kernel == BEST_FATTN_KERNEL_TILE &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_tile_may_use_sparse(Q->ne[0], V->ne[0], ncols2, false) &&
                ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0])) {
            return BEST_FATTN_KERNEL_TILE;
        }
        if (can_use_vector_kernel && quantized &&
                K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr &&
                Q->ne[1] <= 8) {
            return BEST_FATTN_KERNEL_VEC;
        }
    }
#endif // GGML_USE_HIP

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const bool allow_kv_chunk = kernel == BEST_FATTN_KERNEL_MMA_F16;
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V, allow_kv_chunk, true);

    return f16_extra.end - (uintptr_t) dst->data;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
