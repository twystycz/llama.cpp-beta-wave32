#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "mmf.cuh"
#include "convert.cuh"
#include "dequantize.cuh"

static __device__ __forceinline__ float2 mmvf_load_fp8x2(const ggml_fp8_e4m3_t * x, const int col2) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ggml_cuda_cast<float2>(reinterpret_cast<const __nv_fp8x2_e4m3 *>(x)[col2]);
#else
    return make_float2(ggml_cuda_cast<float>(x[2*col2]), ggml_cuda_cast<float>(x[2*col2 + 1]));
#endif
}

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
    typename T_y = float>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 src1 needs BF16 or FP8 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const T_y     * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            use_scale = fusion.x_scale != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        }
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
        if (use_scale) {
            x_scale = static_cast<const float *>(fusion.x_scale);
        }
        if (use_gate_scale) {
            gate_scale = static_cast<const float *>(fusion.gate_scale);
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if (channel_x >= 0) {
        if constexpr (std::is_same_v<T, float>) {
            const float2 * y2 = (const float2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            const float2 * y2 = (const float2 *) y;
            const half2 * x2 = (const half2 *) x;
            [[maybe_unused]] const half2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const half2 *) gate_x;
                }
            }

            if (std::is_same_v<type_acc, float>) {
                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const float2 tmpx = __half22float2(x2[col2]);
                    float2 tmpx_gate = make_float2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = __half22float2(gate_x2[col2]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                            }
                        }
                    }
                }
            } else {
#ifdef FP16_AVAILABLE
                half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const half2 tmpx = x2[col2];
                    half2 tmpx_gate = make_half2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = gate_x2[col2];
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                            }
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                        }
                    }
                }
#else
                NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            const T_y2 * y2 = (const T_y2 *) y;
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
            const bool can_vec128 = (ncols2 >= 4) && ((ncols2 & 3) == 0) &&
                ((uintptr_t) x & 15) == 0 && ((uintptr_t) y & 15) == 0 &&
                (!has_fusion || !use_gate || ((uintptr_t) gate_x & 15) == 0) &&
                ((stride_col_y2 & 3) == 0);
            if (can_vec128) {
                const int ncols8 = ncols2 >> 2;
                const uint4 * x8 = (const uint4 *) x;
                const uint4 * gate_x8 = nullptr;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        gate_x8 = (const uint4 *) gate_x;
                    }
                }
                const int stride_col_y8 = stride_col_y2 >> 2;
                for (int col8 = tid; col8 < ncols8; col8 += block_size) {
                    const uint4 vx = x8[col8];
                    const float tx0 = __uint_as_float((vx.x & 0xFFFFu) << 16);
                    const float tx1 = __uint_as_float(vx.x & 0xFFFF0000u);
                    const float tx2 = __uint_as_float((vx.y & 0xFFFFu) << 16);
                    const float tx3 = __uint_as_float(vx.y & 0xFFFF0000u);
                    const float tx4 = __uint_as_float((vx.z & 0xFFFFu) << 16);
                    const float tx5 = __uint_as_float(vx.z & 0xFFFF0000u);
                    const float tx6 = __uint_as_float((vx.w & 0xFFFFu) << 16);
                    const float tx7 = __uint_as_float(vx.w & 0xFFFF0000u);

                    uint4 vg = make_uint4(0, 0, 0, 0);
                    float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
                    float tg4 = 0.0f, tg5 = 0.0f, tg6 = 0.0f, tg7 = 0.0f;
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            vg = gate_x8[col8];
                            tg0 = __uint_as_float((vg.x & 0xFFFFu) << 16);
                            tg1 = __uint_as_float(vg.x & 0xFFFF0000u);
                            tg2 = __uint_as_float((vg.y & 0xFFFFu) << 16);
                            tg3 = __uint_as_float(vg.y & 0xFFFF0000u);
                            tg4 = __uint_as_float((vg.z & 0xFFFFu) << 16);
                            tg5 = __uint_as_float(vg.z & 0xFFFF0000u);
                            tg6 = __uint_as_float((vg.w & 0xFFFFu) << 16);
                            tg7 = __uint_as_float(vg.w & 0xFFFF0000u);
                        }
                    }

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        if constexpr (std::is_same_v<T_y, float>) {
                            const float4 * yf4 = (const float4 *) (y2 + int64_t(j) * stride_col_y2) + (int64_t) col8 * 2;
                            const float4 ylo = yf4[0];
                            const float4 yhi = yf4[1];
                            ggml_cuda_mad(sumf[j], tx0, ylo.x);
                            ggml_cuda_mad(sumf[j], tx1, ylo.y);
                            ggml_cuda_mad(sumf[j], tx2, ylo.z);
                            ggml_cuda_mad(sumf[j], tx3, ylo.w);
                            ggml_cuda_mad(sumf[j], tx4, yhi.x);
                            ggml_cuda_mad(sumf[j], tx5, yhi.y);
                            ggml_cuda_mad(sumf[j], tx6, yhi.z);
                            ggml_cuda_mad(sumf[j], tx7, yhi.w);
                            if constexpr (has_fusion) {
                                if (use_gate) {
                                    ggml_cuda_mad(sumf_gate[j], tg0, ylo.x);
                                    ggml_cuda_mad(sumf_gate[j], tg1, ylo.y);
                                    ggml_cuda_mad(sumf_gate[j], tg2, ylo.z);
                                    ggml_cuda_mad(sumf_gate[j], tg3, ylo.w);
                                    ggml_cuda_mad(sumf_gate[j], tg4, yhi.x);
                                    ggml_cuda_mad(sumf_gate[j], tg5, yhi.y);
                                    ggml_cuda_mad(sumf_gate[j], tg6, yhi.z);
                                    ggml_cuda_mad(sumf_gate[j], tg7, yhi.w);
                                }
                            }
                        } else {
                            const uint4 vy = ((const uint4 *) y2)[int64_t(j) * stride_col_y8 + col8];
                            const float ty0 = __uint_as_float((vy.x & 0xFFFFu) << 16);
                            const float ty1 = __uint_as_float(vy.x & 0xFFFF0000u);
                            const float ty2 = __uint_as_float((vy.y & 0xFFFFu) << 16);
                            const float ty3 = __uint_as_float(vy.y & 0xFFFF0000u);
                            const float ty4 = __uint_as_float((vy.z & 0xFFFFu) << 16);
                            const float ty5 = __uint_as_float(vy.z & 0xFFFF0000u);
                            const float ty6 = __uint_as_float((vy.w & 0xFFFFu) << 16);
                            const float ty7 = __uint_as_float(vy.w & 0xFFFF0000u);
                            ggml_cuda_mad(sumf[j], tx0, ty0);
                            ggml_cuda_mad(sumf[j], tx1, ty1);
                            ggml_cuda_mad(sumf[j], tx2, ty2);
                            ggml_cuda_mad(sumf[j], tx3, ty3);
                            ggml_cuda_mad(sumf[j], tx4, ty4);
                            ggml_cuda_mad(sumf[j], tx5, ty5);
                            ggml_cuda_mad(sumf[j], tx6, ty6);
                            ggml_cuda_mad(sumf[j], tx7, ty7);
                            if constexpr (has_fusion) {
                                if (use_gate) {
                                    ggml_cuda_mad(sumf_gate[j], tg0, ty0);
                                    ggml_cuda_mad(sumf_gate[j], tg1, ty1);
                                    ggml_cuda_mad(sumf_gate[j], tg2, ty2);
                                    ggml_cuda_mad(sumf_gate[j], tg3, ty3);
                                    ggml_cuda_mad(sumf_gate[j], tg4, ty4);
                                    ggml_cuda_mad(sumf_gate[j], tg5, ty5);
                                    ggml_cuda_mad(sumf_gate[j], tg6, ty6);
                                    ggml_cuda_mad(sumf_gate[j], tg7, ty7);
                                }
                            }
                        }
                    }
                }
            } else {
            const int * x2 = (const int *) x;
            const int * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const int *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const int tmpx = x2[col2];
                int tmpx_gate = 0;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                    const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                    ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                            const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                            ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                        }
                    }
                }
            }
            }
#else
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
            [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const nv_bfloat162 *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const nv_bfloat162 tmpx = x2[col2];
                [[maybe_unused]] nv_bfloat162 tmpx_gate;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
#endif
        } else if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            const T_y2 * y2 = (const T_y2 *) y;
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = mmvf_load_fp8x2(x, col2);
                float2 tmpx_gate = {};
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = mmvf_load_fp8x2(gate_x, col2);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx, tmpy);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                        }
                    }
                }
            }
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            // one write per warp
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        buf_iw_gate[tid/warp_size] = sumf_gate[j];
                    }
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (ids && channel_x < 0) {
            if (fusion.out_silu_dst != nullptr && row < fusion.out_silu_rows) {
                float * silu_dst = fusion.out_silu_dst + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst;
                silu_dst[tid * int64_t(fusion.out_silu_stride_col) + row] = 0.0f;
            } else {
                dst[tid*stride_col_dst + row] = 0.0f;
            }
            return;
        }
        if (use_scale) {
            value *= x_scale[ids ? channel_x : 0];
        }
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_scale) {
                gate_value *= gate_scale[ids ? channel_x : 0];
            }
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
        if (fusion.has_out_scale) {
            value *= fusion.out_scale;
        }
        if (fusion.out_silu_dst != nullptr && row < fusion.out_silu_rows) {
            float * silu_dst = fusion.out_silu_dst + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst;
            silu_dst[tid * int64_t(fusion.out_silu_stride_col) + row] = ggml_cuda_op_silu_single(value);
            return;
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,
            x_scale, gate_scale, sumf_gate);
    }
    if constexpr (!std::is_same_v<T, ggml_fp8_e4m3_t>) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
    }
}

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_out_epilogue = fusion.has_out_scale || fusion.out_silu_dst != nullptr;
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr || has_out_epilogue;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, T_y>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }
    if (has_out_epilogue && !(fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
            fusion.x_scale != nullptr || fusion.gate_scale != nullptr)) {
        ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, T_y>, launch_params,
            x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        return;
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id, T_y>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

#if defined(GGML_USE_HIP)
typedef unsigned int mmvf_u32x4 __attribute__((ext_vector_type(4)));
typedef float        mmvf_f32x4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ uint4 mmvf_ld_nt_u4(const uint4 * p) {
    const mmvf_u32x4 v = __builtin_nontemporal_load((const mmvf_u32x4 *) p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

static __device__ __forceinline__ float4 mmvf_ld_nt_f4(const float4 * p) {
    const mmvf_f32x4 v = __builtin_nontemporal_load((const mmvf_f32x4 *) p);
    return make_float4(v[0], v[1], v[2], v[3]);
}
#else
static __device__ __forceinline__ uint4  mmvf_ld_nt_u4(const uint4  * p) { return *p; }
static __device__ __forceinline__ float4 mmvf_ld_nt_f4(const float4 * p) { return *p; }
#endif

// 1-row-per-block BF16 vec128 GEMV for large-K, small-N shapes (e.g. Qwen4 hc_*_down_inject [8192x260])
// Uses non-temporal weight loads (zero Infinity Cache thrash) and optional out_scale + out_silu epilogue.
template <int nwarps, int ncols_dst, bool has_out_epilogue, typename T_y = float>
static __global__ void mul_mat_vec_bf16_rpb_vec128_rdna3(
        const nv_bfloat16 * __restrict__ x_ptr, const T_y * __restrict__ y_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst_ptr,
        const int ncols8, const int nrows,
        const int stride_row8, const int stride_col_y8, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x8, const int stride_channel_y8, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x8, const int stride_sample_y8, const int stride_sample_dst) {
    constexpr int warp_size = 32;
    constexpr int UNROLL    = 2;
    constexpr int step      = nwarps * warp_size;
    const int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }

    const int tid     = threadIdx.x;
    const int lane    = tid & (warp_size - 1);
    const int warp_id = tid / warp_size;

    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const uint4 * x_row8 = (const uint4 *) x_ptr
        + int64_t(sample_x) * stride_sample_x8
        + int64_t(channel_x) * stride_channel_x8
        + int64_t(row) * stride_row8;
    const char * y_base = (const char *) (y_ptr
        + int64_t(sample_dst) * (stride_sample_y8 * 8)
        + int64_t(channel_dst) * (stride_channel_y8 * 8));
    float * dst = dst_ptr + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst;

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

    auto acc_tile = [&](const uint4 vx, const int col8) {
        const float tx0 = __uint_as_float((vx.x & 0xFFFFu) << 16);
        const float tx1 = __uint_as_float(vx.x & 0xFFFF0000u);
        const float tx2 = __uint_as_float((vx.y & 0xFFFFu) << 16);
        const float tx3 = __uint_as_float(vx.y & 0xFFFF0000u);
        const float tx4 = __uint_as_float((vx.z & 0xFFFFu) << 16);
        const float tx5 = __uint_as_float(vx.z & 0xFFFF0000u);
        const float tx6 = __uint_as_float((vx.w & 0xFFFFu) << 16);
        const float tx7 = __uint_as_float(vx.w & 0xFFFF0000u);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if constexpr (std::is_same_v<T_y, float>) {
                const float4 * yf4 = (const float4 *) (y_base + (int64_t(j) * stride_col_y8 + col8) * 8 * sizeof(float));
                const float4 ylo = yf4[0];
                const float4 yhi = yf4[1];
                ggml_cuda_mad(sumf[j], tx0, ylo.x);
                ggml_cuda_mad(sumf[j], tx1, ylo.y);
                ggml_cuda_mad(sumf[j], tx2, ylo.z);
                ggml_cuda_mad(sumf[j], tx3, ylo.w);
                ggml_cuda_mad(sumf[j], tx4, yhi.x);
                ggml_cuda_mad(sumf[j], tx5, yhi.y);
                ggml_cuda_mad(sumf[j], tx6, yhi.z);
                ggml_cuda_mad(sumf[j], tx7, yhi.w);
            } else {
                const uint4 vy = *((const uint4 *) (y_base + (int64_t(j) * stride_col_y8 + col8) * 8 * sizeof(nv_bfloat16)));
                ggml_cuda_mad(sumf[j], tx0, __uint_as_float((vy.x & 0xFFFFu) << 16));
                ggml_cuda_mad(sumf[j], tx1, __uint_as_float(vy.x & 0xFFFF0000u));
                ggml_cuda_mad(sumf[j], tx2, __uint_as_float((vy.y & 0xFFFFu) << 16));
                ggml_cuda_mad(sumf[j], tx3, __uint_as_float(vy.y & 0xFFFF0000u));
                ggml_cuda_mad(sumf[j], tx4, __uint_as_float((vy.z & 0xFFFFu) << 16));
                ggml_cuda_mad(sumf[j], tx5, __uint_as_float(vy.z & 0xFFFF0000u));
                ggml_cuda_mad(sumf[j], tx6, __uint_as_float((vy.w & 0xFFFFu) << 16));
                ggml_cuda_mad(sumf[j], tx7, __uint_as_float(vy.w & 0xFFFF0000u));
            }
        }
    };

    int col8 = tid;
    for (; col8 + (UNROLL - 1) * step < ncols8; col8 += UNROLL * step) {
        uint4 vx[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            vx[u] = mmvf_ld_nt_u4(x_row8 + col8 + u * step);
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            acc_tile(vx[u], col8 + u * step);
        }
    }
    for (; col8 < ncols8; col8 += step) {
        acc_tile(mmvf_ld_nt_u4(x_row8 + col8), col8);
    }

    __shared__ float buf_iw[ncols_dst][nwarps];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float wsum = warp_reduce_sum<warp_size, true>(sumf[j]);
        if (lane == 0) {
            buf_iw[j][warp_id] = wsum;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float val = (lane < nwarps) ? buf_iw[j][lane] : 0.0f;
            val = warp_reduce_sum<warp_size, true>(val);
            if (lane == 0) {
                if constexpr (has_out_epilogue) {
                    if (fusion.has_out_scale) {
                        val *= fusion.out_scale;
                    }
                    if (fusion.out_silu_dst != nullptr && row < fusion.out_silu_rows) {
                        float * silu_dst = fusion.out_silu_dst
                            + int64_t(sample_dst) * stride_sample_dst
                            + int64_t(channel_dst) * stride_channel_dst;
                        silu_dst[int64_t(j) * int64_t(fusion.out_silu_stride_col) + row] = ggml_cuda_op_silu_single(val);
                        continue;
                    }
                }
                dst[int64_t(j) * stride_col_dst + row] = val;
            }
        }
    }
}

// 1-row-per-block F32 float4 GEMV for large-K, small-N shapes (e.g. Qwen4 ffn_gate_inp [2048x256])
template <int nwarps, int ncols_dst>
static __global__ void mul_mat_vec_f32_rpb_vec128_rdna3(
        const float * __restrict__ x_ptr, const float * __restrict__ y_ptr, float * __restrict__ dst_ptr,
        const int ncols4, const int nrows,
        const int stride_row4, const int stride_col_y4, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x4, const int stride_channel_y4, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x4, const int stride_sample_y4, const int stride_sample_dst) {
    constexpr int warp_size = 32;
    constexpr int UNROLL    = 2;
    constexpr int step      = nwarps * warp_size;
    const int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }

    const int tid     = threadIdx.x;
    const int lane    = tid & (warp_size - 1);
    const int warp_id = tid / warp_size;

    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const float4 * x_row4 = (const float4 *) x_ptr
        + int64_t(sample_x) * stride_sample_x4
        + int64_t(channel_x) * stride_channel_x4
        + int64_t(row) * stride_row4;
    const float4 * y_base4 = (const float4 *) y_ptr
        + int64_t(sample_dst) * stride_sample_y4
        + int64_t(channel_dst) * stride_channel_y4;
    float * dst = dst_ptr + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst;

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

    int col4 = tid;
    for (; col4 + (UNROLL - 1) * step < ncols4; col4 += UNROLL * step) {
        float4 vx[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            vx[u] = mmvf_ld_nt_f4(x_row4 + col4 + u * step);
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int cu = col4 + u * step;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 vy = y_base4[int64_t(j) * stride_col_y4 + cu];
                ggml_cuda_mad(sumf[j], vx[u].x, vy.x);
                ggml_cuda_mad(sumf[j], vx[u].y, vy.y);
                ggml_cuda_mad(sumf[j], vx[u].z, vy.z);
                ggml_cuda_mad(sumf[j], vx[u].w, vy.w);
            }
        }
    }
    for (; col4 < ncols4; col4 += step) {
        const float4 vx = mmvf_ld_nt_f4(x_row4 + col4);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 vy = y_base4[int64_t(j) * stride_col_y4 + col4];
            ggml_cuda_mad(sumf[j], vx.x, vy.x);
            ggml_cuda_mad(sumf[j], vx.y, vy.y);
            ggml_cuda_mad(sumf[j], vx.z, vy.z);
            ggml_cuda_mad(sumf[j], vx.w, vy.w);
        }
    }

    __shared__ float buf_iw[ncols_dst][nwarps];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float wsum = warp_reduce_sum<warp_size, true>(sumf[j]);
        if (lane == 0) {
            buf_iw[j][warp_id] = wsum;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float val = (lane < nwarps) ? buf_iw[j][lane] : 0.0f;
            val = warp_reduce_sum<warp_size, true>(val);
            if (lane == 0) {
                dst[int64_t(j) * stride_col_dst + row] = val;
            }
        }
    }
}

template <int rows_per_warp, int nwarps, int ncols_dst, typename T_y = float>
static __global__ void mul_mat_vec_bf16_vec128_rdna3(
        const nv_bfloat16 * __restrict__ x_ptr, const T_y * __restrict__ y_ptr, float * __restrict__ dst_ptr,
        const int ncols8, const int nrows,
        const int stride_row8, const int stride_col_y8, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x8, const int stride_channel_y8, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x8, const int stride_sample_y8, const int stride_sample_dst) {
    constexpr int warp_size = 32;
    const int tid = threadIdx.x;
    const int lane = tid & (warp_size - 1);
    const int warp_id = tid / warp_size;
    const int row_base = (blockIdx.x * nwarps + warp_id) * rows_per_warp;
    if (row_base >= nrows) {
        return;
    }

    const int channel_dst = blockIdx.y;
    const int sample_dst = blockIdx.z;
    const int channel_x = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x  = fastdiv((uint32_t) sample_dst, sample_ratio);

    const uint4 * x_base8 = (const uint4 *) x_ptr
        + int64_t(sample_x) * stride_sample_x8
        + int64_t(channel_x) * stride_channel_x8
        + int64_t(row_base) * stride_row8;
    const char * y_base = (const char *) (y_ptr + int64_t(sample_dst) * (stride_sample_y8 * 8) + int64_t(channel_dst) * (stride_channel_y8 * 8));
    float * dst = dst_ptr + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst;

    float sumf[rows_per_warp][ncols_dst];
#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[r][j] = 0.0f;
        }
    }

    for (int col8 = lane; col8 < ncols8; col8 += warp_size) {
        float ty[ncols_dst][8];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if constexpr (std::is_same_v<T_y, float>) {
                const float4 * yf4 = (const float4 *) (y_base + (int64_t(j) * stride_col_y8 + col8) * 8 * sizeof(float));
                const float4 ylo = yf4[0];
                const float4 yhi = yf4[1];
                ty[j][0] = ylo.x; ty[j][1] = ylo.y; ty[j][2] = ylo.z; ty[j][3] = ylo.w;
                ty[j][4] = yhi.x; ty[j][5] = yhi.y; ty[j][6] = yhi.z; ty[j][7] = yhi.w;
            } else {
                const uint4 vy = *((const uint4 *) (y_base + (int64_t(j) * stride_col_y8 + col8) * 8 * sizeof(nv_bfloat16)));
                ty[j][0] = __uint_as_float((vy.x & 0xFFFFu) << 16);
                ty[j][1] = __uint_as_float(vy.x & 0xFFFF0000u);
                ty[j][2] = __uint_as_float((vy.y & 0xFFFFu) << 16);
                ty[j][3] = __uint_as_float(vy.y & 0xFFFF0000u);
                ty[j][4] = __uint_as_float((vy.z & 0xFFFFu) << 16);
                ty[j][5] = __uint_as_float(vy.z & 0xFFFF0000u);
                ty[j][6] = __uint_as_float((vy.w & 0xFFFFu) << 16);
                ty[j][7] = __uint_as_float(vy.w & 0xFFFF0000u);
            }
        }

#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            if (row_base + r < nrows) {
                const uint4 vx = x_base8[int64_t(r) * stride_row8 + col8];
                const float tx0 = __uint_as_float((vx.x & 0xFFFFu) << 16);
                const float tx1 = __uint_as_float(vx.x & 0xFFFF0000u);
                const float tx2 = __uint_as_float((vx.y & 0xFFFFu) << 16);
                const float tx3 = __uint_as_float(vx.y & 0xFFFF0000u);
                const float tx4 = __uint_as_float((vx.z & 0xFFFFu) << 16);
                const float tx5 = __uint_as_float(vx.z & 0xFFFF0000u);
                const float tx6 = __uint_as_float((vx.w & 0xFFFFu) << 16);
                const float tx7 = __uint_as_float(vx.w & 0xFFFF0000u);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    ggml_cuda_mad(sumf[r][j], tx0, ty[j][0]);
                    ggml_cuda_mad(sumf[r][j], tx1, ty[j][1]);
                    ggml_cuda_mad(sumf[r][j], tx2, ty[j][2]);
                    ggml_cuda_mad(sumf[r][j], tx3, ty[j][3]);
                    ggml_cuda_mad(sumf[r][j], tx4, ty[j][4]);
                    ggml_cuda_mad(sumf[r][j], tx5, ty[j][5]);
                    ggml_cuda_mad(sumf[r][j], tx6, ty[j][6]);
                    ggml_cuda_mad(sumf[r][j], tx7, ty[j][7]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        if (row_base + r < nrows) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float sum = warp_reduce_sum<warp_size, true>(sumf[r][j]);
                if (lane == 0) {
                    dst[int64_t(j) * stride_col_dst + row_base + r] = sum;
                }
            }
        }
    }
}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false, typename T_y = float>
void launch_mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    const bool has_basic_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    const bool has_out_epilogue = fusion.has_out_scale || fusion.out_silu_dst != nullptr;
    const bool mmvf_has_fusion  = has_basic_fusion || has_out_epilogue;

    if constexpr (std::is_same_v<T, float> && std::is_same_v<T_y, float> && !is_multi_token_id && ncols_dst <= 8) {
        if (!ids && !mmvf_has_fusion && warp_size == 32 && GGML_CUDA_CC_IS_RDNA3(cc) &&
                ncols >= 512 && nrows >= 64 && nrows <= 1024 && ncols % 4 == 0 &&
                stride_row % 4 == 0 && stride_col_y % 4 == 0 &&
                stride_channel_x % 4 == 0 && stride_channel_y % 4 == 0 &&
                stride_sample_x % 4 == 0 && stride_sample_y % 4 == 0 &&
                ((uintptr_t) x % 16 == 0) && ((uintptr_t) y % 16 == 0) &&
                nchannels_y == nchannels_dst) {
            constexpr int nw = 4;
            const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
            const dim3 block_dims(warp_size * nw, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = { block_nums, block_dims, 0, stream };
            ggml_cuda_kernel_launch(
                mul_mat_vec_f32_rpb_vec128_rdna3<nw, ncols_dst>, launch_params,
                x, y, dst, (int)(ncols / 4), (int) nrows,
                (int)(stride_row / 4), (int)(stride_col_y / 4), (int) stride_col_dst,
                channel_ratio_fd, (int)(stride_channel_x / 4), (int)(stride_channel_y / 4), (int) stride_channel_dst,
                sample_ratio_fd, (int)(stride_sample_x / 4), (int)(stride_sample_y / 4), (int) stride_sample_dst);
            return;
        }
    }

    if constexpr (std::is_same_v<T, nv_bfloat16> && !is_multi_token_id && ncols_dst <= 8) {
        if (!ids && !has_basic_fusion && warp_size == 32 && GGML_CUDA_CC_IS_RDNA3(cc) &&
                ncols >= 2048 && nrows >= 64 && nrows <= 1024 && ncols % 8 == 0 &&
                stride_row % 8 == 0 && stride_col_y % 8 == 0 &&
                stride_channel_x % 8 == 0 && stride_channel_y % 8 == 0 &&
                stride_sample_x % 8 == 0 && stride_sample_y % 8 == 0 &&
                ((uintptr_t) x % 16 == 0) && ((uintptr_t) y % 16 == 0) &&
                nchannels_y == nchannels_dst) {
            constexpr int nw = 8;
            const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
            const dim3 block_dims(warp_size * nw, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = { block_nums, block_dims, 0, stream };
            if (has_out_epilogue) {
                ggml_cuda_kernel_launch(
                    mul_mat_vec_bf16_rpb_vec128_rdna3<nw, ncols_dst, true, T_y>, launch_params,
                    x, y, fusion, dst, (int)(ncols / 8), (int) nrows,
                    (int)(stride_row / 8), (int)(stride_col_y / 8), (int) stride_col_dst,
                    channel_ratio_fd, (int)(stride_channel_x / 8), (int)(stride_channel_y / 8), (int) stride_channel_dst,
                    sample_ratio_fd, (int)(stride_sample_x / 8), (int)(stride_sample_y / 8), (int) stride_sample_dst);
            } else {
                ggml_cuda_kernel_launch(
                    mul_mat_vec_bf16_rpb_vec128_rdna3<nw, ncols_dst, false, T_y>, launch_params,
                    x, y, fusion, dst, (int)(ncols / 8), (int) nrows,
                    (int)(stride_row / 8), (int)(stride_col_y / 8), (int) stride_col_dst,
                    channel_ratio_fd, (int)(stride_channel_x / 8), (int)(stride_channel_y / 8), (int) stride_channel_dst,
                    sample_ratio_fd, (int)(stride_sample_x / 8), (int)(stride_sample_y / 8), (int) stride_sample_dst);
            }
            return;
        }
    }

    if constexpr (std::is_same_v<T, nv_bfloat16> && !is_multi_token_id && ncols_dst <= 8) {
        if (!ids && !mmvf_has_fusion && warp_size == 32 && GGML_CUDA_CC_IS_RDNA(cc) &&
                ncols <= 14336 && nrows >= 64 && ncols % 8 == 0 &&
                stride_row % 8 == 0 && stride_col_y % 8 == 0 &&
                stride_channel_x % 8 == 0 && stride_channel_y % 8 == 0 &&
                stride_sample_x % 8 == 0 && stride_sample_y % 8 == 0 &&
                ((uintptr_t) x % 16 == 0) && ((uintptr_t) y % 16 == 0) &&
                nchannels_y == nchannels_dst) {
            if (ncols <= 1024) {
                constexpr int rpw = ncols_dst <= 4 ? 2 : 1;
                constexpr int nw  = 4;
                constexpr int rpb = rpw * nw;
                const dim3 block_nums((nrows + rpb - 1) / rpb, nchannels_dst, nsamples_or_ntokens);
                const dim3 block_dims(warp_size * nw, 1, 1);
                const ggml_cuda_kernel_launch_params launch_params = { block_nums, block_dims, 0, stream };
                ggml_cuda_kernel_launch(
                    mul_mat_vec_bf16_vec128_rdna3<rpw, nw, ncols_dst, T_y>, launch_params,
                    x, y, dst, (int)(ncols / 8), (int) nrows,
                    (int)(stride_row / 8), (int)(stride_col_y / 8), (int) stride_col_dst,
                    channel_ratio_fd, (int)(stride_channel_x / 8), (int)(stride_channel_y / 8), (int) stride_channel_dst,
                    sample_ratio_fd, (int)(stride_sample_x / 8), (int)(stride_sample_y / 8), (int) stride_sample_dst);
                return;
            } else if (ncols_dst <= 4 && ncols <= 2048) {
                constexpr int rpw = 1;
                constexpr int nw  = 1;
                constexpr int rpb = rpw * nw;
                const dim3 block_nums((nrows + rpb - 1) / rpb, nchannels_dst, nsamples_or_ntokens);
                const dim3 block_dims(warp_size * nw, 1, 1);
                const ggml_cuda_kernel_launch_params launch_params = { block_nums, block_dims, 0, stream };
                ggml_cuda_kernel_launch(
                    mul_mat_vec_bf16_vec128_rdna3<rpw, nw, ncols_dst, T_y>, launch_params,
                    x, y, dst, (int)(ncols / 8), (int) nrows,
                    (int)(stride_row / 8), (int)(stride_col_y / 8), (int) stride_col_dst,
                    channel_ratio_fd, (int)(stride_channel_x / 8), (int)(stride_channel_y / 8), (int) stride_channel_dst,
                    sample_ratio_fd, (int)(stride_sample_x / 8), (int)(stride_sample_y / 8), (int) stride_sample_dst);
                return;
            } else if (ncols_dst >= 6) {
                constexpr int rpw = 1;
                constexpr int nw  = 4;
                constexpr int rpb = rpw * nw;
                const dim3 block_nums((nrows + rpb - 1) / rpb, nchannels_dst, nsamples_or_ntokens);
                const dim3 block_dims(warp_size * nw, 1, 1);
                const ggml_cuda_kernel_launch_params launch_params = { block_nums, block_dims, 0, stream };
                ggml_cuda_kernel_launch(
                    mul_mat_vec_bf16_vec128_rdna3<rpw, nw, ncols_dst, T_y>, launch_params,
                    x, y, dst, (int)(ncols / 8), (int) nrows,
                    (int)(stride_row / 8), (int)(stride_col_y / 8), (int) stride_col_dst,
                    channel_ratio_fd, (int)(stride_channel_x / 8), (int)(stride_channel_y / 8), (int) stride_channel_dst,
                    sample_ratio_fd, (int)(stride_sample_x / 8), (int)(stride_sample_y / 8), (int) stride_sample_dst);
                return;
            }
        }
    }

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T, typename type_acc, typename T_y>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template<typename T, typename T_y>
static void mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_UNDEFINED) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    // a BF16 src1 only for BF16 and FP8 weights
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 ||
                       (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3)));
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) src0->data % alignof(uint16_t) == 0);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    const enum ggml_prec prec = fast_fp16_available(cc) && !(fusion && fusion->gate) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1 || fusion->has_out_scale || fusion->out_silu_dst != nullptr);
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_F8_E4M3);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) fusion->gate->data % alignof(uint16_t) == 0);
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        fusion_local.out_scale = fusion->out_scale;
        fusion_local.has_out_scale = fusion->has_out_scale;
        if (fusion->out_silu_dst) {
            GGML_ASSERT(fusion->out_silu_dst->type == GGML_TYPE_F32);
            fusion_local.out_silu_dst = (float *) fusion->out_silu_dst->data;
            fusion_local.out_silu_rows = fusion->out_silu_rows;
            fusion_local.out_silu_stride_col = (uint32_t) (fusion->out_silu_dst->nb[1] / sizeof(float));
        }
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F8_E4M3: {
            const ggml_fp8_e4m3_t * src0_d = (const ggml_fp8_e4m3_t *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream());
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream());
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, int cc, int warp_size, int64_t ne11, bool mul_mat_id) {
    const ggml_type type_src0 = src0->type;
    const int64_t * src0_ne = src0->ne;
    const size_t * src0_nb = src0->nb;

    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type_src0);
    if (src0_nb[0] != ts) {
        return false;
    }

    if (!ggml_cuda_is_aligned(src0, 2*ts)) {
        return false;
    }

    // MMVF reads a BF16 src1 only for BF16 and FP8 weights
    if (type_src1 == GGML_TYPE_BF16 && type_src0 != GGML_TYPE_BF16 && type_src0 != GGML_TYPE_F8_E4M3) {
        return false;
    }

    if (mul_mat_id) {
        // FP8 experts on all GPUs, F32/F16/BF16 experts on AMD, and BF16 experts with a BF16 src1, which MMF can not read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        switch (type_src0) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
                return ne11 <= MMVF_MAX_BATCH_SIZE && (GGML_CUDA_CC_IS_AMD(cc) || type_src1 == GGML_TYPE_BF16);
            case GGML_TYPE_F8_E4M3:
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            default:
                return false;
        }
    }

    switch (type_src0) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                // MMF tiles 32 rows per block, so a matrix of few rows leaves most SMs idle while MMVF runs a block
                // per row: with a long enough K, MMVF wins for the small batches of speculative decoding as long as
                // its work (rows x batch) stays small relative to the SM count, with a budget that grows with K
                if (src0_small && src0_ne[0] >= 1024) {
                    const bool    blackwell = cc >= GGML_CUDA_CC_BLACKWELL;
                    const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
                    const int64_t max_ncols = blackwell ? MMVF_MAX_BATCH_SIZE : 5;
                    const int64_t max_k     = blackwell ? 6144 : 4096;
                    if (ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)) {
                        return true;
                    }
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3(cc) ? MMVF_MAX_BATCH_SIZE : 3);
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F8_E4M3:
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}

template <int nw, int ncols_dst>
static __global__ void mul_mat_vec_bf16_hc_pre_gated_rdna3(
        const nv_bfloat16 * __restrict__ w_up,
        const float       * __restrict__ lo,
        const float       * __restrict__ xn,
        float             * __restrict__ dst,
        const int n_embd,
        const int stride_lo,
        const int sx1,
        const int sx2,
        const int sd1,
        const float scale) {
    constexpr int warp_size = 32;
    constexpr int hc = 4;
    const int tid = threadIdx.x;
    const int lane = tid & (warp_size - 1);
    const int warp_id = tid / warp_size;
    const int e = blockIdx.x * nw + warp_id;

    __shared__ float s_lo[ncols_dst][256];
#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        s_lo[t][tid]       = lo[int64_t(t) * stride_lo + tid];
        s_lo[t][tid + 128] = lo[int64_t(t) * stride_lo + tid + 128];
    }
    __syncthreads();

    if (e >= n_embd) {
        return;
    }

    float ly[ncols_dst][8];
#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        const float4 * lp = (const float4 *) &s_lo[t][lane * 8];
        const float4 l0 = lp[0];
        const float4 l1 = lp[1];
        ly[t][0] = l0.x; ly[t][1] = l0.y; ly[t][2] = l0.z; ly[t][3] = l0.w;
        ly[t][4] = l1.x; ly[t][5] = l1.y; ly[t][6] = l1.z; ly[t][7] = l1.w;
    }

    const uint4 * w8 = (const uint4 *) w_up;
    float acc[ncols_dst];
#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        acc[t] = 0.0f;
    }

    // Issue all hc=4 non-temporal weight loads upfront to overlap GDDR6 latency and avoid L3 thrash.
    uint4 vx_all[hc];
#pragma unroll
    for (int s = 0; s < hc; ++s) {
        const int row = e + s * n_embd;
        vx_all[s] = mmvf_ld_nt_u4(w8 + int64_t(row) * 32 + lane);
    }

#pragma unroll
    for (int s = 0; s < hc; ++s) {
        const uint4 vx = vx_all[s];
        const float tx0 = __uint_as_float((vx.x & 0xFFFFu) << 16);
        const float tx1 = __uint_as_float(vx.x & 0xFFFF0000u);
        const float tx2 = __uint_as_float((vx.y & 0xFFFFu) << 16);
        const float tx3 = __uint_as_float(vx.y & 0xFFFF0000u);
        const float tx4 = __uint_as_float((vx.z & 0xFFFFu) << 16);
        const float tx5 = __uint_as_float(vx.z & 0xFFFF0000u);
        const float tx6 = __uint_as_float((vx.w & 0xFFFFu) << 16);
        const float tx7 = __uint_as_float(vx.w & 0xFFFF0000u);

#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            float dot = 0.0f;
            ggml_cuda_mad(dot, tx0, ly[t][0]);
            ggml_cuda_mad(dot, tx1, ly[t][1]);
            ggml_cuda_mad(dot, tx2, ly[t][2]);
            ggml_cuda_mad(dot, tx3, ly[t][3]);
            ggml_cuda_mad(dot, tx4, ly[t][4]);
            ggml_cuda_mad(dot, tx5, ly[t][5]);
            ggml_cuda_mad(dot, tx6, ly[t][6]);
            ggml_cuda_mad(dot, tx7, ly[t][7]);
            const float gate = warp_reduce_sum<warp_size, true>(dot);
            if (lane == 0) {
                const float xv = xn[int64_t(t) * sx2 + int64_t(s) * sx1 + e];
                acc[t] += xv * (1.0f / (1.0f + expf(-gate)));
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            dst[int64_t(t) * sd1 + e] = scale * acc[t];
        }
    }
}

template <int nw, int ncols_dst>
static __global__ void mul_mat_vec_q4_K_hc_pre_gated_rdna3(
        const block_q4_K * __restrict__ w_up,
        const float      * __restrict__ lo,
        const float      * __restrict__ xn,
        float            * __restrict__ dst,
        const int n_embd,
        const int stride_lo,
        const int sx1,
        const int sx2,
        const int sd1,
        const float scale) {
    constexpr int warp_size = 32;
    constexpr int hc = 4;
    const int tid = threadIdx.x;
    const int lane = tid & (warp_size - 1);
    const int warp_id = tid / warp_size;
    const int e = blockIdx.x * nw + warp_id;

    __shared__ float s_lo[ncols_dst][256];
#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        s_lo[t][tid]       = lo[int64_t(t) * stride_lo + tid];
        s_lo[t][tid + 128] = lo[int64_t(t) * stride_lo + tid + 128];
    }
    __syncthreads();

    if (e >= n_embd) {
        return;
    }

    float ly[ncols_dst][8];
#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            ly[t][2 * il + 0] = s_lo[t][64 * il + lane];
            ly[t][2 * il + 1] = s_lo[t][64 * il + 32 + lane];
        }
    }

    float acc[ncols_dst];
#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        acc[t] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < hc; ++s) {
        const int row = e + s * n_embd;
        const block_q4_K & bq = w_up[row];
        const float dall = float(__low2half(bq.dm));
        const float dmin = float(__high2half(bq.dm));

        float tx_lo[4], tx_hi[4];
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, mn1, sc2, mn2;
            get_scale_min_k4(2 * il + 0, bq.scales, sc1, mn1);
            get_scale_min_k4(2 * il + 1, bq.scales, sc2, mn2);
            const float d1 = dall * sc1;
            const float m1 = dmin * mn1;
            const float d2 = dall * sc2;
            const float m2 = dmin * mn2;
            const uint8_t q = bq.qs[32 * il + lane];
            tx_lo[il] = d1 * (q & 0xF) - m1;
            tx_hi[il] = d2 * (q >>  4) - m2;
        }

#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            float dot = 0.0f;
#pragma unroll
            for (int il = 0; il < 4; ++il) {
                ggml_cuda_mad(dot, tx_lo[il], ly[t][2 * il + 0]);
                ggml_cuda_mad(dot, tx_hi[il], ly[t][2 * il + 1]);
            }
            const float gate = warp_reduce_sum<warp_size, true>(dot);
            if (lane == 0) {
                const float xv = xn[int64_t(t) * sx2 + int64_t(s) * sx1 + e];
                acc[t] += xv * (1.0f / (1.0f + expf(-gate)));
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            dst[int64_t(t) * sd1 + e] = scale * acc[t];
        }
    }
}

void ggml_cuda_op_hc_up_pre_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst,
        float scale) {
    const int n_embd = (int) xn->ne[0];
    const int nt = (int) xn->ne[2];
    const int stride_lo = (int) (lo->nb[1] / sizeof(float));
    const int sx1 = (int) (xn->nb[1] / sizeof(float));
    const int sx2 = (int) (xn->nb[2] / sizeof(float));
    const int sd1 = (int) (dst->nb[1] / sizeof(float));

    constexpr int nw = 4;
    const dim3 block_nums((n_embd + nw - 1) / nw, 1, 1);
    const dim3 block_dims(32 * nw, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = { block_nums, block_dims, 0, ctx.stream() };

    const float * lo_ptr = (const float *) lo->data;
    const float * xn_ptr = (const float *) xn->data;
    float       * d_ptr  = (float *) dst->data;

    if (w_up->type == GGML_TYPE_Q4_K) {
        const block_q4_K * w_ptr = (const block_q4_K *) w_up->data;
        switch (nt) {
            case 1: ggml_cuda_kernel_launch(mul_mat_vec_q4_K_hc_pre_gated_rdna3<nw, 1>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
            case 2: ggml_cuda_kernel_launch(mul_mat_vec_q4_K_hc_pre_gated_rdna3<nw, 2>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
            case 3: ggml_cuda_kernel_launch(mul_mat_vec_q4_K_hc_pre_gated_rdna3<nw, 3>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
            case 4: ggml_cuda_kernel_launch(mul_mat_vec_q4_K_hc_pre_gated_rdna3<nw, 4>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
            case 5: ggml_cuda_kernel_launch(mul_mat_vec_q4_K_hc_pre_gated_rdna3<nw, 5>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
            case 6: ggml_cuda_kernel_launch(mul_mat_vec_q4_K_hc_pre_gated_rdna3<nw, 6>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
            case 7: ggml_cuda_kernel_launch(mul_mat_vec_q4_K_hc_pre_gated_rdna3<nw, 7>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
            case 8: ggml_cuda_kernel_launch(mul_mat_vec_q4_K_hc_pre_gated_rdna3<nw, 8>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
            default: GGML_ABORT("unsupported nt for hc_up_pre_gated");
        }
        return;
    }

    const nv_bfloat16 * w_ptr  = (const nv_bfloat16 *) w_up->data;

    switch (nt) {
        case 1: ggml_cuda_kernel_launch(mul_mat_vec_bf16_hc_pre_gated_rdna3<nw, 1>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
        case 2: ggml_cuda_kernel_launch(mul_mat_vec_bf16_hc_pre_gated_rdna3<nw, 2>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
        case 3: ggml_cuda_kernel_launch(mul_mat_vec_bf16_hc_pre_gated_rdna3<nw, 3>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
        case 4: ggml_cuda_kernel_launch(mul_mat_vec_bf16_hc_pre_gated_rdna3<nw, 4>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
        case 5: ggml_cuda_kernel_launch(mul_mat_vec_bf16_hc_pre_gated_rdna3<nw, 5>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
        case 6: ggml_cuda_kernel_launch(mul_mat_vec_bf16_hc_pre_gated_rdna3<nw, 6>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
        case 7: ggml_cuda_kernel_launch(mul_mat_vec_bf16_hc_pre_gated_rdna3<nw, 7>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
        case 8: ggml_cuda_kernel_launch(mul_mat_vec_bf16_hc_pre_gated_rdna3<nw, 8>, launch_params, w_ptr, lo_ptr, xn_ptr, d_ptr, n_embd, stride_lo, sx1, sx2, sd1, scale); break;
        default: GGML_ABORT("unsupported nt for hc_up_pre_gated");
    }
}
