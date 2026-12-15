#include "common.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float       * __restrict__ dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sw0,
        int64_t sw1_4,
        int64_t sw2_4,
        int64_t sd1_4,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n_embd4) {
        return;
    }
    const int64_t it = blockIdx.y;

    ggml_cuda_pdl_sync();

    const float4 * x4 = (const float4 *) x + it * sx2_4 + i4;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if constexpr (gated) {
        const float4 * w4 = (const float4 *) weights + it * sw2_4 + i4;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float4 xv = x4[ih * sx1_4];
            const float4 wv = w4[ih * sw1_4];
            sum.x += xv.x * (1.0f / (1.0f + expf(-wv.x)));
            sum.y += xv.y * (1.0f / (1.0f + expf(-wv.y)));
            sum.z += xv.z * (1.0f / (1.0f + expf(-wv.z)));
            sum.w += xv.w * (1.0f / (1.0f + expf(-wv.w)));
        }
    } else {
        const float * wp = weights + it * sw1_4;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float4 xv = x4[ih * sx1_4];
            const float  wv = wp[ih * sw0];
            sum.x += xv.x * wv;
            sum.y += xv.y * wv;
            sum.z += xv.z * wv;
            sum.w += xv.w * wv;
        }
    }

    ((float4 *) dst)[it * sd1_4 + i4] = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        float       * __restrict__ dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_4,
        int64_t sd2_4,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n_embd4) {
        return;
    }
    const int64_t it = blockIdx.y;

    ggml_cuda_pdl_sync();

    const float4 xv = ((const float4 *) x)[it * sx1_4 + i4];
    const float4 * r4 = (const float4 *) residual + it * sr2_4 + i4;
    float4 * d4 = (float4 *) dst + it * sd2_4 + i4;

    if constexpr (has_comb) {
        float4 r_arr[DSV4_HC];
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            r_arr[isrc] = r4[isrc * sr1_4];
        }
        for (int64_t idst = 0; idst < hc; ++idst) {
            float p = post[idst * sp0 + it * sp1];
            if constexpr (gated) {
                p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
            }
            float4 sum = make_float4(xv.x * p, xv.y * p, xv.z * p, xv.w * p);
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float c = comb[idst * sc0 + isrc * sc1 + it * sc2];
                sum.x += r_arr[isrc].x * c;
                sum.y += r_arr[isrc].y * c;
                sum.z += r_arr[isrc].z * c;
                sum.w += r_arr[isrc].w * c;
            }
            d4[idst * sd1_4] = sum;
        }
    } else {
        for (int64_t idst = 0; idst < hc; ++idst) {
            float p = post[idst * sp0 + it * sp1];
            if constexpr (gated) {
                p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
            }
            const float4 rv = r4[idst * sr1_4];
            d4[idst * sd1_4] = make_float4(xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
        }
    }
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const bool can_vec4 = (n_embd % 4 == 0) &&
        nbx0 == sizeof(float) && nbd0 == sizeof(float) &&
        (nbx1 % 16 == 0) && (nbx2 % 16 == 0) && (nbd1 % 16 == 0) &&
        ((uintptr_t) x->data % 16 == 0) && ((uintptr_t) dst->data % 16 == 0) &&
        (!gated || (nbw0 == sizeof(float) && (nbw1 % 16 == 0) && (nbw2 % 16 == 0) && ((uintptr_t) weights->data % 16 == 0)));

    const int block_size = 256;
    if (can_vec4) {
        const int64_t n_embd4 = n_embd / 4;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, (unsigned int) n_tokens, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        auto kernel = gated ? dsv4_hc_pre_f32_vec4<true> : dsv4_hc_pre_f32_vec4<false>;
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd4, hc,
                nbx1 / 16, nbx2 / 16,
                nbw0 / sizeof(float), gated ? nbw1 / 16 : nbw1 / sizeof(float), nbw2 / 16,
                nbd1 / 16, scale);
        return;
    }

    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const bool can_vec4 = (n_embd % 4 == 0) && (!comb || hc <= DSV4_HC) &&
        nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float) &&
        (nbx1 % 16 == 0) && (nbr1 % 16 == 0) && (nbr2 % 16 == 0) && (nbd1 % 16 == 0) && (nbd2 % 16 == 0) &&
        ((uintptr_t) x->data % 16 == 0) && ((uintptr_t) residual->data % 16 == 0) && ((uintptr_t) dst->data % 16 == 0);

    const int block_size = 256;
    if (can_vec4) {
        const int64_t n_embd4 = n_embd / 4;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, (unsigned int) n_tokens, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        auto kernel = comb ? (gated ? dsv4_hc_post_f32_vec4<true,  true> : dsv4_hc_post_f32_vec4<true,  false>)
                           : (gated ? dsv4_hc_post_f32_vec4<false, true> : dsv4_hc_post_f32_vec4<false, false>);
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
                n_embd4, hc,
                nbx1 / 16,
                nbr1 / 16, nbr2 / 16,
                nbp0 / sizeof(float), nbp1 / sizeof(float),
                nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                nbd1 / 16, nbd2 / 16,
                gate_in, gate_out);
        return;
    }

    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}

template <bool has_shexp>
static __global__ void dsv4_hc_post_rms_norm_mul_f32(
        const float * __restrict__ x_or_moe,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ w_norm,
        float       * __restrict__ dst_post,
        float       * __restrict__ dst_norm,
        const float * __restrict__ w_sh,
        const float * __restrict__ cur,
        const float * __restrict__ shexp,
        int sx1, int sr1, int sr2,
        int sp0, int sp1,
        int sd1, int sd2,
        int sn1, int sn2,
        int scur1, int sshexp1,
        float gate_in, float gate_out, float eps) {
    constexpr int n_embd = 2048;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.x;
    const int idst = blockIdx.x;
    const int it   = blockIdx.y;

    float sh_gate = 0.0f;
    if constexpr (has_shexp) {
        const float4 * w4   = (const float4 *) w_sh;
        const float4 * cur4 = (const float4 *) (cur + (int64_t) it * scur1);
        const float4 a0 = w4[tid];
        const float4 a1 = w4[tid + 256];
        const float4 b0 = cur4[tid];
        const float4 b1 = cur4[tid + 256];
        float dot = a0.x * b0.x + a0.y * b0.y + a0.z * b0.z + a0.w * b0.w
                  + a1.x * b1.x + a1.y * b1.y + a1.z * b1.z + a1.w * b1.w;
        dot = warp_reduce_sum<warp_size>(dot);
        __shared__ float s_dot[256 / warp_size];
        if ((tid & (warp_size - 1)) == 0) {
            s_dot[tid / warp_size] = dot;
        }
        __syncthreads();
        __shared__ float s_gate;
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 256 / warp_size; ++w) {
                tot += s_dot[w];
            }
            s_gate = 1.0f / (1.0f + expf(-tot));
        }
        __syncthreads();
        sh_gate = s_gate;
    }

    const float p = gate_out * (1.0f / (1.0f + expf(-(gate_in * post[(int64_t) idst * sp0 + (int64_t) it * sp1]))));

    const float4 * x4_ptr = (const float4 *) (x_or_moe + (int64_t) it * sx1);
    const float4 * r4_ptr = (const float4 *) (residual + (int64_t) idst * sr1 + (int64_t) it * sr2);
    float4       * d4_ptr = (float4 *)       (dst_post + (int64_t) idst * sd1 + (int64_t) it * sd2);

    float4 x0 = x4_ptr[tid];
    float4 x1 = x4_ptr[tid + 256];
    if constexpr (has_shexp) {
        const float4 * sh4_ptr = (const float4 *) (shexp + (int64_t) it * sshexp1);
        const float4 sh0 = sh4_ptr[tid];
        const float4 sh1 = sh4_ptr[tid + 256];
        x0.x += sh0.x * sh_gate; x0.y += sh0.y * sh_gate; x0.z += sh0.z * sh_gate; x0.w += sh0.w * sh_gate;
        x1.x += sh1.x * sh_gate; x1.y += sh1.y * sh_gate; x1.z += sh1.z * sh_gate; x1.w += sh1.w * sh_gate;
    }

    const float4 r0 = r4_ptr[tid];
    const float4 r1 = r4_ptr[tid + 256];

    float4 res0, res1;
    res0.x = r0.x + x0.x * p; res0.y = r0.y + x0.y * p; res0.z = r0.z + x0.z * p; res0.w = r0.w + x0.w * p;
    res1.x = r1.x + x1.x * p; res1.y = r1.y + x1.y * p; res1.z = r1.z + x1.z * p; res1.w = r1.w + x1.w * p;

    d4_ptr[tid]       = res0;
    d4_ptr[tid + 256] = res1;

    float sum_sq = res0.x * res0.x + res0.y * res0.y + res0.z * res0.z + res0.w * res0.w
                 + res1.x * res1.x + res1.y * res1.y + res1.z * res1.z + res1.w * res1.w;
    sum_sq = warp_reduce_sum<warp_size>(sum_sq);

    __shared__ float s_sum[256 / warp_size];
    if ((tid & (warp_size - 1)) == 0) {
        s_sum[tid / warp_size] = sum_sq;
    }
    __syncthreads();

    __shared__ float s_inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 256 / warp_size; ++w) {
            tot += s_sum[w];
        }
        s_inv_rms = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const float4 * wn4_ptr = (const float4 *) (w_norm + (int64_t) idst * n_embd);
    const float4 wn0 = wn4_ptr[tid];
    const float4 wn1 = wn4_ptr[tid + 256];

    float4 out0, out1;
    out0.x = res0.x * inv_rms * wn0.x; out0.y = res0.y * inv_rms * wn0.y; out0.z = res0.z * inv_rms * wn0.z; out0.w = res0.w * inv_rms * wn0.w;
    out1.x = res1.x * inv_rms * wn1.x; out1.y = res1.y * inv_rms * wn1.y; out1.z = res1.z * inv_rms * wn1.z; out1.w = res1.w * inv_rms * wn1.w;

    float4 * n4_ptr = (float4 *) (dst_norm + (int64_t) idst * sn1 + (int64_t) it * sn2);
    n4_ptr[tid]       = out0;
    n4_ptr[tid + 256] = out1;
}

template <bool has_shexp>
__launch_bounds__(256, 2)
static __global__ void dsv4_hc_post_rms_norm_mul_1cta_f32(
        const float * __restrict__ x_or_moe,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ w_norm,
        float       * __restrict__ dst_post,
        float       * __restrict__ dst_norm,
        const float * __restrict__ w_sh,
        const float * __restrict__ cur,
        const float * __restrict__ shexp,
        int sx1, int sr1, int sr2,
        int sp0, int sp1,
        int sd1, int sd2,
        int sn1, int sn2,
        int scur1, int sshexp1,
        float gate_in, float gate_out, float eps) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = 256 / warp_size;
    const int tid = threadIdx.x;
    const int it  = blockIdx.x;
    const int warp_id = tid / warp_size;
    const int lane    = tid & (warp_size - 1);

    float sh_gate = 0.0f;
    if constexpr (has_shexp) {
        const float4 * w4   = (const float4 *) w_sh;
        const float4 * cur4 = (const float4 *) (cur + (int64_t) it * scur1);
        const float4 a0 = w4[tid];
        const float4 a1 = w4[tid + 256];
        const float4 b0 = cur4[tid];
        const float4 b1 = cur4[tid + 256];
        float dot = a0.x * b0.x + a0.y * b0.y + a0.z * b0.z + a0.w * b0.w
                  + a1.x * b1.x + a1.y * b1.y + a1.z * b1.z + a1.w * b1.w;
        dot = warp_reduce_sum<warp_size>(dot);
        __shared__ float s_dot[nwarps];
        if (lane == 0) {
            s_dot[warp_id] = dot;
        }
        __syncthreads();
        __shared__ float s_gate;
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < nwarps; ++w) {
                tot += s_dot[w];
            }
            s_gate = 1.0f / (1.0f + expf(-tot));
        }
        __syncthreads();
        sh_gate = s_gate;
    }

    const float4 * x4_ptr = (const float4 *) (x_or_moe + (int64_t) it * sx1);
    float4 x0 = x4_ptr[tid];
    float4 x1 = x4_ptr[tid + 256];
    if constexpr (has_shexp) {
        const float4 * sh4_ptr = (const float4 *) (shexp + (int64_t) it * sshexp1);
        const float4 sh0 = sh4_ptr[tid];
        const float4 sh1 = sh4_ptr[tid + 256];
        x0.x += sh0.x * sh_gate; x0.y += sh0.y * sh_gate; x0.z += sh0.z * sh_gate; x0.w += sh0.w * sh_gate;
        x1.x += sh1.x * sh_gate; x1.y += sh1.y * sh_gate; x1.z += sh1.z * sh_gate; x1.w += sh1.w * sh_gate;
    }

    __shared__ float s_sum[hc][nwarps];
    __shared__ float s_inv_rms[hc];

    float4 res0[hc];
    float4 res1[hc];
#pragma unroll
    for (int idst = 0; idst < hc; ++idst) {
        const float p = gate_out * (1.0f / (1.0f + expf(-(gate_in * post[(int64_t) idst * sp0 + (int64_t) it * sp1]))));
        const float4 * r4_ptr = (const float4 *) (residual + (int64_t) idst * sr1 + (int64_t) it * sr2);
        float4       * d4_ptr = (float4 *)       (dst_post + (int64_t) idst * sd1 + (int64_t) it * sd2);

        const float4 r0 = r4_ptr[tid];
        const float4 r1 = r4_ptr[tid + 256];
        res0[idst].x = r0.x + x0.x * p; res0[idst].y = r0.y + x0.y * p; res0[idst].z = r0.z + x0.z * p; res0[idst].w = r0.w + x0.w * p;
        res1[idst].x = r1.x + x1.x * p; res1[idst].y = r1.y + x1.y * p; res1[idst].z = r1.z + x1.z * p; res1[idst].w = r1.w + x1.w * p;

        d4_ptr[tid]       = res0[idst];
        d4_ptr[tid + 256] = res1[idst];

        float sum_sq = res0[idst].x * res0[idst].x + res0[idst].y * res0[idst].y + res0[idst].z * res0[idst].z + res0[idst].w * res0[idst].w
                     + res1[idst].x * res1[idst].x + res1[idst].y * res1[idst].y + res1[idst].z * res1[idst].z + res1[idst].w * res1[idst].w;
        sum_sq = warp_reduce_sum<warp_size>(sum_sq);
        if (lane == 0) {
            s_sum[idst][warp_id] = sum_sq;
        }
    }
    __syncthreads();

    if (tid < hc) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            tot += s_sum[tid][w];
        }
        s_inv_rms[tid] = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();

#pragma unroll
    for (int idst = 0; idst < hc; ++idst) {
        const float inv_rms = s_inv_rms[idst];
        const float4 * wn4_ptr = (const float4 *) (w_norm + (int64_t) idst * n_embd);
        const float4 wn0 = wn4_ptr[tid];
        const float4 wn1 = wn4_ptr[tid + 256];

        float4 out0, out1;
        out0.x = res0[idst].x * inv_rms * wn0.x; out0.y = res0[idst].y * inv_rms * wn0.y;
        out0.z = res0[idst].z * inv_rms * wn0.z; out0.w = res0[idst].w * inv_rms * wn0.w;
        out1.x = res1[idst].x * inv_rms * wn1.x; out1.y = res1[idst].y * inv_rms * wn1.y;
        out1.z = res1[idst].z * inv_rms * wn1.z; out1.w = res1[idst].w * inv_rms * wn1.w;

        float4 * n4_ptr = (float4 *) (dst_norm + (int64_t) idst * sn1 + (int64_t) it * sn2);
        n4_ptr[tid]       = out0;
        n4_ptr[tid + 256] = out1;
    }
}

void ggml_cuda_op_dsv4_hc_post_rms_norm_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x_or_moe, const ggml_tensor * residual, const ggml_tensor * post,
        const ggml_tensor * w_norm, ggml_tensor * dst_post, ggml_tensor * dst_norm,
        float gate_in, float gate_out, float eps,
        const ggml_tensor * w_sh, const ggml_tensor * cur, const ggml_tensor * shexp) {
    GGML_ASSERT(x_or_moe->ne[0] == 2048 && residual->ne[1] == 4);
    const int hc = (int) residual->ne[1];
    const int nt = (int) residual->ne[2];
    const int sx1 = (int) (x_or_moe->nb[1] / sizeof(float));
    const int sr1 = (int) (residual->nb[1] / sizeof(float));
    const int sr2 = (int) (residual->nb[2] / sizeof(float));
    const int sp0 = (int) (post->nb[0] / sizeof(float));
    const int sp1 = (int) (post->nb[1] / sizeof(float));
    const int sd1 = (int) (dst_post->nb[1] / sizeof(float));
    const int sd2 = (int) (dst_post->nb[2] / sizeof(float));
    const int sn1 = (int) (dst_norm->nb[1] / sizeof(float));
    const int sn2 = (int) (dst_norm->nb[2] / sizeof(float));
    const int scur1   = cur   ? (int) (cur->nb[1]   / sizeof(float)) : 0;
    const int sshexp1 = shexp ? (int) (shexp->nb[1] / sizeof(float)) : 0;

    static const int hc_1cta_min_nt = [] {
        const char * env = getenv("GGML_HIP_HC_1CTA_MODE");
        if (env != nullptr) {
            const int v = std::atoi(env);
            if (v < 0) {
                return INT32_MAX;
            }
            return v == 0 ? 1 : v;
        }
        return 8;
    }();
    const bool use_1cta = (nt >= hc_1cta_min_nt);
    if (use_1cta) {
        const dim3 grid_1(nt, 1, 1);
        const dim3 block_1(256, 1, 1);
        const ggml_cuda_kernel_launch_params lp_1(grid_1, block_1, 0, ctx.stream());
        if (w_sh != nullptr) {
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_1cta_f32<true>, lp_1,
                (const float *) x_or_moe->data, (const float *) residual->data, (const float *) post->data,
                (const float *) w_norm->data, (float *) dst_post->data, (float *) dst_norm->data,
                (const float *) w_sh->data, (const float *) cur->data, (const float *) shexp->data,
                sx1, sr1, sr2, sp0, sp1, sd1, sd2, sn1, sn2, scur1, sshexp1,
                gate_in, gate_out, eps);
        } else {
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_1cta_f32<false>, lp_1,
                (const float *) x_or_moe->data, (const float *) residual->data, (const float *) post->data,
                (const float *) w_norm->data, (float *) dst_post->data, (float *) dst_norm->data,
                nullptr, nullptr, nullptr,
                sx1, sr1, sr2, sp0, sp1, sd1, sd2, sn1, sn2, 0, 0,
                gate_in, gate_out, eps);
        }
        return;
    }

    const dim3 grid_dims(hc, nt, 1);
    const dim3 block_dims(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    if (w_sh != nullptr) {
        ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_f32<true>, launch_params,
            (const float *) x_or_moe->data, (const float *) residual->data, (const float *) post->data,
            (const float *) w_norm->data, (float *) dst_post->data, (float *) dst_norm->data,
            (const float *) w_sh->data, (const float *) cur->data, (const float *) shexp->data,
            sx1, sr1, sr2, sp0, sp1, sd1, sd2, sn1, sn2, scur1, sshexp1,
            gate_in, gate_out, eps);
    } else {
        ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_f32<false>, launch_params,
            (const float *) x_or_moe->data, (const float *) residual->data, (const float *) post->data,
            (const float *) w_norm->data, (float *) dst_post->data, (float *) dst_norm->data,
            nullptr, nullptr, nullptr,
            sx1, sr1, sr2, sp0, sp1, sd1, sd2, sn1, sn2, 0, 0,
            gate_in, gate_out, eps);
    }
}
