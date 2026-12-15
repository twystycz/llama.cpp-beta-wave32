#include "moe-weighted-reduction.cuh"

template <bool has_scale, int fixed_n_expert_used>
static __global__ void moe_weighted_reduction_f32_vec4(const float * __restrict__ experts,
                                                       const float * __restrict__ expert_scale,
                                                       const float * __restrict__ weights,
                                                       float * __restrict__ dst,
                                                       const int64_t n_embd4,
                                                       const int     n_expert_used_arg) {
    const int n_expert_used = fixed_n_expert_used > 0 ? fixed_n_expert_used : n_expert_used_arg;
    const int64_t token = blockIdx.x;
    const int64_t col4  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    const uint64_t first_row = (uint64_t) token * n_expert_used;

    __shared__ float s_w[16];
    if (threadIdx.x < n_expert_used) {
        const uint64_t row = first_row + threadIdx.x;
        const float    sc  = has_scale ? expert_scale[row] : 1.0f;
        s_w[threadIdx.x] = sc * weights[row];
    }
    __syncthreads();

    if (col4 >= n_embd4) {
        return;
    }

    const float4 * experts4 = (const float4 *) experts;
    const float w0 = s_w[0];
    const float4 e0 = experts4[first_row * n_embd4 + col4];
    float sum_x = e0.x * w0;
    float sum_y = e0.y * w0;
    float sum_z = e0.z * w0;
    float sum_w = e0.w * w0;

#pragma unroll
    for (int expert = 1; expert < n_expert_used; ++expert) {
        const float  w  = s_w[expert];
        const float4 ev = experts4[(first_row + expert) * n_embd4 + col4];
        sum_x += ev.x * w;
        sum_y += ev.y * w;
        sum_z += ev.z * w;
        sum_w += ev.w * w;
    }

    ((float4 *) dst)[(uint64_t) token * n_embd4 + col4] = make_float4(sum_x, sum_y, sum_z, sum_w);
}

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    const bool can_vec4 = (n_embd % 4 == 0) && n_expert_used >= 1 && n_expert_used <= 16 &&
        ((uintptr_t) experts % 16 == 0) && ((uintptr_t) dst % 16 == 0);
    if (can_vec4) {
        const int64_t n_embd4 = n_embd / 4;
        const int     threads = (n_tokens <= 4) ? 64 : 128;
        const dim3    blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        if (expert_scale != nullptr) {
            if (n_expert_used == 8) {
                moe_weighted_reduction_f32_vec4<true, 8>
                    <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd4, 8);
            } else {
                moe_weighted_reduction_f32_vec4<true, 0>
                    <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd4, n_expert_used);
            }
        } else {
            if (n_expert_used == 8) {
                moe_weighted_reduction_f32_vec4<false, 8>
                    <<<blocks, threads, 0, stream>>>(experts, nullptr, weights, dst, n_embd4, 8);
            } else {
                moe_weighted_reduction_f32_vec4<false, 0>
                    <<<blocks, threads, 0, stream>>>(experts, nullptr, weights, dst, n_embd4, n_expert_used);
            }
        }
        return;
    }

    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
