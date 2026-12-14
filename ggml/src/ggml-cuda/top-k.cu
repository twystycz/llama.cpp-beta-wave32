#include "argmax.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    if (x <= 1) {
        return 1;
    }
    int64_t n = 1;
    while (n < (int64_t) x) {
        n *= 2;
    }
    return (int) n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __device__ __forceinline__ void top_k_select_bin_parallel(
        const int * __restrict__ histogram,
        int * __restrict__ warp_sums,
        uint32_t & s_prefix,
        uint32_t & s_prefix_mask,
        int & s_rank,
        const int shift) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(BLOCK_SIZE == NBINS, "BLOCK_SIZE must match NBINS");

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int bin  = (NBINS - 1) - tid;
    const int count = histogram[bin];

    int warp_val = count;
#pragma unroll
    for (int offset = 1; offset < warp_size; offset <<= 1) {
        const int up = ggml_cuda_shfl_up(warp_val, offset, warp_size);
        if (lane >= offset) {
            warp_val += up;
        }
    }
    if (lane == warp_size - 1) {
        warp_sums[warp] = warp_val;
    }
    __syncthreads();

    if (warp == 0) {
        int ws = (lane < nwarps) ? warp_sums[lane] : 0;
#pragma unroll
        for (int offset = 1; offset < nwarps; offset <<= 1) {
            const int up = ggml_cuda_shfl_up(ws, offset, warp_size);
            if (lane >= offset) {
                ws += up;
            }
        }
        if (lane < nwarps) {
            warp_sums[lane] = ws;
        }
    }
    __syncthreads();

    const int rank = s_rank;
    const int prev_warps = (warp > 0) ? warp_sums[warp - 1] : 0;
    const int inc = prev_warps + warp_val;
    const int exc = inc - count;

    __syncthreads();

    if ((exc < rank && inc >= rank) || (tid == NBINS - 1 && inc < rank)) {
        s_rank = max(1, rank - exc);
        s_prefix |= (uint32_t) bin << shift;
        s_prefix_mask |= (uint32_t) (NBINS - 1) << shift;
    }
    __syncthreads();
}

#if !defined(CUB_TOP_K_AVAILABLE) && !defined(GGML_CUDA_USE_CUB)
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_wave32_single_block(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int ncols,
        const int k) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;

    __shared__ int      histogram[NBINS];
    __shared__ int      warp_sums[nwarps];
    __shared__ int      s_warp_gt[nwarps];
    __shared__ int      s_warp_eq[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rank;

    if (tid == 0) {
        s_prefix      = 0;
        s_prefix_mask = 0;
        s_rank        = k;
    }

    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        histogram[tid] = 0;
        __syncthreads();

        const uint32_t cur_prefix      = s_prefix;
        const uint32_t cur_prefix_mask = s_prefix_mask;
        for (int64_t col = tid; col < (int64_t) ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & cur_prefix_mask) == cur_prefix) {
                atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        top_k_select_bin_parallel<BLOCK_SIZE, RADIX_BITS>(
            histogram, warp_sums, s_prefix, s_prefix_mask, s_rank, shift);
    }

    const uint32_t threshold = s_prefix;
    const int rank = s_rank;

    const int64_t warp_cols  = (int64_t) ((ncols + BLOCK_SIZE - 1) / BLOCK_SIZE) * warp_size;
    const int64_t warp_begin = (int64_t) warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int w_gt = 0;
    int w_eq = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            w_gt++;
        } else if (key == threshold) {
            w_eq++;
        }
    }
    w_gt = warp_reduce_sum<warp_size>(w_gt);
    w_eq = warp_reduce_sum<warp_size>(w_eq);
    if (lane == 0) {
        s_warp_gt[warp] = w_gt;
        s_warp_eq[warp] = w_eq;
    }
    __syncthreads();

    int gt_pos = 0;
    int eq_pos = 0;
    for (int w = 0; w < warp; ++w) {
        gt_pos += s_warp_gt[w];
        eq_pos += s_warp_eq[w];
    }

    const int eq_end = min(eq_pos + w_eq, rank);
    const ggml_cuda_thread_mask_t lower_mask = (((ggml_cuda_thread_mask_t) 1) << lane) - 1;
    for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
        const int64_t col = tile + lane;
        bool is_gt = false;
        bool is_eq = false;
        if (col < warp_end) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            is_gt = key > threshold;
            is_eq = key == threshold;
        }
        const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(is_gt);
        const ggml_cuda_thread_mask_t eq_mask = ggml_cuda_ballot(is_eq);
        if (is_gt) {
            const int out_pos = gt_pos + ggml_cuda_popc(gt_mask & lower_mask);
            if (out_pos >= 0 && out_pos < k) {
                row_dst[out_pos] = (int) col;
            }
        } else if (is_eq) {
            const int tie_idx = eq_pos + ggml_cuda_popc(eq_mask & lower_mask);
            const int out_pos = (k - rank) + tie_idx;
            if (tie_idx < eq_end && out_pos >= 0 && out_pos < k) {
                row_dst[out_pos] = (int) col;
            }
        }
        gt_pos += ggml_cuda_popc(gt_mask);
        eq_pos += ggml_cuda_popc(eq_mask);
    }
}
#endif // !defined(CUB_TOP_K_AVAILABLE) && !defined(GGML_CUDA_USE_CUB)

static __global__ void top_k_copy_prefix(
        const int * __restrict__ src,
        int * __restrict__ dst,
        const int ncols,
        const int k) {
    const int row = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col < k) {
        dst[(size_t) row * k + col] = src[(size_t) row * ncols + col];
    }
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int      histogram[NBINS];
    __shared__ int      warp_sums[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rank;

    if (tid == 0) {
        const top_k_radix_state state = states[row];
        s_prefix      = state.prefix;
        s_prefix_mask = state.prefix_mask;
        s_rank        = state.rank;
    }

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    top_k_select_bin_parallel<BLOCK_SIZE, RADIX_BITS>(
        histogram, warp_sums, s_prefix, s_prefix_mask, s_rank, shift);

    if (tid == 0) {
        states[row].prefix      = s_prefix;
        states[row].prefix_mask = s_prefix_mask;
        states[row].rank        = s_rank;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + (int64_t) warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);
    const ggml_cuda_thread_mask_t lower_mask = (((ggml_cuda_thread_mask_t) 1) << lane) - 1;

    int nties = 0;
    for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
        const int64_t col = tile + lane;
        bool is_gt = false;
        if (col < warp_end) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            is_gt = key > threshold;
            if (key == threshold) {
                nties++;
            }
        }
        const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(is_gt);
        if (gt_mask != 0) {
            int base_pos = 0;
            if (lane == 0) {
                base_pos = atomicAdd(&state->greater_count, ggml_cuda_popc(gt_mask));
            }
            base_pos = ggml_cuda_shfl(base_pos, 0, warp_size);
            if (is_gt) {
                const int out_pos = base_pos + ggml_cuda_popc(gt_mask & lower_mask);
                if (out_pos >= 0 && out_pos < k) {
                    row_dst[out_pos] = (int) col;
                }
            }
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & lower_mask);
        const int out_pos = k - rank + tie_pos;
        if (is_tie && tie_pos < pos_end && out_pos >= 0 && out_pos < k) {
            row_dst[out_pos] = (int) col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int max_blocks = nrows == 1 ? 96 : 64;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, max_blocks);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        const dim3 copy_blocks(iter_nrows, (k + 255) / 256, 1);
        const dim3 copy_threads(256, 1, 1);
        top_k_copy_prefix<<<copy_blocks, copy_threads, 0, stream>>>(tmp, dst, ncols, k);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    if (k <= 0 || ncols <= 0 || nrows <= 0) {
        return;
    }
    GGML_ASSERT(k <= ncols);

    if (k == 1 && ncols > 16384) {
        ggml_cuda_argmax(ctx, dst);
        return;
    }

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if ((size_t) ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

#if !defined(CUB_TOP_K_AVAILABLE) && !defined(GGML_CUDA_USE_CUB)
    if (ncols <= 16384 || (nrows >= 16 && ncols <= 65536)) {
        GGML_ASSERT(nrows <= INT_MAX);
        constexpr int BLOCK_SIZE = 256;
        constexpr int RADIX_BITS = 8;
        top_k_wave32_single_block<BLOCK_SIZE, RADIX_BITS>
            <<<(unsigned int) nrows, BLOCK_SIZE, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        return;
    }
#endif // !defined(CUB_TOP_K_AVAILABLE) && !defined(GGML_CUDA_USE_CUB)

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
