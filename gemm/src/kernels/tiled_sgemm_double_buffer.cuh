#pragma once

#include "../utils/constants.cuh"
#include "../utils/cuda_utils.cuh"

/**
 * @brief SGEMM Kernel using shared memory tiling with double buffering.
 * A: M x K
 * B: K x N
 * C: M x N
 * CTA output tile: BM x BN
 * K tile: BK
 *
 * The kernel is based on the function tiled_sgemm_kernel() while adding double
 * buffer logic.
 * Each CTA computes a BM x BN output tile and iterates over K in chunks of
 * BK using two sets of shared memory buffers (As[2], Bs[2]) so that loading
 * the next K tile overlaps with computing the current K tile.
 *
 * Each thread computes ROWS_PER_THREAD = BM / THREADS_M output elements
 * in one output column.
 */
template <int BM, int BN, int BK, int THREADS_M>
__global__ void tiled_sgemm_double_buffer_kernel(const float* __restrict__ A,
                                                 const float* __restrict__ B,
                                                 float* __restrict__ C, int M,
                                                 int K, int N, int lda, int ldb,
                                                 int ldc) {
    static_assert(BM > 0 && BN > 0 && BK > 0,
                  "Tile dimensions must be positive");
    static_assert(THREADS_M > 0, "THREADS_M must be positive");
    static_assert(BM % THREADS_M == 0, "BM must be divisible by THREADS_M");
    static_assert(THREADS_M * BN <= constants::MAX_THREADS_PER_BLOCK,
                  "The CTA thread count exceeds the device limit");

    // Ensure the doubled shared memory requirement does not exceed the device
    // limit.
    static_assert(2 * (BM * BK + BK * BN) * sizeof(float) <=
                      constants::MAX_SHARED_MEMORY_SIZE_PER_BLOCK,
                  "Double buffer size exceeds the shared memory limit!");

    constexpr int ROWS_PER_THREAD = BM / THREADS_M;
    constexpr int NUM_THREADS = THREADS_M * BN;

    // Double buffers for shared memory
    __shared__ float As[2][BM][BK];
    __shared__ float Bs[2][BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BN + tx;

    const int block_row_start = blockIdx.y * BM;
    const int block_col_start = blockIdx.x * BN;

    float accumulator[ROWS_PER_THREAD] = {};

    const int num_k_tiles = ceil_div(K, BK);

    // Prologue: Pre-load the first K tile (tile = 0) into buffer 0.
    for (int idx = tid; idx < BM * BK; idx += NUM_THREADS) {
        const int local_row = idx / BK;
        const int local_k = idx % BK;
        const int global_row = block_row_start + local_row;
        const int global_k = local_k;  // tile 0

        As[0][local_row][local_k] = (global_row < M && global_k < K)
                                        ? A[global_row * lda + global_k]
                                        : 0.0f;
    }

    for (int idx = tid; idx < BK * BN; idx += NUM_THREADS) {
        const int local_k = idx / BN;
        const int local_col = idx % BN;
        const int global_k = local_k;  // tile 0
        const int global_col = block_col_start + local_col;

        Bs[0][local_k][local_col] = (global_k < K && global_col < N)
                                        ? B[global_k * ldb + global_col]
                                        : 0.0f;
    }

    // Wait for the first tile to be ready
    __syncthreads();

    // Main Loop: Compute on current buffer, prefetch next tile into the other.
    for (int tile = 0; tile < num_k_tiles; tile++) {
        const int read_buf = tile % 2;
        const int write_buf = (tile + 1) % 2;

        // Prefetch the next K tile into the write buffer before consuming the
        // current shared-memory tile so memory latency can overlap with
        // computation.
        if (tile + 1 < num_k_tiles) {
            const int next_tile_k_start = (tile + 1) * BK;

            for (int idx = tid; idx < BM * BK; idx += NUM_THREADS) {
                const int local_row = idx / BK;
                const int local_k = idx % BK;
                const int global_row = block_row_start + local_row;
                const int global_k = next_tile_k_start + local_k;

                As[write_buf][local_row][local_k] =
                    (global_row < M && global_k < K)
                        ? A[global_row * lda + global_k]
                        : 0.0f;
            }

            for (int idx = tid; idx < BK * BN; idx += NUM_THREADS) {
                const int local_k = idx / BN;
                const int local_col = idx % BN;
                const int global_k = next_tile_k_start + local_k;
                const int global_col = block_col_start + local_col;

                Bs[write_buf][local_k][local_col] =
                    (global_k < K && global_col < N)
                        ? B[global_k * ldb + global_col]
                        : 0.0f;
            }
        }

        // Accumulate the current K tile. The hardware and compiler can overlap
        // these computation instructions with the memory loads issued above.
#pragma unroll
        for (int k = 0; k < BK; k++) {
            const float b = Bs[read_buf][k][tx];

#pragma unroll
            for (int r = 0; r < ROWS_PER_THREAD; r++) {
                const int local_row = r * THREADS_M + ty;
                accumulator[r] += As[read_buf][local_row][k] * b;
            }
        }

        // Synchronize before the next iteration overwrites the read buffer.
        __syncthreads();
    }

    // Store the final output tile. Threads write their owned rows in the same
    // column.
#pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        const int local_row = r * THREADS_M + ty;
        const int global_row = block_row_start + local_row;
        const int global_col = block_col_start + tx;

        if (global_row < M && global_col < N) {
            C[global_row * ldc + global_col] = accumulator[r];
        }
    }
}

/**
 * @brief Launch the double-buffered tiled SGEMM kernel for row-major matrices
 * with explicit leading dimensions.
 *
 * lda, ldb, and ldc are physical row strides measured in elements. They may
 * be larger than the corresponding logical column counts to support padded
 * matrices and submatrix views.
 *
 * Preconditions:
 *   M, N, K >= 0
 *   lda >= K, ldb >= N, ldc >= N
 *   Device pointers refer to valid allocations whenever the corresponding
 *   matrix is accessed.
 *
 * If K == 0, the kernel writes zeros to C, consistent with C = A * B.
 */
template <int BM = 32, int BN = 32, int BK = 32, int THREADS_M = 8>
void launch_tiled_sgemm_double_buffer(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      float* __restrict__ C, int M, int K,
                                      int N, int lda, int ldb, int ldc,
                                      cudaStream_t stream = nullptr) {
    if (M == 0 || N == 0)
        return;

    const dim3 block(BN, THREADS_M);
    const dim3 grid(ceil_div(N, BN), ceil_div(M, BM));

    tiled_sgemm_double_buffer_kernel<BM, BN, BK, THREADS_M>
        <<<grid, block, 0, stream>>>(A, B, C, M, K, N, lda, ldb, ldc);

    CUDA_CHECK(cudaGetLastError());
}

/**
 * @brief Convenience launcher for compact row-major matrices with double
 * buffering. The physical row strides are set to the logical column counts.
 */
template <int BM = 32, int BN = 32, int BK = 32, int THREADS_M = 8>
void launch_tiled_sgemm_double_buffer_compact(const float* __restrict__ A,
                                              const float* __restrict__ B,
                                              float* __restrict__ C, int M,
                                              int K, int N,
                                              cudaStream_t stream = nullptr) {
    launch_tiled_sgemm_double_buffer<BM, BN, BK, THREADS_M>(A, B, C, M, K, N, K,
                                                            N, N, stream);
}
