/**
 * SGEMM Optimization Benchmark.
 *
 * Benchmarks:
 * 1. Naive
 * 2. Tiled
 * 3. Bank conflict free
 * 4. Double buffer
 * 5. Tensor core
 * 6. cuBLAS reference
 */

#include <array>
#include <cstdio>
// #include <cmath>
// #include <cstdlib>
#include <string>
#include <vector>

#include "kernels/naive_sgemm.cuh"
#include "kernels/tiled_sgemm.cuh"
#include "kernels/tiled_sgemm_double_buffer.cuh"
#include "utils/benchmark.cuh"

struct BenchmarkMatrixSize {
    int M;
    int K;
    int N;
};

// Default mode parameters
inline constexpr int WARMUP_RUNS_OF_DEFAULT_MODE = 5;
inline constexpr int BENCHMARK_RUNS_OF_DEFAULT_MODE = 10;
constexpr std::array<BenchmarkMatrixSize, 8> MATRIX_SIZES_OF_DEFAULT_MODE = {{
    // Square matrices
    {256, 256, 256},
    {512, 512, 512},
    {1024, 1024, 1024},
    {2048, 2048, 2048},
    {4096, 4096, 4096},
    // Non-square matrices
    {1024, 512, 2048},
    {2048, 4096, 1024},
    // Non multiple of tile size
    {513, 257, 769},
}};

// Profile mode:
// Smaller workloads for easier kernel-level profiling.
inline constexpr int WARMUP_RUNS_OF_PROFILE_MODE = 1;
inline constexpr int BENCHMARK_RUNS_OF_PROFILE_MODE = 3;
constexpr std::array<BenchmarkMatrixSize, 6> MATRIX_SIZES_OF_PROFILE_MODE = {{
    // Square matrices
    {256, 256, 256},
    {512, 512, 512},
    {1024, 1024, 1024},
    {2048, 2048, 2048},
    // Non-square matrices
    {2048, 4096, 1024},
    // Non multiple of tile size
    {513, 257, 769},
}};

inline constexpr int PROFILE_SINGLE_MATRIX_SIZE_MIN = 0;
inline constexpr int PROFILE_SINGLE_MATRIX_SIZE_MAX = 4096;

void naive_kernel(const float* A, const float* B, float* C, int M, int K,
                  int N) {
    launch_naive_sgemm<32>(A, B, C, M, K, N);
}

template <int BM, int BN, int BK, int THREADS_M>
void tiled_kernel(const float* A, const float* B, float* C, int M, int K,
                  int N) {
    launch_tiled_sgemm_compact<BM, BN, BK, THREADS_M>(A, B, C, M, K, N);
}

template <int BM, int BN, int BK, int THREADS_M>
void tiled_double_buffer_kernel(const float* A, const float* B, float* C, int M,
                                int K, int N) {
    launch_tiled_sgemm_double_buffer_compact<BM, BN, BK, THREADS_M>(A, B, C, M,
                                                                    K, N);
}

void run_benchmark(int M, int K, int N, int warmup_runs, int benchmark_runs) {
    printf("\n");
    printf("============================================================\n");
    printf("                Benchmarking %d x %d x %d\n", M, K, N);
    printf("============================================================\n");

    SGEMMBenchmark benchmark;

    printf("\nRunning cuBLAS for reference...\n");
    benchmark.run_cublas(M, K, N, warmup_runs, benchmark_runs);

    printf("Running naive SGEMM...\n");
    benchmark.run_kernel("Naive", naive_kernel, M, K, N, warmup_runs,
                         benchmark_runs);

    printf("Running tiled SGEMM...\n");
    // These configurations vary the CTA output tile and thread mapping.
    // All use BK=32 so that the effect of BM, BN, and THREADS_M is easier
    // to compare in this first set of experiments.
    benchmark.run_kernel("Tiled 32_32_32_8", tiled_kernel<32, 32, 32, 8>, M, K,
                         N, warmup_runs, benchmark_runs);

    benchmark.run_kernel("Tiled 64_32_32_8", tiled_kernel<64, 32, 32, 8>, M, K,
                         N, warmup_runs, benchmark_runs);

    benchmark.run_kernel("Tiled 64_64_32_8", tiled_kernel<64, 64, 32, 8>, M, K,
                         N, warmup_runs, benchmark_runs);

    benchmark.run_kernel("Tiled 128_64_32_8", tiled_kernel<128, 64, 32, 8>, M,
                         K, N, warmup_runs, benchmark_runs);

    benchmark.run_kernel("Tiled 128_64_32_16", tiled_kernel<128, 64, 32, 16>, M,
                         K, N, warmup_runs, benchmark_runs);

    printf("Running tiled SGEMM with double buffer...\n");

    benchmark.run_kernel("DB 32_32_32_8",
                         tiled_double_buffer_kernel<32, 32, 32, 8>, M, K, N,
                         warmup_runs, benchmark_runs);

    benchmark.run_kernel("DB 64_32_32_8",
                         tiled_double_buffer_kernel<64, 32, 32, 8>, M, K, N,
                         warmup_runs, benchmark_runs);

    benchmark.run_kernel("DB 64_64_32_8",
                         tiled_double_buffer_kernel<64, 64, 32, 8>, M, K, N,
                         warmup_runs, benchmark_runs);

    // Might fail if shared memory exceeds 48KB limit
    benchmark.run_kernel("DB 128_64_32_8",
                         tiled_double_buffer_kernel<128, 64, 32, 8>, M, K, N,
                         warmup_runs, benchmark_runs);

    benchmark.print_results();
}

/**
 * @brief main
 *
 * Usage:
 * 1. ./main
 *    - Run in default mode.
 * 2. ./main -profile
 *    - Run in profile mode. Profile mode tests smaller matrices with few
 * runs to reduce overall profiling overhead.
 * 3. ./main -profile single_matrix_size
 *    - Run in profile mode and test one single square matrix size which is
 * specified by single_matrix_size. single_matrix_size is an integer in
 * range: (PROFILE_SINGLE_MATRIX_SIZE_MIN, PROFILE_SINGLE_MATRIX_SIZE_MAX].
 */
int main(int argc, char* argv[]) {
    printf("\n");
    printf("============================================================\n");
    printf("                SGEMM Benchmark Start...\n");
    printf("============================================================\n");

    print_gpu_info();

    // Profile mode uses fewer iterations and smaller matrices to reduce
    // profiling overhead and make individual kernel launches easier to inspect.
    const bool use_profile_mode =
        (argc > 1 && std::string(argv[1]) == "-profile");

    int single_matrix_size = 0;
    if (use_profile_mode && argc > 2) {
        single_matrix_size = std::stoi(argv[2]);
        if (single_matrix_size <= PROFILE_SINGLE_MATRIX_SIZE_MIN ||
            single_matrix_size > PROFILE_SINGLE_MATRIX_SIZE_MAX) {
            printf("Invalid matrix size %d. Must be in range(%d, %d]\n",
                   single_matrix_size, PROFILE_SINGLE_MATRIX_SIZE_MIN,
                   PROFILE_SINGLE_MATRIX_SIZE_MAX);
            return -1;
        }
    }

    printf("Using %s mode...\n", use_profile_mode ? "profile" : "default");
    if (use_profile_mode && single_matrix_size > 0)
        printf("Test single matrix size %d...\n", single_matrix_size);

    int warmup_runs = use_profile_mode ? WARMUP_RUNS_OF_PROFILE_MODE
                                       : WARMUP_RUNS_OF_DEFAULT_MODE;
    int benchmark_runs = use_profile_mode ? BENCHMARK_RUNS_OF_PROFILE_MODE
                                          : BENCHMARK_RUNS_OF_DEFAULT_MODE;

    auto matrix_sizes = [&]() -> std::vector<BenchmarkMatrixSize> {
        if (use_profile_mode) {
            if (single_matrix_size > 0)
                return {{single_matrix_size, single_matrix_size,
                         single_matrix_size}};
            else
                return {MATRIX_SIZES_OF_PROFILE_MODE.begin(),
                        MATRIX_SIZES_OF_PROFILE_MODE.end()};
        }
        return {MATRIX_SIZES_OF_DEFAULT_MODE.begin(),
                MATRIX_SIZES_OF_DEFAULT_MODE.end()};
    }();

    for (const auto& size : matrix_sizes) {
        run_benchmark(size.M, size.K, size.N, warmup_runs, benchmark_runs);
    }

    printf("\n");
    printf("============================================================\n");
    printf("                SGEMM Benchmark Complete!\n");
    printf("============================================================\n");
    return 0;
}
