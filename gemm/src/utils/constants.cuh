#pragma once

#include <cstdint>

namespace constants {

inline constexpr uint32_t RANDOM_SEED1 = 2026;
inline constexpr uint32_t RANDOM_SEED2 = 2027;
inline constexpr float ATOL = 1e-3f;
inline constexpr float RTOL = 1e-4f;
inline constexpr float EPSILON = 1e-6f;
inline constexpr float SGEMM_ALPHA = 1.0f;
inline constexpr float SGEMM_BETA = 0.0f;

// The values below are designed for A10. They vary with different GPU
// architectures. So the official implementation is to query the values from the
// device in runtime. But for demo, let's hardcode them for convenience.
inline constexpr int MAX_THREADS_PER_BLOCK = 1024;
inline constexpr int MAX_SHARED_MEMORY_SIZE_PER_BLOCK = 48 * 1024;

}  // namespace constants
