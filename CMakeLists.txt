cmake_minimum_required(VERSION 3.18)
project(CUDALearn LANGUAGES CXX CUDA)

# 使用 C++17 与 CUDA 17 标准（与代码中的 inline constexpr 等特性兼容）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 为 nvcc 统一设置编译选项（优化级别、架构、行号信息）
# 架构 sm_86 对应你的 A10；-lineinfo 便于 Nsight 分析
add_compile_options(
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_86>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
)

# 生成 compile_commands.json，供 clangd 使用
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 查找 CUDA Toolkit（CMake 3.17+ 推荐方式）
find_package(CUDAToolkit REQUIRED)

# 添加子目录
add_subdirectory(gemm)
add_subdirectory(misc)
