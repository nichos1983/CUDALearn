# 收集 gemm/src 下所有源文件（.cu 和 .cpp）
file(GLOB_RECURSE GEMM_SOURCES CONFIGURE_DEPENDS "src/*.cu" "src/*.cpp")

add_executable(sgemm_bench ${GEMM_SOURCES})

target_include_directories(sgemm_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# gemm 需要链接 cuBLAS（用于参考实现）
target_link_libraries(sgemm_bench PRIVATE CUDA::cublas)
