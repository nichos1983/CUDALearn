#!/bin/sh
# 早期手写该shell脚本构建，后全面迁移至CMake，该旧脚本作为纪念保留:)
set -e
mkdir -p debug
nvcc -O3 -arch=sm_86 -lineinfo -Wno-deprecated-gpu-targets \
    ./src/main.cu \
    ./src/utils/benchmark.cu \
    ./src/utils/verifier.cu \
    ./src/utils/cuda_utils.cu \
    -lcublas \
    -o ./debug/main

echo 'Build done.'
