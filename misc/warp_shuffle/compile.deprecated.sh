#!/bin/sh
# 早期手写该shell脚本构建，后全面迁移至CMake，该旧脚本作为纪念保留:)
mkdir -p debug
nvcc -O3 -arch=sm_86 -lineinfo -Wno-deprecated-gpu-targets warp_shuffle.cu -o ./debug/warp_shuffle
