#!/bin/sh
mkdir -p profile
nsys profile --force-overwrite=true -o ./profile/gemm_nsys ../build/gemm/sgemm_bench -profile 1024
