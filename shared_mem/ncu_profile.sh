#!/bin/sh
mkdir -p profile
ncu --set full -f -o ./profile/shared_mem_ncu_full ./debug/shared_mem
ncu --set detailed -f -o ./profile/shared_mem_ncu_detailed ./debug/shared_mem
