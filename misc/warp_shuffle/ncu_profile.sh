#!/bin/sh
mkdir -p profile
ncu --set full -f -o ./profile/warp_shuffle_ncu ../../build/misc/warp_shuffle
