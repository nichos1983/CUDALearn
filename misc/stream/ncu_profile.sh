#!/bin/sh
mkdir -p profile
ncu --set full -f -o ./profile/stream_ncu ../../build/misc/stream
