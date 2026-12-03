#!/bin/sh
mkdir -p profile
# for tests except testMultiAddStream
# nsys profile -t cuda --force-overwrite=true -o ./profile/stream_report_serial ../../build/misc/stream
# nsys profile -t cuda --force-overwrite=true -o ./profile/stream_report_concurrent ../../build/misc/stream multi

#for test testMultiAddStream
nsys profile -t cuda --force-overwrite=true -o ./profile/stream_default ../../build/misc/stream
nsys profile -t cuda --force-overwrite=true -o ./profile/stream_nonblocking ../../build/misc/stream nonblocking
