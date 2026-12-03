#!/bin/sh
# 一键编译生成所有目标文件

# 遇到错误立即退出，防止在配置失败时继续编译
set -e

# mkdir -p build && cd build
# cmake ..
# cmake --build . -j$(nproc)

# 现代 CMake 推荐的写法：直接指定源码目录 (-S) 和构建目录 (-B)
# 这样就不用在脚本里 cd 来回切换了，脚本执行完后终端依然在根目录
cmake -S . -B build

cmake --build build -j$(nproc)

echo 'Build done.'
