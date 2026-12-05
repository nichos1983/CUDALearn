# CUDALearn

## 📖 目录

- [TL;DR](#tldr)
- [工程说明](#工程说明)
  - [工程目录](#工程目录)
  - [/gemm 说明](#目录-gemm-说明)
  - [/misc 说明](#目录-misc-说明)
- [开发，构建和运行](#开发构建和运行)
  - [开发环境](#开发环境)
  - [运行和测试环境](#运行和测试环境)
  - [如何构建](#如何构建)
  - [如何运行](#如何运行)
  - [如何性能测试](#如何性能测试)
- [CuBLAS SGEMM](#cublas-sgemm)
- [Naive SGEMM](#naive-sgemm)
- [Tiled SGEMM](#tiled-sgemm)
  - [代码实现](#代码实现)
  - [测试配置](#测试配置)
  - [初步分析](#初步分析)
    - [模板配置的最优值](#模板配置的最优值)
    - [Summary 简要分析](#summary-简要分析)
  - [两个配置的对比分析](#两个配置的对比分析)
    - [问题](#问题)
    - [测试数据](#测试数据)
    - [Launch Statistics 和 Occupancy](#launch-statistics-和-occupancy)
    - [Speed Of Light 和 Workload Analysis](#speed-of-light-和-workload-analysis)
    - [预期外的 Bank Conflicts](#预期外的-bank-conflicts)
- [Tiled SGEMM with Double Buffer](#tiled-sgemm-with-double-buffer)
  - [代码实现](#代码实现-1)
  - [双缓冲的通用原理](#双缓冲的通用原理)
  - [💡跨越不同时空的“双缓冲”](#跨越不同时空的双缓冲)
  - [测试和初步分析](#测试和初步分析)
  - [进一步分析](#进一步分析)
- [What's Next?](#whats-next)

## TL;DR

**工程特点**

- 简易完整的 GEMM 性能测试框架，良好的框架和代码质量，一键构建和运行。
- 手写 SGEMM kernel，特定尺寸矩阵下的性能达到 cuBLAS 库的 50% 以上。
- 使用 Nsight Systems / Compute 对关键性能指标做深度分析，记录到本文档。
- 解析双缓冲技术，对比其在不同技术领域的同构性。

## 工程说明

该工程是笔者学习 CUDA 的代码实践，包括 GEMM 算子的实现，CUDA 核心概念和原理的测试，用 Nsight Systems / Compute 做性能测试和深度分析。

### 工程目录

```text
CUDALearn/
├── gemm/                    # GEMM 实现
│   └── src/kernels/
│       ├── naive_sgemm.cuh  # Naive sgemm kernel
│       ├── tiled_sgemm.cuh  # Tiled sgemm kernel
│       └── tiled_sgemm_double_buffer.cuh # 带双缓冲的 Tiled sgemm kernel
├── misc/                    # 部分 CUDA 核心概念和原理的简单测试
│   ├── shared_mem/          # 共享内存，矩阵转置，Bank conflicts
│   ├── stream/              # Stream 和 Event，多流并行
│   ├── vec_add/             # 向量相加
│   └── warp_shuffle/        # 用 Warp Shuffle 实现归约，向量求和与求积
├── scripts/                 # 仅供没有 CUDA 工具链的开发环境使用
├── assets/                  # ReadMe 文档里索引的资源文件
├── .clang-format            # Clang 代码风格规则配置文件
├── .clang-tidy              # Clang 代码静态检查规则配置文件
├── .clangd.template         # Clangd 语言服务器配置文件模板，需根据自己开发环境修改
├── CMakeLists.txt           # CMake 全局配置文件
├── compile.sh               # 一键生成所有目标文件
└── clean_build.sh           # 删除构建目录下的所有文件
```

### 目录 /gemm 说明

目录 /gemm 的代码，是该工程的重点部分。笔者以工业级代码为目标，追求框架质量和代码质量。对不同数据做了一定量的性能测试，并将分析结果记录成本文档。

Github cuda-foundations 工程的 sgemm-tutorial 的测试框架实现比较清晰，因此我在实现本工程的测试框架中参考了它的实现：
https://github.com/holtwood-systems/cuda-foundations/blob/master/01-sgemm-tutorial/README.md

但笔者对其做了较多的工程结构和逻辑上的改进，并重新实现了所有核心 gemm kernel。具体改动有：

**工程结构优化**
1. 更细粒度的文件，类和函数结构拆分。
2. 优化统一代码风格，消除大量clang-tidy警告。
3. 重构冗余代码，比如将类 SGEMMBenchmark 中相似的 `run()` 和 `runCublas()` 统一为 `run_internal()`。
4. 消除硬编码，常量统一配置管理。
5. 改进代码健壮性，使用部分新版C++语法，修复错误注释。


**逻辑优化**
1. 删减部分统计某些运行性能的逻辑。相应地，详细性能结果用Nsight工具分析。
2. 增加测试数据类型，比如测试非方阵尺寸以验证逻辑正确性。
3. 提供 default 和 profile 两种模式，profile 模式下测试更小尺寸的矩阵，以减少性能测试时间。
4. 优化测试结果打印格式，增加部分调试日志以方便查错。


**Kernel**
1. 重新实现所有 kernel。


### 目录 /misc 说明

目录 /misc 的代码是笔者学习 CUDA 早期时做的单元测试，仅做记录用，重要性较低，没有对代码质量和风格等做过多要求。

这部分代码的逻辑源头来自于两本经典书，但根据自己的需求做了改进和扩展：
- `Programming Massively Parallel Processors`
- `Professional CUDA C Programming`

> 注：本文档以下所有内容只针对 /gemm 部分做分析，不包含 /misc 的任何内容。


## 开发，构建和运行

### 开发环境

笔者自己的开发环境是 Mac 系统 VSCode + Clang 插件。由于 mac 本地没有 cuda 工具链的环境，但又需要 clang 帮我识别 cuda 库函数，能做自动代码补全，所以笔者在本地通过一些配置模拟了 cuda 环境，使得 clang 能正常识别。对于有真实 cuda 环境的用户，按照常规的配置即可。对于没有真实 cuda 环境的 mac 或 windows 用户，可参考此方法：

1. 从有 cuda 环境的 linux 机器上下载 cuda 头文件，存放到本地，常见目录为：


```text
cuda/
├── src/
├── include/
└── version.json
```

2. 确保工程根目录的 `scripts/.clangd_cuda_stub.h` 文件存在。该文件用于让 `clang` 识别 `kernel` 函数调用时的 `<<< >>>` 语法。
3. 复制工程根目录下的 `.clangd.template` 文件，命名为 `.clangd`，将文件内容中的这两处改为你的本地路径：


```yaml
CompileFlags:
  Add:
    # 改成你本地 cuda 头文件的真实路径
    - --cuda-path=/path/to/your/cuda
    # 改成你本地工程的真实路径
    - -include
    - /path/to/your/project/.clangd_cuda_stub.h
```

4. 确保 clang 已安装和常规配置已完成，就能获得和有真实 cuda 环境一样的开发环境。


### 运行和测试环境

笔者使用了阿里云 ECS，通过 VSCode 的 Remote-SSH 插件远程连接。阿里云 ECS 的运行和测试环境为：
- ECS规格：i-uf60jmnfvrzj2fbde3mo
- GPU: NVIDIA A10
- GPU 显存：24G
- CPU: 8 vCPU
- Compute Capability: 8.6

笔者在早期曾使用过 AutoDL 云服务，但 AutoDL 等很多云厂商都未开放 GPU 硬件性能计数器权限，导致在运行 ncu 命令时会报错 `ERR_NVGPUCTRPERM`。该问题无法解决或绕过。后使用阿里云 ECS，独享一个物理机，就可以使用 ncu 命令了。

### 如何构建

工程使用 CMake，使用常规 cmake 命令即可构建工程。工程根目录下提供了两个快捷 shell 脚本：
- `compile.sh`：一键编译生成所有目标文件
- `clean_build.sh`：删除构建目录下的所有文件

### 如何运行

构建完成后，转到模块子目录下运行 `execute.sh` 即可以运行。

GEMM 提供了三种运行方式，对应不同的命令行参数：
1. `./sgemm_bench`

   - 以 default 默认模式执行，等同于执行 `./execute.sh`
   - 该模式下会测试一组更大的矩阵和更多的迭代测试次数，具体配置见 `main.cu`。
2. `./sgemm_bench -profile`

   - 以 profile 模式执行。
   - 该模式下会测试一组更小的矩阵和更少的迭代测试次数，以节省测试时间。具体配置见 `main.cu`。
3. `./sgemm_bench -profile single_matrix_size`

   - 以 profile 模式执行，只测试单个尺寸的方阵，以节省测试时间。
   - `single_matrix_size`: 测试的方阵尺寸，比如 1024。

### 如何性能测试

使用模块子目录下的脚本：
- `nsys_profile.sh`: 运行 nsys 生成 Nsight Systems 报告。
- `ncu_profile.sh`: 运行 ncu 生成 Nsight Compute 报告。

可根据自己测试需求修改这两个脚本内容。报告不上传 github，通过远程命令将报告文件拷贝至本地查看。

## CuBLAS SGEMM

CuBLAS SGEMM 作为工业级的高性能库，笔者将其作为基准测试，并做简单的分析。后续自己实现的 GEMM 算子会测试其和 cuBLAS 的性能差异。

> 注：该报告的所有分析结论都是在有限的数据测试下得出的，仅供学习参考。更通用和准确的结论需经过更完整的测试数据和更详尽的分析才能得出。

### Nsight Systems 的 Timeline View

```text
CUDA HW (0000:00:05.0 - NVIDIA A10)
83.3% Kernels
    89.0% naive_sgemm_kernel
        100.0% naive_sgemm_kernel(const float *, const float *, float *, int, int, int)
    10.0% Kernel2
        100.0% void cutlass::Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nn_align1>(T1::Params)
    0.8% ampere_sgemm_128x64_nn
        100.0% ampere_sgemm_128x64_nn
    0.1% ampere_sgemm_64x32_sliced1x4_nn
        100.0% ampere_sgemm_64x32_sliced1x4_nn
    <0.1% ampere_sgemm_32x32_sliced1x4_nn
        100.0% ampere_sgemm_32x32_sliced1x4_nn
```

原始截图：[点击查看 Timeline View 原始截图](assets/cublas/cublas_nsys_timeline_view.jpg)

其中，`naive_sgemm_kernel` 为自己实现的版本，目前忽略。观察由 cuBLAS 产生的几个函数调用，有以下初步结论：
1. 代码中对 cuBLAS GEMM 的调用只有一个入口，即 `cublasSgemm` 函数，但在底层实际调用了 4 个不同的函数执行。函数名中有 ampere 架构信息，且不同的矩阵大小对应不同的函数。这说明 cuBLAS 会根据不同的架构及矩阵尺寸选择不同的二进制实现。
2. 方阵维度为 2048 时，调用了 CUTLASS SIMT kernel。


根据 cuBLAS 函数名的信息，做整理推断：

| 方阵 M=N=K | 观察到的 kernel | Tile 大小 |
| :--- | :--- | :--- |
| 256 | ampere_sgemm_32x32_sliced1x4_nn | 32x32 |
| 512 | ampere_sgemm_64x32_sliced1x4_nn | 64x32 |
| 1024 | ampere_sgemm_128x64_nn | 128x64 |
| 2048 | cutlass_80_simt_sgemm_256x128_8x4_nn_align1 | 256x128 |

函数名的其他信息推断：
1. `sliced` 及后续数字待确定。
2. `nn` 表示两个矩阵都不做转置。
3. `cutlass_80_simt_sgemm_256x128_8x4_nn_align1` 中的 `simt` 表示是 SIMT FP32 GEMM，不是 Tensor Core GEMM。


### Nsight Systems 的 Stats System View

将报告中的数据整理如下：

| Name | Total Time (us) | Instances | GridXYZ | BlockXYZ | Avg (us) | Med (us) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ampere_sgemm_128x64_nn | 798.949 | 5 | 8 16 5 | 128 1 1 | 159.789 | 159.649 |
| ampere_sgemm_32x32_sliced1x4_nn | 40.384 | 5 | 8 8 1 | 128 1 1 | 8.076 | 8.000 |
| ampere_sgemm_64x32_sliced1x4_nn | 131.745 | 5 | 8 16 1 | 256 1 1 | 26.349 | 26.496 |
| naive_sgemm_kernel (32x32) | 40.476 | 4 | 32 64 1 | 32 32 1 | 10.119 | 10.052 |
| naive_sgemm_kernel (64x64) | 40.085 | 4 | 64 64 1 | 32 32 1 | 10.021 | 9.980 |
| naive_sgemm_kernel (32x32, 1024) | 4.723 | 4 | 32 32 1 | 32 32 1 | 1.181 | 1.179 |
| naive_sgemm_kernel (16x16, 1024) | 637.956 | 4 | 16 16 1 | 32 32 1 | 159.489 | 159.473 |
| naive_sgemm_kernel (8x8) | 85.537 | 4 | 8 8 1 | 32 32 1 | 21.384 | 21.376 |
| void cutlass::Kernel2 (64x4) | 5.013 | 5 | 64 4 1 | 256 1 1 | 1.003 | 1.003 |
| void cutlass::Kernel2 (128x1) | 4.664 | 5 | 128 1 1 | 256 1 1 | 932.760 | 932.805 |

原始截图：[点击查看 Stats System View 原始截图](assets/cublas/cublas_nsys_stats_system_view.jpg)

结合前面的信息，整理得：

| 数据层 (1) 方阵尺寸 M=N=K | 数据层 (2) 是否调用 cutlass | 数据层 (3) Tile 尺寸 | 逻辑层 (4) Grid 维度 | 逻辑层 (5) Block 维度 | 推导结论 (6) CTA 数量 | 推导结论 (7) 每 CTA 线程数 | 推导结论 (8) 每线程平均处理元素个数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 256 | 否 | 32×32 | 8×8×1 | 128×1×1 | 64 | 128 | 8 |
| 512 | 否 | 64×32 | 8×16×1 | 256×1×1 | 128 | 256 | 8 |
| 1024 | 否 | 128×64 | 8×16×5 | 128×1×1 | 128 | 128 | 64 |
| 2048 | 是 | 256×128 | 64×4×1 | 256×1×1 | 256 | 256 | 128 |
| 2048 | 是 | 256×128 | 128×1×1 | 256×1×1 | 128 | 256 | 128 |

表格中列的解释：
1. **(4)**：Grid 维度，由列(1)矩阵尺寸和列(3) Tile 尺寸决定：`(4) = ceil((1) / (3))`。对于 1024 矩阵，Grid Z=5，该逻辑待确定。
2. **(6)**：CTA 数量，为列(4)的 Grid XY 维度的乘积。没考虑 Z 因为 Z 的逻辑待确定。
3. **(7)**：每 CTA 线程数，为 Block XYZ 维度的乘积。
4. **(8)**：每线程平均处理的元素个数，数值由(3)和(7)决定：`(8) = (3) / (7)`。


从整理的数据可看出：
1. 矩阵尺寸小 -> Tile 尺寸小，矩阵尺寸大 -> Tile 尺寸大。
2. Tile 尺寸变化时，CTA 数量在区间[64, 256]。而 A10 的 SM 数量为 72。推测 CTA 数量一般至少保证不比 72 少太多，以保证一波 Block 能基本填满这些 SM。
3. 矩阵尺寸增加到 2048 时，cuBLAS 转向调用 cutlass 模板库。


对以上结论的分析推断：

| 矩阵尺寸 | 选择的 tile 尺寸 | Tile 的数据复用率 | CTA 数量 | CTA 的并行度 |
| :--- | :--- | :--- | :--- | :--- |
| 大 | 大 | 高 | 低 | 低 |
| 小 | 小 | 低 | 高 | 高 |

表格中，选择的 tile 尺寸决定了 tile 的数据复用率，tile 尺寸同时决定了 CTA 数量，CTA 数量决定了 CTA 的并行度。

**结论：**
给定一个矩阵尺寸，cuBLAS 通过 heuristic 方法，在单个 tile 的数据复用率和 CTA 的并行度之间权衡，综合考虑硬件资源限制和利用率等因素，最终选择合适的 tile 尺寸和二进制实现。

## Naive SGEMM

Naive SGEMM 为最简单的 GEMM kernel 实现，每个线程负责计算一个输出元素，每个元素做 K 次乘加。该算法的性能测试结果作为性能下限基准，cuBLAS SGEMM 的性能测试结果作为性能上限基准。后续改进 kernel 的性能应介于这两个基准之间。

## Tiled SGEMM

### 代码实现

本代码相比网上流行的用于教学的 Tile GEMM（比如 cuda-foundations 工程的 tiled_sgemm.cuh），有如下改进：

1. **解耦 Tile 尺寸和 CTA 的线程数量**：CTA 的每个线程对应计算多个输出元素，使得在不突破单个 CTA 线程数量 1024 限制的情况下可以增加 Tile 尺寸，单个线程计算时更充分利用寄存器资源。
2. **支持非方阵 Tile**：M, N, K 可定义为不同的数值，使得寻找最优 Tile 尺寸成为可能。
3. **解耦矩阵的逻辑列数和物理存储跨度**：支持 Leading Dimensions 参数，以应对求分块矩阵等场景。
4. **测试多组模板参数以观察性能并找出最优参数组**：对 BM, BN, BK, THREADS_M 模板参数做了不同数值的组合测试，以分析优化性能。


### 测试配置

测试了以下几组配置：

| 配置 | BM | BN | BK | THREADS_M | CTA 线程数 | 每线程处理元素个数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A | 32 | 32 | 32 | 8 | 256 | 4 |
| B | 64 | 32 | 32 | 8 | 256 | 8 |
| C | 64 | 64 | 32 | 8 | 512 | 8 |
| D | 128 | 64 | 32 | 8 | 512 | 16 |
| E | 128 | 64 | 32 | 16 | 1024 | 8 |

其中，
```text
CTA 线程数 = THREADS_M × BN
每线程处理元素个数 = Tile 尺寸 / CTA 尺寸 = BM × BN / THREADS_M × BN = BM / THREADS_M
```

### 初步分析

#### 模板配置的最优值

统计不同矩阵尺寸和不同 kernel 模板参数的 kernel 耗时表（单位 ms），**粗体**为每一列的最小值（即最优值），对应该计算矩阵尺寸下的最优 Tile 尺寸。

| Kernel \ 计算矩阵 | 256³ | 512³ | 1024³ | 2048³ | 4096³ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| cuBLAS ref | 0.009 | 0.027 | 0.164 | 0.946 | 10.735 |
| Naive | 0.022 | 0.161 | 1.187 | 11.578 | 94.507 |
| A. Tile 32×32 | **0.014** | 0.061 | 0.409 | 3.811 | 35.074 |
| B. Tile 64×32 | 0.019 | **0.049** | 0.347 | 2.671 | 26.539 |
| C. Tile 64×64 | 0.026 | **0.049** | **0.332** | **2.578** | 24.096 |
| D. Tile 128×64 (THREADS_M 8) | 0.040 | 0.078 | 0.345 | 2.814 | **23.088** |
| E. Tile 128×64 (THREADS_M 16) | 0.044 | 0.086 | 0.378 | 3.061 | 24.712 |

表格说明：
1. 该数据取自 default 模式下运行时用 event 统计的输出 log。由于 log 搜集数据较方便，且数据不会受到 profile 工具的影响，所以该分析结论是可靠的。而且，log 中每个 kernel 的耗时数值略大于 Nsight 工具统计出的每个 kernel 的运行时间。但是，log 中的 kernel 不同模板参数之间的相对时间大小关系和 Nsight 工具搜集的数据中反应的大小关系是一样的。
2. Kernel 配置中的 Tile 为 BM×BN。因为 BK 均为 32，所以省略。


**结论：**
1. 对比手写 Tiled 版本和 cuBLAS 基准库的耗时，可知在不同矩阵尺寸下，手写 Tiled 的最优性能是 cuBLAS 库性能的 40% ~ 60% 之间。中位数为 50%。对于我们分析的矩阵典型尺寸 1024 来说，手写 Tiled 的最优性能是 cuBLAS 库性能的是 50% 左右。该数据符合预期。
2. 手写 Tiled 版本随着计算矩阵的尺寸变大，最优值从配置 A 逐渐过渡到 D，Tile 尺寸和CTA 线程数都逐渐变大。
3. 上述结论和前面 cuBLAS 选择 Tile 尺寸的规律一致。


#### Summary 简要分析

从 Nsight Compute 的 Summary 中截取了 512 方阵下的核心参数汇总：

| Demangled Name | Duration (ms) | Compute Throughput (%) | Memory Throughput (%) | # Registers | Grid Size | Block Size |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ampere_sgemm_64x32_sliced1x4_nn | 0.05 | 59.66 | 59.66 | 82 | 8, 16, 1 | 256, 1, 1 |
| **void tiled_sgemm_kernel\<32, 32, 32, 8\>** | 0.11 | 75.55 | 75.55 | 40 | 16, 16, 1 | 32, 8, 1 |
| **void tiled_sgemm_kernel\<64, 32, 32, 8\>** | 0.09 | 67.39 | 67.39 | 64 | 16, 8, 1 | 32, 8, 1 |
| **void tiled_sgemm_kernel\<64, 64, 32, 8\>** | 0.10 | 58.75 | 58.75 | 64 | 8, 8, 1 | 64, 8, 1 |
| **void tiled_sgemm_kernel\<128, 64, 32, 8\>** | 0.15 | 31.14 | 31.14 | 80 | 8, 4, 1 | 64, 8, 1 |
| **void tiled_sgemm_kernel\<128, 64, 32, 16\>** | 0.17 | 32.99 | 32.99 | 64 | 8, 4, 1 | 64, 16, 1 |
| ampere_sgemm_128x64_nn | 0.24 | 69.10 | 58.34 | 122 | 8, 16, 5 | 128, 1, 1 |

原始截图：[点击查看 Summary 原始截图](assets/tiled_gemm/tiled_ncu_summary.jpg)

几个结论：
1. 表中的 `#Registers[register / thread]` 列为使用的寄存器数量，每个 kernel 对应的 `#Registers` 数值和前面的配置表格中的每线程处理元素个数成线性关系。
2. Grid size 为 8×4 和 8×8 的 kernel，Nsight compute 中会提示 Small Grid，因为 block 数量小于 SM 的数量 72，执行时不足一个 wavefront。
3. 对于大部分 Tile kernel，Nsight 会提示 Tail Effect。因为 block 数量不是 72 的整数倍，且 wave 数量太少（该测试中一般为 1~2 个 full wave 和最后 1 个 partial wave）。


### 两个配置的对比分析

#### 问题

根据模板配置的最优值的表格，可知对于 1024 方阵，最优配置是 C. Tile 64×64，表格中耗时 0.332，配置 D. Tile 128×64 (THREADS_M 8) 表格中耗时 0.345。

由于更大的 Tile 能带来更好的数据复用，从这个角度说，配置 D 的性能更可能优于 C。然而实测结果表明配置 C 的性能更好，所以我们分析下原因。

#### 测试数据

为简化测试分析，只比较下面两组配置：

| 配置 | BM | BN | BK | THREADS_M |
| :--- | :--- | :--- | :--- | :--- |
| C. [2465] | 64 | 64 | 32 | 8 |
| D. [2501] | 128 | 64 | 32 | 8 |

以 default 模式运行，查看 log:

```text
| Tiled 64_64_32_8  | 1024 1024 1024 | time= 0.332 ms | 6468.70 GFLOPS | 37.90 GB/s |
| Tiled 128_64_32_8 | 1024 1024 1024 | time= 0.345 ms | 6215.74 GFLOPS | 36.42 GB/s |
```

以 profile 模式运行 ncu，ncu 以 `--set detailed` 模式运行（后续分析 bank conflicts 时均以 `--set full` 模式运行）。Nsight compute 的 Details 报告详细见文件：
原始截图：[点击查看 Tiled 2465 详细报告](assets/tiled_gemm/tiled_ncu_detailed_2465.jpg) | [点击查看 Tiled 2501 详细报告](assets/tiled_gemm/tiled_ncu_detailed_2501.jpg)

#### Launch Statistics 和 Occupancy

选取了以下核心指标：

| 指标 | [2501] 128x64 | [2465] 64x64 |
| :--- | :--- | :--- |
| Registers Per Thread | 80 | 64 |
| Static Shared Memory | 24.58 KB | 16.38 KB |
| Block Limit Registers | 1 | 2 |
| Theoretical Occupancy | 33.33% | 66.67% |
| Achieved Occupancy | 33.38% | 58.23% |

[2465] 的整体指标显著优于 [2501]。

指标分析和一些交叉验证：
1. **Registers Per Thread**

   - [2501] 计算出每个线程算 16 个输出，因此需要更多的寄存器。
   - [2465] 计算出每个线程算 8 个输出，因此需要更少的寄存器。
2. **Static Shared Memory**

   - [2501] 共享内存使用量：`As(128*32) + Bs(32*64) = 4096 + 2048 = 6144` 个 float，即 24.58 KB。
   - [2465] 共享内存使用量：`As(64*32) + Bs(32*64) = 2048 + 2048 = 4096` 个 float，即 16.38 KB。
3. **Block Limit Registers**

   - [2501] 的 Block Limit Registers 计算：
     - A10 每个 SM 有 65536 个寄存器。
     - 每个 Block 有 512 个线程，每个线程需要 80 个寄存器，每个 Block 总共需要 `512 * 80 = 40960` 个寄存器。
     - 每个 SM 能放寄存器的个数：`65536 / 40960 = 1.6`，向下取整为 1 个 Block。
   - [2465] 的每个 Block 需要 `512 * 64 = 32768` 个，`65536 / 32768 = 2`，能放 2 个 Block。
4. **Theoretical Occupancy**

   - [2465] 的 Theoretical Occupancy 计算：
     - A10 的最大活跃 warp 数为 48。
     - 配置 C. Tile 64×64 对应的 Block 维度（CTA 线程数）为 `THREADS_M × BN = 8 × 64 = 512`，包含的 warp 数为 `512 / 32 = 16`，即一个 block 包含 16 个 warp。
     - 受 Block Limit Registers 项的限制，可驻留的 block 数为 2。
     - Theoretical Occupancy = `16 × 2 / 48 = 66.67%`。
   - [2501] 相比 [2465]，Block Limit Registers 从 2 变为了 1，其他条件不变，因此 [2501] 的 Theoretical Occupancy 为 [2465] 的一半 `33.33%`。
5. **Achieved Occupancy**

   - 受 Theoretical Occupancy 的约束，该项指标 [2465] 也优于 [2501]。

**结论：**
该表应该反应了 [2465] 性能优于 [2501] 的核心原因。在 [2501] 配置中，寄存器压力成了压倒性的限制条件（Register-bound）。每个 SM 只能容纳 1 个 Block（16 个 Warp），导致 SM 内部没有足够的线程来掩盖内存访问和 `__syncthreads` 的延迟。[2465] 虽然单 Block 的计算量减半，但成功将驻留 Block 数翻倍，大幅提升了延迟隐藏能力。

#### Speed Of Light 和 Workload Analysis

| 指标 | [2501] 128x64 | [2465] 64x64 |
| :--- | :--- | :--- |
| Compute (SM) Throughput | 63.21% | 76.11% |
| Memory Throughput [%] / L1 | 63.21% / 71.48% | 76.11% / 84.94% |
| Memory Throughput [Gbyte/s] | 34.84 | 35.93 |
| DRAM Throughput | 5.81% | 5.99% |
| SM Busy | 44.98% | 50.02% |
| Max Bandwidth | 63.21% | 76.11% |

类似地，[2465] 的整体指标显著优于 [2501]。

指标分析和一些交叉验证：
1. 内存相关指标反映出 [2465] 和 [2501] 的内存带宽都没有打满，离饱和差很多。GEMM 本质是一个高计算强度的算子，内存利用率偏低是符合预期的。
2. 为什么在内存方面的指标 [2465] 也优于 [2501]？根据前面 occupancy 等分析，[2465] 相比 [2501] 更好地利用了计算资源。具体地说，[2465] 每个 SM 能够同时驻留更多 Warp，因此在一个 SM 内可以同时发出更多访存请求、执行更多的内存访问。而两个配置的内存带宽都没打满。因此在内存利用率指标上 [2465] 也优于 [2501]，且在内存指标的领先幅度数值和计算指标的领先幅度数值类似。
3. 两个配置在 Compute (SM) Throughput 和 Memory Throughput [%] 上都表现出同样的百分比数值，推测是某个底层瓶颈同时影响了两边的利用率，具体原因有待进一步分析。
4. A10 的理论带宽推导
- ncu 报告中 A10 的 DRAM Frequency 为 6.24Ghz。
- Log 打印里 Memory Bus Width 为 384 bits，即 `384 / 8 = 48 bytes`。
- 理论带宽为 `6.24 × 48 × 2 = 600 GByte / s`。其中乘 2 是因为 DDR，一个时钟周期的上升沿和下降沿传输两次数据。
- 计算出的该理论带宽数据与官方标称一致。
5. Memory Throughput [Gbyte/s] 和 DRAM Throughput
- [2465] 的 Memory Throughput 为：`600 × 5.99% = 35.94 GByte / s`，和 DRAM Throughput 项数据基本一致。
- [2501] 的 Memory Throughput 为：`600 × 5.81% = 34.86 GByte / s`，和 DRAM Throughput 项数据基本一致。
- ncu 报告中的 Memory Throughput 数值和用 default 模式运行下来的 Log 数值基本一致（log 中的 GByte / s 略高于 ncu 的数值）。

**结论：**
该表在内存指标上继续反应了 [2465] 的性能优于 [2501]，且核心原因是 [2465] 的计算性能优于 [2501]，且两者在内存利用率上都没有达到饱和，因此在内存指标上 [2465] 的性能也优于 [2501]。

#### 预期外的 Bank Conflicts

前面的测试数据是用 `ncu --set detailed` 获得的。测试发现该模式下不会统计 bank conflicts 问题。于是用 `ncu --set full` 再次运行，查看 Memory Workload Analysis：

**[2465] Memory Workload Analysis:**
| 指标 | 值 | 指标 | 值 |
| :--- | :--- | :--- | :--- |
| Memory Throughput [Gbyte/s] | 36.14 | Mem Busy [%] | 59.78 |
| L1/TEX Hit Rate [%] | 0.74 | Max Bandwidth [%] | 76.00 |
| L2 Hit Rate [%] | 90.01 | Mem Pipes Busy [%] | 76.00 |
| L2 Compression Input Sectors | 0 | L2 Compression Success Rate [%] | 0 |
| L2 Compression Ratio | 0 | - | - |

原始截图：[点击查看 [2465] 原图](assets/tiled_gemm/tiled_ncu_memory_workload_analysis_2465.jpg)

**[2501] Memory Workload Analysis:**
| 指标 | 值 | 指标 | 值 |
| :--- | :--- | :--- | :--- |
| Memory Throughput [Gbyte/s] | 34.74 | Mem Busy [%] | 53.73 |
| L1/TEX Hit Rate [%] | 0.00 | Max Bandwidth [%] | 63.32 |
| L2 Hit Rate [%] | 87.52 | Mem Pipes Busy [%] | 63.32 |
| L2 Compression Input Sectors | 0 | L2 Compression Success Rate [%] | 0 |
| L2 Compression Ratio | 0 | - | - |

**[2501] Shared Store Bank Conflicts** (Est. Speedup: 8.65%)

The memory access pattern for shared stores might not be optimal and causes on average a 1.1 - way bank conflict across all 786432 shared store requests. This results in 108288 bank conflicts, which represent 12.10% of the overall 895151 wavefronts for shared stores. Check the Source Counters section for uncoalesced shared stores.

| Metric Name | Value | Guidance |
| :--- | :--- | :--- |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` | 108288 | Decrease bank conflicts for shared stores |
| `l1tex__throughput.avg.pct_of_peak_sustained_active` | 71.5297 | The higher the L1/TEX cache throughput the more severe th... |

原始截图：[点击查看 [2501] 原图](assets/tiled_gemm/tiled_ncu_memory_workload_analysis_2501.jpg)

配置 [2501] 出现了 Shared Memory Bank Conflict 警告，而配置 [2465] 没有。

该结果是预期外的。对 `tiled_sgemm_kernel` 函数里对共享内存变量 As 和 Bs 的读写操作逻辑分析可知，[2465] 和 [2501] 都不会出现 bank conflicts。更进一步，[2465] 和 [2501] 配置只在 BM 维度上有差异，BK 和 BN 的维度是相同的，且 [2501] 的 BM 数值是 [2465] 的 BM 的两倍。而 BM 数值对 bank 访问模式没有任何影响，BK 和 BN 可能会有影响。因此，两者在 bank conflicts 问题上应该要么都有，要么都没有，不应该出现只有一个有 bank conflicts 问题。因此很可能有其他原因。

继续查看 Memory Workload Analysis 项中的 Memory Table。

**[2465] Shared Memory Table:**
| 类型 | Instructions | Requests | Wavefronts | % Peak | Bank Conflicts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Shared Load | 12,582,912 | 12,582,912 | 20,974,423 | 54.11 | 0 |
| Shared Load Matrix | 0 | 0 | 0 | 0 | 0 |
| Shared Store | 1,048,576 | 1,048,576 | 1,048,576 | 0.68 | 0 |
| Shared Store From Global Load | 0 | 0 | 0 | 0 | 0 |
| Shared Atomic | 0 | 0 | 0 | 0 | 0 |
| Other | - | - | 32,768 | 2.11 | 0 |
| Total | 13,631,488 | 13,631,488 | 22,055,767 | 56.90 | 0 |

原始截图：[点击查看 [2465] 原图](assets/tiled_gemm/tiled_ncu_memory_table_2465.jpg))

**[2501] Shared Memory Table:**
| 类型 | Instructions | Requests | Wavefronts | % Peak | Bank Conflicts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Shared Load | 10,485,760 | 10,485,760 | 18,874,368 | 48.87 | 0 |
| Shared Load Matrix | 0 | 0 | 0 | 0 | 0 |
| Shared Store | 786,432 | 786,432 | 786,432 | 0.51 | 0 |
| Shared Store From Global Load | 0 | 0 | 0 | 0 | 0 |
| Shared Atomic | 0 | 0 | 0 | 0 | 0 |
| Other | - | - | 254,127 | 2.19 | 108,288 |
| Total | 11,272,192 | 11,272,192 | 19,914,927 | 51.56 | 108,288 |

原始截图：[点击查看 [2501] 原图](assets/tiled_gemm/tiled_ncu_memory_table_2501.jpg)

**指标分析：**

两种配置的 Shared Load 和 Shared Store 均为 **0 Bank Conflicts**。这印证了前面的推断，即应该不是 Kernel 逻辑中对 As、Bs 读写的地址冲突导致了 bank conflicts。

[2501] 的 108,288 次 Bank Conflicts 全部被归类在 **Other**，而非常规 Shared Load/Store。查看检查 cuBLAS 库函数 ampere_sgemm_xxx 的 ncu 报告，发现同样也存在一定数量的 Other 类型的 Bank Conflicts。Other 可能涉及特殊指令、被屏蔽的内存访问，以及 Shared Memory 与其他访问客户端之间的硬件资源仲裁等情况。继续探究，查到 NVIDIA 的 Compute Triage Guide：

https://docs.nvidia.com/nsight-compute/ComputeTriage/

文档中提到：

`Per-instruction bank-conflict counts in the source view can be **lower** than the aggregate counts in the memory tables, because the tables also include cross-client conflicts between shared-memory and L1 accesses targeting the same physical banks in the same cycle.`

一个猜测是 Memory Tables 的汇总指标还可能包括 Shared Memory 与 L1 访问在同一个周期竞争同一物理 Bank 所造成的跨客户端冲突，但需要进一步搜集证据证实。

如果继续深入查该问题，一个方式是查 Source Counters 和源代码关联结果，尝试定位 [2501] 的 Other 冲突是否能归因到某个具体的 SASS 指令。但由于我们已经确定了 kernel 里对共享内存的访问逻辑不导致 bank conflicts，已到达了原计划目标，也无需按计划实现 +1 padding 等规避逻辑 bank conflict 的代码。导致 Other 冲突的可能原因已经超出了本学习的计划范围，因此对该问题不继续深究。

## Tiled SGEMM with Double Buffer

### 代码实现

该 kernel 实现是在 Tiled SGEMM 的 kernel 基础上，增加了双缓冲 double buffer 技术，其他逻辑保持不变。

### 双缓冲的通用原理

双缓冲是一种通用的技术，可以应用在很多领域。很多具有生产者-消费者模型的地方，都可以用双缓冲技术使两者解耦并行。

在单缓冲下，生产者和消费者只能串行执行。生产者写数据，消费者读数据。两者在数据上有前后依赖关系。一方工作时另一方在等待。

```text
生产者：[写数据1] -> [等待]    -> [写数据2] ->  [等待]    ...
消费者：[等待]    -> [读数据1] -> [等待]    -> [读数据2] ...
```

使用双缓冲后，生产者和消费者可以并行执行，达到一个简单的两级流水线的效果。由于两者工作的 buffer 不能互相干扰，因此需要两个 buffer。等每个阶段生产者写完一次数据，且消费者读完一次数据，就交换 buffer，这是一个同步点（sync point）。

```text
生产者：[写数据1] -> [读数据2] -> [写数据3] -> [写数据4] ...
消费者：[等待]    -> [读数据1] -> [读数据2] -> [读数据3] ...
```

在 GPU 计算的场景中，从共享内存的视角看：
- **生产者**：数据从全局内存写入共享内存，这是昂贵缓慢的访存操作。
- **消费者**：数据从共享内存读取到寄存器然后计算，这是快速但密集的计算操作。

既然是两级流水线，就应尽量保证流水线中生产者和消费者的工作负载尽量均衡，避免出现一方忙碌另一方等待的情况。在我们实现 SGEMM，各种算子，甚至 AI Infra 的工作之一就是充分利用硬件和软件特性使得生产者和消费者都保持忙碌。在 GPU 计算的大部分场景中，由于计算很快，而存储访问较慢，就需要充分地让计算覆盖存储访问的延迟，避免计算等待存储访问的情况。

### 💡跨越不同时空的“双缓冲”

扩展聊一点，由于笔者曾经从事过游戏渲染和嵌入式音视频编解码的工作，正好在这两个领域里也遇到过双缓冲技术，和 CUDA SGEMM 里的双缓冲有异曲同工之处，这让笔者有一种“他乡遇故知”的亲切感。虽然三者处于三个不同的技术领域和软件层级，但双缓冲蕴含的架构思维内核是完美同构的:

> **通过空间换时间，解耦慢速 IO 和快速计算，用流水线重叠来掩盖长延时。**

因此，我整理了下表，以记录这种跨越技术栈的底层同构。这表明，底层性能优化的思想，可以跨越不同的领域，语言和框架而存在。

| 对比维度 | 音视频 Ping-Pong Buffer | 游戏渲染双缓冲 (Double Buffering) | CUDA GEMM 双缓冲 |
| :--- | :--- | :--- | :--- |
| 所处软件层级 | 应用层 / 框架层 | 驱动层 / 图形 API 层 | 硬件微架构层 (GPU Kernel) |
| 生产者 (写端) | 解码器 / 网络接收线程 | GPU 渲染管线 (写入 Back Buffer) | 访存加载单元 (LDG/STS 预取数据) |
| 消费者 (读/算端) | 播放器 / 编码消费线程 | 显示控制器 (读取 Front Buffer) | SM 算力单元 (FMA 计算当前 Tile) |
| 切换机制 / 同步点 | 临界区互斥锁 / 信号量 / 硬件中断 | VSync 垂直同步信号 | 线程块内同步 `__syncthreads()` + 索引翻转 |
| 要掩盖的“慢环节” | 解码/网络 I/O 的平滑抖动，避免卡顿 | GPU 管线渲染帧的耗时，避免画面撕裂与读写冲突 | 全局内存的访存延迟 |

三者的流程图：

```text
音视频：    解码器(写)   -> [Ping-Pong Buffer]  -> 播放器(读)
游戏渲染：  GPU渲染(写)  -> [Front&Back Buffer] -> 显示器(读)
CUDA GEMM：访存指令(写) -> [Shared Memory]     -> SM算力(读)
```

### 测试和初步分析

详细报告见该目录：[点击查看 Double Buffer NCU 报告目录](assets/double_buffer_tiled_gemm/)

选取下面配置做分析：

| 配置号 | 函数 | BM×BN×BK×THREADS_M |
| :--- | :--- | :--- |
| 1899 | tiled_sgemm_kernel | 32×32×32×8 |
| 1973 | tiled_sgemm_kernel | 64×64×32×8 |
| 2084 | tiled_sgemm_double_buffer_kernel | 32×32×32×8 |
| 2158 | tiled_sgemm_double_buffer_kernel | 64×64×32×8 |

整理核心指标：

| 分类/指标 | [1899] Tiled 32x32 | [1973] Tiled 64x64 | [2084] DB 32x32 | [2158] DB 64x64 |
| :--- | :--- | :--- | :--- | :--- |
| Kernel 耗时 (Duration) | 730.27 us | 608.29 us | 740.29 us | 604.41 us |
| 计算吞吐 (Compute SM %) | 90.49% | 76.05% | 89.18% | 76.36% |
| 访存吞吐 (Memory %) | 90.43% | 76.05% | 89.16% | 76.36% |
| 实际占用率 (Achieved Occ.) | 86.21% | 58.23% | 73.38% | 58.24% |
| 每线程寄存器 (Registers) | 40 | 64 | 40 | 64 |
| 静态共享内存 (Static SMEM) | 12.38 KB | 16.38 KB | 24.84 KB | 32.77 KB |
| Block Limit (Registers) | 4 | 2 | 4 | 2 |
| Block Limit (Shared Mem) | 6 | 3 | 6 | 3 |
| Bank Conflicts Other | 0 | 0 | 257601 | 174871 |

我们需对比同一个 BM×BN 的配置下，Tiled SGEMM 和 Tiled SGEMM 双缓冲的实测性能对比，即：
- 32×32：对比单缓冲 [1899] 和双缓冲 [2084]
- 64×64：对比单缓冲 [1973] 和双缓冲 [2158]

有如下初步结论：
1. **从 kernel 耗时**上看，双缓冲算法对比单缓冲算法，没有实质性的性能提升。具体数值上，[2084] 甚至比 [1899] 略微下降，[2158] 对比 [1973] 的性能提升可以忽略不计。这是预期之外的，接下来要重点分析。
2. **计算吞吐**和**访存吞吐**上，双缓冲算法和单缓冲算法相差无几，初步显示了双缓冲没有带来性能提升的直接原因。
3. **静态共享内存**的使用量，双缓冲算法是单缓冲算法的两倍，和理论一致。
4. **Block Limit Registers** 的数值较小，说明在这些配置下，寄存器资源都是制约 block 数量（并行度）的瓶颈。
5. **Block Limit Shared Mem** 指标上，双缓冲算法和单缓冲算法的数值一致。理论上双缓冲的共享内存消耗量是单缓冲的两倍，那么双缓冲受限制的 block 数值很可能是单缓冲的一半，或者至少更小。但两者数值一致，推测是因为 SM 共享内存容量可以动态配置，共享内存和 L1 共享统一物理 SRAM。在双缓冲使用了更多的共享内存容量后，系统也为其分配了更多的共享内存。但是，这个推测需要更多实验和数据的证实。
6. 不论上述推测正确与否，真正卡死 block 数量的是 **Block Limit Registers**，两种配置下均小于 Block Limit Shared Mem。也就是说，对于双缓冲，瓶颈也仍在寄存器上，共享内存的限制没有起到决定性作用。因此双缓冲算法也没有因为共享内存的限制而降低实际驻留的 block 数量。
7. **Bank Conflicts Other** 指标上，单缓冲为 0，双缓冲不为 0。该 Other 项在前面 Tiled SGEMM 的章节 [预期外的 Bank Conflicts](#预期外的-bank-conflicts) 里出现过，表现和单缓冲在大的 BM×BN 配置下类似，原因前面做过推测分析，尚未证实确认。


### 进一步分析

对于双缓冲算法对比单缓冲算法没有性能提升的问题，继续分析。

1. 从计算吞吐，访存吞吐，实际 Occupancy 几个指标上看，双缓冲相比单缓冲算法没有实质性提升。这说明单缓冲配置下 SM 硬件层面的多 Warp 并发已充分掩盖了访存延迟。事实上，在 Ampere 架构上，硬件调度器的零开销上下文切换已经能很好地处理覆盖访存延迟。以笔者的理解，双缓冲的目的也是让当前 tile 的计算和下一个 tile 的访存重叠，以提高并行度，本质上与多 Warp 调度并发在做同一件事。当单缓冲已经有了较高的计算吞吐，访存吞吐和 occupancy，那么双缓冲潜在的性能提升空间就会较小。但这没有解释双缓冲完全没有提升的原因。
2. 对于单缓冲和双缓冲，寄存器都是限制 block 数量的最大短板，在 `64 × 64` 配置下，Block Limit Registers = 2。受此约束，双缓冲无法进一步提高并行度。进一步推测，在此极限压力下，同步拷贝（LDG 加载到寄存器再 STS 存入 SMEM）需要大量空闲寄存器来支持编译器的指令级并行重排（ILP）。编译器为了防溢出，放弃了将预取与计算交织，导致代码逻辑上是双缓冲，底层 SASS 依然串行。该推测需要进一步实验和数据的证实。
3. 使用双缓冲后，出现了少量 Bank Conflicts，分类项为 Other。该问题的分析在 Tiled SGEMM 的章节 [预期外的 Bank Conflicts](#预期外的-bank-conflicts) 里出现过，这里不赘述。这些 Bank Conflicts 一定程度上降低了双缓冲的性能。数值上看，32×32 配置里双缓冲相比 64×64 配置的双缓冲的 bank conflicts 次数更多，也一定程度上解释了 32×32 配置里双缓冲的性能下降更多一些。


至此，实验证明了单纯地增加双缓冲技术未必能提高性能。笔者认为：

> **在做性能优化时，单纯地引入优化技术未必能有实质性提升性能，我们必须先实测，找出核心瓶颈，针对核心瓶颈进行分析，分析时综合考虑多维度因素的影响，最终对症下药做优化。该思路是一个通用优化准则，不仅适用于优化 CUDA 的场景，也适用于任何工程场景的优化。**

若要进一步分析和提升双缓冲版本的性能，可尝试以下方法，测试观察再分析：
- 使用 `cp.async`（异步拷贝）指令，让数据绕过寄存器直接进入共享内存，解除寄存器对 ILP 的限制。
- 连同 Tiled SGEMM 算法中的 Bank conflicts other 问题，找出导致 Other 类型的原因。这可能需要深入研究硬件调度，仲裁机制，分析 SASS。
- 进一步优化计算吞吐和访存吞吐，occupancy 等指标。

由于目前的分析已达到了原定双缓冲的学习目标，故不对上述问题继续深入。

## What's Next?

GEMM 的优化到此远没有结束。GEMM 作为 AI 基础设施中的核心算子，值得我们深入探究。如果想继续深入，有以下工作值得考虑：

1. 查清报告中提到的待确定问题，比如 cuBLAS 的一些实现细节，Bank conflicts Other 项的原因等。
2. 实现 TensorCore WMMA 算子，和已有的实现做性能对比。
3. 已有的实现仍有优化余地，寻求更优的参数配置，提高计算吞吐，访存吞吐，occupancy 等，看极限能达到 cuBLAS 性能的百分之多少。
4. 将 GEMM 优化经验迁移至 vLLM 中的 PagedAttention 与 KV Cache 管理等模块。


感谢您的阅读:)
