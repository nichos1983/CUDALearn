# CUDALearn

工程说明
该工程是笔者学习CUDA的代码实践，主要包括CUDA的核心概念和原理的代码实现，GEMM算子的实现，和用Nsight工具做性能分析和调优。其中，GEMM部分是学习和报告记录的重点，对涉及的技术和性能测试做了详细的分析。MISC部分是早期学习核心概念和原理时的简单测试。
工程目录和文件说明：
CUDALearn/
├── gemm/                       # GEMM 实现
│   └── src/kernels/
│       ├── naive_sgemm.cuh     # Naive sgemm kernel
│       ├── tiled_sgemm.cuh     # Tiled sgemm kernel
│       └── tiled_sgemm_double_buffer.cuh # 带双缓冲的 Tiled sgemm kernel
├── misc/                       # 部分 CUDA 核心概念和原理的简单测试
│   ├── shared_mem/             # 共享内存，矩阵转置，Bank conflicts
│   ├── stream/                 # Stream 和 Event，多流并行
│   ├── vec_add/                # 向量相加
│   └── warp_shuffle/           # 用 Warp Shuffle 实现归约，向量求和与求积
├── scripts/                    # 仅供没有CUDA工具链的开发环境使用
├── assets/                     # ReadMe 文档里索引的资源文件
├── .clang-format               # Clang 代码风格规则配置文件
├── .clang-tidy                 # Clang 代码静态检查规则配置文件
├── .clangd.template            # Clangd 语言服务器配置文件模板，需根据自己开发环境修改
├── CMakeLists.txt              # CMake 全局配置文件
├── compile.sh                  # 一键生成所有目标文件
└── clean_build.sh              # 删除构建目录下的所有文件

/gemm 说明
目录 /gemm 的代码，笔者以工业级代码为目标，追求框架性，代码质量和风格。对不同数据做了一定量的性能测试，并将分析结果记录成本文档。
Github cuda-foundations工程的sgemm-tutorial的测试框架实现比较清晰，因此我在实现本工程的测试框架中参考了它的实现：
https://github.com/holtwood-systems/cuda-foundations/blob/master/01-sgemm-tutorial/README.md
但笔者对其做了较多的工程结构和逻辑上的改进，并重新实现了所有核心gemm kernel。具体改动有：
- 工程结构优化
- 更细粒度的文件，类和函数结构拆分。
- 优化统一代码风格，消除大量clang-tidy警告。
- 重构冗余代码，比如将类SGEMMBenchmark中相似的run()和runCublas()统一为run_internal()。
- 消除硬编码，常量统一配置管理。
- 改进代码健壮性，使用部分新版C++语法，修复错误注释。
- 逻辑优化
- 删减部分统计某些运行性能的逻辑。相应地，详细性能结果用Nsight工具分析。
- 增加测试数据类型，比如测试非方阵尺寸以验证逻辑正确性。
- 提供default和profile两种模式，profile模式下测试更小尺寸的矩阵，以减少性能测试时间。
- 优化测试结果打印格式，增加部分调试日志以方便查错。
- Kernel
- 重新实现所有kernel

/misc 说明
目录 /misc 的代码是笔者学习CUDA早期时做的简单测试，没有对代码质量和风格等做过多要求。
这部分代码的逻辑源头来自于两本经典书，但根据自己的需求做了改进和扩展：
- Programming Massively Parallel Processors
- Professional CUDA C Programming

以下报告内容均只针对GEMM做分析讨论，不包含 /misc 的任何内容。

开发，构建和运行
开发环境
笔者自己的开发环境是Mac系统VSCode + Clang插件。由于mac本地没有cuda工具链的环境，但又需要clang帮我识别cuda库函数，能做自动代码补全，所以笔者在本地通过一些配置模拟了cuda环境，使得clang能正常识别。对于有真实cuda环境的用户，按照常规的配置即可。对于没有真实cuda环境的mac或windows用户，可参考此方法：
- 从有cuda环境的linux机器上下载cuda头文件，存放到本地，常见目录为：
cuda/
├── src/
├── include/
└── version.json
- 确保工程根目录的 scripts/.clangd_cuda_stub.h 文件存在。该文件用于让clang识别kernel函数调用时的<<< >>>语法。
- 复制工程根目录下的.clangd.template文件，命名为.clangd，将文件内容中的这两处改为你的本地路径：
CompileFlags:
  Add:
    # 改成你本地cuda头文件的真实路径
    - --cuda-path=/path/to/your/cuda
    # 改成你本地工程的真实路径
    - /path/to/your/project/.clangd_cuda_stub.h
- 确保clang已安装和常规配置已完成，就能获得和有真实cuda环境一样的开发环境。

运行和测试环境
笔者使用了阿里云ECS，通过VSCode的Remote-SSH插件远程连接。阿里云ECS的运行和测试环境为：
- ECS规格：i-uf60jmnfvrzj2fbde3mo
- GPU: NVIDIA A10
- GPU显存：24G
- CPU: 8 vCPU
- Compute Capability: 8.6

笔者在早期曾使用过AutoDL云服务，但AutoDL等很多云厂商都未开放GPU硬件性能计数器权限，导致在运行ncu命令时会报错ERR_NVGPUCTRPERM。该问题无法解决或绕过。后使用阿里云ECS，独享一个物理机，就可以使用ncu命令了。为了节省成本，使用了阿里云ECS的按量付费模式，停机时使用节省停机模式。

如何构建
工程使用CMake，使用常规cmake命令即可构建工程。工程根目录下提供了两个快捷shell脚本：
- compile.sh：一键编译生成所有目标文件
- clean_build.sh：删除构建目录下的所有文件

如何运行
构建完成后，转到模块子目录下运行execute.sh即可以运行。
GEMM提供了三种运行方式，对应不同的命令行参数：
- ./sgemm_bench
- 以default默认模式执行，等同于执行./execute.sh
- 该模式下会测试一组更大的矩阵和更多的迭代测试次数，具体配置见main.cu。
- ./sgemm_bench -profile
- 以profile模式执行。
- 该模式下会测试一组更小的矩阵和更少的迭代测试次数，以节省测试时间。具体配置见main.cu
- ./sgemm_bench -profile single_matrix_size
- 以profile模式执行，只测试单个尺寸的方阵，以节省测试时间。
- single_matrix_size: 测试的方阵尺寸，比如1024。

如何性能测试
使用模块子目录下的脚本：
- nsys_profile.sh：运行nsys生成Nsight Systems报告。
- ncu_profile.sh：运行ncu生成Nsight Compute报告。
可根据自己测试需求修改这两个脚本内容。
报告不上传github，通过远程命令将报告文件拷贝至本地查看。

CuBLAS SGEMM
CuBLAS SGEMM作为工业级的高性能库，笔者将其作为基准测试，并做简单的分析。后续自己实现的GEMM算子会测试其和cuBLAS的性能差异。
注：该报告的所有分析结论都是在有限的数据测试下得出的，仅供学习参考。更通用和准确的结论需经过更完整的测试数据和更详尽的分析才能得出。

Nsight Systems的Timeline View：
![cuBLAS Timeline View](assets/cublas/cublas_nsys_timeline_view.jpg)

其中，naive_sgemm_kernel为自己实现的版本，目前忽略。观察由cuBLAS产生的几个函数调用，有以下初步结论：
- 代码中对cuBLAS GEMM的调用只有一个入口，即cublasSgemm函数，但在底层实际调用了4个不同的函数执行。函数名中有ampere架构信息，且不同的矩阵大小对应不同的函数。这说明cuBLAS会根据不同的架构及矩阵尺寸选择不同的二进制实现。
- 方阵维度为2048时，调用了 CUTLASS SIMT kernel。
- 根据cuBLAS函数名的信息，做整理推断
方阵M=N=K观察到的kernelTile大小256ampere_sgemm_32x32_sliced1x4_nn32×32512ampere_sgemm_64x32_sliced1x4_nn64×321024ampere_sgemm_128x64_nn128x642048cutlass_80_simt_sgemm_256x128_8x4_nn_align1256x128

函数名的其他信息推断：
- sliced及后续数字待确定。
- nn表示两个矩阵都不做转置。
- cutlass_80_simt_sgemm_256x128_8x4_nn_align1中的simt表示是SIMT FP32 GEMM，不是Tensor Core GEMM。

Nsight Systems的Stats System View：
![cuBLAS Stats System View](assets/cublas/cublas_nsys_stats_system_view.jpg)

结合前面的信息，整理得：
数据层逻辑层推导的结论(1)方阵尺寸M=N=K(2)是否调用cutlass(3)Tile尺寸(4)Grid维度(5)Block维度(6)CTA 数量(7)每 CTA 线程数(8)每线程平均处理的元素个数256否32×328×8×1128×1×1641288512否64×328×16×1256×1×112825681024否128×648×16×5128×1×1128128642048是256×12864×4×1256×1×12562561282048是256×128128×1×1256×1×1128256128
表格中列的解释：
- (4)：Grid维度，由列(1) 矩阵尺寸和列(2) Tile尺寸决定：
(4) = ceil((1) / (3))
对于1024矩阵，Grid Z=5，该逻辑待确定。
- (6)：CTA数量，为列(4)的Grid XY维度的乘积。没考虑Z因为Z的逻辑待确定。
- (7)：每CTA线程数，为Block XYZ维度的乘积。
- (8)：每线程平均处理的元素个数，数值由(3)和(7)决定：
(8) = (3) / (7)

从整理的数据可看出：
- 矩阵尺寸小 -> Tile尺寸小，矩阵尺寸大 -> Tile尺寸大
- Tile尺寸变化时，CTA数量在区间[64, 256]。而A10的SM数量为72。推测CTA数量一般至少保证不比72少太多，以保证一波Block能基本填满这些SM。
- 矩阵尺寸增加到2048时，cuBLAS转向调用cutlass模板库。

对以上结论的分析推断：
矩阵尺寸选择的tile尺寸Tile的数据复用率CTA数量CTA的并行度大大高低低小小低高高
表格中，选择的tile尺寸决定了tile的数据复用率，tile尺寸同时决定了CTA数量，CTA数量决定了CTA的并行度。

结论：
给定一个矩阵尺寸，cuBLAS通过heuristic方法，在单个tile的数据复用率和CTA的并行度之间权衡，综合考虑硬件资源限制和利用率等因素，最终选择合适的tile尺寸和二进制实现。

Naive SGEMM
Naive SGEMM为最简单的GEMM kernel实现，每个线程负责计算一个输出元素，每个元素做K次乘加。
该算法的性能测试结果作为性能下限基准，cuBLAS SGEMM的性能测试结果作为性能上限基准。后续改进kernel的性能应介于这两个基准之间。

Tiled SGEMM
代码实现
本代码相比网上流行的用于教学的Tile GEMM（比如cuda-foundations工程的tiled_sgemm.cuh），有如下改进：
- 解耦Tile尺寸和CTA的线程数量
- CTA的每个线程对应计算多个输出元素，使得在不突破单个CTA线程数量1024限制的情况下可以增加Tile尺寸，单个线程计算时更充分利用寄存器资源。
- 支持非方阵Tile
- M，N，K可定义为不同的数值，使得寻找最优Tile尺寸成为可能。
- 解耦矩阵的逻辑列数和物理存储跨度
- 增加Leading Dimensions参数，以应对求分块矩阵等场景。
- 去除tiled_sgemm_kernel_scaled的实现
- 该实现只是为了提供完整的GEMM语义，涉及的性能特点和优化机制和tiled sgemm并无区别。
- 测试多组模板参数以观察性能并找出最优参数组
- 对BM，BN，BK，THREADS_M模板参数做了不同数值的组合测试，以分析优化性能。

测试配置
测试了以下几组配置：
配置BMBNBKTHREADS_MCTA 线程数每线程处理元素个数A32323282564B64323282568C64643285128D1286432851216E12864321610248
其中，
CTA线程数 = THREADS_M × BN
每线程处理元素个数 = Tile尺寸 / CTA尺寸 = BM × BN / THREADS_M × BN = BM / THREADS_M

初步分析
模板配置的最优值
统计不同矩阵尺寸和不同kernel模板参数的kernel耗时表（单位ms），红色为每一列的最小值，对应该计算矩阵尺寸下的最优Tile尺寸。
Kernel \ 计算矩阵256³512³1024³2048³4096³cuBLAS ref0.0090.0270.1640.94610.735Naive0.0220.1611.18711.57894.507A. Tile 32×320.0140.0610.4093.81135.074B. Tile 64×320.0190.0490.3472.67126.539C. Tile 64×640.0260.0490.3322.57824.096D. Tile 128×64THREADS_M 80.0400.0780.3452.81423.088E. Tile 128×64THREADS_M 160.0440.0860.3783.06124.712

表格的补充说明：
- 该数据取自default模式下运行时用event统计的输出log，其每个kernel的耗时数值略大于nsys工具统计出的每个kernel的运行时间。但由于log搜集数据较方便，且Kernel不同模板参数之间的相对时间大小和nsys中反应的相对时间完全一样，所以分析结论仍是可靠的。
- Kernel配置中的Tile为BM×BN。因为BK均为32，所以省略。

结论：
- 随着计算矩阵的尺寸变大，最优值从配置A逐渐过渡到D，而配置A到配置D的Tile逐渐变大，CTA线程数也分阶段变大。
- 上述结论和前面cuBLAS选择Tile尺寸的规律一致

Summary简要分析
Nsight Compute的Summary（矩阵为512方阵）
![ncu Summary](assets/tiled_gemm/tiled_ncu_summary.jpg)

几个结论：
- 表中的#Registers[register / thread]列为使用的寄存器数量，每个kernel对应的#Registers数值和前面的配置表格中的每线程处理元素个数成线性关系。
- Grid size为8×4和8×8的kernel，Nsight会提示Small Grid，因为block数量小于SM的数量72。
- 对于大部分Tile kernel，Nsight会提示Tail Effect。因为block数量不是72的整数倍，且wave数量太少（该测试中一般为1~2个full wave和最后1个partial wave）。

两个配置的对比分析
问题
根据模板配置的最优值的表格，可知对于1024方阵，最优配置是C. Tile 64×64，表格中耗时0.332，配置D. Tile 128×64（THREADS_M 8）表格中耗时0.345。
由于更大的Tile能带来更好的数据复用，从这个角度说，配置D的性能更可能优于C。然而实测结果表明配置C的性能更好，所以我们分析下原因。

测试数据
为简化测试分析，只比较下面两组配置
配置BMBNBKTHREADS_MC. [2465]6464328D. [2501]12864328

以default模式运行，查看log：
| Kernel            | Dimensions     | Time           | GFLOPS          | Bandwidth   |
| Tiled 64_64_32_8  | 1024 1024 1024 | time= 0.332 ms |  6468.70 GFLOPS |  37.90 GB/s |
| Tiled 128_64_32_8 | 1024 1024 1024 | time= 0.345 ms |  6215.74 GFLOPS |  36.42 GB/s |

以profile模式运行ncu，ncu以--set detailed模式运行（后续分析bank conflicts时以--set full模式运行）。Nsight compute的Details报告详细见文件：
assets/tiled_gemm/Tiled ncu Detailed 2465.jpg
assets/tiled_gemm/Tiled ncu Detailed 2501.jpg

Launch Statistics和Occupancy
选取了以下核心指标：
指标[2501] 128x64[2465] 64x64Registers Per Thread8064Static Shared Memory24.58 KB16.38 KBBlock Limit Registers12Theoretical Occupancy33.33%66.67%Achieved Occupancy33.38%58.23%

[2465] 的整体指标显著优于 [2501]。

指标分析和一些交叉验证：
- Registers Per Thread
- [2501] 根据代码计算得每个线程算16个输出，因此需要更多的寄存器。
- [2465] 根据代码计算得每个线程算8个输出，因此需要更少的寄存器。
- Static Shared Memory
- [2501] 共享内存使用量：As(128*32) + Bs(32*64) = 4096 + 2048 = 6144 个 float，即 24.58 KB。
- [2465] 共享内存使用量：As(64*32) + Bs(32*64) = 2048 + 2048 = 4096 个 float，即 16.38 KB。
- Block Limit Registers
- [2501] 的Block Limit Registers计算：
- A10每个SM有65536个寄存器。
- 每个Block有512个线程，每个线程需要80个寄存器，每个Block总共需要512 * 80 = 40960 个寄存器
- 每个SM能放寄存器的个数：65536 / 40960 = 1.6，向下取整为1个Block。
- [2465] 的每个Block需要512 * 64 = 32768 个，65536 / 32768 = 2，能放2个Block。
- Theoretical Occupancy
- [2465] 的Theoretical Occupancy计算：
- A10的最大活跃warp数为48。
- 配置C. Tile 64×64对应的Block维度（CTA线程数）为THREADS_M × BN = 8 × 64 = 512，包含的warp数为512 / 32 = 16，即一个block包含16个warp。
- 受Block Limit Registers项的限制，可驻留的block数为2。
- Theoretical Occupancy = 16 × 2 / 48 = 66.67%
- [2501] 相比 [2465]，Block Limit Registers从2变为了1，其他条件不变，因此[2501]的Theoretical Occupancy为 [2465] 的一半33.33%。
- Achieved Occupancy
- 受Theoretical Occupancy的约束，该项指标 [2465] 也优于 [2501]。

结论：
- 该表应该反应了 [2465] 性能优于 [2501]的核心原因。在 [2501] 配置中，寄存器压力成了压倒性的限制条件（Register-bound）。每个 SM 只能容纳 1 个 Block（16 个 Warp），导致 SM 内部没有足够的线程来掩盖内存访问和 __syncthreads 的延迟。[2465] 虽然单 Block 的计算量减半，但成功将驻留 Block 数翻倍，大幅提升了延迟隐藏能力。

Speed Of Light和Workload Analysis
指标[2501] 128x64[2465] 64x64Compute (SM) Throughput63.21%76.11%Memory Throughput [%] / L163.21% / 71.48%76.11% / 84.94%Memory Throughput [Gbyte/s]34.8435.93DRAM Throughput5.81%5.99%SM Busy44.98%50.02%Max Bandwidth63.21%76.11%

类似地，[2465] 的整体指标显著优于 [2501]。

指标分析和一些交叉验证：
- 内存相关指标反应出 [2465] 和 [2501] 的内存带宽都没有打满，离接近饱和还差很多。GEMM本质是一个高计算强度的算子，内存利用率偏低是符合预期的。
- 为什么在内存方面的指标 [2465] 也优于 [2501]？根据前面occupancy等分析，[2465] 相比 [2501] 更好地利用了计算资源。具体地说，[2465] 每个 SM 能够同时驻留更多 Warp，因此在一个 SM 内可以同时发出更多访存请求、执行更多的内存访问。而两个配置的内存带宽都没打满。因此在内存利用率指标上 [2465] 也优于 [2501] ，且在内存指标的领先幅度数值和计算指标的领先幅度数值类似。
- 两个配置在Compute (SM) Throughput和Memory Throughput [%]上都表现出同样的百分比数值，推测是某个底层瓶颈同时影响了两边的利用率，具体原因有待进一步分析。
- A10的理论带宽推导
- 报告中A10的DRAM Frequency为6.24Ghz
- Log打印里Memory Bus Width为384 bits，即384 / 8 = 48 bytes
- 理论带宽为6.24 × 48 × 2 = 600 Gbyte / s。其中乘2是因为DDR，一个时钟周期的上升沿和下降沿传输两次数据。计算出的理论带宽数据与官方标称一致。
- Memory Throughput [Gbyte/s]和DRAM Throughput
- [2465] 的Memory Throughput为：600 × 5.99% = 35.94 GByte / s，和DRAM Throughput项数据基本一致。
- [2501] 的Memory Throughput为：600 × 5.81% = 34.86 GByte / s，和DRAM Throughput项数据基本一致。
- ncu报告中的Memory Throughput数值和用default模式运行下来的Log数值基本一致（log中的GByte / s略高于ncu的数值）

结论：
- 该表在内存指标上继续反应了 [2465] 的性能优于 [2501]，且核心原因是 [2465] 的计算性能优于 [2501]，且两者在内存利用率上都没有达到饱和，因此在内存指标上 [2465] 的性能也优于 [2501]。

预期外的Bank Conflicts
前面的测试数据是用ncu --set detailed获得的。测试发现该模式下不会统计bank conflicts问题。于是用ncu --set full再次运行，查看Memory Workload Analysis：
[2465]:
![Memory Workload Analysis](assets/tiled_gemm/tiled_ncu_memory_workload_analysis_2465.jpg)

[2501]:
![Memory Workload Analysis](assets/tiled_gemm/tiled_ncu_memory_workload_analysis_2501.jpg)

配置 [2501] 出现了 Shared Memory Bank Conflict 警告，而配置 [2465] 没有。
这个结果是预期之外的。对tiled_sgemm_kernel函数里对共享内存变量As和Bs的读写操作逻辑分析可知，[2465] 和 [2501] 都应该不会出现bank conflicts。更进一步，[2465] 和 [2501]配置只在BM维度上有差异，BK和BN的维度是相同的，且[2501] 的BM数值是 [2465] 的BM的两倍。而BM数值对bank访问模式没有任何影响，BK和BN可能会有影响。因此，两者在bank conflicts问题上应该要么都有，要么都没有。可能有其他原因。

进一步观察Memory Workload Analysis项中的Memory Table。
[2465]:
![Memory Table](assets/tiled_gemm/tiled_ncu_memory_workload_analysis_2465.jpg)

[2501]:
![Memory Table](assets/tiled_gemm/tiled_ncu_memory_workload_analysis_2501.jpg)

指标分析：
- 两种配置的 Shared Load 和 Shared Store 均为 0 Bank Conflicts。这印证了前面的推断，即应该不是Kernel逻辑中对As、Bs读写的地址冲突导致了bank conflicts。
- [2501] 的 108,288 次 Bank Conflicts 全部被归类在 Other，而非常规 Shared Load/Store。
Other 可能涉及特殊指令、被屏蔽的内存访问，以及 Shared Memory 与其他访问客户端之间的硬件资源仲裁等情况。目前统计无法确定具体来源。

查到NVIDIA的Compute Triage Guide：
https://docs.nvidia.com/nsight-compute/ComputeTriage/
其中有提到：
Per-instruction bank-conflict counts in the source view can be lower than the aggregate counts in the memory tables, because the tables also include cross-client conflicts between shared-memory and L1 accesses targeting the same physical banks in the same cycle.
一个猜测是 Memory Tables 的汇总指标还可能包括 Shared Memory 与 L1 访问在同一个周期竞争同一物理 Bank 所造成的跨客户端冲突，但需要进一步搜集证据证实。
如果继续深入查该问题，一个方式是查Source Counters和源代码关联结果，尝试定位 [2501] 的Other冲突是否能归因到某个具体的SASS指令。但由于我们已经确定了kernel里对共享内存的访问逻辑不导致bank conflicts，已到达了原计划目标，也无需按计划实现 +1 padding等规避逻辑bank conflict的代码。导致Other冲突的可能原因已经超出了本学习的计划范围，因此对该问题不继续深究。

Tiled SGEMM with Double Buffer
代码实现
该kernel实现是在Tiled SGEMM的kernel基础上，增加了双缓冲double buffer技术，其他逻辑保持不变。

双缓冲的通用原理
双缓冲是一种通用的技术，可以应用在很多领域。很多具有生产者-消费者模型的地方，都可以用双缓冲技术使两者解耦并行。

在single buffer下，生产者和消费者只能串行执行。生产者写数据，消费者读数据。两者在数据上有前后依赖关系。一方工作时另一方在等待。
生产者：[写数据 1] ->   [等待]   -> [写数据 2] ->   [等待]   ...
消费者：  [等待]   -> [读数据 1] ->   [等待]   -> [读数据 2] ...

使用双缓冲后，生产者和消费者可以并行执行，达到一个简单的两级流水线的效果。由于两者工作的buffer不能互相干扰，因此需要两个buffer。等每个阶段生产者写完一次数据，且消费者读完一次数据，就交换buffer，这是一个同步点（sync point）。
生产者：[写数据 1] -> [写数据 2] -> [写数据 3] -> [写数据 4] ...
消费者：  [等待]   -> [读数据 1] -> [读数据 2] -> [读数据 3] ...

在GPU计算的场景中，站在共享内存的视角看：
- 生产者：数据从全局内存写入共享内存，这是昂贵缓慢的访存操作。
- 消费者：数据从共享内存读取到寄存器然后计算，这是快速但密集的计算操作。
既然是两级流水行，就应尽量保证流水线中生产者和消费者的工作负载尽量均衡，避免出现一方忙碌另一方等待的情况。在我们实现SGEMM，各种算子，甚至AI Infra的工作之一就是充分利用硬件和软件特性使得生产者和消费者都保持忙碌。在GPU计算的大部分场景中，由于计算很快，而存储访问较慢，就需要充分地让计算覆盖存储访问的延迟，避免计算等待存储访问的情况。

💡跨越不同时空的“双缓冲”
扩展聊一点，由于笔者曾经从事过游戏渲染和嵌入式音视频编解码的工作，正好在这两个领域里也应遇到过双缓冲技术，和 CUDA SGEMM 里的双缓冲有异曲同工之处，这让我有一种“他乡遇故知”的亲切感。虽然三者处于三个不同的技术领域和软件层级，但双缓冲蕴含的架构思维内核是完美同构的 —— 通过空间换时间，解耦慢速IO和快速计算，用流水线重叠来掩盖长延时。
因此，我整理了下表，以记录这种跨越技术栈的底层同构。这表明，对底层性能优化的理解，是可以跨越不同领域的语言和框架而存在的。
对比维度音视频 Ping-Pong Buffer游戏渲染双缓冲 (Double Buffering)CUDA GEMM 双缓冲所处软件层级应用层 / 框架层驱动层 / 图形 API 层硬件微架构层 (GPU Kernel)生产者 (写端)解码器 / 网络接收线程GPU 渲染管线 (写入 Back Buffer)访存加载单元 (LDG/STS 预取数据)消费者 (读/算端)播放器 / 编码消费线程显示控制器 (读取 Front Buffer)SM 算力单元 (FMA 计算当前 Tile)切换机制 / 同步点临界区互斥锁 / 信号量 / 硬件中断VSync 垂直同步信号线程块内同步 __syncthreads() + 索引翻转要掩盖的“慢环节”解码/网络 I/O 的平滑抖动，避免卡顿GPU 管线渲染帧的耗时，避免画面撕裂与读写冲突全局内存的访存延迟

三者的流程图：
音视频：     解码器(写)  -> [Ping-Pong Buffer]  -> 播放器(读)
游戏渲染：   GPU渲染(写) -> [Front&Back Buffer] -> 显示器(读)
CUDA GEMM： 访存指令(写) ->   [Shared Memory]   -> SM算力(读)

测试和初步分析
详细报告见该目录：assets/double_buffer_tiled_gemm/

选取了下面配置做观察分析
配置号函数BM×BN×BK×THREADS_M1899tiled_sgemm_kernel32×32×32×81973tiled_sgemm_kernel64×64×32×82084tiled_sgemm_double_buffer_kernel32×32×32×82158tiled_sgemm_double_buffer_kernel64×64×32×8

整理核心指标
分类 / 指标[1899] Tiled 32x32[1973] Tiled 64x64[2084] DB 32x32[2158] DB 64x64Kernel 耗时 (Duration)730.27 us608.29 us740.29 us604.41 us计算吞吐 (Compute SM %)90.49%76.05%89.18%76.36%访存吞吐 (Memory %)90.43%76.05%89.18%76.36%实际占用率 (Achieved Occ.)86.21%58.23%73.38%58.24%每线程寄存器 (Registers)40644064静态共享内存 (Static SMEM)12.38 KB16.38 KB24.84 KB32.77 KBBlock Limit (Registers)4242Block Limit (Shared Mem)6363Bank Conflicts Other00257601174871

我们需对比同一个BM×BN的配置下，Tiled SGEMM和Tiled SGEMM
双缓冲的实测性能对比，即
- 32×32：对比单缓冲 [1899] 和双缓冲 [2084]
- 64×64：对比单缓冲 [1973] 和双缓冲 [2158]

有如下初步结论：
- 从kernel耗时上看，双缓冲算法对比单缓冲算法，没有实质性的性能提升。具体数值上，[2085] 甚至比 [1899] 略微下降，[2158] 对比 [1973] 的性能提升可以忽略不计。这是预期之外的，接下来要重点分析。
- 计算吞吐和访存吞吐上，双缓冲算法和单缓冲算法相差无几，初步说明双缓冲确实没有带来计算或存储性能上的提升。
- 静态共享内存的使用量，双缓冲算法是单缓冲算法的两倍，和理论一致。
- Block Limit Registers的数值较小，说明寄存器资源一直是制约block数量（并行度）的瓶颈。
- Block Limit Shared Mem指标上，双缓冲算法和单缓冲算法的数值一致。理论上双缓冲的共享内存消耗量是单缓冲的两倍，那么双缓冲受限制的block数值很可能是单缓冲的一半，或者至少更小。但两者数值一致，有如下推测：
- 因为SM共享内存容量是可以动态配置的，共享内存和L1共享统一物理SRAM。在双缓冲使用了更多的共享内存容量后，系统也为其分配了更多的共享内存。这个推测需要更多实验的证实。
- 不论上述推测正确与否，真正卡死block数量的是Block Limit Registers，两种配置下均小于Block Limit Shared Mem。因此双缓冲算法并没有因为共享内存的限制而降低实际驻留的block数量。
- Bank Conflicts Other指标上，单缓冲为0，双缓冲不为0。这个Other项在前面的<Tiled SGEMM里的预期外的Bank Conflicts>章节里出现过，表现和单缓冲在大的BM×BN配置下类似，原因前面做过推测分析，尚未证实确认。

进一步分析
对于双缓冲算法对比单缓冲算法没有性能提升的问题，继续分析。
- 从计算吞吐，访存吞吐，实际Occupancy几个指标上看，双缓冲相比单缓冲算法没有实质性提升。也就是说，单缓冲配置下 SM 硬件层面的多 Warp 并发已充分掩盖了访存延迟。事实上，在 Ampere 架构上，硬件调度器的零开销上下文切换已经能很好地处理覆盖访存延迟。以笔者自己的理解，双缓冲的目的也是让当前tile的计算和下一个tile的访存重叠，以提高并行度，本质上与多 Warp 调度并发在做同一件事。那么这几个指标显示单缓冲已经有了较高的计算吞吐，访存吞吐和occupancy，那么双缓冲在此基础上无法进一步提升就是符合逻辑的。
- 对于单缓冲和双缓冲，寄存器都是限制block数量的最大短板，在 64×64 配置下，Block Limit Registers = 2。受此约束，双缓冲无法进一步提高并行度。进一步推测，在此极限压力下，同步拷贝（LDG 加载到寄存器再 STS 存入 SMEM）需要大量空闲寄存器来支持编译器的指令级并行重排（ILP）。编译器为了防溢出，放弃了将预取与计算交织，导致代码逻辑上是双缓冲，底层 SASS 依然串行。该推测需要进一步实验观察来证实。
- 使用双缓冲后，出现了少量 Bank Conflicts，分类项为Other。这问题在Tiled SGEMM的分析里出现过，这里不赘述。这些 Bank Conflicts 一定程度上降低双缓冲的性能。数值上看，32×32配置里双缓冲相比64×64配置的双缓冲的bank conflicts次数更多，可能一定程度上解释了32×32配置里双缓冲的性能下降更多一些。

至此，实验证明了单纯地增加双缓冲技术未必能提高性能。在通用的性能优化层面上，性能优化必须以实测结果为准，分析时综合考虑多方面因素的影响，找出核心瓶颈，再对症下药。
若要进一步分析和提升双缓冲版本的性能，可尝试以下方法，测试观察再分析：
- 使用 cp.async（异步拷贝）指令，让数据绕过寄存器直接进入共享内存，解除寄存器对 ILP 的限制。
- 连同Tiled SGEMM算法中的Bank conflicts other问题，找出导致Other类型的原因。这可能需要深入研究硬件调度，仲裁机制，分析SASS。
- 进一步优化计算吞吐和访存吞吐，occupancy等指标。
由于目前已达到了原定的双缓冲的学习目标，若继续深入上述问题性价比不高，因此到此为止。

What's Next?
GEMM的优化到此远没有结束。GEMM作为AI基础设施中的核心算子，值得我们深入探究。但由于时间有限，笔者没有进一步深入。如果想完善这部分工作，有以下工作值得考虑：
- 查清报告中提到的待确定问题，比如cuBLAS的一些实现细节，Bank conflicts Other项的原因等。
- 实现Tensor Core版本GEMM，做性能测试，和已有的实现做对比。
- 已有的实现仍有优化余地，寻求更优的参数配置，提高计算吞吐，访存吞吐，occupancy等。
- 综合所有技巧将自己实现的GEMM性能提高至cuBLAS版本的70%~90%。

感谢您的阅读！

