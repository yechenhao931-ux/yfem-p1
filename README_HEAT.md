# `mask_heat` — Build & Profile 指南

基于 MFEM `ex16p.cpp` 改造的多材料 EUV 掩模热仿真 baseline,目的是给硕士论文的 **变系数 PA Diffusion + Mass kernel 优化** 提供一个干净、可 profile 的起点。

## 1. 放置位置

把 `mask_heat.cpp` 拷贝到 MFEM 源码树的 `examples/` 目录下:

```bash
cp mask_heat.cpp <MFEM_SRC>/examples/
cd <MFEM_SRC>/examples
```

## 2. 构建

需要先把 MFEM 用 MPI + (可选 CUDA) 编译好:

```bash
# 在 MFEM 根目录
make config MFEM_USE_MPI=YES MFEM_USE_CUDA=YES CUDA_ARCH=sm_61 -j
make -j
# 然后回到 examples/
make mask_heat
```

注意 Titan XP 是 Pascal,`CUDA_ARCH=sm_61`。

如果你只想先在 CPU 上跑通,`MFEM_USE_CUDA=NO` 也可以,二进制依然能跑(`-d cpu`)。

## 3. 跑通三种 baseline 配置

```bash
# CPU + 完全装配 (作为正确性参考)
./mask_heat -fa -d cpu  -nx 16 -ny 16 -nz 8  -o 2 -nsteps 20

# CPU + PA
./mask_heat -pa -d cpu  -nx 32 -ny 32 -nz 16 -o 3 -nsteps 50

# GPU + PA  (论文主战场)
./mask_heat -pa -d cuda -nx 64 -ny 64 -nz 24 -o 3 -nsteps 50
```

最后会打印一段 "Timing summary":

```
==================== Timing summary ====================
Assembly      : PA
Device        : cuda
Order p       : 3
DOFs (global) : 1419937
# time steps  : 50
Total wall    : 12.3456 s
  SetParams   :  4.1234 s   (K rebuild)
  Assemble Q  :  0.5678 s
  Form T      :  0.0123 s   (M + dt K setup)
  CG solve    :  7.6543 s
CG iters tot. : 4180
  ...
========================================================
```

加 `-csv` 会改成单行 CSV 输出,方便扫参/堆图。

## 4. 你应该首先看的几个数字

跑完后对比 PA vs FA、CPU vs CUDA,关注:

| 量 | 含义 | 优化方向 |
|---|---|---|
| `SetParams` | 每步 K 重新装配 (PA 下就是 D 重算) | **变系数 PA 的核心瓶颈** |
| `Form T` | 每步 (M + dt·K) 的 wrapper 构造 | 应该很小;否则就是你少 reuse 了 |
| `CG solve` | 矩阵作用 + 预处理的总时间 | 真正的 mat-vec hot path |
| `cg_per_solve` | 平均迭代数 | PA 跟 FA 应几乎一致;否则是 preconditioner 退化 |
| `dofs_per_sec` | DOF·iter/s,粗粒度算子吞吐 | 用作横向 baseline,跟 libCEED BP 对齐 |

**典型的论文叙事:** PA 把 mat-vec 加速了 ×N,但 SetParams 因为变系数 D 重算变成了主导(占总时间 ≥ 30%)→ 这就是论文要解决的问题。

## 5. Profile 命令

### Nsight Systems —— 看 wallclock timeline

```bash
nsys profile --stats=true --trace=cuda,nvtx,osrt -o mask_pa \
    ./mask_heat -pa -d cuda -nsteps 30
```

打开 `mask_pa.nsys-rep`,搜索每个 `Step` 内部的 CUDA kernel 调用,看清:
- D 重算阶段调了哪些 kernel
- mat-vec 阶段调了哪些 kernel
- 之间有没有 host↔device 同步

### Nsight Compute —— 看 kernel 级 metrics

跳过前 50 步预热,只对接下来 5 步采样:

```bash
ncu --set full --launch-skip 500 --launch-count 20 \
    -o mask_kernel_metrics \
    ./mask_heat -pa -d cuda -nsteps 60
```

在 `ncu-ui` 里看的最关键 section:
- **Memory Workload Analysis**:你的 kernel 是 memory-bound 还是 compute-bound?
- **Occupancy**:寄存器/共享内存是否限制了 occupancy?
- **Source Counters**:哪一行汇编是热点?
- **Roofline**:你离理论峰值还有多远?

Pascal 没有 Tensor Core,所以 roofline 上限是 FP32 SM 算力(~12 TFLOPS)和 547 GB/s 带宽。

## 6. 调参建议

| 参数 | 用途 |
|---|---|
| `-nx -ny -nz -o` | 控制问题规模 / 多项式阶,扫这两个轴是论文标配 |
| `-nsteps` | profile 时设 20-50,正式跑设 100+ |
| `-dt` | 越小 CG 越好收敛(M 主导),越大 K 主导,反映不同物理 regime |
| `-rtol` | 比较 PA/FA 时务必相同,否则 CG 数字没法对比 |

## 7. 接下来该改的地方

按论文计划的 M3-M5 阶段,优化候选:

1. **K 重装的 D 重算独立 kernel**:把变系数 `MaterialKCoeff::Eval` 路径替换为 `QuadratureFunction`,在 GPU 上批量重算
2. **Mass + Diffusion fusion**:`TOperator::Mult` 现在是两次独立 kernel,可以合并
3. **薄膜单元 Jacobian 优化**:absorber/multilayer 层是高 aspect ratio hex,J 退化,有简化空间
4. **混合精度**:`Vector::UseDevice(true)` 已经打开,可以加 FP32 版本的 mat-vec kernel
5. **多材料 element batching**:目前每个 element 独立查 `MATERIALS[m]`,在 GPU 上会引入 divergence

每一项做完都对应一组 before/after 数字,正好填论文的 evaluation 章节。