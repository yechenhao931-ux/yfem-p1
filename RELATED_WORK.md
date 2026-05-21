# 论文 Related Work 文献清单

按"两栋楼"组织 —— 你的论文恰好在它们之间架桥。

```
楼A: 掩模热-力建模 (应用层)         楼B: 高阶 FEM / matrix-free GPU 加速 (方法层)
   ANSYS-based 工程类工作              MFEM / deal.II / libCEED 类
   缺乏 PA / GPU 现代计算          ←→  缺乏掩模/半导体场景
                          [你在这里架桥]
```

---

## 楼 A — 掩模(光罩)热-力建模与 FEM 仿真

### A1. EUV 掩模热致 overlay / image placement 误差 [核心动机]

* **K. M. Cho et al., "Thermal effects on EUV mask and its impact on image placement," SPIE BACUS Newsletter, Aug. 2020.**
  韩国研究组用 ANSYS FEM 做的多层 EUV 掩模热-变形耦合;给出温度场、变形场、对成像的影响。**用作你 motivation 的主参考之一**,论证"为什么掩模热计算需要快"。
  https://spie.org/documents/Membership/BacusNewsletters/BACUS-Newsletter-August-2020.pdf

* **N. Vukkadala et al., "EUV mask image placement management in writing, registration, and exposure tools," SPIE Photomask Tech.**
  Wisconsin Computational Mechanics Center 系列,3D FEM 模型预测掩模 IPD/OPD。经典引用。

* **A. R. Mikkelson et al., "Determination of image placement accuracy due to EUV mask fabrication procedures," Microelectronic Engineering, 2002.**
  早期但被频繁引用的 EUV 掩模 FEM 工作,涵盖整个制造-曝光流程。

* **"EUVL printing results of a low-thermal expansion material (LTEM) mask," SPIE 3997, 2000.**
  论证 CTE < 20 ppb/K 的 LTEM 衬底是关键,FEM 是预测工具。

### A2. EUV 掩模结构(用作物理建模依据)

* **EUV mask 结构综述**:多层 Mo/Si (40-50 对,6.7 nm 周期,总厚约 280 nm),capping layer (Ru ~2.5 nm),absorber (TaN/TaBN ~50-70 nm),LTEM 衬底。任意 EUV 综述都可。
* "Inside an EUV mask: Multilayer structure, absorber, and pellicle explained" — 科普性,但材料堆叠数字可信。

### A3. 选区/局部加密的物理动机

* 吸收主要发生在 absorber 和最顶部几对 multilayer 中(指数衰减),所以**网格在 z 方向高度非均匀**,这是为什么张量积单元的高阶 PA + aspect ratio 优化是有意义的。

---

## 楼 B — 高阶 FEM 与 Matrix-Free GPU 加速

### B1. 张量因子分解 / Partial Assembly 经典基础

* **M. O. Deville, P. F. Fischer, E. H. Mund, _High-Order Methods for Incompressible Fluid Flow_, Cambridge, 2002.**
  Sum factorization 的祖宗文献。**论文 background 必引。**

* **M. Kronbichler, K. Kormann, "A generic interface for parallel cell-based finite element operator application," _Comput. Fluids_, 63:135-147, 2012.**
  deal.II 的 matrix-free 设计,跨库的方法学奠基。

* **M. Kronbichler, K. Kormann, "Fast matrix-free evaluation of discontinuous Galerkin finite element operators," _ACM TOMS_, 45(3), 2019.**
  把矩阵-free 推到 DG / SIMD 极致。

### B2. GPU 上的 matrix-free FEM

* **K. Ljungkvist, M. Kronbichler, "Multigrid for Matrix-Free High-Order Finite Element Computations on Graphics Processors," _ACM TOPC_, 6(1), 2019.**
  跟你方向最接近的方法学论文。多重网格 + PA + GPU。

* **P. Munch, K. Kormann, M. Kronbichler, "hyper.deal: an efficient, matrix-free finite-element library for high-dimensional PDEs," _ACM TOMS_, 47(4), 2021.**

* **N. Fehn, W. A. Wall, M. Kronbichler, "A matrix-free high-order discontinuous Galerkin compressible Navier–Stokes solver…," _Int. J. Numer. Methods Fluids_, 89(3):71-102, 2019.**

### B3. MFEM 自身的高性能工作 [最直接 baseline]

* **R. Anderson et al., "MFEM: a modular finite element library," _Comput. Math. Appl._, 81:42-74, 2021.**
  MFEM 主引用。

* **J. Camier, V. Dobrev, P. Knupp, Tz. Kolev, et al., "Accelerating high-order mesh optimization using finite element partial assembly on GPUs," _J. Comput. Phys._, 474:111808, 2023.**
  TMOP + PA + GPU。技术细节最像你想做的事。

* **W. Pazner, Tz. Kolev, J. Camier, "End-to-end GPU acceleration of low-order-refined preconditioning for high-order finite element discretizations," _IJHPCA_, 2023. (arXiv:2210.12253)**
  LOR 预处理子在 GPU 上的端到端实现 —— 如果你扩展去做 preconditioner,这是必读。

* **W. Pazner, Tz. Kolev, C. Dohrmann, "Low-order preconditioning for the high-order finite element de Rham complex," _SISC_, 2023.**

* **K. Mittal, A. Parik, S. Dutta, P. Fischer, Tz. Kolev, J. Lottes, "General Field Evaluation in High-Order Meshes on GPUs," _Computers & Fluids_, 2025.**
  GPU 上的通用场评估 —— 跟你"变系数评估"问题有方法学交集。

* **"Shifting the Sweet Spot: High-Performance Matrix-Free Method for High-Order Elasticity," 2026 (arXiv:2601.08374).**
  **必读且必反复引。** 直接证明了 MFEM 现有 PA kernel 在 p≈2 之后退化,并展示 O(p^6)→O(p^4) + Voigt 对称 + kernel fusion 的方法论。**你的论文叙事可以直接对标"在变系数 + 多材料 + 消费级 GPU 上,把同样的 sweet-spot shift 做出来"。**

### B4. libCEED — 跨库 PA 基础设施

* **A. Abdelfattah et al., "GPU algorithms for efficient exascale discretizations," _Parallel Computing_, 108:102841, 2021.** (CEED 项目综述)
* **V. Barra et al., libCEED User Manual** — 写作时可引,作为 PA 算子分解 (D-restriction × B-evaluation) 标准抽象的引用。
* **CEED Bakeoff Problems (BP1-BP6)** — benchmark 集合,你的论文应当至少跟 BP1/BP3/BP5 对齐做对比,以确保结果的可比性。

### B5. 极致 GPU 优化 / Tensor Core(用作 future work / 对比)

* **"Accelerating High-Order Finite Element Simulations at Extreme Scale with FP64 Tensor Cores," 2026 (arXiv:2603.09038).**
  H100/Alps,2025 Gordon Bell 海啸应用的底层加速。你**不做** Tensor Core(Pascal 没有),但在论文里**应该指出**你的优化在没有 TC 的硬件上的价值,以及未来在 TC 硬件上的可移植性。

---

## 楼 A ↔ 楼 B 之间(你的精确 niche)

这片基本是空白,这就是你的论文价值所在。少数零星交集:

* **"Efficient matrix-free GPU implementation of Fixed Grid Finite Element Analysis," _Finite Elements in Analysis and Design_,** 应用到 L-PBF 增材制造瞬态热传导。
  方法学最接近你 —— matrix-free PCG + voxel hex + 温度相关材料 + GPU。
  **强烈推荐**对照阅读,他们用在金属增材打印,你用在 EUV 掩模,问题形态高度相似。

* **GPU-based matrix-free FEM exploiting symmetry of elemental matrices,** _Computing_, 2020.
  在材料对称性维度上的优化思路,可用于讨论"如何利用各向同性热传导算子的对称性"。

* 工业 ANSYS / COMSOL 上做的 EUV 掩模热仿真论文(楼 A 全部)**几乎从不讨论 PA / matrix-free / GPU kernel-level performance**。这是你的论文最干净的对照面 —— 你证明 method-level 加速能让 device-level 仿真从"过夜跑"变成"分钟级反馈"。

---

## 推荐的引用结构(给开题/论文 Related Work 章)

1. **Mask thermal motivation** — 引 A1 的 2-3 篇 (Cho/Vukkadala/Mikkelson),说明问题重要,且现有方法慢
2. **High-order FEM 与 PA 基础** — Deville/Kronbichler 各 1 篇 (B1)
3. **MFEM 端的方法学** — Camier 2023 + Pazner 2023 + "Shifting Sweet Spot" 2026 (B3)
4. **跨学科最近邻** — L-PBF matrix-free 那篇 (楼间过渡)
5. **Future work 钩子** — Tensor Core 那篇 (B5),表明你的工作未来如何延伸

引完这一套,你就在做"应用-方法"交叉。导师/评审一看就懂你的位置。

---

## 拿到文献后的下一步

1. 把上面每一类的核心 1-2 篇先精读,做一份 1 页 "method summary table"
2. 在 MFEM repo 的 `CHANGELOG`、PR 列表、issues 里搜 "partial assembly", "variable coefficient", "diffusion" — 还能挖到几篇会议/技术报告
3. Google Scholar 用 "EUV mask thermal finite element GPU" / "mask heating matrix-free" 反向搜近 3 年新工作,你的论文要确保**没有人已经在做完全同一件事**(目前看应该没有)