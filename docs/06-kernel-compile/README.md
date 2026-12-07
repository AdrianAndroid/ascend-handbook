# 06 · 手写算子：Triton-Ascend 与 TileLang

> 一句话目标：用高层 DSL（Triton / TileLang）在昇腾上写高性能 kernel，理解「DSL → 编译 → NPU 二进制」的全链路。
>
> 学完验收：能写一个 vector_add / 简单 matmul kernel，能画出 Triton-Ascend 的编译管线，能说清 TileLang 与 Triton 的抽象差异。

> 本章部分 demo 可在 CPU 上跑（Triton 有 CPU 后端、TileLang 可在 CPU 学习语法）；真机才验证 NPU 性能。

---

## 1. 前置知识
- 完成 `02-cann`（知道 Cube/Vector/UB、tiling、三段式）
- 写过一点 Python + 了解「kernel/grid/block」概念
- 有性能优化直觉（memory-bound vs compute-bound，见 `01-basics`）

## 2. 懒人类比

- **Ascend C** = 手写汇编级（最贴近硬件，最费劲）。
- **Triton / TileLang** = 高级语言 + 编译器（你描述「怎么切 tile、怎么算」，编译器负责映射到 Cube/Vector 指令）。
- 类比：Ascend C ≈ 写 C+SIMD；Triton/TileLang ≈ 写 SQL，让「查询优化器（编译器）」生成执行计划。

| 工具 | 抽象层级 | 类比 |
|---|---|---|
| Ascend C | 低（显式管 UB/Cube/Vector） | 手写汇编/SIMD |
| Triton(-Ascend) | 中（block 级，Python DSL） | CUDA-free 的 kernel DSL |
| TileLang | 中高（tile 级 DSL） | 面向 tile 的调度语言 |

## 3. 核心概念

### 3.1 Triton-Ascend：把 Triton 跑在 NPU 上
- Triton 是 OpenAI 系的 Python kernel DSL：你写 `@triton.jit` 函数，按 `BLOCK/num_warps` 描述并行。
- **Triton-Ascend** 提供 Ascend 后端。编译链路（检索到的官方描述）：
```
Triton DSL → MLIR → AscendNPUIR → LLVM → NPU 二进制
```
- 仓：https://github.com/triton-lang/triton-ascend ｜ 另有 `Ascend/triton-ascend`、`Ascend/triton-ascend-ops`（算子/样例）。
- 迁移思路：把 `tl.dot` 落到 Cube 单元、其余落到 Vector；注意 UB 分配。官方有《Migrating Triton Operators from GPUs》文档。

### 3.2 TileLang：面向 tile 的 DSL，原生支持 Ascend 950
- 仓：https://github.com/tile-ai/tilelang （官方 README：now officially supports Huawei Ascend 950 with native codegen）。
- Ascend 专用变体：https://github.com/tile-ai/tilelang-ascend ｜ `tilelang-mlir-ascend`。
- 依赖（检索自 TileLang-Ascend 编程指南）：**CANN ≥ 8.3.RC1、torch-npu ≥ 2.6.0.RC1**。
- 特点：在「tile 粒度」写 kernel，编译器自动做调度/同步、SIMD/SIMT 向量化，把并行原语映射到 Cube/Vector 指令。

### 3.3 「为什么要 DSL」
手写 Ascend C 的痛点：tiling 手算、同步手写、易错。DSL 让编译器：
- 自动推导 tiling / 线程绑定；
- 自动插同步；
- 在 Cube（矩阵）与 Vector（逐元素）间做映射。

## 4. 关键术语表

| 术语 | 一句话 |
|---|---|
| Triton | Python 写的 GPU/NPU kernel DSL |
| @triton.jit | 把 Python 函数编译成 kernel |
| BLOCK/num_warps | Triton 的并行/分块参数 |
| Triton-Ascend | Triton 的昇腾后端 |
| TileLang | 面向 tile 的 kernel DSL |
| tilelang-ascend | TileLang 昇腾变体 |
| AscendNPUIR | Triton→Ascend 编译链中的 NPU 中间表示 |

## 5. 最小 demo

### CPU 学习路径（无卡）
```bash
# Triton 可在 CPU（x86）上跑小 kernel 学习语法（以 triton 官方 CPU 支持为准）
pip install triton
python examples/06-kernel-compile/triton_vector_add_cpu.py

# TileLang 语法学习（以 tilelang 官方示例为准）
pip install tilelang
python examples/06-kernel-compile/tilelang_matmul_cpu.py
```
预期：跑通 vector_add / 小 matmul，看到 schedule 映射，理解「描述 tile → 编译器生成」。

### 昇腾真机路径
```bash
# 前置：CANN(≥8.3.RC1) + torch-npu(≥2.6.0.RC1)
# Triton-Ascend：按 triton-lang/triton-ascend README 安装后端后跑官方 tutorial
# TileLang-Ascend：按 tilelang-ascend 编程指南 source set_env.sh 后跑示例
```
预期：kernel 在 NPU 上执行，输出与 numpy 对比误差 < 1e-3。

> 报错排查：CANN/torch-npu 版本过低是最常见原因（TileLang-Ascend 要求 ≥8.3.RC1 / ≥2.6.0.RC1）。

## 6. 源码导读（分步）
1. Triton-Ascend：读 README 的「Project Architecture」→ 看编译链 5 层（Triton→MLIR→AscendNPUIR→LLVM→二进制）。
2. 读一个 `tutorial/vector_add`：理解 `program_id`, `BLOCK_SIZE`, `tl.load/store`。
3. 读一个 matmul：看 `tl.dot` 如何落到 Cube。
4. TileLang：读「编程指南」+ 一个 GEMM 示例，对比 Triton 写法。

## 7. 进阶阅读
- Triton-Ascend https://github.com/triton-lang/triton-ascend ⭐⭐⭐
- Ascend/triton-ascend-ops https://github.com/Ascend/triton-ascend-ops ⭐⭐
- TileLang https://github.com/tile-ai/tilelang ⭐⭐⭐
- TileLang-Ascend https://github.com/tile-ai/tilelang-ascend ⭐⭐
- 大会议题「Triton：昇腾NPU原生算子加速」「TileLang：软硬协同」⭐⭐（截图）
- 博客《Triton-Ascend 编译链路深度解构》2025-12 ⭐

## 8. 自测题（先答后看）
1. 为什么有了 Ascend C 还要 Triton/TileLang？
2. Triton-Ascend 的编译链顺序是什么？
3. TileLang 相比 Triton 在「抽象层级」上差在哪？
4. TileLang-Ascend 对 CANN / torch-npu 的最低版本要求（据检索）？
5. 为什么 matmul 的 `tl.dot` 要特别落到 Cube 单元？

<details><summary>参考答案</summary>
1. 降低手写门槛：自动 tiling/同步/映射，开发快、易移植。
2. Triton DSL → MLIR → AscendNPUIR → LLVM → NPU 二进制。
3. TileLang 以「tile」为一等公民，抽象更高，编译器负责更多调度；Triton 以 block/lane 描述，相对更贴近 CUDA 心智。
4. CANN ≥ 8.3.RC1、torch-npu ≥ 2.6.0.RC1（据 TileLang-Ascend 编程指南，待以最新文档核对）。
5. Cube 是昇腾专做矩阵乘的单元，把 dot 落到 Cube 才能跑满硬件矩阵算力；其余落到 Vector。
</details>

## 9. 常见坑
- CANN/torch-npu 版本过低（TileLang-Ascend 强要求）。
- 把 GPU 的 Triton 写法直接搬到 Ascend，`tl.dot`/访存模式不匹配。
- 忘了 UB 容量导致 tile 过大 OOM/编译失败。
- 误把 vendor 性能数字当你的实测。

## 10. 参考资料
- Triton-Ascend https://github.com/triton-lang/triton-ascend ⭐⭐⭐
- TileLang https://github.com/tile-ai/tilelang ⭐⭐⭐（官方：支持 Ascend 950 native codegen）
- TileLang-Ascend https://github.com/tile-ai/tilelang-ascend ⭐⭐（CANN≥8.3.RC1、torch-npu≥2.6.0.RC1）
- 编译链博客（CSDN）2025-12 ⭐
