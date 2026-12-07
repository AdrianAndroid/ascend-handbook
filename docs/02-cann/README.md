# 02 · CANN / AscendCL / Ascend C 算子开发

> 一句话目标：搞懂 CANN 是什么、AscendCL 怎么管设备/内存/流、Ascend C 怎么写一个算子。
>
> 学完验收：能画出「PyTorch 算子 → torch_npu → AscendCL/aclnn → Ascend C kernel → NPU」的下发链；能读懂一个官方 Vector Add 样例的三段式结构。

> ⚠️ 本章强依赖真机或官方算子仿真环境。**函数名/参数请以 CANN 官方文档与样例仓为准**，本手册给结构与思路，不给臆造的 API 签名。

---

## 1. 前置知识
- 完成 `01-basics`（知道 Cube/Vector/带宽等）
- C/C++ 基础（你会 C++，够用）
- 了解「kernel 是一段在设备上跑的并行函数」这个概念（类似 CUDA kernel）

## 2. 懒人类比

- **CANN = 昇腾的 CUDA + 驱动 + 运行时 + 算子库 全家桶**。
- **AscendCL = libc + 系统调用封装**（device/context/stream/memory 管理）。
- **Ascend C = 写 kernel 的「C++ 方言」**（对着 Cube/Vector 单元编程）。
- **HCCL = NCCL 对标**，集合通信。
- **GE（图引擎）= 一个编译器/执行引擎**，把整张图优化后下发。

| CANN 组件 | 对标 CUDA 生态 | 你熟悉的后端类比 |
|---|---|---|
| AscendCL | CUDA Runtime API + driver | 系统调用 + 线程池 |
| Ascend C | CUDA C / PTX 手写 | 手写 SIMD 汇编 |
| aclnn/op 库 | cuBLAS/cuDNN | 标准库函数 |
| HCCL | NCCL | 集群 RPC 数据面 |
| GE 图引擎 | TensorRT/图优化 | 查询优化器 + 执行计划 |

## 3. 核心概念

### 3.1 CANN 分层

```
┌───────────────────────────────────────────────┐
│ 框架层（PyTorch/MindSpore）→ 调 aclnn/AscendCL │
├───────────────────────────────────────────────┤
│ 图引擎 GE：子图优化、算子融合、内存规划         │
├───────────────────────────────────────────────┤
│ 算子库：aclnn 算子 / 自定义 Ascend C 算子        │
│ 运行时：AscendCL（流、事件、内存、设备）         │
│ 通信：HCCL（AllReduce 等）/ HCOMM 基础库         │
├───────────────────────────────────────────────┤
│ 驱动 / 固件 → NPU 硬件                           │
└───────────────────────────────────────────────┘
```

### 3.2 AscendCL：运行时 API 的「五件套」

典型调用顺序（类比 CUDA 的 init → malloc → kernel → sync → free）：

```
aclInit
 → aclrtSetDevice(devId)
 → aclrtCreateContext / aclrtCreateStream
 → aclrtMalloc(设备侧内存)
 → 下发算子(aclnn 或 自定义)
 → aclrtSynchronizeStream
 → aclrtFree / aclrtDestroyStream / aclrtResetDevice / aclFinalize
```
> 这些是 AscendCL 的**概念性流程**，具体函数签名以官方《AscendCL API 参考》为准。

### 3.3 Ascend C 算子的「三段式」结构（最重要）

昇腾算子 kernel 通常遵循 **CopyIn → Compute → CopyOut** 的数据搬运管线，配合「分核 + Tiling（切块）」：

```
Global Memory (HBM)
   │ CopyIn           ┌───────────────┐
   ▼                  │  Unified Buffer│  (片上高速缓存，类似 L1/共享内存)
Unified Buffer (UB) ──┤    (UB)        │
   │ Compute          └───────────────┘
   ▼
Cube 单元(矩阵) / Vector 单元(逐元素) 运算
   │ CopyOut
   ▼
Global Memory
```

- **Tiling**：大矩阵太少核喂不饱，按 UB 容量切成块，每核处理一块（类比「批处理分页」）。
- **核间/核内并行**：多 AI Core 并行 + Vector 内 SIMD。
- 官方样例常见关键字（以文档核对为准）：`__global__`/`__aicore__`、`AscendC::GlobalTensor`、`AscendC::LocalTensor`、`AscendC::TPipe`、`CopyIn/CopyOut`、`Add/Mul` 等。

### 3.4 一个算子的开发流程（工程化）

```
① 定义算子原型(输入输出 shape/dtype)
② 用 Ascend C 写 kernel(三段式 + tiling)
③ 编译(算子工程/MSOp 工具) → 生成 .o / 算子包
④ 部署到 CANN，用 aclnn 接口调用
⑤ 用官方精度/性能工具验证
```
> 具体 CLI（如 `msopgen`、算子工程目录结构）以 CANN 官方《Ascend C 算子开发》指南为准。⚠️ 不同 CANN 版本工程脚手架不同。

## 4. 关键术语表

| 术语 | 一句话 |
|---|---|
| CANN | 昇腾异构计算架构（总包） |
| AscendCL | CANN 运行时 C/C++ API |
| Ascend C | CANN 算子开发语言 |
| aclnn | 昇腾算子库的对外调用接口前缀 |
| GE | 图引擎，负责图优化与下发 |
| UB | Unified Buffer，片上高速缓存 |
| Tiling | 按 UB 容量切块分配任务 |
| Cube/Vector | 矩阵计算单元 / 向量逐元素单元 |
| HCCL | 集合通信库（对标 NCCL） |

## 5. 最小 demo

### 真机路径（有昇腾卡）
```bash
# 前置：CANN 已安装，source set_env.sh
# 以官方 Ascend C 快速入门 Vector Add 样例为模板
#（样例仓/路径请以 CANN 文档与 github.com/Ascend 组织的最新样例为准）
```
预期：编译出算子，`Add` 两个向量，打印结果与 CPU 对比误差 < 1e-3。

### 无卡路径（本手册提供）
```bash
python examples/02-cann/cpu_add_reference.py
```
用 numpy 实现「三段式 CopyIn-Compute-CopyOut + 手写 tiling」，**在 CPU 上模拟算子结构**，让你先理解「为什么要 tiling、三段式在干嘛」，再上真机时一眼看懂样例。

预期输出：打印每个 tile 的搬运/计算，模拟 UB 容量限制。

> 报错排查：无卡时 Ascend C 样例无法编译（缺 `ascendc` 工具链），这是正常的；用无卡路径理解结构即可。

## 6. 源码导读（分步，不一次讲完）
1. 先读官方 **Vector Add 样例**（三段式骨架）。
2. 再读 **Matmul 样例**（引入 Cube 单元 + 更复杂 tiling）。
3. 然后读 **AscendCL 设备/流管理样例**（对应 3.2 五件套）。
4. 最后看 HCCL 单机多卡 AllReduce 样例（衔接 `01-basics` 通信）。
入口：`github.com/Ascend` 组织 + CANN 文档「Ascend C」章节。

## 7. 进阶阅读
- CANN 文档聚合 https://www.hiascend.com/cann/document ⭐⭐⭐
- Ascend GitHub 组织（含算子/样例）https://github.com/Ascend ⭐⭐⭐
- Ascend C 入门博客（导览）CSDN《从零开始学Ascend C》2025-12 ⭐（非官方）
- 腾讯云《Ascend C 算子开发入门指南》2025-12 ⭐（非官方）

## 8. 自测题（先答后看）
1. AscendCL 和 Ascend C 各自负责什么？会一起用吗？
2. 什么是 Tiling？为什么需要它？
3. CopyIn/Compute/CopyOut 三段式的意义？
4. GE 图引擎在整条链路里省了什么开销？
5. HCCL 和 AscendCL 是同一层吗？

<details><summary>参考答案</summary>
1. AscendCL 管设备/内存/流等运行时资源；Ascend C 写具体 kernel。会一起用：AscendCL 分配好内存和流，再把 Ascend C 算子下发上去。
2. 把大 tensor 按片上 UB 容量切块分发到多核，解决「核喂不饱/UB 太小」；类比分页/分批。
3. 把数据从 HBM 搬到片上 UB，就近计算，再写回；减少低效的全局访存。
4. 整图优化：算子融合、内存复用、减少 host-device 往返与冗余 kernel 启动。
5. 不同层：HCCL 是通信库（对标 NCCL），AscendCL 是运行时资源管理，但都在 CANN 内、可协同。
</details>

## 9. 常见坑
- CANN 版本 ↔ 驱动/固件版本必须匹配，否则 `aclInit` 失败。
- 忘了 `source set_env.sh` 导致找不到 `libascendcl.so`。
- 无卡机器强行编译 Ascend C → 工具链缺失报错（正常）。
- Tiling 参数手写易错，先抄官方样例再改。

## 10. 参考资料
- CANN 文档 https://www.hiascend.com/cann/document ⭐⭐⭐（检索时页面标 CANN 9.3.0-beta.1）
- Ascend GitHub https://github.com/Ascend ⭐⭐⭐
- 昇腾文档总站 https://www.hiascend.com/document ⭐⭐⭐
- 博客导览 CSDN / 腾讯云（2025-12）⭐
