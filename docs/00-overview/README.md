# 00 · 全景地图：昇腾 AI 软件栈到底分几层

> 一句话目标：建立一张「谁在哪一层、谁调用谁」的地图，之后钻任何一层都不会迷路。
>
> 学完验收：给你任意一个昇腾生态项目（vLLM/SGLang/TileLang/verl/Mooncake…），你能 3 秒内说出它属于哪一层、上下游是谁。

---

## 1. 前置知识
- 知道 Transformer 大体结构（Attention、FFN、KV cache 是什么）→ 不熟先看 `01-basics`
- 有过「一层调用一层」的后端分层经验（controller → service → dao → db）→ 本层就是这套思路搬到 AI 计算

## 2. 懒人类比（先建立直觉）

把整个昇腾栈想成**一个云原生后端系统**：

| 昇腾概念 | 你熟悉的后端类比 |
|---|---|
| NPU / 超节点 | 服务器 / 整个机房 |
| CANN + AscendCL | 操作系统 + libc + 网络栈（Runtime/SDK） |
| Ascend C 算子 | 汇编 / 手写 SIMD kernel |
| HCCL | gRPC/Thrift 集群 RPC + 数据面（集合通信） |
| torch_npu | ORM 适配层（让 PyTorch 能「调用」NPU） |
| vLLM / SGLang | 你的 Web 服务框架（调度、并发、缓存） |
| verL / LlamaFactory | 数据 pipeline + 离线作业（后训练） |
| Triton-Ascend / TileLang | 高级语言 → 汇编的「编译器/JIT」 |
| 超节点 | 更大的单机（更少网络跳数） |

一句话：**vLLM 之于 NPU，就像 Nginx 之于 CPU 服务器。**

## 3. 核心概念：完整分层图

```
┌─────────────────────────────────────────────────────────────┐
│ ⑦ 应用 / Agent / 行业 / AI4S                                  │  07-ecosystem
│    智能体、具身智能、石化/金融行业、AI for Science            │
├─────────────────────────────────────────────────────────────┤
│ ⑥ 模型层                                                      │  07-ecosystem
│    Qwen · DeepSeek · openPangu（昇腾原生）· Llama 系          │
├─────────────────────────────────────────────────────────────┤
│ ⑤ 训推加速库（这一层最像「服务框架」）                         │  04 / 05
│    ┌─ 推理：vLLM(vllm-ascend) · SGLang · vLLM-Omni           │
│    ├─ 后训练/RL：verl · LLaMA-Factory(RSI)                   │
│    └─ 缓存/存储：Mooncake（KV cache 分离式）                  │
├─────────────────────────────────────────────────────────────┤
│ ④ AI 框架层                                                   │  03-framework
│    PyTorch + torch_npu（Ascend Extension）· MindSpore        │
│    （training: MindSpeed / MindSpeed-LLM 作为框架上的加速库） │
├─────────────────────────────────────────────────────────────┤
│ ③ 算子编译层（DSL → kernel）                                  │  06-kernel-compile
│    Triton-Ascend · TileLang(tilelang-ascend) · FlagOS(待核实)│
├─────────────────────────────────────────────────────────────┤
│ ② 算子 / 运行时层（CANN 主体）                                │  02-cann
│    Ascend C 算子 · AscendCL(运行时 API) · HCCL(集合通信)     │
│    aclnn / op 库 · 图编译(GE) · HCOMM(通信基础库)            │
├─────────────────────────────────────────────────────────────┤
│ ① 硬件层                                                      │  01-basics
│    NPU: 310(边缘) / 910B(A2) / A3(910C级) / 950PR·950DT      │
│    超节点：CloudMatrix 384 · Atlas 900 A3 SuperPoD(384节点)  │
└─────────────────────────────────────────────────────────────┘

调用方向：上层调下层。你写的 vLLM 请求，最终变成无数 ② 层 kernel 在 ① 层上跑。
```

### 每个开源项目落位（对齐 2026 昇腾开源软件大会议题）

| 大会分类 | 项目 | 本手册落位 | 一句话定位 |
|---|---|---|---|
| 算子 | CANN / Ascend C | 02-cann | 昇腾的「OS+SDK+汇编」 |
| AI 框架 | PyTorch×昇腾 / MindSpore | 03-framework | 训练/推理的「语言运行时」 |
| 模型 | openPangu 等 | 07-ecosystem | 昇腾原生大模型 |
| 训推加速库 | vLLM | 04-inference | LLM 高吞吐服务框架 |
| 训推加速库 | SGLang | 04-inference | 结构化/多轮 LLM 服务 + RadixAttention |
| 训推加速库 | verl | 05-posttraining-rl | 分布式 RL 后训练（HybridFlow） |
| 训推加速库 | LLaMA-Factory | 05-posttraining-rl | 一站式微调平台（RSI 智能体驱动） |
| 训推加速库 | Mooncake | 07-ecosystem | Kimi 的 KV cache 分离式服务平台 |
| 算子编译 | Triton | 06-kernel-compile | Python 写 GPU/NPU kernel |
| 算子编译 | TileLang | 06-kernel-compile | 面向 tile 的 DSL，原生支持 Ascend 950 |
| 算子编译 | FlagOS | 07-ecosystem(待核实) | 跨芯片统一软件栈 |
| 行业 / AI4S | — | 07-ecosystem | 了解即可 |

## 4. 关键术语速查（详见 `notes/glossary.md`）

| 术语 | 一句话 |
|---|---|
| NPU | Neural Processing Unit，昇腾 AI 加速卡 |
| CANN | 异构计算架构，昇腾的「CUDA 对标物」 |
| AscendCL | CANN 的运行时 C/C++ API（设备/内存/流管理） |
| Ascend C | CANN 的算子开发语言（类 C++） |
| HCCL | 华为集合通信库，对标 NCCL |
| torch_npu | PyTorch 的昇腾适配插件 |
| PagedAttention | vLLM 的分页 KV cache（借鉴 OS 虚拟内存） |
| RadixAttention | SGLang 用基数树复用前缀 KV |
| 超节点 | 把几百张卡用高速总线连成一个「大单机」 |

## 5. 最小 demo：不需要卡，先跑通「栈的感觉」

本模块的 demo 是**概念性**的：用 PyTorch CPU 跑一次带 KV cache 的迷你自回归推理，体会「框架层」在做什么。

```bash
# 仅需 Python + CPU torch，无 NPU
pip install torch --index-url https://download.pytorch.org/whl/cpu
python examples/00-overview/tiny_autoregress.py
```

预期输出：打印每一步复用的 KV cache 长度，让你直观看到「为什么 vLLM 要管 KV cache」。

> 真机路径：本模块无需真机。后续模块再逐步引入 NPU。

## 6. 源码导读（本层不读源码，读「地图」）
本模块产出物就是你自己的那张栈地图。建议做法：把上面 ASCII 图抄一遍，用笔标出「我已经会的层」和「我要攻的层」。

## 7. 8~12 周计划（细化到读哪个文件）

| 周 | 主题 | 具体动作 | 产出 |
|---|---|---|---|
| W1 | 基础 | 读 `01-basics`；搞清显存(HBM)/算力/带宽 | 笔记 |
| W2 | 全景 | 读本章；画自己的栈图；跑 `tiny_autoregress.py` | 栈图 |
| W3 | vLLM | 读 `04-inference`；读 vLLM `PagedAttention` 博客 + `vllm/core` 调度器 | 笔记 |
| W4 | SGLang | 读 RadixAttention 概念；对比 vLLM | 对比表 |
| W5 | 微调 | LLaMA-Factory 用 CPU/小卡跑 LoRA | 跑通截图 |
| W6 | RL | verl `docs` 看 HybridFlow 数据流 | 数据流图 |
| W7 | torch_npu | 读 `03-framework`；追一次 `tensor.npu()` 下发 | 调用链笔记 |
| W8 | Triton | `06-kernel-compile` 跑 vector_add（CPU 版 Triton 亦可） | 代码 |
| W9 | TileLang | TileLang 入门 + 对比 Triton | 对比笔记 |
| W10 | Ascend C | 有卡：写一个 Add 算子；无卡：读官方算子样例 | 算子/笔记 |
| W11 | HCCL | 读集合通信原语（all-reduce/all-gather） | 笔记 |
| W12 | 复盘 | 选一个项目提 issue / 读其 PR | 总结 |

## 8. 自测题（先答后看参考）
1. `vllm-ascend` 落在上面第几层？它的下游依赖是什么？
2. `torch_npu` 和 CANN 是什么关系？谁调谁？
3. 为什么说 vLLM 像「Nginx for NPU」？对应关系是什么？
4. 超节点解决的核心瓶颈是「算力」还是「通信/内存」？给出你的判断和理由。
5. TileLang 和 Ascend C 都能写算子，二者的抽象层级差在哪？

<details><summary>参考答案（先自己想）</summary>
1. 第⑤层训推加速库；下游是第④层 torch_npu/PyTorch 与第②层 CANN 算子。
2. torch_npu 是 PyTorch 的适配插件（第④层），把 PyTorch 算子翻译成对 CANN(第②层) 的调用；torch_npu 调 CANN，不是反过来。
3. vLLM 负责请求调度/批处理/KV 缓存管理，把底层 NPU 当执行单元，类比 Nginx 调度 CPU 处理连接。
4. 主要是通信/内存带宽与「单机规模上限」——把多卡连成一个对等大单机，减少跨机网络跳数；算力密度也提升，但核心卖点是以网强算/以存强算。
5. Ascend C 更贴近硬件（显式管 UB/Cube/Vector），TileLang 是 tile 级 DSL，由编译器映射到 Cube/Vector 指令，抽象更高。
</details>

## 9. 常见坑与排查
- **迷路**：不要一上来读 CANN，先有地图。
- **版本对不上**：CANN/torch_npu/vllm-ascend 强耦合，先读各仓 README 的版本矩阵。
- **把 Alembic… 把博客当权威**：博客只作导览，命令以官方 README 为准。

## 10. 参考资料
- 昇腾文档总站 https://www.hiascend.com/document ⭐⭐⭐
- CANN 文档聚合 https://www.hiascend.com/cann/document ⭐⭐⭐
- Ascend GitHub 组织 https://github.com/Ascend ⭐⭐⭐
- 2026 昇腾开源软件大会议程（本地截图 `昇腾上.jpeg`/`昇腾下.jpeg`）⭐⭐（活动一手材料，具体以当天为准）
- vLLM PagedAttention 博客 https://blog.vllm.ai/2023/06/20/vllm.html ⭐⭐⭐
