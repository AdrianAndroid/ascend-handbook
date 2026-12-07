# ascend-handbook · 昇腾开源 AI 软件栈自学手册

> 面向「有后端/全栈/C++/Rust/TS/Python 基础，但没碰过 NPU」的工程师。
> 目标：从零到能读懂 **vLLM / SGLang / TileLang / CANN** 这类项目的架构与源码，并亲手跑通最小示例。
>
> 本手册以 **2026 昇腾开源软件大会**（2026-12-12）的项目地图为骨架组织，所有版本号/命令均来自官方一手资料（见各章参考资料），不确定处显式标注「待核实」。

---

## 这本手册解决什么问题

你现在会写 Web 服务、懂内存管理、懂并发和 RPC。昇腾这套东西让你别扭的地方在于：

- 名词密集：CANN、AscendCL、Ascend C、HCCL、torch_npu、910B、A2/A3、超节点……
- 资料分散在 hiascend.com、GitHub 组织、各种博客里，版本还对不上（CANN 9.1 / 9.2.1 / 9.3-beta 同时存在）
- 大多数教程默认你有真机，而你手上只有一台笔记本

**本手册的两个承诺**：
1. **先类比、再定义、再代码**——每个抽象概念都对标你熟悉的「后端服务 / 内存管理 / 并发 / 微服务 RPC」。
2. **没有昇腾卡也能学**——每个 demo 都给出「真机路径」和「CPU/开源替代路径」两条线。

---

## 软件栈全景（30 秒版）

```
应用 / Agent
      │
   ┌──▼───────────────────────────────┐
   │ 模型：Qwen / DeepSeek / openPangu │
   ├──────────────────────────────────┤
   │ 训推加速库：vLLM / SGLang / verl  │  ← 04、05
   │            LlamaFactory / Mooncake │
   ├──────────────────────────────────┤
   │ 框架：PyTorch(torch_npu) / MindSpore│ ← 03
   ├──────────────────────────────────┤
   │ 算子编译：Triton-Ascend / TileLang │  ← 06
   ├──────────────────────────────────┤
   │ 算子层 / CANN：AscendCL / Ascend C │  ← 02
   │             / HCCL（集合通信）      │
   ├──────────────────────────────────┤
   │ 硬件：NPU(910B/A2/A3/950) / 超节点  │  ← 01
   └──────────────────────────────────┘
```

> 完整分层 ASCII 图、每个项目的落位、由易到难的学习理由 → 见 [`docs/00-overview/`](docs/00-overview/README.md)

---

## 目录索引

| 章节 | 主题 | 关键项目 | 是否需要真机 |
|---|---|---|---|
| [00-overview](docs/00-overview/README.md) | 全景地图 + 8~12 周计划 | — | 否 |
| [01-basics](docs/01-basics/README.md) | 训练/推理/显存/算力/通信/分布式/超节点 | HCCL、CloudMatrix 384 | 否 |
| [02-cann](docs/02-cann/README.md) | CANN / AscendCL / Ascend C 算子 | CANN、Ascend C | **是**（或仿真） |
| [03-framework](docs/03-framework/README.md) | 框架适配 | torch_npu、MindSpore | **是** |
| [04-inference](docs/04-inference/README.md) | 推理与部署 | vLLM、vllm-ascend、SGLang | 部分 |
| [05-posttraining-rl](docs/05-posttraining-rl/README.md) | 后训练 / RL | verl、LLaMA-Factory | 否（小模型） |
| [06-kernel-compile](docs/06-kernel-compile/README.md) | 手写算子/编译 | Triton-Ascend、TileLang | 部分 |
| [07-ecosystem](docs/07-ecosystem/README.md) | 模型 / 行业 / AI4S | openPangu、Mooncake | 否（了解） |

配套：[`examples/`](examples/README.md) 最小可运行 demo ｜ [`notes/glossary.md`](notes/glossary.md) 术语表

---

## 学习路线（由易到难，附理由）

```
① 01-basics（概念对齐）
      │  不碰硬件，先把「为什么 NPU 不一样」讲清
      ▼
② 00-overview（建立地图）
      │  知道每个项目在哪一层，再钻任何一层都不迷路
      ▼
③ 04-inference + 05-posttraining（最贴近后端/服务经验，先出成就感）
      │  vLLM/SGLang 是「LLM 的服务框架」，和你写过的 Web 服务同构
      ▼
④ 03-framework（torch_npu）
      │  理解「PyTorch 怎么把算子下发到 NPU」
      ▼
⑤ 06-kernel-compile（Triton/TileLang）
      │  开始写自己的 kernel，性能意识上线
      ▼
⑥ 02-cann（Ascend C 算子 / AscendCL）
      │  最底层，最硬核，放在有上下文之后
      ▼
⑦ 07-ecosystem（选学，开拓视野）
```

**为什么先推理后底层**：推理框架的抽象（调度、KV cache、批处理）和你已掌握的「服务端并发/缓存」最像，最快建立正反馈；而 CANN 算子开发需要真机 + 长反馈循环，放在后面才不会劝退。

### 8~12 周计划总表

| 周 | 主题 | 投入 | 产出物 | 必学/选学 |
|---|---|---|---|---|
| W1 | 01 基础概念 | 6h | 笔记：AI 计算 vs 传统计算差异 | 必学 |
| W2 | 00 全景 + 环境规划 | 4h | 一张自己的栈地图 | 必学 |
| W3 | 04 vLLM 架构（PagedAttention） | 8h | 笔记 + 读 vLLM 调度器源码 | 必学 |
| W4 | 04 SGLang（RadixAttention） | 6h | 对比笔记 vLLM vs SGLang | 必学 |
| W5 | 05 微调入门（LLaMA-Factory / LoRA） | 6h | CPU/小卡跑通一次 LoRA | 必学 |
| W6 | 05 RL 入门（verl 架构） | 6h | 笔记：RLHF/GRPO 数据流图 | 选学 |
| W7 | 03 torch_npu 下发链路 | 6h | 读 torch_npu 一次算子调用 | 必学 |
| W8 | 06 Triton-Ascend 入门 | 8h | 跑通 vector_add | 必学 |
| W9 | 06 TileLang 入门 | 6h | 对比 Triton/TileLang 笔记 | 选学 |
| W10 | 02 Ascend C 算子（如可上机） | 10h | 一个自定义 Add 算子 | 必学(有卡) |
| W11 | 02 HCCL / 分布式通信 | 5h | 笔记：集合通信原语 | 选学 |
| W12 | 07 生态 + 复盘 | 4h | 自我总结 + 选一个项目提 issue | 选学 |

> 详细到「每周读哪个文件」的拆解见 00-overview。进度表见文末。

---

## 写作约定（读本手册前请知悉）

- **版本会漂移**。凡涉及版本号，本手册写「检索时版本 + 获取最新版本的官方入口」，例如：
  - CANN 文档聚合页：https://www.hiascend.com/cann/document （检索时页面标注 CANN 9.3.0-beta.1）
  - torch_npu：https://github.com/Ascend/pytorch （检索时 PyTorch/torch-npu 2.12.0）
  - vllm-ascend：https://github.com/vllm-project/vllm-ascend （检索时 vLLM v0.30.0 稳定版，要求 CANN==9.2.1）
- **版本必须严格对齐**：CANN ↔ torch_npu ↔ vllm-ascend 三者版本强耦合，装错必挂。这一点和「前端 SDK 要配后端 API 版本」同理。
- **标注规则**：⭐⭐⭐ 官方一手 ｜ ⭐⭐ 官方链接但细节待二次确认 ｜ ⭐ 社区博客，仅导览。
- **待核实**：找不到官方来源的，一律标「待核实」，绝不编造链接、版本、参数。

---

## 参考资料总集（一手源索引）

- 昇腾文档总站 https://www.hiascend.com/document ｜ CANN 文档 https://www.hiascend.com/cann/document
- Ascend GitHub 组织 https://github.com/Ascend ｜ 社区仓 https://github.com/Ascend/community
- torch_npu https://github.com/Ascend/pytorch ｜ PyPI https://pypi.org/project/torch-npu/
- MindSpore 安装 https://www.mindspore.cn/install
- vLLM PagedAttention 论文 arXiv:2309.06180（Kwon et al., 2023）｜ blog https://blog.vllm.ai/2023/06/20/vllm.html
- vllm-ascend 仓 https://github.com/vllm-project/vllm-ascend ｜ 文档 https://docs.vllm.ai/projects/ascend
- SGLang https://github.com/sgl-project/sglang （Ascend 安装页见 `docs.sglang.io`）
- verl https://github.com/verl-project/verl ｜ LLaMA-Factory https://github.com/hiyouga/LLaMA-Factory
- TileLang https://github.com/tile-ai/tilelang （+ `tilelang-ascend`）
- Triton-Ascend https://github.com/triton-lang/triton-ascend
- MindSpeed https://github.com/Ascend/MindSpeed ｜ MindSpeed-LLM https://github.com/Ascend/MindSpeed-LLM
- Mooncake https://github.com/kvcache-ai/Mooncake

> 各模块的完整「标题 + URL + 可信度」清单分散写在每章末尾的「参考资料」小节。

---

## 进度表（自测打卡）

| 模块 | 读完 | demo 跑通 | 自测题 | 源码读到 |
|---|---|---|---|---|
| 01 基础 | ☐ | ☐ | ☐ | — |
| 00 全景 | ☐ | — | — | — |
| 04 推理 | ☐ | ☐ | ☐ | ☐ |
| 03 框架 | ☐ | ☐ | ☐ | ☐ |
| 06 编译 | ☐ | ☐ | ☐ | ☐ |
| 02 CANN | ☐ | ☐ | ☐ | ☐ |
| 05 后训练 | ☐ | ☐ | ☐ | ☐ |
| 07 生态 | ☐ | — | — | — |

---

## 许可 / 声明

本手册为个人学习整理，所有项目版权归各自作者。昇腾为华为商标。文中性能数字均为厂商/社区口径，标注「宣称」处请自行核实。
