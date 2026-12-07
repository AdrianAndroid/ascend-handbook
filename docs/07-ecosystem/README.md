# 07 · 生态概览：模型 / 行业 / 超节点 / AI4S（了解即可）

> 一句话目标：知道昇腾生态里「模型、行业、AI4S」有哪些玩家和项目，建立全局视野，不深入实现。
>
> 学完验收：能说出 openPangu、Mooncake、超节点各自是什么，以及它们在本手册栈图的哪一层。

> 本章以「建立地图」为主，**多条信息为会议议题/厂商口径，标注 ⚠️ 待核实**。

---

## 1. 前置知识
- 完成 `00~06` 任一章即可，本章是视野拓展

## 2. 懒人类比
- 模型层 = 「货架上卖什么」；行业 = 「谁在买、怎么用」；超节点 = 「更大的仓库」；AI4S = 「AI 去搞科研」。

## 3. 核心概念

### 3.1 模型层
- **openPangu**：昇腾原生自研大模型系列，基于昇腾 NPU（含 950 超节点 FP8 低精训练实践）。发布在 GitCode `ascend-tribe/openPangu-*`（如 openPangu-Embedded-7B-V1.1，Dense 架构）。
- Qwen / DeepSeek / Llama 系：主流开源模型，通过 `04-inference`/`05-posttraining` 在昇腾上运行。
- ⚠️ **MiniMax / Kimi 开源**：大会议题有「MiniMax 开源之路」「月之暗面 Kimi」，具体开源项目/仓库 **待核实**（Kimi 侧可关联 Mooncake）。

### 3.2 Mooncake（Kimi 的 KV cache 分离式平台）
- 仓：https://github.com/kvcache-ai/Mooncake （docs `kvcache-ai.github.io/Mooncake`）。
- 定位：Moonshot AI 为 Kimi 打造的服务平台，**以 KVCache 为中心的解耦架构**：prefill 集群 / decode 集群 / 跨机 CPU+DRAM+SSD 缓存池分离。
- 价值：异构资源池化，提升 cache 命中与吞吐（厂商宣称显著提升，⚠️ 数字待核实）。
- 落位：第⑤层「缓存/存储」。
- ⚠️ **昇腾适配程度待核实**：主体面向 NVIDIA RDMA/GPU 集群。

### 3.3 超节点（硬件层放大）
- **CloudMatrix 384**（华为云）：384 卡全对等互联成逻辑大机，宣称最高 ~300 PFlops 量级，主打 MoE 亲和、以网强算、以存强算。
- **Atlas 900 A3 SuperPoD**：384 计算节点，7 层并行通信架构，自研「灵衢(UnifiedBus)」网络。
- 落位：第①层硬件。核心是「用总线把几百卡焊成一台」降低跨机开销。
- ⚠️ 性能数字均为厂商口径。

### 3.4 行业 & AI4S（了解）
- **行业**：智能体(Agent)、具身智能、石化化工、金融等昇腾落地场景。
- **AI4S（AI for Science）**：AI 解码生命机制、AI 赋能物质模拟发现等。
- **FlagOS**：会议议题「FlagOS 赋能异构 AI 算力底座」（跨芯片统一软件栈），⚠️ **官方仓/文档待核实**。

## 4. 关键术语表

| 术语 | 一句话 |
|---|---|
| openPangu | 昇腾原生自研大模型 |
| Mooncake | Kimi 的 KV cache 分离式服务平台 |
| CloudMatrix 384 | 华为云 384 卡超节点 |
| Atlas 900 A3 SuperPoD | 384 节点超节点集群 |
| UnifiedBus/灵衢 | 自研高速互联总线 |
| AI4S | AI for Science |
| FlagOS | 跨芯片统一软件栈（待核实）|

## 5. 最小 demo（可选，纯了解）
本章无需动手。可选：读 openPangu 的 model card（GitCode）了解其训练配方；读 Mooncake 的 README 架构图。

```bash
python examples/07-ecosystem/readme_checklist.py  # 打印本章「待核实」清单，提醒你查最新官方
```

## 6. 源码导读
- Mooncake：读 README 的「prefill/decode/storage 解耦」架构图即可，不必读 C++。
- openPangu：读 model card（架构/训练数据/评测）。
- 超节点：读厂商白皮书/报道，理解「全对等互联 / 以网强算」概念。

## 7. 进阶阅读
- Mooncake https://github.com/kvcache-ai/Mooncake ⭐⭐
- openPangu（GitCode `ascend-tribe/openPangu-*`）⭐⭐
- CloudMatrix 384 / Atlas 900 A3 SuperPoD 报道（厂商口径）⭐⭐
- 大会议程（模型/行业/AI4S 议题，本地截图）⭐⭐

## 8. 自测题（先答后看）
1. Mooncake 的「分离式」分离了什么？
2. 超节点在栈图第几层？解决什么瓶颈？
3. openPangu 的「昇腾原生」指什么？
4. 本章哪些信息你应主动去官方二次核实？

<details><summary>参考答案</summary>
1. 分离 prefill 集群、decode 集群、跨机 KVCache 存储池。
2. 第①层硬件；缓解跨机通信开销与单机规模上限。
3. 基于昇腾 NPU 从零训练（非把别人模型搬过来）。
4. MiniMax/Kimi 具体仓库、Mooncake 昇腾适配、FlagOS 来源、所有厂商性能数字。
</details>

## 9. 常见坑
- 把会议议题当「已开源事实」——很多是「将要/计划」。
- 把厂商宣称性能当实测。
- 把 Mooncake（NVIDIA 导向）直接套到昇腾。

## 10. 参考资料
- Mooncake https://github.com/kvcache-ai/Mooncake ⭐⭐
- openPangu GitCode ⭐⭐
- 超节点报道（新浪/CSDN，厂商口径）⭐⭐
- 2026 昇腾开源软件大会议程（本地截图 `昇腾上.jpeg`/`昇腾下.jpeg`）⭐⭐
- ⚠️ MiniMax/Kimi/FlagOS 具体来源：待核实
