# 04 · 推理与部署：vLLM 与 SGLang

> 一句话目标：搞懂 LLM 推理服务框架的核心机制——PagedAttention、连续批处理、RadixAttention 前缀复用，以及它们在昇腾上怎么跑。
>
> 学完验收：能讲清 vLLM 与 SGLang 的核心差异、各自解决什么瓶颈；能在 CPU 上跑通 vLLM 的离线推理，并知道昇腾路径怎么装。

> 本章是「最贴近你后端经验」的一章。vLLM/SGLang 本质是 **LLM 的服务框架**，和你写过的 Web 服务同构。

---

## 1. 前置知识
- 完成 `01-basics`（prefill/decode、KV cache、memory-bound）
- 了解「分页」「缓存命中」「调度器」「批处理」→ 你已有

## 2. 懒人类比（最强的类比）

| LLM 推理 | 你的 Web 后端 |
|---|---|
| 一个请求 = 一次生成 | 一个 HTTP 请求 |
| 调度器 batch 多个请求一起跑 | 事件循环 coalesce IO |
| **KV cache** | **每个会话的上下文缓存** |
| **PagedAttention** | **用「虚拟内存分页」管理会话缓存，避免碎片** |
| **连续批处理** | **动态请求合并（dynamic batching）** |
| **RadixAttention** | **用前缀树（radix tree）复用公共前缀缓存** |
| prefill/decode 分离 | 冷热请求分池、读写分离 |

一句话：**vLLM/SGLang 之于 LLM，就像 Nginx/Envoy 之于 HTTP。**

## 3. 核心概念

### 3.1 为什么需要 vLLM？KV cache 的碎片问题

朴素实现：每个请求预分配 `max_seq_len` 的 KV cache → 浪费巨大 + 碎片。

**PagedAttention（借鉴 OS 虚拟内存）**：
```
逻辑上连续的 KV  →  物理上可分散在多个「块(block)」  →  用块表(block table)映射
```
- 像操作系统的页表：逻辑地址 → 物理页。
- 好处：按需分配、几乎零碎片、可共享相同前缀的块（copy-on-write）。
- 论文：arXiv:2309.06180（Kwon et al., 2023）。

**连续批处理（Continuous Batching）**：不等整批结束，谁完成谁退出、新请求随时插入 → 大幅提升吞吐。

### 3.2 vLLM 架构速览
```
OpenAI 兼容 API server
   │
Engine（调度器：Continuous Batching + PagedAttention 块管理）
   │
Worker / Executor（单卡或多卡，TP/PP）
   │
Model Runner（跑 forward，管理 KV blocks）
   │
注意力后端（FlashAttention / PagedAttention kernel）
   │
硬件后端：CUDA | **Ascend(vllm-ascend)** | CPU
```

### 3.3 SGLang 的差异点：RadixAttention
- 用 **radix tree（基数树）** 管理所有请求的前缀 KV，多轮对话/共享 system prompt 时**自动复用公共前缀**，命中即跳过重算（prefill 提速）。
- 调度：更激进的 prefix caching + 结构化生成（约束解码）。
- 适合「多轮 / 大量共享前缀 / 结构化输出」场景；vLLM 更通用高吞吐。

### 3.4 昇腾后端（重点，版本强相关）

**vllm-ascend**（官方文档 https://docs.vllm.ai/projects/ascend ，仓 https://github.com/vllm-project/vllm-ascend）
检索时实测（README）：

| 项 | 值 |
|---|---|
| vLLM | `v0.30.0`（latest stable）/ `v0.23.0`（stable），**须与插件同版本** |
| CANN | `== 9.2.1` |
| Python / PyTorch / TorchNPU | 3.12 / 2.13.0 / 2.13.0.post1 |
| 支持硬件 | Atlas 800I A2、A3、300I Duo、950PR & 950DT |
| 定位 | 社区维护的 vLLM 硬件插件（RFC: hardware pluggable） |

> ⚠️ 注意：README **未列 910B/910C**，用官方 A2/A3 叫法。安装命令以官方 QuickStart 为准（README 未直接给一行 pip）。

**SGLang 昇腾**：官方 README 列 Huawei Ascend 支持硬件 `A2, A3, 950PR/DT`；Ascend 安装见 `docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation`；Docker 镜像 `lmsysorg/sglang:latest`。

## 4. 关键术语表

| 术语 | 一句话 |
|---|---|
| KV cache | 历史 token 的 K/V 缓存 |
| PagedAttention | 分页管理 KV cache（借鉴 OS 虚拟内存） |
| block table | 逻辑块→物理块映射表 |
| Continuous Batching | 连续/动态批处理 |
| RadixAttention | 基数树复用前缀 KV |
| prefill/decode 分离 | 冷热阶段分池部署 |
| TP/PP | 张量/流水线并行 |
| vllm-ascend | vLLM 昇腾硬件插件 |

## 5. 最小 demo

### CPU 路径（无卡可跑，强烈推荐先做）
```bash
# vLLM 支持 CPU 后端，用极小模型验证「服务框架」流程
pip install vllm
python examples/04-inference/vllm_cpu_offline.py
```
预期：加载极小模型、离线批量生成，打印吞吐与首 token 延迟，肉眼可见 PagedAttention/连续批处理带来的差异。

> CPU 版 vLLM 需 CPU 支持（x86 AVX 等），速度慢属正常，目的是看流程。

### 昇腾真机路径
```bash
# 严格按官方 QuickStart，下列为「步骤骨架」，版本以官方页为准
# 1) 装 CANN == 9.2.1 + 驱动/固件
# 2) pip install torch==2.13.0 --index-url .../cpu
# 3) pip install torch-npu==2.13.0.post1
# 4) 安装 vllm==<匹配版本> 与 vllm-ascend
# 5) VLLM_USE_V1=... python examples/04-inference/vllm_ascend_offline.py
```
预期：`npu` 上离线批量生成，吞吐显著高于 CPU。

### SGLang 路径
```bash
# Docker 最省事
docker run --rm --device /dev/davinci0 ... lmsysorg/sglang:latest
# 或按 docs.sglang.io 的 Ascend 安装页
```

> 报错排查：版本不匹配是 90% 的问题；`npu-smi info` 先确认卡在。

## 6. 源码导读（分步，强烈建议按序）
1. **先读博客**：vLLM PagedAttention 博客，建立 block/block table 心智模型。
2. **vLLM 调度器**：`vllm/core/scheduler.py`——看 continuous batching 如何挑 running/waiting 队列。
3. **块管理器**：`vllm/core/block_manager*.py`——逻辑块↔物理块、前缀共享（copy-on-write）。
4. **Worker/ModelRunner**：一次 forward 怎么读 KV blocks。
5. **vllm-ascend**：看插件如何把 attention/linear 落到 Ascend kernel。

## 7. 进阶阅读
- vLLM PagedAttention 博客 https://blog.vllm.ai/2023/06/20/vllm.html ⭐⭐⭐
- arXiv:2309.06180 ⭐⭐⭐
- vllm-ascend 文档 https://docs.vllm.ai/projects/ascend ⭐⭐⭐
- vllm-ascend 仓 https://github.com/vllm-project/vllm-ascend ⭐⭐⭐
- SGLang https://github.com/sgl-project/sglang ⭐⭐⭐
- SGLang Ascend 安装页 docs.sglang.io ⭐⭐

## 8. 自测题（先答后看）
1. PagedAttention 解决了什么问题？它借鉴了哪个操作系统概念？
2. 连续批处理相比静态批处理，吞吐提升来自哪里？
3. RadixAttention 用什么数据结构复用前缀？什么场景收益最大？
4. vLLM 与 vllm-ascend 的关系？谁定版本？
5. prefill/decode 分离部署（Mooncake 式）主要优化什么？

<details><summary>参考答案</summary>
1. KV cache 预分配浪费与碎片；借鉴 OS 虚拟内存分页（逻辑块→物理块映射）。
2. 不等整批结束，完成即退出、新请求即时插入，GPU 利用率更高。
3. radix tree（基数树）；多轮对话 / 共享 system prompt 等大量公共前缀场景。
4. vllm-ascend 是 vLLM 的硬件插件，vLLM 主版本决定 vllm-ascend 版本，必须同版本匹配。
5. 把 compute-bound 的 prefill 与 memory-bound 的 decode 分到不同资源池，避免互相抢占、提升整体吞吐。
</details>

## 9. 常见坑
- vLLM 与 vllm-ascend 版本不一致（最高频）。
- CANN 不是 9.2.1 导致插件 ABI 不符。
- CPU 版 vLLM 装不上（缺编译依赖），改用官方 docker。
- 硬件叫法混乱：用官方 A2/A3，不要写 910C。
- 盲目调大 `max_model_len` 导致 OOM。

## 10. 参考资料
- vllm-ascend 文档 https://docs.vllm.ai/projects/ascend ⭐⭐⭐
- vllm-ascend 仓 https://github.com/vllm-project/vllm-ascend ⭐⭐⭐（实测 vLLM v0.30.0/v0.23.0，CANN==9.2.1，Py3.12+torch2.13.0+torch_npu2.13.0.post1，A2/A3/300I Duo/950）
- SGLang https://github.com/sgl-project/sglang ⭐⭐⭐（A2/A3/950PR/DT）
- vLLM 博客 https://blog.vllm.ai/2023/06/20/vllm.html ⭐⭐⭐
