# 01 · 基础：训练/推理/显存/算力/通信/分布式/超节点

> 一句话目标：搞懂「为什么 NPU 和 CPU 不一样」「为什么大模型推理瓶颈常在显存和带宽」，为后面所有模块打地基。
>
> 学完验收：你能用「食堂打饭 / 仓库搬运」类比讲清 训练 vs 推理、显存带宽 vs 算力、为什么需要超节点。

---

## 1. 前置知识
- 会一点 PyTorch（tensor、`.to(device)`、前向传播）
- 知道矩阵乘（GEMM）是什么 → 不熟先补一节线性代数
- 了解「缓存命中率」「内存带宽」这类后端性能概念 → 你已有的知识正好用

## 2. 懒人类比（先建立直觉）

- **训练 vs 推理**：训练像「反复试菜谱、改配方」（要反向传播、存梯度、三份显存：参数+梯度+优化器状态）；推理像「照着已定菜谱出菜」（只要参数+激活，显存省很多）。
- **算力 vs 显存带宽**：算力是「厨师切菜速度」，带宽是「把食材从仓库搬到灶台的速度」。大模型 decode（逐字生成）时，厨师一直在等仓库送货 → **卡在带宽（memory-bound）**，不在算力。
- **超节点**：本来要跨城市调货（跨机网络），现在把整个仓库和厨房搬进一个园区（高速总线全对等互联）。

## 3. 核心概念

### 3.1 NPU 和 CPU/GPU 有什么不同

| 维度 | CPU | GPU | NPU（昇腾） |
|---|---|---|---|
| 核心数 | 几十核 | 上千 SM | 大量 Cube(矩阵)+Vector(向量) 单元 |
| 强项 | 通用、分支 | 并行浮点 | 矩阵乘(AI 专用)、低精度(FP16/BF16/INT8) |
| 思想 | 指令流水 | SIMT | 达芬奇架构：Cube 做矩阵、Vector 做逐元素、Scalar 做标量调度 |
| 对标物 | — | CUDA | CANN |

> 类比：CPU 是全能白领，GPU 是一群流水线工人，NPU 是「专门的矩阵乘流水线车间」。

### 3.2 训练 vs 推理（显存账本）

```
训练（以 Adam 为例，混合精度）大概需要：
  参数 2 bytes(FP16) + 梯度 2 + 主权重 4(FP32) + Adam m/v 8
  ≈ 每参数 ~16 bytes 量级  + 激活值(随 batch/seq 增长，大头！)

推理：
  仅权重（FP16 ~2 bytes / INT8 ~1 byte / INT4 ~0.5）+ KV cache（随并发/上下文增长）
```

**关键结论**：训练「激活值」是显存杀手（尤其长序列/大 batch）；推理「KV cache」是显存与带宽杀手。

### 3.3 推理的两个阶段：Prefill vs Decode

```
请求进来
  │
  ├─ Prefill：一次性算完 prompt 的所有 token（大矩阵乘，compute-bound，吃算力）
  │
  └─ Decode ：逐 token 生成，每步只算 1 个新 token（memory-bound，吃带宽 + KV cache 带宽）
```

> 这就是为什么 vLLM 有「连续批处理」，SGLang 有「RadixAttention 前缀复用」，Mooncake 要「prefill/decode 分离部署」——全是围绕这个阶段差异做文章。

### 3.4 通信与分布式（HCCL 的舞台）

| 集合通信原语 | 干什么 | 后端类比 |
|---|---|---|
| AllReduce | 所有卡求和/平均后每卡都有结果 | 分布式计数器汇总 |
| AllGather | 每卡的分片拼成全量给所有卡 | 分片广播汇总 |
| ReduceScatter | 求和后按卡分片 | map-reduce 的 reduce |
| All2All | 每卡给每卡不同数据 | 服务网格全连接投递（MoE 路由必用） |

- **数据并行 DP**：每卡一份模型副本，梯度 AllReduce。
- **张量并行 TP**：一层拆到多卡，前向 AllReduce/AllGather（如 Megatron）。
- **流水线并行 PP**：层切段，卡间只传激活。
- **专家并行 EP**：MoE 专家分卡，All2All 路由。

### 3.5 超节点（SuperPod）

- **CloudMatrix 384**（华为云）：384 卡经高速总线全对等互联成一个逻辑大机器，宣称最高 ~300 PFlops 量级。
- **Atlas 900 A3 SuperPoD**：384 个计算节点，7 层并行通信架构，自研「灵衢(UnifiedBus)」网络。
- **为什么需要**：单卡放不下大模型 + 跨机网络太慢 → 用总线把几百卡「粘成一台」降低通信开销、提升可用带宽与内存池化。

> 类比：微服务拆太细导致 RPC 网络开销爆炸 → 改成「同机部署 / service mesh 直连」。超节点就是硬件层面的「同机化」。

## 4. 关键术语表

| 术语 | 一句话 |
|---|---|
| Prefill | 一次性算完 prompt，compute-bound |
| Decode | 逐 token 生成，memory-bound |
| KV cache | 缓存历史 token 的 K/V，避免重复算 attention |
| MFU | Model FLOPs Utilization，算力利用率 |
| memory-bound | 性能被显存带宽卡住 |
| AllReduce/AllGather | 集合通信原语 |
| EP/TP/PP/DP | 专家/张量/流水线/数据 并行 |
| SuperPod | 超节点，多卡焊成逻辑大单机 |

## 5. 最小 demo：估算显存 + 观察 prefill/decode 差异

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
python examples/01-basics/mem_estimate.py
```

脚本做两件事（纯 CPU，用公式而非真模型）：
1. 输入「参数量 + 精度 + batch + seq_len」，打印训练/推理显存估算表。
2. 用 numpy 模拟一个注意力，测量「长序列」下内存访问占比，直观感受 memory-bound。

预期输出：一张显存估算表 + 一句「decode 阶段算子受带宽限制」的打印。

> 真机路径：`npu-smi info` 查看卡型号与显存；本 demo 公式在真机上同样成立，只是把估算对照 `npu-smi` 实测。

## 6. 源码导读（本章不读深水区，读「概念对应」）
- 若想先摸推理服务：跳到 `04-inference`，看 vLLM 如何把 prefill/decode 拆成两个 batch 阶段。
- 若想摸通信：看 HCCL 文档里的集合通信原语表（CANN 文档内）。

## 7. 进阶阅读
- vLLM PagedAttention 博客 https://blog.vllm.ai/2023/06/20/vllm.html ⭐⭐⭐
- PagedAttention 论文 arXiv:2309.06180 ⭐⭐⭐
- CANN 文档（HCCL 章节）https://www.hiascend.com/cann/document ⭐⭐
- 超节点 CloudMatrix 384 / Atlas 900 A3 SuperPoD 报道（厂商口径，标「宣称」）⭐⭐

## 8. 自测题（先答后看）
1. 为什么 decode 阶段是 memory-bound 而 prefill 是 compute-bound？
2. 训练显存大头通常是什么？推理显存大头是什么？
3. AllReduce 和 AllGather 的区别？张量并行主要用哪个？
4. 超节点主要缓解哪类瓶颈？
5. 为什么 MoE 模型特别依赖 All2All？

<details><summary>参考答案</summary>
1. Prefill 一次处理整段 prompt，是巨大矩阵乘，算力利用率高；Decode 每步只有 1 个新 token，要反复读整个 KV cache，带宽成瓶颈。
2. 训练大头是激活值（随 batch/seq 增长）；推理大头是权重 + KV cache（随并发/上下文增长）。
3. AllReduce 求和后每卡得全量；AllGather 分片拼接成全量。TP 前向多用 AllReduce（或 AllGather+ReduceScatter 组合）。
4. 跨机通信开销与单机规模上限（以网强算、内存池化）。
5. MoE 每个 token 路由到不同专家（在不同卡），需 All2All 把 token 发到对应专家再收回。
</details>

## 9. 常见坑
- 把「参数量显存」当全部，忽略了激活值/KV cache。
- 以为「算力高 = 快」，实际被带宽卡住。
- 混淆 TP（拆层内）和 PP（拆层间）。

## 10. 参考资料
- 昇腾文档 https://www.hiascend.com/document ⭐⭐⭐
- vLLM blog https://blog.vllm.ai/2023/06/20/vllm.html ⭐⭐⭐
- arXiv:2309.06180 ⭐⭐⭐
- CloudMatrix 384 / Atlas 900 A3 SuperPoD：见 `07-ecosystem`（厂商口径，⚠️宣称）
