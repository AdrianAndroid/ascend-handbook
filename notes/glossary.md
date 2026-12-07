# 术语表 · Glossary

> 一页速查。每条一句话。更详细解释见对应 doc 模块。

## 硬件 / 基础设施
| 术语 | 一句话 | 详见 |
|---|---|---|
| NPU | Neural Processing Unit，昇腾 AI 加速卡 | 01 |
| 910B / A2 | 昇腾训练卡代号（A2 为官方叫法） | 01 |
| A3 / 950PR / 950DT | 新一代昇腾产品系列 | 01 |
| 300I Duo | 推理卡 | 01 |
| SuperPod / 超节点 | 几百卡焊成逻辑大单机的集群 | 01/07 |
| CloudMatrix 384 | 华为云 384 卡超节点 | 07 |
| Atlas 900 A3 SuperPoD | 384 节点超节点集群 | 07 |
| UnifiedBus / 灵衢 | 自研高速互联总线 | 07 |
| HBM | 高带宽显存 | 01 |

## CANN / 算子
| 术语 | 一句话 | 详见 |
|---|---|---|
| CANN | 昇腾异构计算架构（对标 CUDA 全家桶） | 02 |
| AscendCL | CANN 运行时 C/C++ API | 02 |
| Ascend C | CANN 算子开发语言 | 02 |
| aclnn | 昇腾算子库调用接口前缀 | 02 |
| GE | 图引擎，图优化与下发 | 02 |
| UB | Unified Buffer，片上高速缓存 | 02 |
| Cube / Vector | 矩阵计算单元 / 向量逐元素单元 | 02 |
| Tiling | 按 UB 容量切块分发到多核 | 02 |
| HCCL | 华为集合通信库（对标 NCCL） | 01/02 |
| AllReduce/AllGather/ReduceScatter/All2All | 集合通信原语 | 01 |

## 框架
| 术语 | 一句话 | 详见 |
|---|---|---|
| torch_npu | PyTorch 昇腾适配插件 | 03 |
| PrivateUse1 backend | PyTorch 第三方设备后端机制 | 03 |
| `.npu()` | 把 tensor 拷到 NPU | 03 |
| MindSpore | 华为自研框架（Ascend/CPU/GPU） | 03 |
| MindSpeed | Megatron 系昇腾训练加速库 | 03 |
| MindSpeed-LLM | 端到端训练套件（原 ModelLink） | 03 |

## 推理
| 术语 | 一句话 | 详见 |
|---|---|---|
| Prefill / Decode | 一次性算 prompt / 逐 token 生成 | 01 |
| KV cache | 历史 token 的 K/V 缓存 | 01 |
| PagedAttention | 分页管理 KV cache（借鉴 OS 虚拟内存） | 04 |
| block table | 逻辑块→物理块映射表 | 04 |
| Continuous Batching | 连续/动态批处理 | 04 |
| RadixAttention | 基数树复用前缀 KV | 04 |
| TP / PP / DP / EP | 张量/流水线/数据/专家 并行 | 01 |
| vllm-ascend | vLLM 昇腾硬件插件 | 04 |

## 后训练 / RL
| 术语 | 一句话 | 详见 |
|---|---|---|
| SFT | 监督微调 | 05 |
| Reward Model | 给回答打分的模型 | 05 |
| PPO / GRPO / DPO | 三种对齐算法（GRPO 省 Critic） | 05 |
| Rollout | 用当前策略生成轨迹 | 05 |
| KL 约束 | 防策略偏离参考模型 | 05 |
| HybridFlow | verl 单控制器+多执行器架构 | 05 |
| RSI | 强化自我进化（自我出题） | 05 |
| LoRA | 低秩适配微调 | 05 |

## 算子编译
| 术语 | 一句话 | 详见 |
|---|---|---|
| Triton | Python kernel DSL | 06 |
| @triton.jit | 把 Python 函数编译成 kernel | 06 |
| Triton-Ascend | Triton 昇腾后端 | 06 |
| AscendNPUIR | Triton→Ascend 编译链中间表示 | 06 |
| TileLang | 面向 tile 的 kernel DSL | 06 |
| tilelang-ascend | TileLang 昇腾变体 | 06 |

## 生态
| 术语 | 一句话 | 详见 |
|---|---|---|
| openPangu | 昇腾原生自研大模型 | 07 |
| Mooncake | Kimi 的 KV cache 分离式服务平台 | 07 |
| FlagOS | 跨芯片统一软件栈（待核实） | 07 |
| AI4S | AI for Science | 07 |
