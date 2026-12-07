# 05 · 后训练 / RL：verl 与 LLaMA-Factory

> 一句话目标：搞懂「后训练」在训练流程里的位置（SFT / 奖励建模 / RLHF / GRPO），以及 verl（RL 框架）和 LLaMA-Factory（微调平台）各自解决什么。
>
> 学完验收：能画出 RLHF/GRPO 的「生成→打分→更新」数据流；能说清 verl 的 HybridFlow 与 LLaMA-Factory 的 RSI 各是什么。

> ⚠️ 本章 RL 部分无需昇腾卡即可理解概念；真要跑 verl 分布式训练需多卡。LLaMA-Factory 的 LoRA 可在 CPU / 单张小卡上跑通小模型。

---

## 1. 前置知识
- 完成 `01-basics`
- 知道 Transformer 微调（SFT）、LoRA 是什么
- 大致听过 PPO / RLHF 名词（本章会补）

## 2. 懒人类比

把「训一个大模型」想成**培养一个员工**：

| 阶段 | 类比 | 技术名 |
|---|---|---|
| 预训练 | 上完大学，通识教育 | Pretrain |
| SFT | 岗前培训，给标准答案模仿 | Supervised Fine-Tuning |
| 奖励建模 | 培养一个「评委」来打分 | Reward Model |
| RLHF/RL | 员工自己练，评委打分，按反馈改进 | RL 后训练 |
| RSI | 让 AI 自己出题自己练（自我进化） | Reinforcement Self-Improvement |

## 3. 核心概念

### 3.1 后训练全景
```
Pretrain ──► SFT ──► (Reward Model / 规则打分) ──► RL(PPO/GRPO/DPO) ──► 对齐模型
                          │
                     verl 主战场 / LLaMA-Factory 也可做 SFT+DPO
```

### 3.2 RL 训练的「四方角色」（理解 verl 的钥匙）

```
① Actor（策略模型）：生成回答            ← 类比：业务服务
② Reference（参考模型）：算 KL 约束        ← 类比：基线/限流器
③ Reward（奖励模型/规则）：打分           ← 类比：评分服务
④ Critic/Value（可选，PPO 用）：估价值     ← 类比：监控指标
        │
   Rollout（生成轨迹，最贵） → 打分 → 算 advantage → 更新 Actor
```

- **GRPO**（DeepSeek 常用）：去掉 Critic，用一组采样的相对奖励算 advantage，省显存。
- 分布式难点：rollout（推理）与 train（训练）要**交替抢占同一批卡**，还要跨进程传数据。

### 3.3 verl 的 HybridFlow（单控制器 + 多执行器）

- 定位：灵活、高效、生产就绪的 **LLM RL 后训练框架**（论文名 HybridFlow）。
- 核心思想：用**单控制器（single-controller）**写「训练流程」，把每个角色（actor/rollout/reward）映射到**分布式执行器**，像写单机代码一样写分布式 RL。
- 类比：你写一个 orchestrator，声明「调 rollout 服务 → 调 reward 服务 → 更新模型」，框架负责把每个服务扩到 N 卡、管好数据搬运。
- 生态：https://github.com/verl-project/verl （原 volcengine/verl）；示例 https://github.com/verl-project/verl-recipe
- ⚠️ **昇腾侧成熟度待核实**：上游 verl 主要通过 vLLM/SGLang 后端运行 rollout，NPU 支持随其后端而定；昇腾原生优化多见 MindSpeed 生态。使用前先查最新 README 的硬件支持矩阵。

### 3.4 LLaMA-Factory：一站式微调平台

- 定位：https://github.com/hiyouga/LLaMA-Factory ，一个「配置/WebUI 驱动」的 LLM 训练微调平台。
- 支持：预训练、SFT、多模态、奖励模型、DPO 等；上百模型。
- **RSI**：大会议题「LlamaFactory × 昇腾：RSI 智能体驱动超节点训推共创」中的 RSI（Reinforcement Self-Improvement，自进化）——让智能体自动出题/评估/迭代，属较新方向，**细节以官方最新文档为准（待核实）**。
- 昇腾上跑：需 torch_npu 环境；小模型 + LoRA 可先在小卡/CPU 验证流程。

## 4. 关键术语表

| 术语 | 一句话 |
|---|---|
| SFT | 监督微调 |
| Reward Model | 给回答打分的模型 |
| PPO/GRPO/DPO | 三种对齐算法（GRPO 省 Critic） |
| Rollout | 用当前策略生成轨迹/回答 |
| KL 约束 | 防止策略跑偏参考模型太远 |
| HybridFlow | verl 的单控制器+多执行器架构 |
| RSI | 强化自我进化（自我出题训练） |
| LoRA | 低秩适配，低成本微调 |

## 5. 最小 demo

### 无卡可跑：LoRA 微调一个小到能 CPU 跑的模型
```bash
# 思路：LLaMA-Factory 用一个极小模型 + LoRA，CPU/单卡即可
# 具体命令以 LLaMA-Factory README 的 quickstart 为准
# 核心：llamafactory-cli train examples/train_lora/... .yaml
```
> 见 `examples/05-posttraining-rl/`：给出「最小可跑配置说明 + 命令骨架」，并标注哪些要替换成你机器路径。

### 概念 demo（纯 CPU，无需模型）
```bash
python examples/05-posttraining-rl/rl_loop_sim.py
```
用极小「伪模型」模拟一次 GRPO 循环（采样→相对奖励→更新），让你看懂 RL 后训练的控制流，不依赖任何大模型。

### verl（需多卡，了解为主）
- 读 `docs/` 的 HybridFlow 图；能画出四方角色即可。真跑需多卡 + 安装依赖，本手册不承诺一键脚本。

> 报错排查：LLaMA-Factory 常见是 CUDA/NPU 设备与 bitsandbytes 版本问题；纯 CPU 跑用 `--cpu`/`fp32` 规避。

## 6. 源码导读（分步）
1. LLaMA-Factory：先读 README quickstart → 一个 `train_lora` 的 yaml → `src/llamafactory/train`。
2. verl：先读 HybridFlow 论文/文档的架构图 → 一个 example（如 GRPO）的「rollout → reward → update」配置。
3. 理解「rollout 复用 vLLM/SGLang」的接口（衔接 `04-inference`）。

## 7. 进阶阅读
- verl https://github.com/verl-project/verl ⭐⭐⭐（HybridFlow，RL post-training）
- verl-recipe https://github.com/verl-project/verl-recipe ⭐⭐
- LLaMA-Factory https://github.com/hiyouga/LLaMA-Factory ⭐⭐⭐
- 大会议题「强化学习与智能体生态 / verl」「LlamaFactory×昇腾 RSI」（本地截图）⭐⭐

## 8. 自测题（先答后看）
1. SFT 与 RLHF 的区别？奖励从哪来？
2. GRPO 相比 PPO 省掉了什么？代价是什么？
3. verl 的 HybridFlow「单控制器」解决了什么工程痛点？
4. 为什么 RL 训练里 rollout（推理）很贵？和 vLLM 什么关系？
5. LLaMA-Factory 和 verl 是竞争还是互补？

<details><summary>参考答案</summary>
1. SFT 模仿标注答案；RLHF 用奖励模型/规则打分做 RL。奖励来自奖励模型或可验证规则。
2. 省掉 Critic/Value 模型（省显存），用一组采样的相对奖励估 advantage；代价是需要多次采样、实现更讲究。
3. 让用户像写单机流程一样编排分布式多角色（actor/rollout/reward），框架负责扩缩容与数据搬运。
4. rollout 要跑大量自回归生成，是典型推理负载；常直接复用 vLLM/SGLang 做 rollout 引擎以提吞吐。
5. 互补：LLaMA-Factory 偏一站式 SFT/DPO 微调；verl 偏大规模分布式 RL 后训练。
</details>

## 9. 常见坑
- 把 SFT 当成 RL（奖励从哪来没想清）。
- GRPO/PPO 显存估算低估（采样 + 参考模型 + 多模型并存）。
- verl 依赖复杂，先跑官方最小 example，别自己拼。
- LLaMA-Factory 在 NPU 上的 bitsandbytes/算子兼容问题（以最新 issue 为准）。

## 10. 参考资料
- verl https://github.com/verl-project/verl ⭐⭐⭐
- LLaMA-Factory https://github.com/hiyouga/LLaMA-Factory ⭐⭐⭐
- 大会议程（RL/RSI 议题，本地截图）⭐⭐
- ⚠️ 昇腾原生 RL 支持细节：待核实
