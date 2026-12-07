# 03 · 框架适配：torch_npu（Ascend Extension for PyTorch）与 MindSpore

> 一句话目标：搞懂 PyTorch 代码怎么「几乎不改」就跑在 NPU 上，以及 torch_npu 在中间做了什么。
>
> 学完验收：能解释 `import torch_npu` 后 `.npu()` 发生了什么；能说清 CANN↔torch_npu↔PyTorch 的版本强耦合关系。

> ⚠️ **必须有昇腾 NPU**。本章无有效 CPU 替代（可在 CPU 上跑 torch 学概念，但验证不了 NPU 路径）。

---

## 1. 前置知识
- 会用 PyTorch（`tensor.to(device)`、`autograd`、`DataLoader`）
- 完成 `02-cann` 的 AscendCL 部分（知道设备/流/内存是谁管的）

## 2. 懒人类比

- **torch_npu = 给 PyTorch 装的「NPU 驱动插件」**，就像你给 Node 装一个 native addon：对上层暴露的 API 不变，底层换了执行后端。
- 你写 `x.to("cuda")` 是切到 GPU，写 `x.npu()` 是切到昇腾 NPU，心智模型完全一样。

| 你的经验 | 昇腾对应 |
|---|---|
| `import torch; cuda` | `import torch_npu; npu` |
| `.to("cuda")` / `torch.cuda.*` | `.npu()` / `torch.npu.*` |
| cuBLAS/cuDNN | aclnn 算子库 |
| NCCL | HCCL |
| `torch.compile` backend | torch_npu 的后端 |

## 3. 核心概念

### 3.1 「不改代码上 NPU」的真相

```
你的 PyTorch 代码
      │  x.npu() / 算子调用
      ▼
torch_npu 插件（把 aten 算子分发到 NPU backend）
      │  调用 aclnn / AscendCL
      ▼
CANN 运行时 + 算子库
      ▼
NPU
```

- PyTorch 有「dispatcher/backend」机制：同一算子可有 CPU/CUDA/NPU 多实现，按 tensor 的 device 选择。
- `torch_npu` 注册了 `PrivateUse1`（或 ascend）后端，把算子映射到 CANN。

### 3.2 版本强耦合（最容易踩坑）

官方 README 明确：**PyTorch 版本 == torch-npu 版本**，且要匹配对应 CANN。检索时的实测：

| 组件 | 实测版本（官方 README） |
|---|---|
| CANN | 9.1.0（README 示例） |
| PyTorch | 2.12.0（CPU wheel + NPU 插件） |
| torch-npu | 2.12.0 |

安装（来自 README 示例，**以你机器对应版本为准**）：
```bash
# 1) 先装 CANN（见 02-cann）及匹配驱动/固件
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.12.0
```
> PyPI 上还有 2.9.0 / 2.7.1 / 2.6.0.post3 / 2.1.0 等历史版本。**务必**用「PyTorch 版本表」把 torch 与 torch-npu 对齐，版本错位 = import 报错或运行崩溃。

### 3.3 最小可用代码

```python
import torch
import torch_npu   # 触发 NPU 设备注册

x = torch.randn(1024, 1024).npu()
y = torch.randn(1024, 1024).npu()
z = x @ y
print(z.device)          # npu:0
print(torch.npu.synchronize())
```

### 3.4 训练侧加速：MindSpeed / MindSpeed-LLM

- **MindSpeed**：昇腾大模型加速库，基于 Megatron-LM 做昇腾适配 + 融合算子。
- **MindSpeed-LLM（原 ModelLink）**：端到端大模型训练套件（数据、脚本、下游任务）。
- 类比：MindSpeed ≈ 昇腾版 Megatron 加速补丁；MindSpeed-LLM ≈ 开箱即用训练配方。

### 3.5 MindSpore（另一条框架路线）

- 华为自研框架，支持 Ascend/CPU/GPU，API 与 PyTorch 风格不同（更接近「图 + 函数式」）。
- 安装官方页：https://www.mindspore.cn/install
- 了解即可；本手册主线仍以 PyTorch+torch_npu 为主（生态项目 vLLM/SGLang/verl 都在 PyTorch 侧）。

## 4. 关键术语表

| 术语 | 一句话 |
|---|---|
| torch_npu | PyTorch 昇腾适配插件 |
| PrivateUse1 backend | PyTorch 的第三方设备后端机制 |
| `.npu()` | 把 tensor 拷到 NPU |
| aclnn | 昇腾算子库调用接口 |
| MindSpeed | Megatron 系昇腾训练加速库 |
| MindSpeed-LLM | 端到端训练套件（原 ModelLink） |

## 5. 最小 demo

### 真机路径
```bash
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.12.0     # 版本按你机器的版本表对齐
python examples/03-framework/npu_smoke_test.py
```
预期：打印 `npu:0`，完成一次 `@`，误差与 CPU 一致。

### 无卡路径
```bash
python examples/03-framework/cpu_smoke_test.py
```
在 CPU 上跑相同逻辑，理解 `.npu()`/`.cuda()` 的 device 切换心智模型。**它不能证明 NPU 可用**，只帮你读懂代码。

> 报错排查：
> - `ImportError: torch_npu`：没装或版本与 torch 不匹配。
> - `RuntimeError: ... device`：CANN 驱动/固件异常，先 `npu-smi info` 看卡。
> - 版本错位：`python -c "import torch, torch_npu; print(torch.__version__)"` 自查。

## 6. 源码导读（分步）
1. 读 torch_npu 仓 README 的「版本矩阵」与「quick start」。
2. 追一次 `x.npu()`：看它如何走 PyTorch dispatcher 注册到 ascend backend。
3. 看一个最小算子（如 `mm`）在 torch_npu 里的注册与 aclnn 调用。
4. （进阶）看 `torch.npu.synchronize` 如何映射到 AscendCL 的流同步。
入口：https://github.com/Ascend/pytorch

## 7. 进阶阅读
- torch_npu 仓 https://github.com/Ascend/pytorch ⭐⭐⭐
- torch-npu PyPI https://pypi.org/project/torch-npu/ ⭐⭐⭐
- MindSpore 安装 https://www.mindspore.cn/install ⭐⭐⭐
- MindSpeed https://github.com/Ascend/MindSpeed ｜ MindSpeed-LLM https://github.com/Ascend/MindSpeed-LLM ⭐⭐

## 8. 自测题（先答后看）
1. `import torch_npu` 后 `.npu()` 背后发生了什么？
2. 为什么 torch 和 torch-npu 版本必须一致？
3. torch_npu 与 CANN 谁调用谁？
4. MindSpeed 和 Megatron-LM 的关系？
5. 只有 CPU 时你能验证 torch_npu 的什么、不能验证什么？

<details><summary>参考答案</summary>
1. 触发 ascend 后端注册，`.npu()` 把 tensor 建成 NPU 设备上的存储；后续算子被 dispatcher 路由到 NPU 实现。
2. torch-npu 是针对特定 torch 版本编译的插件，ABI/算子签名需完全对齐，否则 import/运行失败。
3. torch_npu 调 CANN（aclnn/AscendCL），CANN 不调 torch_npu。
4. MindSpeed 是基于 Megatron-LM 做昇腾适配与融合算子的加速库。
5. 能验证 API 用法与 device 切换心智模型；不能验证真实 NPU 执行与性能。
</details>

## 9. 常见坑
- 版本错位（最常见）：torch/torch-npu/CANN 三者任一不匹配都挂。
- 忘 `import torch_npu` 就用 npu 设备 → 报错。
- 用 CPU wheel 的 torch + 错版本 torch-npu。
- 驱动/固件与 CANN 不匹配 → `aclInit`/device 异常。

## 10. 参考资料
- torch_npu 仓 https://github.com/Ascend/pytorch ⭐⭐⭐（实测 PyTorch/torch-npu 2.12.0，CANN 9.1.0）
- torch-npu PyPI https://pypi.org/project/torch-npu/ ⭐⭐⭐
- MindSpore https://www.mindspore.cn/install ⭐⭐⭐
- MindSpeed/MindSpeed-LLM GitHub ⭐⭐
