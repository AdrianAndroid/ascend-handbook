# examples · 最小可运行 demo

每个子目录对应一个模块的 demo。**默认全部可在 CPU（无昇腾卡）上运行**，需要 NPU 的部分会显式说明并提供 CPU 替代。

## 运行前提
```bash
# 最小依赖（多数脚本只需 python3；部分需 numpy/torch）
python3 --version        # >= 3.10
pip install numpy        # 部分脚本
```

## 索引

| 目录 | 脚本 | 需要 | 说明 |
|---|---|---|---|
| `00-overview` | `tiny_autoregress.py` | numpy | 迷你自回归，观察 KV cache 复用 |
| `01-basics` | `mem_estimate.py` | numpy | 训练/推理显存估算表 + memory-bound 演示 |
| `02-cann` | `cpu_add_reference.py` | numpy | CPU 模拟 CopyIn-Compute-CopyOut + tiling |
| `03-framework` | `cpu_smoke_test.py` / `npu_smoke_test.py` | torch / torch+torch_npu | device 切换心智模型 / NPU 冒烟 |
| `04-inference` | `vllm_cpu_offline.py` / `vllm_ascend_offline.py` | vllm / +vllm-ascend | 离线推理骨架 |
| `05-posttraining-rl` | `rl_loop_sim.py` | numpy | 模拟一次 GRPO 循环 |
| `06-kernel-compile` | `triton_vector_add_cpu.py` / `tilelang_matmul_cpu.py` | triton / tilelang | 学习 DSL 语法 |
| `07-ecosystem` | `readme_checklist.py` | 无 | 打印「待核实」清单 |

> 约定：脚本顶部都有 `# 需要：...` 注释；报错先看该行与 README 的「常见坑」。
> 所有脚本都做了「依赖缺失时优雅退出」处理，缺依赖不会抛一堆栈。
