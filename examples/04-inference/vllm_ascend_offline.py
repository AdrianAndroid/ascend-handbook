# 需要：昇腾 NPU + CANN==9.2.1 + vllm + vllm-ascend（版本严格对齐，见 docs/04-inference）
"""
vllm_ascend_offline.py — vLLM 昇腾离线推理骨架。

版本矩阵（检索时实测，务必以官方页为准）：
  vLLM        v0.30.0 (latest stable) / v0.23.0 (stable)，须与 vllm-ascend 同版本
  CANN        == 9.2.1
  Python/PyTorch/TorchNPU  3.12 / 2.13.0 / 2.13.0.post1
  硬件        Atlas 800I A2/A3, 300I Duo, 950PR&950DT

安装请严格按官方 QuickStart：https://docs.vllm.ai/projects/ascend
本脚本只演示调用形态，不替你处理安装。
"""
import sys

def main():
    try:
        import torch
        import torch_npu  # noqa: F401
        from vllm import LLM, SamplingParams
    except ImportError as e:
        print(f"缺依赖或缺昇腾环境: {e}")
        print("按 docs.vllm.ai/projects/ascend 的 QuickStart 安装同版本 vllm + vllm-ascend")
        sys.exit(0)

    model = "Qwen/Qwen2.5-0.5B-Instruct"   # 换成你有权重的模型 / 本地路径
    prompts = ["用一句话解释什么是 KV cache：", "昇腾 NPU 是什么？"]
    sampling = SamplingParams(temperature=0.6, max_tokens=64)

    # vLLM 会自动通过 vllm-ascend 插件使用 NPU
    llm = LLM(model=model, device="npu", max_model_len=2048)
    outs = llm.generate(prompts, sampling)
    for o in outs:
        print("PROMPT:", o.prompt)
        print("OUTPUT:", o.outputs[0].text)
        print("-" * 40)

if __name__ == "__main__":
    main()
