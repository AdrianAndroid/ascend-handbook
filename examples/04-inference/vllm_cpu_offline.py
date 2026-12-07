# 需要：pip install vllm （CPU 后端，x86 需 AVX；较慢，仅看流程）
"""
vllm_cpu_offline.py — vLLM 离线批量推理骨架（CPU）。

用的是 vLLM 官方公开 API：from vllm import LLM, SamplingParams。
CPU 跑很慢，目的是让你看到「服务框架」的调用形态；
真实吞吐差异请上显卡/昇腾（见 vllm_ascend_offline.py）。
"""
import sys

try:
    from vllm import LLM, SamplingParams
except ImportError:
    print("未安装 vllm。pip install vllm  （CPU 需 x86 + AVX）")
    print("若装不上，用官方 docker: docker run --rm vllm/vllm-openai:latest")
    sys.exit(0)

def main():
    model = "facebook/opt-125m"   # 极小模型；换成你本地路径
    prompts = [
        "Hello, my name is",
        "The capital of France is",
        "Write a haiku about",
    ]
    sampling = SamplingParams(temperature=0.7, max_tokens=16)
    print(f"加载模型 {model}（CPU，可能需要下载权重，第一次较慢）...")
    llm = LLM(model=model, device="cpu", enforce_eager=True)
    outs = llm.generate(prompts, sampling)
    for o in outs:
        print("PROMPT:", o.prompt)
        print("OUTPUT:", o.outputs[0].text)
        print("-" * 40)

if __name__ == "__main__":
    main()
