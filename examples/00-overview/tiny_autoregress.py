# 需要：python3（无第三方依赖）
"""
tiny_autoregress.py — 迷你自回归，直观展示 KV cache 为什么是核心。

不跑真模型：用一个"伪注意力"演示 decode 阶段每一步都要读取全部历史 KV。
你会看到：随生成步数增长，每步需要读取的 KV 长度线性增长 —— 这正是
memory-bound 的来源，也是 vLLM/SGLang 要管理 KV cache 的根本原因。
"""

import random

def fake_kv_len(prompt_len: int, step: int) -> int:
    return prompt_len + step  # 历史 KV 长度 = prompt + 已生成

def main():
    random.seed(0)
    prompt_len = 8
    total_steps = 16
    print(f"prompt_len={prompt_len}, 生成 {total_steps} 个 token\n")
    print(f"{'step':>4} | {'本步需读 KV 长度':>16} | {'说明':<28}")
    print("-" * 60)
    read_total = 0
    for step in range(total_steps):
        kv = fake_kv_len(prompt_len, step)
        read_total += kv
        note = "prefill(一次算完 prompt)" if step == 0 else "decode(逐 token,读全部历史KV)"
        print(f"{step:>4} | {kv:>16} | {note}")
    print("-" * 60)
    print(f"总读取 KV 长度(cumulative) = {read_total}")
    print("\n结论：decode 每步都要读全量 KV，序列越长越吃带宽 → memory-bound →")
    print("      需要 PagedAttention(04) / RadixAttention 前缀复用(04) 来省。")

if __name__ == "__main__":
    main()
