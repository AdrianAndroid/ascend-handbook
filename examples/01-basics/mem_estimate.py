# 需要：python3（无第三方依赖）
"""
mem_estimate.py — 训练/推理显存估算 + memory-bound 直观说明。

公式为工程近似（不同优化器/并行策略差异很大），用于建立"量级感"，
真机请用 npu-smi info 对照实测。所有字节数均为"每参数"的量级估计。
"""

def gb(x_bytes: float) -> str:
    return f"{x_bytes / (1024**3):.2f} GB"

def train_mem(n_params_b: float, bytes_optim: int = 16, activation_gb: float = 0.0) -> float:
    # bytes_optim 近似：FP16 参数2+梯度2+FP32主权重4+Adam m/v 8 ≈ 16
    params_bytes = n_params_b * 1e9 * bytes_optim
    act = activation_gb * (1024**3)
    return params_bytes + act

def infer_mem(n_params_b: float, weight_bytes: int = 2, kv_gb: float = 0.0) -> float:
    # weight_bytes: FP16=2, INT8=1, INT4≈0.5
    return n_params_b * 1e9 * weight_bytes + kv_gb * (1024**3)

def main():
    print("=== 训练显存估算（每参数 ~16B + 激活值）===")
    print(f"{'参数量':>8} | {'仅权重/梯度/优化器':>20} | {'+激活 10GB':>12}")
    for n in [1, 7, 70, 405]:
        base = train_mem(n, 16, 0)
        with_act = train_mem(n, 16, 10)
        print(f"{n:>6}B | {gb(base):>20} | {gb(with_act):>12}")

    print("\n=== 推理显存估算（权重 + KV cache）===")
    print(f"{'参数量':>8} | {'FP16权重':>10} | {'INT8权重':>10}")
    for n in [1, 7, 70, 405]:
        print(f"{n:>6}B | {gb(infer_mem(n, 2)):>10} | {gb(infer_mem(n, 1)):>10}")

    print("\n=== 为什么 decode 是 memory-bound ===")
    # 粗略：每生成 1 token，要读全部权重一次
    n = 7.0
    weight_gb = infer_mem(n, 2)
    print(f"7B FP16 权重 = {gb(weight_gb)}")
    print("decode 每步几乎要把这些权重全部读一遍 → 带宽决定速度，而非算力。")
    print("→ 这就是量化的动机(INT8/INT4)、也是权重流式加载/超节点内存池化的动机。")

if __name__ == "__main__":
    main()
