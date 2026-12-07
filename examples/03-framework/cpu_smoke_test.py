# 需要：pip install torch  (CPU wheel 即可)
"""
cpu_smoke_test.py — 在 CPU 上理解 device 切换心智模型。

它证明不了 NPU 可用，只帮你读懂 .npu()/.cuda() 这类 device 切换在代码长什么样。
真机请用 npu_smoke_test.py。
"""
import sys

try:
    import torch
except ImportError:
    print("未安装 torch。pip install torch --index-url https://download.pytorch.org/whl/cpu")
    sys.exit(0)

def main():
    device = "cpu"
    x = torch.randn(256, 256, device=device)
    y = torch.randn(256, 256, device=device)
    z = x @ y
    print(f"torch={torch.__version__}, device={z.device}, shape={tuple(z.shape)}")
    print("心智模型：把 device 换成 'npu' 就是昇腾路径（torch_npu 提供）。")
    # 校验：CPU 上做一次确定性算子
    a = torch.arange(9.0).reshape(3, 3)
    print("arange@: \n", a @ a.T)

if __name__ == "__main__":
    main()
