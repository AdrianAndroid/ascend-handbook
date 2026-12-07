# 需要：昇腾 NPU + CANN + torch + torch_npu（版本严格对齐，见 docs/03-framework）
"""
npu_smoke_test.py — 昇腾真机冒烟测试。

严格按 torch_npu README 的版本矩阵安装。检索时示例：torch==2.12.0, torch-npu==2.12.0。
报错先 npu-smi info 看卡，再核对 CANN 与三个包版本是否一致。
"""
import sys

try:
    import torch
    import torch_npu  # noqa: F401  触发 ascend 后端注册
except ImportError as e:
    print(f"缺少依赖或缺昇腾环境: {e}")
    print("需要 NPU + CANN + 版本对齐的 torch/torch-npu，见 docs/03-framework")
    sys.exit(0)

def main():
    x = torch.randn(1024, 1024).npu()
    y = torch.randn(1024, 1024).npu()
    z = x @ y
    torch.npu.synchronize()
    print(f"torch={torch.__version__}, device={z.device}, shape={tuple(z.shape)}")
    # 与 CPU 结果对比
    zc = (x.cpu().float() @ y.cpu().float())
    err = (z.cpu().float() - zc).abs().max().item()
    print(f"max |npu - cpu| = {err:.3e}")
    assert err < 1e-2, "误差过大，检查 CANN/驱动/固件"
    print("✓ NPU 冒烟通过")

if __name__ == "__main__":
    main()
