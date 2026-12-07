# 需要：pip install triton （真跑 kernel 需 GPU/昇腾后端；无后端时本脚本打印讲解+CPU参考）
"""
triton_vector_add_cpu.py — 学习 Triton kernel 语法，理解 "block 级 DSL"。

Triton 的 @triton.jit kernel 需要真实后端（GPU 或 Triton-Ascend）才能执行。
无后端时，本脚本：打印标准 vector_add kernel 源码 + 用纯 python 算出参考结果，
让你先读懂语法，再上真机/昇腾跑（见 docs/06-kernel-compile）。
"""
import sys

def reference_add(n):
    a = [float(i) for i in range(n)]
    b = [float(i * 10) for i in range(n)]
    return [x + y for x, y in zip(a, b)]

def print_kernel():
    print(r'''
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                 # 我这个 block 的编号
    offs = pid * BLOCK + tl.arange(0, BLOCK)  # 本 block 负责的下标
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)   # CopyIn
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)  # 算完 CopyOut
# 宿主侧：每个 block 处理 BLOCK 个元素；grid=ceil(n/BLOCK)
''')

def main():
    print_kernel()
    n = 8
    print(f"BLOCK=4, n={n} → grid = {(n + 3)//4} 个 program")
    print("CPU 参考结果:", reference_add(n))
    ok = True
    try:
        import triton  # noqa: F401
    except ImportError:
        print("\n[triton 未安装] pip install triton。")
        ok = False
    if ok:
        print("\ntriton 已安装。真跑需后端：GPU 或 Triton-Ascend(昇腾)。")
        print("昇腾路径见 docs/06-kernel-compile（triton-lang/triton-ascend）。")
    print("\n要点：program_id/arange/mask + load/store —— 与 CUDA 心智一致，但用 Python 写。")

if __name__ == "__main__":
    main()
