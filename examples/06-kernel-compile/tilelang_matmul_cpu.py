# 需要：pip install tilelang （真跑需后端；无后端时打印讲解+CPU参考）
"""
tilelang_matmul_cpu.py — 学习 TileLang "tile 级 DSL" 的写法。

无后端时打印一个典型 GEMM kernel 结构 + 用纯 python 做小 matmul 参考，
让你对比 Triton 的 block 心智，理解 TileLang 的 tile 心智。
昇腾上跑见 tile-ai/tilelang-ascend（需 CANN>=8.3.RC1, torch-npu>=2.6.0.RC1）。
"""
import sys

def matmul_ref(A, B):
    n, k = len(A), len(A[0])
    k2, m = len(B), len(B[0])
    assert k == k2
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += A[i][t] * B[t][j]
            C[i][j] = s
    return C

def print_kernel():
    print(r'''
# TileLang 风格（伪代码，具体 API 以 tile-ai/tilelang 官方 paste 为准）
@tilelang.jit
def matmul(M, N, K, block_M, block_N, block_K, dtype="float16"):
    @T.prim_func
    def main(A, B, C):
        # 在 tile 粒度描述：如何切块、如何在片上缓存块、如何累加
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M)) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local   = T.alloc_fragment((block_M, block_N), dtype)
            T.clear(C_local)
            for k in range(T.ceildiv(K, block_K)):
                T.copy(A[by*block_M, k*block_K], A_shared)   # tile 搬运
                T.copy(B[k*block_K, bx*block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)          # 落到 Cube
            T.copy(C_local, C[by*block_M, bx*block_N])
''')

def main():
    print_kernel()
    A = [[1.0, 2.0], [3.0, 4.0]]
    B = [[5.0, 6.0], [7.0, 8.0]]
    print("CPU 参考 A@B =", matmul_ref(A, B))
    try:
        import tilelang  # noqa: F401
    except ImportError:
        print("\n[tilelang 未安装] pip install tilelang。")
    print("\n对比：Triton=block 心智；TileLang=tile + 显式 shared/fragment 心智，编译器映射到 Cube/Vector。")

if __name__ == "__main__":
    main()
