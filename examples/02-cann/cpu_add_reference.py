# 需要：python3（无第三方依赖）
"""
cpu_add_reference.py — 在 CPU 上模拟 Ascend C 算子的三段式结构与 tiling。

目的：上真机前，先用你能跑的代码理解：
  1) CopyIn -> Compute -> CopyOut 三段式在干嘛
  2) 为什么大 tensor 要按 UB 容量切成 tile
这不是 Ascend C，只是同构的"心智模型"。
"""

UB_CAP = 4  # 模拟片上 Unified Buffer 只能放 4 个数

def copy_in(global_buf, offset, n):
    return global_buf[offset:offset + n]

def compute_add(a, b):
    return [x + y for x, y in zip(a, b)]

def copy_out(dst, offset, tile):
    dst[offset:offset + len(tile)] = tile

def ascendc_style_add(x, y):
    n = len(x)
    out = [0] * n
    n_tiles = (n + UB_CAP - 1) // UB_CAP
    print(f"总元素 {n}，UB 容量 {UB_CAP} → 切 {n_tiles} 个 tile")
    for t in range(n_tiles):
        off = t * UB_CAP
        length = min(UB_CAP, n - off)
        a_ub = copy_in(x, off, length)      # CopyIn
        b_ub = copy_in(y, off, length)      # CopyIn
        c_ub = compute_add(a_ub, b_ub)      # Compute (在片上)
        copy_out(out, off, c_ub)            # CopyOut
        print(f"  tile {t}: offset={off}, len={length}, 片上结果={c_ub}")
    return out

def main():
    x = list(range(10))
    y = list(range(100, 110))
    print("x =", x)
    print("y =", y)
    out = ascendc_style_add(x, y)
    print("out =", out)
    assert out == [a + b for a, b in zip(x, y)]
    print("\n✓ 结果正确。真机上 Ascend C 的 CopyIn/CopyOut 走 HBM<->UB，Compute 在 Cube/Vector。")

if __name__ == "__main__":
    main()
