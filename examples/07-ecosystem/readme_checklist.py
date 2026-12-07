# 需要：python3（无第三方依赖）
"""
readme_checklist.py — 打印第七章的「待核实」清单，提醒你去官方二次确认。

昇腾生态变化快，会议议题≠已开源事实。本脚本把需要你主动核实项列出来。
"""

CHECKLIST = [
    ("MiniMax 开源仓库", "大会议题提及；具体 repo 待核实"),
    ("Kimi 开源项目", "可关联 Mooncake；具体待核实"),
    ("Mooncake 昇腾/NPU 适配程度", "主体面向 NVIDIA RDMA/GPU；待核实"),
    ("FlagOS 官方仓/文档", "跨芯片统一软件栈；来源待核实"),
    ("openPangu 最新版本/权重", "GitCode ascend-tribe/openPangu-*"),
    ("超节点性能数字(CloudMatrix 384 / Atlas 900 A3)", "厂商口径，标宣称"),
    ("verl 昇腾原生支持成熟度", "上游经 vLLM/SGLang 后端；待核实"),
]

def main():
    print(f"{'项目':<40} | 状态")
    print("-" * 80)
    for name, status in CHECKLIST:
        print(f"{name:<40} | {status}")
    print("-" * 80)
    print("行动：逐一访问官方页/最新 README/issue 确认，再更新 docs/07-ecosystem。")
    print("原则：找不到权威来源就保留「待核实」，绝不编造链接或版本。")

if __name__ == "__main__":
    main()
