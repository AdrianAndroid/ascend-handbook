# 需要：python3（无第三方依赖）
"""
rl_loop_sim.py — 用"伪模型"模拟一次 GRPO 风格的后训练循环，理解控制流。

不训练真模型，只演示四个角色与数据流：
  policy(actor) 生成一组回答 -> reward 打分 -> 组内相对 advantage -> 策略更新
让你把 verl(05) 里 actor/rollout/reward/update 的概念"跑"一遍。
"""
import random

def policy_generate(prompt, group_size, skill):
    # 伪模型：skill 越高，回答"质量分"越高、越稳定
    return [random.gauss(mu=skill, sigma=0.5) for _ in range(group_size)]

def reward_score(samples):
    # 伪奖励就是"质量分"本身
    return samples

def grpo_advantage(rewards):
    # GRPO: 用组内均值/标准差做归一化当 advantage（无需 critic）
    n = len(rewards)
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = var ** 0.5 + 1e-8
    return [(r - mean) / std for r in rewards]

def update_policy(skill, advantages, lr=0.1):
    # 伪更新：advantage 为正的方向把"技能"往上推一点
    return skill + lr * sum(advantages) / len(advantages)

def main():
    random.seed(42)
    skill = 5.0
    group_size = 4
    for epoch in range(1, 6):
        samples = policy_generate("prompt", group_size, skill)
        rewards = reward_score(samples)
        adv = grpo_advantage(rewards)
        skill = update_policy(skill, adv)
        print(f"epoch {epoch}: rewards={[f'{r:.2f}' for r in rewards]} "
              f"adv={[f'{a:.2f}' for a in adv]} -> skill={skill:.3f}")
    print("\n数据流：policy生成组 -> reward打分 -> 组内相对advantage -> update policy")
    print("真 verl 里：rollout 复用 vLLM/SGLang，actor/reward 分布到多卡，KL 约束参考模型。")

if __name__ == "__main__":
    main()
