# test_env.py - 测试环境是否正常工作
import sys
sys.path.append('.')

from env.pursuit_env import PursuitEvasionEnv
from utils.config import Config

print("测试环境初始化...")
env = PursuitEvasionEnv(n_pursuers=4, config=Config)
obs, state = env.reset()

print(f"✓ 环境创建成功")
print(f"  观测shape: {obs.shape}")
print(f"  状态shape: {state.shape}")

print("\n测试环境步进...")
actions = [0] * 4
obs, state, reward, done, info = env.step(actions)

print(f"✓ 环境步进成功")
print(f"  奖励: {reward:.4f}")
print(f"  完成: {done}")
print(f"  主导区域面积: {info['St']:.2f}")

print("\n环境测试通过！")
