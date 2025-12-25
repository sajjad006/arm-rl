from envs.arm_env import ArmEnv
import numpy as np

env = ArmEnv(render=True)
obs, _ = env.reset()

for _ in range(10000):
    action = env.action_space.sample()
    obs, reward, done, _, _ = env.step(action)
    print (action, reward)
    if done:
        env.reset()
