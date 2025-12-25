import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from envs.arm_env import ArmEnv

def make_env():
    return ArmEnv(render=True)

env = DummyVecEnv([make_env])

model = PPO(
    policy="MultiInputPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    verbose=1,
    tensorboard_log="./logs/"
)

# model.learn(total_timesteps=3_000_000)
model.learn(total_timesteps=500000)
model.save("arm_grasp_ppo")
