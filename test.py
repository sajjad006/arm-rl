import time
import numpy as np
from stable_baselines3 import PPO
from envs.arm_env import ArmEnv
import pybullet as p

# -----------------------------
# Load environment (GUI)
# -----------------------------
env = ArmEnv(render=True)

# -----------------------------
# Load trained model
# -----------------------------
# MODEL_PATH = "./models/ppo_arm_final.zip"
MODEL_PATH = "./arm_grasp_ppo.zip"
model = PPO.load(MODEL_PATH)

# -----------------------------
# Test parameters
# -----------------------------
NUM_EPISODES = 10
MAX_STEPS = 1500

success_count = 0

for ep in range(NUM_EPISODES):
    obs, _ = env.reset()

    print(f"\nEpisode {ep + 1}")

    for step in range(MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)

        time.sleep(1. / 60.)  # slow down for visualization

        if done:
            print("✔ Grasp success")
            success_count += 1
            break

    if not done:
        print("✘ Failed grasp")

    time.sleep(1.0)

print(f"\nSuccess rate: {success_count}/{NUM_EPISODES}")
