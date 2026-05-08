from stable_baselines3 import PPO
from ackermann_env import DrivingEnv
from TestingEnv import TestingEnv
import time

env = DrivingEnv()
model = PPO.load("44-18", env=env)

obs, info = env.reset()
print("Initial obs:", obs)

try:
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        print(f"action={action}, reward={reward:.3f}, obs={obs}")

        if terminated or truncated:
            print("Episode ended. Resetting...")
            obs, info = env.reset()

        time.sleep(0.05)

except KeyboardInterrupt:
    print("Stopped by user.")