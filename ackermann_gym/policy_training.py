from stable_baselines3 import PPO 
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env

import matplotlib.pyplot as plt
import numpy as np
import os

from ackermann_env import DrivingEnv

class TrainingDiagnosticsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.step_rewards = []
        self.episode_rewards = []
        self.episode_lengths = []
        self.timesteps = []

        self.goal_count = 0
        self.collision_count = 0
        self.timeout_count = 0
        
        self.termination_reasons = []

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")

        if rewards is not None:
            self.step_rewards.append(float(rewards[0]))
            self.timesteps.append(self.num_timesteps)

        if dones is not None and infos is not None:
            for i, done in enumerate(dones):
                if done:
                    if infos[i].get("goal_reached", False):
                        self.goal_count += 1
                        self.termination_reasons.append("Goal")
                    elif infos[i].get("collision", False):
                        self.collision_count += 1
                        self.termination_reasons.append("Collision")
                    elif infos[i].get("time_limit", False):
                        self.timeout_count += 1
                        self.termination_reasons.append("Timeout")

                    if "episode" in infos[i]:
                        self.episode_rewards.append(float(infos[i]["episode"]["r"]))
                        self.episode_lengths.append(int(infos[i]["episode"]["l"]))

        return True

def moving_average(x, window=20):
    if len(x) < window:
        return np.array([])
    return np.convolve(x, np.ones(window) / window, mode="valid")

def make_env():
    return DrivingEnv()


env = DrivingEnv()
env = Monitor(env)

check_env(env, warn=True)

callback = TrainingDiagnosticsCallback()
checkpoint_path = "promising_train"

#vec_env = make_vec_env(make_env, n_envs=4)

if os.path.exists(checkpoint_path + ".zip"):
    print(f"Loading existing checkpoint: {checkpoint_path}.zip")
    model = PPO.load(checkpoint_path, env=env, n_steps = 512,)
else:
    print("No checkpoint found, creating new PPO model.")
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(
            net_arch=dict(pi=[128, 128], vf=[128, 128])
        ),
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        clip_range=0.2,
        verbose=1,
    )

model.learn(total_timesteps=5000, callback=callback, reset_num_timesteps=False)

print("\nTermination summary:")
print(f"  Goals reached : {callback.goal_count}")
print(f"  Collisions    : {callback.collision_count}")
print(f"  Timeouts      : {callback.timeout_count}")

# ---- Show diagnostics BEFORE saving ----
fig = plt.figure(figsize=(12, 8))

ax1 = fig.add_subplot(2, 2, 1)
ax1.plot(callback.timesteps, callback.step_rewards)
ax1.set_title("Step Reward vs Timestep")
ax1.set_xlabel("Timestep")
ax1.set_ylabel("Reward")
ax1.grid(True)

ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(callback.episode_rewards, label="Episode reward")
ma_rewards = moving_average(callback.episode_rewards, window=10)
if len(ma_rewards) > 0:
    ax2.plot(
        range(10 - 1, 10 - 1 + len(ma_rewards)),
        ma_rewards,
        label="10-episode moving avg",
        linewidth=2,
    )
ax2.set_title("Episode Return vs Episode")
ax2.set_xlabel("Episode")
ax2.set_ylabel("Return")
ax2.legend()
ax2.grid(True)

ax3 = fig.add_subplot(2, 2, 3)
ax3.plot(callback.episode_lengths)
ax3.set_title("Episode Length vs Episode")
ax3.set_xlabel("Episode")
ax3.set_ylabel("Length")
ax3.grid(True)

ax4 = fig.add_subplot(2, 2, 4)

if len(callback.termination_reasons) > 0:
    reason_to_y = {"Goal": 2, "Collision": 1, "Timeout": 0}
    y_vals = [reason_to_y[r] for r in callback.termination_reasons]
    x_vals = list(range(len(callback.termination_reasons)))

    ax4.scatter(x_vals, y_vals)
    ax4.set_title("Termination Reason per Episode")
    ax4.set_xlabel("Episode")
    ax4.set_ylabel("Reason")
    ax4.set_yticks([0, 1, 2])
    ax4.set_yticklabels(["Timeout", "Collision", "Goal"])
    ax4.grid(True)

plt.tight_layout()
plt.show()

save_choice = input("Save model now? [y/n]: ").strip().lower()
if save_choice == "y":
    model.save("promising_train")
    print("Model saved.")
else:
    print("Model not saved.")