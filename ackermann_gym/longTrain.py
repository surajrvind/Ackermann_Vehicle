from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
print("0")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import matplotlib.image as mpimg
print("1")
import numpy as np
print("2")
import os

from ackermann_env import DrivingEnv
from TestingEnv import TestingEnv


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
        self.backtrack_fail_count = 0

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
                    elif infos[i].get("backtrack_fail", False):
                        self.backtrack_fail_count += 1
                        self.termination_reasons.append("BacktrackFail")

                    if "episode" in infos[i]:
                        self.episode_rewards.append(float(infos[i]["episode"]["r"]))
                        self.episode_lengths.append(int(infos[i]["episode"]["l"]))

        return True

class TrajectoryPlotCallback(BaseCallback):
    def __init__(self, save_every=1, save_path="Trajectory_logs/trajectory_progress.png", img_path="env_top_down.png", verbose=0):
        super().__init__(verbose)
        self.save_every = save_every
        self.save_path = save_path
        self.episode_count = 0

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(7, 7))

    def _draw_world(self):
        ax = self.ax
        ax.clear()

        # world bounds
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 12)
        ax.set_aspect("equal")
        ax.set_facecolor("#d9e3ee")
        ax.grid(True, alpha=0.2)

        # outer walls
        wall_color = "dimgray"
        edge_color = "black"

        walls = [
            (0.0, 0.0, 16.0, 0.35),   # bottom
            (0.0, 11.65, 16.0, 0.35), # top
            (0.0, 0.0, 0.35, 12.0),   # left
            (15.65, 0.0, 0.35, 12.0), # right
        ]

        # internal walls / rectangular obstacles
        rects = [
            (9, 7.2, 2.0, 1.0),     # blue box area from your current code
            (6.0, 8.8, 5.0, 0.2),     # upper shelf/wall from your current code
        ]

        # cylinders from your world includes
        circles = [
            (12.5, 5.65, 0.35),
            (9.6, 3.2, 0.35),
            (6.1, 1.7, 0.35),
            (3.4, 3.4, 0.35),
            (2.9, 7.4, 0.35),
            (0.8, 5.74, 0.35),
        ]

        for x, y, w, h in walls:
            ax.add_patch(Rectangle((x, y), w, h, facecolor=wall_color, edgecolor=edge_color, alpha=0.9))

        for x, y, w, h in rects:
            ax.add_patch(Rectangle((x, y), w, h, facecolor="gray", edgecolor=edge_color, alpha=0.8))

        for cx, cy, r in circles:
            ax.add_patch(Circle((cx, cy), r, facecolor="lightgray", edgecolor="gray", linewidth=1.5))

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")

    def _update_plot(self):
        self._draw_world()
        env = self.training_env.envs[0].unwrapped

        # Iterate through history (last 8 episodes)
        for entry in env.trajectory_history[-20:]:
            # Extract path and result from our new dictionary format
            traj = np.array(entry["path"], dtype=float)
            result = entry["result"]

            # Set styling based on the outcome
            if result == "success":
                line_color = "green"
                line_style = "--"  # Dashed for goals
            else:
                line_color = "red"
                line_style = ":"   # dots for failures

            # --- Your existing Jump Filter ---
            jumps = np.linalg.norm(np.diff(traj, axis=0), axis=1)
            
            if np.any(jumps > 1.5):
                last_jump_idx = np.where(jumps > 1.5)[0][-1]
                traj = traj[last_jump_idx + 1:]

            # Plot the line with custom styling
            if len(traj) > 1:
                self.ax.plot(
                    traj[:, 0], traj[:, 1], 
                    color=line_color, 
                    linestyle=line_style, 
                    linewidth=1.2,
                    alpha=0.8
                )
                
                # Plot start point
                self.ax.plot(traj[0, 0], traj[0, 1], "ko", markersize=3)

        if len(env.goal_history) > 0:
            goals = np.array(env.goal_history, dtype=float)
            self.ax.scatter(goals[:, 0], goals[:, 1], marker="x", s=80, color="tab:blue", linewidths=2, label="Targets")
            self.ax.legend(loc="upper right")

        self.fig.tight_layout()
        self.fig.savefig(self.save_path, dpi=200)
        plt.pause(0.01)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        for done in dones:
            if done:
                self.episode_count += 1
                if self.episode_count % self.save_every == 0:
                    self._update_plot()
        return True
        
def moving_average(x, window=20):
    if len(x) < window:
        return np.array([])
    return np.convolve(x, np.ones(window) / window, mode="valid")


def save_diagnostics_plot(callback: TrainingDiagnosticsCallback, filepath: str):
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
        reason_to_y = {
            "Timeout": 0,
            "Collision": 1,
            "Goal": 2,
            "BacktrackFail": 3,
        }
        y_vals = [reason_to_y[r] for r in callback.termination_reasons]
        x_vals = list(range(len(callback.termination_reasons)))

        ax4.scatter(x_vals, y_vals)
        ax4.set_title("Termination Reason per Episode")
        ax4.set_xlabel("Episode")
        ax4.set_ylabel("Reason")
        ax4.set_yticks([0, 1, 2, 3])
        ax4.set_yticklabels(["Timeout", "Collision", "Goal", "Backtrack"])
        ax4.grid(True)

    plt.tight_layout()
    plt.savefig(filepath, dpi=200)
    plt.close(fig)


def main():
    env = DrivingEnv()
    env = Monitor(env)

    check_env(env, warn=True)

    checkpoint_path = "44-18"
    checkpoint_dir = "checkpoints"
    grid_map = "gridmap"
    os.makedirs(checkpoint_dir, exist_ok=True)

    diagnostics_callback = TrainingDiagnosticsCallback()

    checkpoint_callback = CheckpointCallback(
        save_freq=5000,
        save_path=grid_map,
        name_prefix="promising_train_ckpt",
    )

    trajectory_callback = TrajectoryPlotCallback(
        save_every=10,
        save_path="Trajectory_logs/trajectory_progress1.png"
    )

    callbacks = CallbackList([
        diagnostics_callback,
        trajectory_callback,
        checkpoint_callback
    ])

    if os.path.exists(checkpoint_path + ".zip"):
        print(f"Loading existing checkpoint: {checkpoint_path}.zip")
        model = PPO.load("testing", env=env)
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
            tensorboard_log="./ppo_tensorboard/",
        )

    total_timesteps = 50_000

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        reset_num_timesteps=False,
    )

    print("\nTermination summary:")
    print(f"  Goals reached   : {diagnostics_callback.goal_count}")
    print(f"  Collisions      : {diagnostics_callback.collision_count}")
    print(f"  Timeouts        : {diagnostics_callback.timeout_count}")
    print(f"  Backtrack fails : {diagnostics_callback.backtrack_fail_count}")

    model.save(checkpoint_path)
    print(f"Final model saved to {checkpoint_path}.zip")

    diagnostics_path = "diagnostics/training_diagnostics13.png"
    save_diagnostics_plot(diagnostics_callback, diagnostics_path)
    print(f"Diagnostics plot saved to {diagnostics_path}")


if __name__ == "__main__":
    main()