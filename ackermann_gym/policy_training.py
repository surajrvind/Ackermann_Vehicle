from stable_baselines3 import PPO 
from stable_baselines3.common.env_checker import check_env
from ackermann_env import DrivingEnv

env = DrivingEnv()

check_env(env, warn=True)

model = PPO(
    policy = "MlpPolicy",
    env = env, # The environment to learn from
    verbose = 1, # 0 for no messages, 1 for info, 2 for debug messags
    learning_rate = 0.0003,
    n_steps = 1024, # number of steps to run for each env per update
    batch_size = 64, # minibatch size
    gamma = 0.99, # discount factor (try starting from 0.7)
    gae_lambda = 0.95, # Factor for trade-off of bias vs variance for Generalized Advantage Estimator
    ent_coef = 0.01, # Entropy coefficient for loss calculation
    clip_range = 0.2, # Clipping parameter; how much the new policy can change from the old (usually 0.1-0.3)
    )

model.learn(total_timesteps = 5000)
model.save("ppo_ackermann")