from ackermann_env import DrivingEnv
import time
import numpy as np

env = DrivingEnv()
obs, info = env.reset()
print("Initial observation: ", obs)

for i in range(100):
    action = env.action_space.sample()
    #action = np.array([0.0, 0.3], dtype=np.float32)
    obs,reward, terminated, truncated, info = env.step(action)
    print("Step Result: ", obs, reward, terminated, truncated)
    
    if terminated or truncated:
        print("Episode rended, resetting...")
        obs, info = env.reset()
        print("Reset Observation", obs)
        
    time.sleep(0.05)