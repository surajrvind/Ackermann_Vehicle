import gymnasium as gym 
import numpy as np
from gymnasium import spaces
from ros_interface import RosInterface
import rclpy
import subprocess
import time

class DrivingEnv(gym.Env):
    def __init__(self):
        # Definition of observation/action space dimensions, bounds and data types
        super().__init__()
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, -0.61, 0.0, -np.pi], dtype=np.float32),
            # front, f_left, f_right, velocity, steering, displacement, bearing
            high=np.array([np.inf, np.inf, np.inf, np.inf, 0.61, np.inf,  np.pi], dtype=np.float32),
            dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=np.array([-0.61,0.0], dtype=np.float32), # Lower bounds for steering (-0.61 rad) & velocity (0 m/s)
            high=np.array([0.61,1.0], dtype=np.float32), # Upper bounds for steering (0.61 rad) & velocity (1.0 m/s)
            dtype=np.float32
        )
        
        if not rclpy.ok():
            rclpy.init()

        self.ros = RosInterface()
        self.last_observation = None
        self.step_count = 0
        self.max_steps = 500
        
    def _observe(self, timeout=1.0):
        start = time.time()
        
        while time.time() - start < timeout:
            rclpy.spin_once(self.ros, timeout_sec= 0.01)
            if self.ros.latest_observation is not None:
                return self.ros.latest_observation.copy()
        return None
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed) # Resets the sim, waits for latest_observation to be valid
        self.step_count = 0
        self.ros.pubAction(0.0, 0.0)
        time.sleep(0.1)
        
        self._gz_reset_car()
        time.sleep(0.2)
        
        self.ros.latest_observation = None
        obs = self._observe()
        
        if obs is None:
            obs = np.zeros(7, dtype=np.float32)
            
        self.last_observation = obs.copy()
        info = {}
        return obs, info
        
    def step(self, action):
        steering = float(action[0])
        velocity = float(action[1])
        
        # Publish action
        self.ros.pubAction(steering, velocity)
        
        obs = self._observe()
        self.step_count += 1
        
        if obs is None:
            truncated = True
            reward = -1.0
            info = {"observation_timeout": True}
            return self.last_observation.copy(), reward, False, True, info

        reward = self.reward_function(self.last_observation, obs)
        terminated = False
        truncated = False        
        
            
        goal_reached = bool(obs[5] < 0.3)
        collision = bool(min(obs[0], obs[1], obs[2]) < 0.12)
        
        terminated = bool(goal_reached or collision)
        truncated = bool(self.step_count >= self.max_steps)
        
        if goal_reached:
            reward += 10.0
        elif collision:
            reward -= 10.0
        elif truncated:
            reward -= 2.0
            
        self.last_observation = obs.copy()
        info = {}
        
        return obs, reward, terminated, truncated, info
    
    def reward_function(self, last_obs, obs):
        if last_obs is None:
            return 0.0
        
        front, left, right, velocity, steering, displacement, bearing = obs
        last_displacement = last_obs[5]
        
        d_min = min(front, left, right)
        
        progress_reward = last_displacement - displacement  # If last disp is bigger, results in positive (closer than before)
        step_penalty = -0.01
        
        prox_penalty = 0.0
        if d_min < 0.4:
            prox_penalty = -0.2
        
        reward = progress_reward + step_penalty + prox_penalty
        return float(reward)
    
    def _gz_reset_car(self):
        world_name = "car_world"
        
        req = (
            'name: "ackermann_steering_vehicle" '
            'position { x: 2.0 y: 0.0 z: 0.0 } '
            'orientation { x: 0.0 y: 0.0 z: 0.7071 w: 0.7071 }'
        )
        
        cmd = ["ign", "service", "-s", f"/world/{world_name}/set_pose",
               "--reqtype", "ignition.msgs.Pose",
               "--reptype", "ignition.msgs.Boolean",
               "--timeout", "3000",
               "--req", req
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(
                f"Gazebo reset failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            )