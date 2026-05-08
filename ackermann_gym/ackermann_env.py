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
            high=np.array([np.inf, np.inf, np.inf, np.inf, 1.5, np.inf,  np.pi], dtype=np.float32),#
            # high=np.array([10.0, 10.0, 10.0, 2.0, 0.61, 20.0, np.pi], dtype=np.float32),
            dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=np.array([-0.61,0.0], dtype=np.float32), # Lower bounds for steering (-0.61 rad) & velocity (0 m/s)
            high=np.array([0.61,1.0], dtype=np.float32), # Upper bounds for steering (0.61 rad) & velocity (1.0 m/s)
            dtype=np.float32
        )
        
        self.goal_sequence = [
            (13.2, 9.75),
            (13.2, 2.62),
            (2.00, 2.62),
            (2.22, 8.32)
        ]
        
        self.current_trajectory = []
        self.trajectory_history = []
        self.goal_history = []
        self.max_saved_trajectories = 50
        self.current_goal = None
        
        self.goal_index = 0
        
        
        
        if not rclpy.ok():
            rclpy.init()

        self.ros = RosInterface()
        self.last_observation = None
        self.step_count = 0
        self.max_steps = 5000
        self.goal_latched = False
        self.backtrack_count = 0 
        self.max_backtrack_steps = 10
        
    def _set_goal(self, goal_x, goal_y):
        self._gz_set_goal_pose(goal_x, goal_y)
        self.ros.set_goal(goal_x, goal_y)
        
    def get_next_goal(self):
        goal = self.goal_sequence[self.goal_index]
        self.goal_index = (self.goal_index + 1) % len(self.goal_sequence)
        return goal
        
    def _observe(self, timeout=1.0):    
        start = time.time()
        
        while time.time() - start < timeout:
            rclpy.spin_once(self.ros, timeout_sec= 0.01)
            if self.ros.latest_observation is not None:
                return self.ros.latest_observation.copy()
        return None
        
    def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.step_count = 0
            self.ros.pubAction(0.0, 0.0)
            self.goal_latched = False
            
            # 1. Update goals and teleport the car
            goal_x, goal_y = self.get_next_goal()
            self.current_goal = (goal_x, goal_y)
            self.ros.set_goal(goal_x, goal_y)
            self._gz_set_goal_pose(goal_x, goal_y)
            self._gz_reset_car()

            # 2. CLEAR the trajectory list
            self.current_trajectory = []

            # 3. Wait for fresh Odometry from ROS
            # This prevents the first recorded point from being the previous goal location
            start_wait = time.time()
            while time.time() - start_wait < 1.0:
                rclpy.spin_once(self.ros, timeout_sec=0.01)
                # Check if current position matches the known spawn area (~7.17, 5.07)
                x = getattr(self.ros, "current_x", None)
                y = getattr(self.ros, "current_y", None)
                if x is not None and abs(x - 7.17) < 1.0: 
                    break 

            self.backtrack_count = 0
            self.ros.latest_observation = None
            obs = self._observe(timeout=2.0)

            if obs is None:
                obs = np.zeros(7, dtype=np.float32)

            self.last_observation = obs.copy()
            info = {}
            return obs, info
       
    def step(self, action):
        steering = float(action[0])
        velocity = float(action[1])
        #velocity = float(action[1])
        
        # Safety advice
        # if self.last_observation is not None:
        #     front = self.last_observation[0]
        #     left = self.last_observation[1]
        #     right = self.last_observation[2]
            
        #     if front < 0.3:
        #         if left > right:
        #             steering = 0.61
        #         else:
        #             steering = -0.61
                    
        #         velocity = min(velocity, 0.3)
        
        self.ros.pubAction(steering, velocity)
        self.ros.latest_observation = None
        obs = self._observe()
        
        if obs is None:
            reward = -1.0
            info = {"observation_timeout": True}
            return self.last_observation.copy(), reward, False, True, info
        
        x = getattr(self.ros, "current_x", None)
        y = getattr(self.ros, "current_y", None)
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
            self.current_trajectory.append((float(x), float(y)))
        
        self.step_count += 1
        
        raw_progress = self.last_observation[5] - obs[5]

        if raw_progress < -0.01:
            self.backtrack_count += 1
        else:
            self.backtrack_count = 0
        
        # backtrack_fail = self.backtrack_count >= self.max_backtrack_steps
        
        # if obs is None:
        #     truncated = True
        #     reward = -1.0
        #     info = {"observation_timeout": True}
        #     return self.last_observation.copy(), reward, False, True, info

        reward = self.reward_function(self.last_observation, obs)
        terminated = False
        truncated = False        
        
            
        if obs[5] < 0.6:
            self.goal_latched = True

        goal_reached = self.goal_latched
        collision = bool(min(obs[0], obs[1], obs[2]) < 0.15) and not goal_reached
        
        if goal_reached:
            reward += 500.0
            traj_copy = self.current_trajectory.copy()
            goal_copy = self.current_goal

            if len(traj_copy) > 1:
                # Store as a dictionary to keep track of the outcome
                self.trajectory_history.append({"path": traj_copy, "result": "success"})
                self.goal_history.append(goal_copy)

                if len(self.trajectory_history) > self.max_saved_trajectories:
                    self.trajectory_history.pop(0)
                if len(self.goal_history) > self.max_saved_trajectories:
                    self.goal_history.pop(0)

            info = {
                "goal_reached": True,
                "collision": False,
                "time_limit": False,
                "backtrack_fail": False,
                "trajectory": traj_copy,
                "goal_position": goal_copy,
            }
            self.last_observation = obs.copy()
            print(f"[EP END] goal=True, disp={obs[5]:.3f}")
            return obs, reward, True, False, info

        if collision:
            reward -= 100.0
            traj_copy = self.current_trajectory.copy()
            goal_copy = self.current_goal
                        
            if len(traj_copy) > 1:
                # Store as a dictionary to keep track of the outcome
                self.trajectory_history.append({"path": traj_copy, "result": "collision"})
                self.goal_history.append(goal_copy)


                if len(self.trajectory_history) > self.max_saved_trajectories:
                    self.trajectory_history.pop(0)
                if len(self.goal_history) > self.max_saved_trajectories:
                    self.goal_history.pop(0)
                    
            info = {
                "goal_reached": False,
                "collision": True,
                "time_limit": False,
                "trajectory": traj_copy,
                "backtrack_fail": False,
                "goal_position": goal_copy
            }
            self.last_observation = obs.copy()
            return obs, reward, True, False, info
        

        # if backtrack_fail:
        #     reward -= 25.0
        #     info = {
        #         "goal_reached": False,
        #         "collision": False,
        #         "time_limit": False,
        #         "backtrack_fail": True
        #     }
        #     self.last_observation = obs.copy()
        #     return obs, reward, True, False, info

        truncated = bool(self.step_count >= self.max_steps)
        if truncated:
            reward -= 1.0
            
            traj_copy = self.current_trajectory.copy()
            goal_copy = self.current_goal
                        
            if len(traj_copy) > 1:
                # Store as a dictionary to keep track of the outcome
                self.trajectory_history.append({"path": traj_copy, "result": "timeout"})
                self.goal_history.append(goal_copy)

                if len(self.trajectory_history) > self.max_saved_trajectories:
                    self.trajectory_history.pop(0)
                if len(self.goal_history) > self.max_saved_trajectories:
                    self.goal_history.pop(0)
                    
            info = {
                "goal_reached": False,
                "collision": False,
                "time_limit": True,
                "backtrack_fail": False,
                "trajectory": traj_copy,
                "goal_position": goal_copy,                
            }
            self.last_observation = obs.copy()
            return obs, reward, False, True, info
            
        self.last_observation = obs.copy()
        
        info = {
            "goal_reached": False,
            "collision": False,
            "time_limit": False,
            "backtrack_fail": False,
        }

        return obs, reward, terminated, truncated, info
    
    def reward_function(self, last_obs, obs):
        if last_obs is None:
            return 0.0

        front, left, right, velocity, steering, displacement, bearing = obs
        last_front, last_left, last_right = last_obs[0], last_obs[1], last_obs[2]
        last_displacement = last_obs[5]

        d_min = min(front, left, right)
        last_d_min = min(last_front, last_left, last_right)

        clearance_gain = d_min-last_d_min
        raw_progress = (last_displacement - displacement)
        step_penalty = -0.5

        danger_dist = 0.40
        safe_dist = 0.55

        turn_alignment_reward = 0.0
        if front < 0.5:
            space_bias = np.clip((left - right) / 1.0, -1.0, 1.0)
            steering_norm = steering / 0.61
            turn_alignment_reward = 0.15 * space_bias * steering_norm

        if d_min < danger_dist:
            prox_penalty = -1.0
            clearance_reward = 4.0 * clearance_gain
            

            reward = 0.0
            reward += prox_penalty
            reward += clearance_reward
            reward += turn_alignment_reward
            reward += step_penalty
        else:
            if d_min >= safe_dist:
                progress_reward = 5.0 * raw_progress
                move_reward = 0.1 * velocity if velocity < 0.5 else 0.0

            else:
                progress_reward = 0.8 * raw_progress
                move_reward = 0.0
            
            clearance_bonus = 0.5 * min(d_min, 0.6)

            backtrack_penalty = 0.0
            if raw_progress < 0:
                backtrack_penalty = 3.0 * raw_progress

            reward = 0.0
            reward += progress_reward
            reward += move_reward
            reward += backtrack_penalty
            reward += step_penalty
            reward += clearance_bonus
            
        return float(reward)
    
    def _gz_reset_car(self):
        world_name = "warehouse_world"

        base_x = 7.17
        base_y = 5.073
        base_z = 0.1
        base_yaw = np.pi / 2

        # spawn randomization
        spawn_radius = 0.25
        yaw_jitter = 0.08

        dx = np.random.uniform(-spawn_radius, spawn_radius)
        dy = np.random.uniform(-spawn_radius, spawn_radius)
        yaw = base_yaw + np.random.uniform(-yaw_jitter, yaw_jitter)

        qz = np.sin(yaw / 2.0)
        qw = np.cos(yaw / 2.0)

        req = (
            f'name: "ackermann_steering_vehicle" '
            f'position {{ x: {base_x + dx:.3f} y: {base_y + dy:.3f} z: {base_z:.3f} }} '
            f'orientation {{ x: 0.0 y: 0.0 z: {qz:.6f} w: {qw:.6f} }}'
        )

        cmd = [
            "ign", "service", "-s", f"/world/{world_name}/set_pose",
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
    
    def _gz_set_goal_pose(self, goal_x, goal_y):
        world_name = "warehouse_world"

        req = (
            f'name: "goal" '
            f'position {{ x: {goal_x:.3f} y: {goal_y:.3f} z: 2.0 }} '
            f'orientation {{ x: 0.0 y: 0.0 z: 0.0 w: 1.0 }}'
        )

        cmd = [
            "ign", "service", "-s", f"/world/{world_name}/set_pose",
            "--reqtype", "ignition.msgs.Pose",
            "--reptype", "ignition.msgs.Boolean",
            "--timeout", "3000",
            "--req", req
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Goal pose update failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            )