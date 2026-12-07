# Ackermann Vehicle: PPO navigation in Gazebo

This is the simulation half of my MEng final year project, training a reinforcement learning agent for a 1/10th scale Ackermann-steering RC car. A PPO agent learns to drive to goal coordinates in Gazebo based on three LiDAR distance bins, its own speed and steering, along with the distance and bearing to the goal. The agent has no access to a gridmap and must learn to avoid obstacles reactively compared to using a traditional routing algorithm. The physical car lives in [MEng-Final-Year-Project---ROS-AGV-Training](https://github.com/surajrvind/MEng-Final-Year-Project---ROS-AGV-Training) and [Hardware-Interface](https://github.com/surajrvind/Hardware-Interface).

**Development Stack:** ROS 2 Jazzy · Gazebo Harmonic · Python (Gymnasium, Stable-Baselines3, TensorBoard, Matplotlib) · C++ (rclcpp)

![Final policy demo]((https://github.com/surajrvind/Ackermann_Vehicle/blob/main/assets/Untitled_design.gif?raw=true))

## How it fits together

![How the policy interacts with ROS2/Gazebo](https://github.com/surajrvind/Ackermann_Vehicle/blob/main/assets/PPO_flow_chart.png?raw=true)


- **`ackermann_vehicle/src/observation_node.cpp`** turns the raw LiDAR scan and odometry into a 7-value observation: the minimum range in three sectors (left 10–30°, front ±10°, right −30 to −10°), current velocity and steering, distance to the goal, and goal bearing relative to the car's heading (normalised to ±π). Ranges are capped at 10 m and goal distance at 20 m. The goal can be changed at runtime on `/goal_pose`.
- **`ackermann_gym/ackermann_env.py`** is a Gymnasium environment around the ROS 2 graph. Actions are continuous: steering ±0.61 rad and speed 0–1 m/s. On `reset()` it teleports the car and goal marker in Gazebo and waits for fresh odometry. It then cycles through a fixed sequence of goal points.
- **Reward:** a progress term (reduction in goal distance), a per-step penalty, a proximity penalty inside 0.40 m of an obstacle, a clearance bonus and a small turn-toward-open-space term. Reaching the goal (within 0.6 m) gives +500 and a collision (under 0.15 m) gives −100. The episode limit is 5,000 steps.
- **`ackermann_gym/longTrain.py`** handles long training runs. It saves a checkpoint every N steps, plots live trajectories over a top-down map of the world and saves training diagnostic plots.
- **Analysis:** `extract_board.py`, `compare-runs.py` and `plot_comparison.py` pull TensorBoard logs into `ppo_run_comparison.csv`. It holds 97 PPO runs, with explained variance, value loss, entropy, KL divergence and clip fraction for each, so runs can be compared side by side.
- **Worlds:** `ackermann_vehicle/worlds/` has an empty world, obstacle courses, an RL training world and a warehouse world.

## Running it

```bash
# build
cd ~/ros2_ws/src && git clone https://github.com/surajrvind/Ackermann_Vehicle.git
cd ~/ros2_ws && colcon build --packages-select ackermann_vehicle && source install/setup.bash

# terminal 1: simulation (maze.headless.py runs without the GUI)
ros2 launch ackermann_vehicle maze.launch.py

# terminal 2: training
cd ~/ros2_ws/src/Ackermann_Vehicle/ackermann_gym
pip install gymnasium stable-baselines3 tensorboard matplotlib
python3 longTrain.py          # or policy_training.py for a short run
python3 policy_testing.py     # run a saved policy
```

## Results
The final model trained showed reactive behaviour toward obstacles with 80% success rate, as shown by its choice of various paths to reach the same destination. While not the most efficient way to reach a point, it allows for more freedom in decision making when faced with moving obstacles or inconsistent geometry from LiDAR scans. If paired with a routing algorithm (A* for example), a highly robust navigation stack could be achieved. 

![Trajectory Analysis](https://github.com/surajrvind/Ackermann_Vehicle/blob/main/assets/trajectory_progress1.png?raw=true)


## Credits

The car model, `vehicle_controller`, `joystick_controller` and the Docker setup come from [lucasmazzetto/gazebo_ackermann_steering_vehicle](https://github.com/lucasmazzetto/gazebo_ackermann_steering_vehicle) (MIT licence). I added the 2D LiDAR, observation and odometry nodes, the extra worlds and everything in `ackermann_gym/`.
