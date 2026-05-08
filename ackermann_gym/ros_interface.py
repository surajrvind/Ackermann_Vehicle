from std_msgs.msg import Float64, Float64MultiArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
import numpy as np

class RosInterface(Node):
    def __init__(self, node_name='driving_gym_interface'):
        super().__init__(node_name)
        
        self.latest_observation = None
        
        # /Observations subscription
        self.observations_sub = self.create_subscription(
            Float64MultiArray, '/observations', self.obsCallback, 10
        )
        
        self.current_x = None
        self.current_y = None

        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odomCallback, 10
        )
        
        self.goal_pub = self.create_publisher(Float64MultiArray, "/goal_pose", 10)
        
        # Command publishers
        self.steering_pub = self.create_publisher(Float64, '/steering_angle', 10)
        self.velocity_pub = self.create_publisher(Float64, '/velocity', 10)
    
    
    def odomCallback(self, msg):
        self.current_x = float(msg.pose.pose.position.x)
        self.current_y = float(msg.pose.pose.position.y)
               
    def obsCallback(self,msg):
        self.latest_observation = np.array(msg.data, dtype=np.float32)
        
    def set_goal(self, x, y):
        msg = Float64MultiArray()
        msg.data = [float(x), float(y)]
        self.goal_pub.publish(msg)
        
    def pubAction(self, steering, velocity):
        steering_msg = Float64()
        velocity_msg = Float64()
        steering_msg.data = float(steering)
        velocity_msg.data = float(velocity)
        
        self.velocity_pub.publish(velocity_msg)
        self.steering_pub.publish(steering_msg)
            