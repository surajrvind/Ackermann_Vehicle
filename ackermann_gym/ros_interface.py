from std_msgs.msg import Float64, Float64MultiArray
from rclpy.node import Node
import numpy as np

class RosInterface(Node):
    def __init__(self):
        super().__init__('driving_gym_interface')
        
        self.latest_observation = None
        
        # /Observations subscription
        self.observations_sub = self.create_subscription(
            Float64MultiArray, '/observations', self.obsCallback, 10
        )
        
        # Command publishers
        self.steering_pub = self.create_publisher(Float64, '/steering_angle', 10)
        self.velocity_pub = self.create_publisher(Float64, '/velocity', 10)
       
    def obsCallback(self,msg):
        self.latest_observation = np.array(msg.data, dtype=np.float32)
        
    def pubAction(self, steering, velocity):
        steering_msg = Float64()
        velocity_msg = Float64()
        steering_msg.data = float(steering)
        velocity_msg.data = float(velocity)
        
        self.velocity_pub.publish(velocity_msg)
        self.steering_pub.publish(steering_msg)
        
        