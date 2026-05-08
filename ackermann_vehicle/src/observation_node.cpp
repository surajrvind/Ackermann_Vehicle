#include <cmath>
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "nav_msgs/msg/odometry.hpp"

class ObservationNode : public rclcpp::Node
{
public:
    ObservationNode():
        Node("observation_node"),
        latest_scan_(nullptr),
        latest_velocity_(0.0),
        latest_steering_(0.0),
        current_x_(0.0),
        current_y_(0.0),
        yaw_(0.0),    
        delta_x(0.0), 
        delta_y(0.0)  
    {
        goal_x_ = this->declare_parameter<double>("goal_x", 0.0);
        goal_y_ = this->declare_parameter<double>("goal_y", 0.0);
        
        RCLCPP_INFO(this->get_logger(), "Goal position: (%.2f,   %.2f)", goal_x_, goal_y_);
        // Initiate susbcriptions to the necessary topics
        scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
            "/scan", 10, std::bind(&ObservationNode::scanCallback, this, std::placeholders::_1));
        velocity_sub_ = this->create_subscription<std_msgs::msg::Float64>(
            "/velocity", 10, std::bind(&ObservationNode::velocityCallback, this, std::placeholders::_1));
        steering_sub_ = this->create_subscription<std_msgs::msg::Float64>(
            "/steering_angle", 10, std::bind(&ObservationNode::steeringCallback, this, std::placeholders::_1));
        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/odom", 10, std::bind(&ObservationNode::odomCallback, this, std::placeholders::_1));
        goal_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/goal_pose", 10, std::bind(&ObservationNode::goalCallback, this, std::placeholders::_1));
        
        observe_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/observations", 10);

        timer_= this->create_wall_timer(
            std::chrono::milliseconds(20),  // 50 Hz
            std::bind(&ObservationNode::observe, this));
    
        RCLCPP_INFO(this->get_logger(), "ObservationNode has started.");
    }
private:
    void scanCallback(const sensor_msgs::msg::LaserScan::SharedPtr msg){
        latest_scan_ = msg;
    }
    void velocityCallback(const std_msgs::msg::Float64::SharedPtr msg){
        latest_velocity_ = msg->data;
    }
    void steeringCallback(const std_msgs::msg::Float64::SharedPtr msg){
        latest_steering_ = msg->data;
    }
    void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg){
        current_x_ = msg->pose.pose.position.x;
        current_y_ = msg->pose.pose.position.y;
  
        const double qx = msg->pose.pose.orientation.x;
        const double qy = msg->pose.pose.orientation.y;
        const double qz = msg->pose.pose.orientation.z;
        const double qw = msg->pose.pose.orientation.w;
       
        yaw_= std::atan2(
                            2.0 * (qw * qz + qx * qy),
                            1.0 - 2.0 * (qy * qy + qz * qz)
                        );

        delta_x = goal_x_ - current_x_;
        delta_y = goal_y_ - current_y_;
    }

    void goalCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        if (msg->data.size() < 2) {
            RCLCPP_WARN(this->get_logger(), "Received /goal_pose with fewer than 2 values");
            return;
        }

        goal_x_ = msg->data[0];
        goal_y_ = msg->data[1];

        delta_x = goal_x_ - current_x_;
        delta_y = goal_y_ - current_y_;

        RCLCPP_INFO(this->get_logger(), "Updated goal to (%.2f, %.2f)", goal_x_, goal_y_);
    }

    double minSectorDistance(const sensor_msgs::msg::LaserScan & scan, double angle_min_deg, double angle_max_deg)
    {
        if (scan.ranges.empty()) {
            return std::numeric_limits<double>::infinity();
        }

        const double start_angle = degreesToRadians(angle_min_deg);
        const double end_angle = degreesToRadians(angle_max_deg);

        const int start_idx = angleToIndex(start_angle, scan);
        const int end_idx = angleToIndex(end_angle, scan);

        const int i_min = std::min(start_idx, end_idx);
        const int i_max = std::max(start_idx, end_idx);

        double min_range = std::numeric_limits<double>::infinity();

        for (int i = i_min; i <= i_max; ++i){
            const float r = scan.ranges[static_cast<std::size_t>(i)];

            if (!std::isfinite(r)) {
                continue;  // Skip invalid measurements
            }
            if (r < scan.range_min || r > scan.range_max){
                continue;  // Skip out-of-range measurements
            }
            if (r < min_range){
                min_range = r;
            }
        }
        return min_range;
    }

    int angleToIndex(double angle, const sensor_msgs::msg::LaserScan & scan)
    {
        int index = static_cast<int>(std::round((angle - scan.angle_min) / scan.angle_increment));
        return std::clamp(index, 0, static_cast<int>(scan.ranges.size()) - 1);
    }

    static double degreesToRadians(double degrees)
    {
        return degrees * M_PI / 180.0;
    }

    void observe(){
        if  (!latest_scan_) {
            return;  // No scan data yet
        }
        
        const double MAX_RANGE = 10.0;
        auto clamp_inf = [&](double v){ return std::isfinite(v) ? std::min(v, MAX_RANGE) : MAX_RANGE; };

        const double front_distance = minSectorDistance(*latest_scan_, -10, 10);
        const double left_distance = minSectorDistance(*latest_scan_, 10, 30);
        const double right_distance = minSectorDistance(*latest_scan_, -30, -10);

        double goal_displacement = std::sqrt(delta_x * delta_x + delta_y * delta_y);
        double goalHeading = std::atan2(delta_y, delta_x); // Absolute direction from car to goal in the world frame
        double goalBearing = goalHeading - yaw_; // Direction from car to goal relative to where the car is facing 
        goalBearing = std::atan2(std::sin(goalBearing), std::cos(goalBearing)); // Normalize to [-pi, pi]

        // RCLCPP_INFO(this->get_logger(), "Front : %.2f   Left: %.2f   Right: %.2f   Velocity: %.2f   Steering: %.2f   Displacement: %.2f   Bearing: %.2f", 
        //                                 front_distance, left_distance, right_distance, latest_velocity_, latest_steering_, goal_displacement, goalBearing);

        std_msgs::msg::Float64MultiArray observation_msg;
        observation_msg.data = {
            clamp_inf(left_distance),
            clamp_inf(front_distance),
            clamp_inf(right_distance),
            latest_velocity_,
            latest_steering_,
            std::min(goal_displacement, 20.0),   // cap displacement too
            goalBearing
        };
        // observation_msg.data = {left_distance, front_distance, right_distance, latest_velocity_, latest_steering_, goal_displacement, goalBearing};// You can choose to publish other distances or a combination of them as needed
        observe_pub_->publish(observation_msg);
    }

    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr velocity_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr steering_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr observe_pub_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr goal_sub_;
    rclcpp::TimerBase::SharedPtr timer_;

    sensor_msgs::msg::LaserScan::SharedPtr latest_scan_;

    double latest_velocity_;
    double latest_steering_;
    double current_x_;
    double current_y_;
    double yaw_;
    double goal_x_;
    double goal_y_;
    double delta_x; 
    double delta_y;

};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ObservationNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}