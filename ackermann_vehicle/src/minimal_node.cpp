#include <cmath>
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

class MinimalNode : public rclcpp::Node
{
public:
    MinimalNode():
        Node("minimal_node"),
        latest_scan_(nullptr)
    {
        scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
            "/scan", 10, std::bind(&MinimalNode::scanCallback, this, std::placeholders::_1));
        
        steering_pub_ = this->create_publisher<std_msgs::msg::Float64>("/steering_angle", 10);
        velocity_pub_ = this->create_publisher<std_msgs::msg::Float64>("/velocity", 10);

        clear_distance_ = 1.0;  // meters
        forward_speed_ = 1.0;
        turn_speed_ = 0.5; 
        turn_angle_ = 0.45; // rad, +left
        front_half_angle_deg_ = 20.0;

        // Continuous command publishing:
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(20),  // 50 Hz
            std::bind(&MinimalNode::controlLoop, this));
        
        RCLCPP_INFO(this->get_logger(), "MinimalNode has started.");
    }
private:
    void scanCallback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
    {
        latest_scan_ = msg;
    }
    void controlLoop()
    {
        if (!latest_scan_) {
            return;  // No scan data yet
        }

        const double min_front = getMinFrontDistance(*latest_scan_);

        std_msgs::msg::Float64 steering_msg;
        std_msgs::msg::Float64 velocity_msg;

        if (min_front < clear_distance_) {
            // Obstacle ahead, turn
            steering_msg.data = turn_angle_;
            velocity_msg.data = turn_speed_;
        } else {
            // Path is clear, go forward
            steering_msg.data = 0.0;
            velocity_msg.data = forward_speed_;
        }

        steering_pub_->publish(steering_msg);
        velocity_pub_->publish(velocity_msg);

        RCLCPP_DEBUG(this->get_logger(),
            "Min front distance: %.2f, Steering: %.2f, Velocity: %.2f",
            min_front, steering_msg.data, velocity_msg.data);
    }

    double getMinFrontDistance(const sensor_msgs::msg::LaserScan & scan)
    {
        if (scan.ranges.empty()) {
            return std::numeric_limits<double>::infinity();
        }

        const double right_angle = degreesToRadians(-front_half_angle_deg_);
        const double left_angle = degreesToRadians(front_half_angle_deg_);

        const int right_idx = angleToIndex(right_angle, scan);
        const int left_idx = angleToIndex(left_angle, scan);

        const int start_idx = std::min(right_idx, left_idx);
        const int end_idx = std::max(right_idx, left_idx);

        double min_range = std::numeric_limits<double>::infinity();

        for (int i = start_idx; i <= end_idx; ++i){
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
    
    int angleToIndex(double target_angle, const sensor_msgs::msg::LaserScan & scan) const
    {
        const double raw_index = (target_angle - scan.angle_min) / scan.angle_increment;
        int index = static_cast<int>(std::round(raw_index));

        const int max_index = static_cast<int>(scan.ranges.size()) - 1;
        index = std::max(0, std::min(index, max_index));  // Clamp to valid range
        return index;
    }

    static double degreesToRadians(double degrees)
    {
        return degrees * M_PI / 180.0;
    }

    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr steering_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr velocity_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    sensor_msgs::msg::LaserScan::SharedPtr latest_scan_;

    double clear_distance_;
    double forward_speed_;
    double turn_speed_;
    double turn_angle_;
    double front_half_angle_deg_;
};

int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MinimalNode>());
    rclcpp::shutdown();
    return 0;
}