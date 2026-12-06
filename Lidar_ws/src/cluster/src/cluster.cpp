#include "cluster.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <pcl/PCLPointCloud2.h>
#include <pcl/common/common.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/segmentation/extract_clusters.h>
#include <rclcpp/duration.hpp>
namespace tdt_radar {

Cluster::Cluster(const rclcpp::NodeOptions& node_options)
    : Node("cluster_node", node_options)
{
    RCLCPP_INFO(this->get_logger(), "cluster_node start");
    this->declare_parameter<std::string>(
        "region_split_axis", region_split_axis_);
    this->declare_parameter<double>(
        "near_middle_split_position", near_middle_split_position_);
    this->declare_parameter<double>(
        "middle_far_split_position", middle_far_split_position_);
    this->declare_parameter<bool>(
        "near_region_positive", near_region_positive_);
    this->declare_parameter<double>(
        "near_cluster_tolerance", near_cluster_params_.tolerance);
    this->declare_parameter<int>(
        "near_min_cluster_size", near_cluster_params_.min_size);
    this->declare_parameter<int>(
        "near_max_cluster_size", near_cluster_params_.max_size);
    this->declare_parameter<double>(
        "middle_cluster_tolerance", middle_cluster_params_.tolerance);
    this->declare_parameter<int>(
        "middle_min_cluster_size", middle_cluster_params_.min_size);
    this->declare_parameter<int>(
        "middle_max_cluster_size", middle_cluster_params_.max_size);
    this->declare_parameter<double>(
        "far_cluster_tolerance", far_cluster_params_.tolerance);
    this->declare_parameter<int>(
        "far_min_cluster_size", far_cluster_params_.min_size);
    this->declare_parameter<int>(
        "far_max_cluster_size", far_cluster_params_.max_size);
    this->declare_parameter<bool>("enable_fly_check", enable_fly_check_);
    this->declare_parameter<double>(
        "fly_min_center_distance", fly_min_center_distance_);
    this->declare_parameter<double>(
        "fly_max_center_distance", fly_max_center_distance_);
    this->declare_parameter<double>(
        "car_min_center_distance", car_min_center_distance_);

    this->get_parameter("region_split_axis", region_split_axis_);
    this->get_parameter(
        "near_middle_split_position", near_middle_split_position_);
    this->get_parameter(
        "middle_far_split_position", middle_far_split_position_);
    this->get_parameter("near_region_positive", near_region_positive_);
    this->get_parameter(
        "near_cluster_tolerance", near_cluster_params_.tolerance);
    this->get_parameter(
        "near_min_cluster_size", near_cluster_params_.min_size);
    this->get_parameter(
        "near_max_cluster_size", near_cluster_params_.max_size);
    this->get_parameter(
        "middle_cluster_tolerance", middle_cluster_params_.tolerance);
    this->get_parameter(
        "middle_min_cluster_size", middle_cluster_params_.min_size);
    this->get_parameter(
        "middle_max_cluster_size", middle_cluster_params_.max_size);
    this->get_parameter(
        "far_cluster_tolerance", far_cluster_params_.tolerance);
    this->get_parameter(
        "far_min_cluster_size", far_cluster_params_.min_size);
    this->get_parameter(
        "far_max_cluster_size", far_cluster_params_.max_size);
    this->get_parameter("enable_fly_check", enable_fly_check_);
    this->get_parameter(
        "fly_min_center_distance", fly_min_center_distance_);
    this->get_parameter(
        "fly_max_center_distance", fly_max_center_distance_);
    this->get_parameter(
        "car_min_center_distance", car_min_center_distance_);

    std::transform(
        region_split_axis_.begin(), region_split_axis_.end(),
        region_split_axis_.begin(), [](unsigned char value) {
            return static_cast<char>(std::tolower(value));
        });
    if (region_split_axis_ != "x" && region_split_axis_ != "y") {
        RCLCPP_WARN(
            this->get_logger(),
            "region_split_axis仅支持x或y，当前为%s，回退到x",
            region_split_axis_.c_str());
        region_split_axis_ = "x";
    }
    if (!std::isfinite(near_middle_split_position_) ||
        !std::isfinite(middle_far_split_position_)) {
        RCLCPP_WARN(
            this->get_logger(),
            "聚类区域分界坐标不是有限数，回退到7.0m和14.0m");
        near_middle_split_position_ =
            near_region_positive_ ? 14.0 : 7.0;
        middle_far_split_position_ =
            near_region_positive_ ? 7.0 : 14.0;
    }
    if ((!near_region_positive_ &&
         near_middle_split_position_ > middle_far_split_position_) ||
        (near_region_positive_ &&
         near_middle_split_position_ < middle_far_split_position_)) {
        RCLCPP_WARN(
            this->get_logger(),
            "聚类区域分界顺序与near_region_positive不一致，自动交换两个分界值");
        std::swap(
            near_middle_split_position_, middle_far_split_position_);
    }
    auto validate_cluster_params = [this](
                                       const char* region,
                                       ClusterParameters& params) {
        if (!std::isfinite(params.tolerance) || params.tolerance <= 0.0) {
            RCLCPP_WARN(
                this->get_logger(),
                "%s_cluster_tolerance必须为正有限数，回退到0.25",
                region);
            params.tolerance = 0.25;
        }
        if (params.min_size < 1) {
            RCLCPP_WARN(
                this->get_logger(),
                "%s_min_cluster_size必须大于0，回退到5", region);
            params.min_size = 5;
        }
        if (params.max_size < params.min_size) {
            RCLCPP_WARN(
                this->get_logger(),
                "%s_max_cluster_size必须不小于min，回退到%d",
                region, std::max(1000, params.min_size));
            params.max_size = std::max(1000, params.min_size);
        }
    };
    validate_cluster_params("near", near_cluster_params_);
    validate_cluster_params("middle", middle_cluster_params_);
    validate_cluster_params("far", far_cluster_params_);
    if (!std::isfinite(fly_min_center_distance_) ||
        !std::isfinite(fly_max_center_distance_) ||
        !std::isfinite(car_min_center_distance_) ||
        fly_min_center_distance_ <= 0.0 ||
        fly_max_center_distance_ < fly_min_center_distance_ ||
        car_min_center_distance_ <= fly_max_center_distance_) {
        RCLCPP_WARN(
            this->get_logger(),
            "飞行器/车辆的聚类中心距离阈值非法，回退到0.10m、0.20m和0.25m");
        fly_min_center_distance_ = 0.10;
        fly_max_center_distance_ = 0.20;
        car_min_center_distance_ = 0.25;
    }

    RCLCPP_INFO(
        this->get_logger(),
        "聚类三分区配置: 近端=%.3fm/%d/%d 中间=%.3fm/%d/%d "
        "远端=%.3fm/%d/%d 分界轴=%s 近中=%.3fm 中远=%.3fm 近端位于%s方向 "
        "飞行器检验=%s 半径[%.3f, %.3f]m 车辆半径>=%.3fm",
        near_cluster_params_.tolerance, near_cluster_params_.min_size,
        near_cluster_params_.max_size, middle_cluster_params_.tolerance,
        middle_cluster_params_.min_size, middle_cluster_params_.max_size,
        far_cluster_params_.tolerance, far_cluster_params_.min_size,
        far_cluster_params_.max_size, region_split_axis_.c_str(),
        near_middle_split_position_, middle_far_split_position_,
        near_region_positive_ ? "正" : "负",
        enable_fly_check_ ? "开" : "关",
        fly_min_center_distance_, fly_max_center_distance_,
        car_min_center_distance_);

    // 队列深度1：聚类约100ms时丢掉积压旧帧，始终处理最新动态点，减小位置滞后。
    sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        "/livox/lidar_dynamic", rclcpp::QoS(1),
        std::bind(&Cluster::callback, this, std::placeholders::_1));
    pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
        "/livox/lidar_cluster", 10);
    fly_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
        "/livox/lidar_fly_cluster", 10);
}

void Cluster::callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    clusterAndPublish(msg);
}

ClusterRegion Cluster::GetClusterRegion(
    const pcl::PointXYZ& point) const
{
    const double coordinate =
        region_split_axis_ == "x" ? point.x : point.y;
    if (near_region_positive_) {
        if (coordinate >= near_middle_split_position_) {
            return ClusterRegion::Near;
        }
        if (coordinate >= middle_far_split_position_) {
            return ClusterRegion::Middle;
        }
        return ClusterRegion::Far;
    }
    if (coordinate <= near_middle_split_position_) {
        return ClusterRegion::Near;
    }
    if (coordinate <= middle_far_split_position_) {
        return ClusterRegion::Middle;
    }
    return ClusterRegion::Far;
}

void Cluster::AppendClusterCenters(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    const ClusterParameters& params,
    pcl::PointCloud<pcl::PointXYZ>& car_cloud,
    pcl::PointCloud<pcl::PointXYZ>& fly_cloud) const
{
    if (cloud->empty()) {
        return;
    }

    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(
        new pcl::search::KdTree<pcl::PointXYZ>);
    tree->setInputCloud(cloud);

    pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
    ec.setClusterTolerance(params.tolerance);
    ec.setMinClusterSize(params.min_size);
    ec.setMaxClusterSize(params.max_size);
    ec.setSearchMethod(tree);
    ec.setInputCloud(cloud);
    std::vector<pcl::PointIndices> cluster_indices;
    ec.extract(cluster_indices);

    const double fly_min_radius_sq =
        fly_min_center_distance_ * fly_min_center_distance_;
    const double fly_max_radius_sq =
        fly_max_center_distance_ * fly_max_center_distance_;
    const double car_radius_sq =
        car_min_center_distance_ * car_min_center_distance_;
    for (const auto& indices : cluster_indices) {
        pcl::PointXYZ center{};
        for (const int point_index : indices.indices) {
            const auto& point = cloud->points[point_index];
            center.x += point.x;
            center.y += point.y;
            center.z += point.z;
        }
        const float point_count =
            static_cast<float>(indices.indices.size());
        center.x /= point_count;
        center.y /= point_count;
        center.z /= point_count;

        double max_distance_sq = 0.0;
        for (const int point_index : indices.indices) {
            const auto& point = cloud->points[point_index];
            const double dx = point.x - center.x;
            const double dy = point.y - center.y;
            const double dz = point.z - center.z;
            max_distance_sq = std::max(
                max_distance_sq, dx * dx + dy * dy + dz * dz);
        }
        if (enable_fly_check_ &&
            max_distance_sq >= fly_min_radius_sq &&
            max_distance_sq <= fly_max_radius_sq) {
            fly_cloud.points.push_back(center);
        } else if (max_distance_sq >= car_radius_sq) {
            car_cloud.points.push_back(center);
        }
    }
}

void Cluster::clusterAndPublish(
    const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    std::chrono::steady_clock::time_point t1 =
        std::chrono::steady_clock::now();
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(
        new pcl::PointCloud<pcl::PointXYZ>);

    pcl::fromROSMsg(*msg, *cloud);
    if (cloud->empty()) {
        return;
    }
    // 临时 0.1m 体素，减轻平面地图下聚类耗时；上真实地图后可再去掉。
    pcl::PointCloud<pcl::PointXYZ>::Ptr downsampled(
        new pcl::PointCloud<pcl::PointXYZ>);
    pcl::VoxelGrid<pcl::PointXYZ> voxel;
    voxel.setInputCloud(cloud);
    voxel.setLeafSize(0.1f, 0.1f, 0.1f);
    voxel.filter(*downsampled);
    cloud = downsampled;
    if (cloud->empty()) {
        return;
    }
    pcl::PointCloud<pcl::PointXYZ>::Ptr near_cloud(
        new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr middle_cloud(
        new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr far_cloud(
        new pcl::PointCloud<pcl::PointXYZ>);
    near_cloud->reserve(cloud->size());
    middle_cloud->reserve(cloud->size());
    far_cloud->reserve(cloud->size());
    for (const auto& point : *cloud) {
        switch (GetClusterRegion(point)) {
        case ClusterRegion::Near:
            near_cloud->push_back(point);
            break;
        case ClusterRegion::Middle:
            middle_cloud->push_back(point);
            break;
        case ClusterRegion::Far:
            far_cloud->push_back(point);
            break;
        }
    }

    pcl::PointCloud<pcl::PointXYZ> car_cloud;
    pcl::PointCloud<pcl::PointXYZ> fly_cloud;
    AppendClusterCenters(
        near_cloud, near_cluster_params_, car_cloud, fly_cloud);
    AppendClusterCenters(
        middle_cloud, middle_cluster_params_, car_cloud, fly_cloud);
    AppendClusterCenters(
        far_cloud, far_cluster_params_, car_cloud, fly_cloud);
    sensor_msgs::msg::PointCloud2 output;
    pcl::toROSMsg(car_cloud, output);
    output.header.frame_id = "rm_frame";
    output.header.stamp = msg->header.stamp;
    pub_->publish(output);
    pcl::toROSMsg(fly_cloud, output);
    output.header.frame_id = "rm_frame";
    output.header.stamp = msg->header.stamp;
    fly_pub_->publish(output);
    std::chrono::steady_clock::time_point t2 =
        std::chrono::steady_clock::now();
    RCLCPP_INFO(
        this->get_logger(), "Cluster callback time: %f",
        std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1)
                .count() /
            1000.0);
}
}  // namespace tdt_radar

RCLCPP_COMPONENTS_REGISTER_NODE(tdt_radar::Cluster)
