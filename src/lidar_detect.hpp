/*
Developer: Chunran Zheng <zhengcr@connect.hku.hk>

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#ifndef LIDAR_DETECT_HPP
#define LIDAR_DETECT_HPP
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <pcl/filters/voxel_grid.h>
#include <pcl/sample_consensus/sac_model_circle3d.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/passthrough.h>
#include <pcl/registration/transformation_estimation_svd.h>
#include <pcl/features/boundary.h>
#include <pcl/features/normal_3d.h>
#include <pcl/segmentation/extract_clusters.h>

#include <pcl/filters/extract_indices.h>
#include <pcl/io/ply_io.h>
#include "common_lib.h"

class LidarDetect
{
private:
    double x_min_, x_max_, y_min_, y_max_, z_min_, z_max_;
    double circle_radius_;
    rclcpp::Node::SharedPtr node_;
    std::string output_path_;

    // 存储中间结果的点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr plane_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr aligned_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr edge_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr center_z0_cloud_;

public:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr filtered_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr plane_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr aligned_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr edge_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_z0_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_pub_;

    LidarDetect(rclcpp::Node::SharedPtr node, Params &params)
        : node_(node),
          filtered_cloud_(new pcl::PointCloud<pcl::PointXYZ>),
          plane_cloud_(new pcl::PointCloud<pcl::PointXYZ>),
          aligned_cloud_(new pcl::PointCloud<pcl::PointXYZ>),
          edge_cloud_(new pcl::PointCloud<pcl::PointXYZ>),
          center_z0_cloud_(new pcl::PointCloud<pcl::PointXYZ>)
    {
        x_min_ = params.x_min;
        x_max_ = params.x_max;
        y_min_ = params.y_min;
        y_max_ = params.y_max;
        z_min_ = params.z_min;
        z_max_ = params.z_max;
        circle_radius_ = params.circle_radius;
        output_path_ = params.output_path + "/";

        filtered_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("filtered_cloud", 1);
        plane_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("plane_cloud", 1);
        aligned_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("aligned_cloud", 1);
        edge_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("edge_cloud", 1);
        center_z0_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_z0_cloud", 10);
        center_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_cloud", 10);
    }

    void detect_lidar(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, pcl::PointCloud<pcl::PointXYZ>::Ptr center_cloud)
    {
        // 1. X、Y、Z方向滤波
        filtered_cloud_->reserve(cloud->size());

        pcl::PassThrough<pcl::PointXYZ> pass_x;
        pass_x.setInputCloud(cloud);
        pass_x.setFilterFieldName("x");
        pass_x.setFilterLimits(x_min_, x_max_); // 设置X轴范围
        pass_x.filter(*filtered_cloud_);

        pcl::PassThrough<pcl::PointXYZ> pass_y;
        pass_y.setInputCloud(filtered_cloud_);
        pass_y.setFilterFieldName("y");
        pass_y.setFilterLimits(y_min_, y_max_); // 设置Y轴范围
        pass_y.filter(*filtered_cloud_);

        pcl::PassThrough<pcl::PointXYZ> pass_z;
        pass_z.setInputCloud(filtered_cloud_);
        pass_z.setFilterFieldName("z");
        pass_z.setFilterLimits(z_min_, z_max_); // 设置Z轴范围
        pass_z.filter(*filtered_cloud_);

        RCLCPP_INFO(node_->get_logger(), "Filtered cloud size: %ld", filtered_cloud_->size());

        pcl::VoxelGrid<pcl::PointXYZ> voxel_filter;
        voxel_filter.setInputCloud(filtered_cloud_);
        voxel_filter.setLeafSize(0.002f, 0.002f, 0.002f); // finer grid → denser plane → fewer false boundary pts
        voxel_filter.filter(*filtered_cloud_);
        RCLCPP_INFO(node_->get_logger(), "Filtered cloud size: %ld", filtered_cloud_->size());
        save2PLY(filtered_cloud_, output_path_ + "filtered_cloud.ply");
        // 2. 平面分割
        plane_cloud_->reserve(filtered_cloud_->size());

        pcl::ModelCoefficients::Ptr plane_coefficients(new pcl::ModelCoefficients);
        pcl::PointIndices::Ptr plane_inliers(new pcl::PointIndices);
        pcl::SACSegmentation<pcl::PointXYZ> plane_segmentation;
        plane_segmentation.setModelType(pcl::SACMODEL_PLANE);
        plane_segmentation.setMethodType(pcl::SAC_RANSAC);
        plane_segmentation.setDistanceThreshold(0.01); // 平面分割阈值
        plane_segmentation.setInputCloud(filtered_cloud_);
        plane_segmentation.segment(*plane_inliers, *plane_coefficients);

        pcl::ExtractIndices<pcl::PointXYZ> extract;
        extract.setInputCloud(filtered_cloud_);
        extract.setIndices(plane_inliers);
        extract.filter(*plane_cloud_);
        RCLCPP_INFO(node_->get_logger(), "Plane cloud size: %ld", plane_cloud_->size());

        // 2b. 从平面点中取最大连通簇 → 剔除背景墙/地面等共面杂点
        {
            pcl::search::KdTree<pcl::PointXYZ>::Ptr tree_p(new pcl::search::KdTree<pcl::PointXYZ>);
            tree_p->setInputCloud(plane_cloud_);
            std::vector<pcl::PointIndices> plane_clusters;
            pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec_p;
            ec_p.setClusterTolerance(0.03);
            ec_p.setMinClusterSize(50);
            ec_p.setMaxClusterSize(500000);
            ec_p.setSearchMethod(tree_p);
            ec_p.setInputCloud(plane_cloud_);
            ec_p.extract(plane_clusters);
            if (!plane_clusters.empty())
            {
                auto best = std::max_element(plane_clusters.begin(), plane_clusters.end(),
                    [](const pcl::PointIndices &a, const pcl::PointIndices &b){
                        return a.indices.size() < b.indices.size(); });
                pcl::PointCloud<pcl::PointXYZ>::Ptr board_only(new pcl::PointCloud<pcl::PointXYZ>);
                pcl::ExtractIndices<pcl::PointXYZ> ex2;
                ex2.setInputCloud(plane_cloud_);
                ex2.setIndices(std::make_shared<pcl::PointIndices>(*best));
                ex2.filter(*board_only);
                *plane_cloud_ = *board_only;
                RCLCPP_INFO(node_->get_logger(), "Board-only cloud size (largest cluster): %ld", plane_cloud_->size());
            }
        }
        save2PLY(plane_cloud_, output_path_ + "plane_cloud.ply");
        // 3. 平面点云对齐
        aligned_cloud_->reserve(plane_cloud_->size());

        Eigen::Vector3d normal(plane_coefficients->values[0],
                               plane_coefficients->values[1],
                               plane_coefficients->values[2]);
        normal.normalize();
        Eigen::Vector3d z_axis(0, 0, 1);

        Eigen::Vector3d axis = normal.cross(z_axis);
        double angle = acos(normal.dot(z_axis));

        Eigen::AngleAxisd rotation(angle, axis);
        Eigen::Matrix3d R = rotation.toRotationMatrix();

        // 应用旋转矩阵，将平面对齐到 Z=0 平面
        float average_z = 0.0;
        int cnt = 0;
        for (const auto &pt : *plane_cloud_)
        {
            Eigen::Vector3d point(pt.x, pt.y, pt.z);
            Eigen::Vector3d aligned_point = R * point;
            aligned_cloud_->push_back(pcl::PointXYZ(aligned_point.x(), aligned_point.y(), 0.0));
            average_z += aligned_point.z();
            cnt++;
        }
        average_z /= cnt;
        save2PLY(aligned_cloud_, output_path_ + "aligned_cloud.ply");
        // 4. 提取边缘点
        edge_cloud_->reserve(aligned_cloud_->size());

        pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> normal_estimator;
        pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
        normal_estimator.setInputCloud(aligned_cloud_);
        normal_estimator.setRadiusSearch(0.015);
        normal_estimator.compute(*normals);

        pcl::PointCloud<pcl::Boundary> boundaries;
        pcl::BoundaryEstimation<pcl::PointXYZ, pcl::Normal, pcl::Boundary> boundary_estimator;
        boundary_estimator.setInputCloud(aligned_cloud_);
        boundary_estimator.setInputNormals(normals);
        boundary_estimator.setRadiusSearch(0.015);
        boundary_estimator.setAngleThreshold(M_PI / 4);
        boundary_estimator.compute(boundaries);

        // 只保留离板面包围盒边缘足够远的边缘点（去除板子本身的外边缘）
        float ax_min = std::numeric_limits<float>::max(), ax_max = -ax_min;
        float ay_min = ax_min, ay_max = -ax_min;
        for (const auto &pt : *aligned_cloud_)
        {
            ax_min = std::min(ax_min, pt.x); ax_max = std::max(ax_max, pt.x);
            ay_min = std::min(ay_min, pt.y); ay_max = std::max(ay_max, pt.y);
        }
        const float trim = static_cast<float>(circle_radius_) * 0.4f;

        for (size_t i = 0; i < aligned_cloud_->size(); ++i)
        {
            if (boundaries.points[i].boundary_point > 0)
            {
                const auto &pt = aligned_cloud_->points[i];
                if (pt.x < ax_min + trim || pt.x > ax_max - trim ||
                    pt.y < ay_min + trim || pt.y > ay_max - trim)
                    continue;
                edge_cloud_->push_back(pt);
            }
        }
        RCLCPP_INFO(node_->get_logger(), "Edge points after trim: %ld", edge_cloud_->size());
        save2PLY(edge_cloud_, output_path_ + "edge_cloud.ply");
        // 5. 对边缘点进行聚类
        if (edge_cloud_->empty())
        {
            RCLCPP_WARN(node_->get_logger(), "No edge points found after trimming.");
            return;
        }

        pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
        tree->setInputCloud(edge_cloud_);

        std::vector<pcl::PointIndices> cluster_indices;
        pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
        ec.setClusterTolerance(0.012);
        ec.setMinClusterSize(10);
        ec.setMaxClusterSize(2000);
        ec.setSearchMethod(tree);
        ec.setInputCloud(edge_cloud_);
        ec.extract(cluster_indices);

        RCLCPP_INFO(node_->get_logger(), "Edge clusters: %ld", cluster_indices.size());

        // 6. 对每个聚类进行圆拟合，收集所有候选，最终取 error 最小的 4 个
        Eigen::Matrix3d R_inv = R.inverse();

        struct CircleCandidate {
            double error;
            pcl::PointXYZ center_z0;
            pcl::PointXYZ center_orig;
        };
        std::vector<CircleCandidate> candidates;

        for (size_t i = 0; i < cluster_indices.size(); ++i)
        {
            pcl::PointCloud<pcl::PointXYZ>::Ptr cluster(new pcl::PointCloud<pcl::PointXYZ>);
            for (const auto &idx : cluster_indices[i].indices)
                cluster->push_back(edge_cloud_->points[idx]);

            pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
            pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
            pcl::SACSegmentation<pcl::PointXYZ> seg;
            seg.setOptimizeCoefficients(true);
            seg.setModelType(pcl::SACMODEL_CIRCLE2D);
            seg.setMethodType(pcl::SAC_RANSAC);
            seg.setDistanceThreshold(0.005);
            seg.setMaxIterations(1000);
            seg.setRadiusLimits(circle_radius_ * 0.7, circle_radius_ * 1.3);
            seg.setInputCloud(cluster);
            seg.segment(*inliers, *coefficients);

            if (inliers->indices.empty()) continue;

            double error = 0.0;
            for (const auto &idx : inliers->indices)
            {
                double dx = cluster->points[idx].x - coefficients->values[0];
                double dy = cluster->points[idx].y - coefficients->values[1];
                error += std::abs(std::sqrt(dx*dx + dy*dy) - circle_radius_);
            }
            error /= inliers->indices.size();

            RCLCPP_INFO(node_->get_logger(),
                "Cluster %ld: %ld pts, inliers %ld, radius %.4f, error %.4f",
                i, cluster->size(), inliers->indices.size(),
                coefficients->values[2], error);

            if (error < 0.015)
            {
                pcl::PointXYZ cp0;
                cp0.x = coefficients->values[0];
                cp0.y = coefficients->values[1];
                cp0.z = 0.0;

                Eigen::Vector3d orig = R_inv * Eigen::Vector3d(cp0.x, cp0.y, average_z);
                pcl::PointXYZ cp;
                cp.x = orig.x(); cp.y = orig.y(); cp.z = orig.z();

                candidates.push_back({error, cp0, cp});
            }
        }

        // 按 error 升序，取最好的 4 个
        std::sort(candidates.begin(), candidates.end(),
                  [](const CircleCandidate &a, const CircleCandidate &b){ return a.error < b.error; });

        size_t n_keep = std::min(candidates.size(), size_t(4));
        RCLCPP_INFO(node_->get_logger(),
            "Circle candidates: %ld, keeping best %ld", candidates.size(), n_keep);

        center_z0_cloud_->reserve(4);
        for (size_t i = 0; i < n_keep; ++i)
        {
            center_z0_cloud_->push_back(candidates[i].center_z0);
            center_cloud->points.push_back(candidates[i].center_orig);
        }
    }

    // 获取中间结果的点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr getFilteredCloud() const { return filtered_cloud_; }
    pcl::PointCloud<pcl::PointXYZ>::Ptr getPlaneCloud() const { return plane_cloud_; }
    pcl::PointCloud<pcl::PointXYZ>::Ptr getAlignedCloud() const { return aligned_cloud_; }
    pcl::PointCloud<pcl::PointXYZ>::Ptr getEdgeCloud() const { return edge_cloud_; }
    pcl::PointCloud<pcl::PointXYZ>::Ptr getCenterZ0Cloud() const { return center_z0_cloud_; }
};

typedef std::shared_ptr<LidarDetect> LidarDetectPtr;

#endif