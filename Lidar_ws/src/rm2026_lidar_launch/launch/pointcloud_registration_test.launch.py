import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg_share = get_package_share_directory("rm2026_lidar_launch")
    pipeline_launch = os.path.join(pkg_share, "launch", "lidar_pipeline.launch.py")

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=os.path.join(pkg_share, "config", "params_registration_test.yaml"),
        description="配准测试全流程参数（定位、动态点云、聚类）",
    )
    launch_rviz_arg = DeclareLaunchArgument(
        "launch_rviz",
        default_value="true",
        description="是否启动 RViz",
    )

    pipeline = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(pipeline_launch),
        launch_arguments={
            "params_file": LaunchConfiguration("params_file"),
            "start_livox": "true",
            "start_downstream": "true",
            "launch_rviz": LaunchConfiguration("launch_rviz"),
        }.items(),
    )

    return LaunchDescription(
        [
            params_file_arg,
            launch_rviz_arg,
            pipeline,
        ]
    )
