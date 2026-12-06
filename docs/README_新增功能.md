# 新增功能与启动命令

这份说明只补充当前工作区相对原版新增的用法。原有总览仍以 `README.md` 为准。

命令默认在仓库根目录执行。先按本机方式 source ROS2 Humble，雷达相关命令再进入下面的环境：

```bash
source ../livox_ros_driver2/install/setup.bash
source Lidar_ws/install/setup.bash
```

雷达工作空间有改动时先构建一次：

```bash
source ../livox_ros_driver2/install/setup.bash
cd Lidar_ws
./build.sh
cd ..
```

## 新增了什么

- 外参位姿页面。主程序启动后打开 http://127.0.0.1:8770/ ，显示场地矩形、相机箭头、R、t 和投影残差。标定窗口关掉并且求解成功后就会更新，不必先点「启动雷达站」。残差达到 `Main_ws/config/params.yaml` 里的 `debug.extrinsics_pose_viewer.residual_warn_px`（当前 30 px）时页面报警。没有新的 PnP 残差时显示「无残差」。
- HAP 驱动改为依赖仓库同级目录 `../livox_ros_driver2`。本包的 `livox_hap.launch.py` 启动其中的 `livox_ros_driver2_node`，网口配置在 `Lidar_ws/src/rm2026_lidar_launch/config/hap_config.json`。
- 雷达管线可以只开定位、不启动 `dynamic_cloud` 和 `cluster`。配准范围、调试点云和 TF 发布可在定位参数里开关。新增话题 `/livox/lidar_filtered` 和 `/livox/lidar_map_filtered`。
- 点云配准测试 launch 和脚本，使用 `params_registration_test.yaml`。
- 海康相机像素格式改为 BayerGB8，内参与 `device.yaml`、`params.yaml` 中的 5472×3648 相机一致。主程序会对每辆检出的车在终端打印底边中心的场地投影。

## 各部分怎么启动

### 相机主程序和雷达一起启动

```bash
./start_fusion.sh
```

可选环境变量：

```bash
CONDA_ENV=cud128 LAUNCH_RVIZ=false LIVOX_WS_DIR=../livox_ros_driver2 ./start_fusion.sh
```

主程序起来后，外参页面地址是 http://127.0.0.1:8770/ 。不要再单独运行下面的外参页面脚本，否则会抢同一个端口。

### 只启动相机主程序

```bash
cd Main_ws
conda activate cud128
bash run_scripts/run.sh
```

外参页面同样由主程序打开。没有雷达时，页面仍可用配置里的默认 R、t 显示场地和相机箭头。

### 只查看外参页面

不启动相机和雷达，只读 `params.yaml` 里的默认外参。顶栏保持「无残差」。

```bash
cd Main_ws
python3 tools/extrinsics_pose_viewer.py
```

浏览器打开 http://127.0.0.1:8770/ 。Ctrl+C 结束。

### 完整雷达管线

包含 HAP、定位、动态点云、聚类，以及配置里是否打开 RViz。

```bash
ros2 launch rm2026_lidar_launch lidar_pipeline.launch.py
```

不打开 RViz：

```bash
ros2 launch rm2026_lidar_launch lidar_pipeline.launch.py launch_rviz:=false
```

只保留定位和 HAP，不启动后级动态点云与聚类：

```bash
ros2 launch rm2026_lidar_launch lidar_pipeline.launch.py start_downstream:=false
```

### 只启动 HAP

发布 `/livox/lidar`，坐标系 `livox_frame`。

```bash
ros2 launch rm2026_lidar_launch livox_hap.launch.py
```

### 点云配准测试

用测试参数启动整条雷达管线：

```bash
ros2 launch rm2026_lidar_launch pointcloud_registration_test.launch.py
```

不接真实雷达、用场地点云回灌来核对定位外参时，先只开定位，再跑测试节点：

```bash
ros2 launch rm2026_lidar_launch lidar_pipeline.launch.py start_livox:=false start_downstream:=false
ros2 run rm2026_lidar_launch pointcloud_registration_test.py
```

### 录制点云和屏幕

```bash
./record.sh
```

默认把 Livox rosbag 和整屏录像写到 `recorder/时间戳/`。Ctrl+C 停止。
