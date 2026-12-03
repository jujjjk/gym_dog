# URDF4 横移模型接入 LZC2 LIVE

本包包含第 250 次更新模型的冻结 TorchScript 导出、离线回放和 LZC2 真机只读诊断。默认运行模型核验。当前真机运动入口关闭，开放条件见[实机信号](URDF4_LZC2_SIGNALS.md)。

## 安装到 Jetson

机器人停止且有机械支撑时，由操作员从 Git 仓库检出验收过的部署提交。先检查原副本 `git status --short`，在独立副本检出明确的部署提交并记录原在线版本、模型和 A/B 固件的来源。将该副本的 `zhenji/` 整体同步到 Jetson 的本地路径，保留线上工作空间与服务设置。

Jetson 使用已有 ROS 2 Humble 和与实际 JetPack 版本匹配的 ARM64 PyTorch。选择包含系统 ROS 依赖的 Python 环境，确认 `torch`、`numpy`、`rclpy` 可用。需要现场只读诊断时，同一个环境还应可导入 `spidev` 与已有的 `YbImuLib`。使用 [NVIDIA PyTorch 兼容表](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)选择 wheel，安装步骤见 [NVIDIA Jetson 安装指南](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)。

```bash
deploy_commit='填入已验收的部署提交 SHA'
deploy_checkout="$HOME/gym_dog-urdf4-lzc2"
git fetch origin
git show --no-patch "$deploy_commit"
git worktree add --detach "$deploy_checkout" "$deploy_commit"

source /opt/ros/humble/setup.bash
cd "$deploy_checkout/zhenji/mydog_ros2_ws"
python3 -c 'import numpy, rclpy, torch; print(torch.__version__)'
python3 -m colcon build --packages-select mydog_policy
source install/setup.bash
ros2 launch mydog_policy urdf4_lzc2.launch.py
```

使用同一个 Python 环境构建和运行。通过 `ros2 launch mydog_policy urdf4_lzc2.launch.py --show-args` 查看启动参数。

## 影子回放

```bash
capture="$deploy_checkout/zhenji/mydog_ros2_ws/src/mydog_policy/test/data/urdf4_lzc2_flat_omni.npz"
ros2 launch mydog_policy urdf4_lzc2.launch.py \
  mode:=shadow_replay capture:="$capture" report:="$HOME/urdf4-shadow.json"
```

此模式核对历史、模型输出和策略坐标中的目标角。回放依赖含完整路径控制器状态的录制文件。真实对时定位、时序预算和电机角度尚待分别确定。[回放工具和验证](URDF4_LZC2_VALIDATION.md)

## 真机只读诊断

现场先看 SPI 所有权。旧 `lingzu-motor.service` 和 `lzc2-monitor.service` 可能安装为系统或用户服务。由操作员在安全停机后释放两条 SPI 的占用，本入口复用已有共享锁。双板应处于 `DISARMED`，且没有未关闭的 LIVE 会话或网页驱动掩码。链路报文损坏可能使固件锁存故障。若诊断报故障，按现场已有急停和人工恢复流程处理。

```bash
systemctl status lingzu-motor.service lzc2-monitor.service
systemctl --user status lingzu-motor.service lzc2-monitor.service
export PYTHONPATH="$deploy_checkout/zhenji/jetson_motor_service${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import spidev, YbImuLib; import closed_loop.urdf4_readonly'
ros2 launch mydog_policy urdf4_lzc2.launch.py mode:=read_only samples:=10 \
  imu_device:=/dev/myimu report:="$HOME/urdf4-readonly.json"
```

入口只读取 `HELLO`、`STATUS`、`MOTOR`、`DIAG` 与 `HOLD_DIAG`，同时被动监听 IMU。固件兼容要求双板 LZC2 v2 LIVE、能力字 `0x01fe`，对应 `zhenji_dog` 的 `651fec3`。能力字相同的板也应现场核对镜像版本。若驱动未主动发布，停机状态的电机反馈可能为空。`valid_reads_by_motor` 统计有效缓存查询轮数，`distinct_valid_reports_by_motor` 统计不同的电机反馈帧。`feedback_ready` 表示每轮缓存有效，更新频率需单独实测。报告的 MCU 时间为各板本地时刻，`clock_synchronized_by_reader` 记录是否建立了共同时间基准。

## 回滚

在停机条件下退出本入口。核对前一部署的源码、服务、模型和固件版本，按原运行记录恢复前一工作空间和当时使用的通信服务。诊断程序没有安装服务或改写固件。现场若需要停止已使能的驱动，使用操作员已经验证的独立急停流程。LZC2 的 FAULT_HOLD 请求不等于故障已失能，CAN TX 也不等于电机已经应用目标。
