# URDF4 横移模型接入 LZC2 LIVE

正式 Sim2Real 入口 `policy` 运行第 250 次更新的全向 ONNX 模型，以 50 Hz 控制全部 12 个电机。每帧 12 个位置目标映射到 A/B 两板，每板六个。`joint` 供直接下发 12 路位置，`jog` 供单电机标定。各模式使用同一 LZC2 LIVE 双板链路。

## 安装到 Jetson

机器人停止且有机械支撑时，由操作员从 Git 仓库检出验收过的部署提交。先检查原副本 `git status --short`，在独立副本检出明确的部署提交并记录原在线版本、模型和 A/B 固件的来源。将该副本的 `zhenji/` 整体同步到 Jetson 的本地路径，保留线上工作空间与服务设置。

Jetson 使用已有 ROS 2 Humble。`policy` 使用 `numpy`、`rclpy`、`spidev`、`YbImuLib` 和 `onnxruntime`，正式策略推理运行在 `CPUExecutionProvider`。路径、步态相位和观测历史仍使用与实际 JetPack 版本匹配的 PyTorch。CPython 3.10 可使用 [ONNX Runtime 1.20.1 官方 ARM64 wheel](https://pypi.org/project/onnxruntime/1.20.1/#files)。按 [NVIDIA PyTorch 兼容表](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)选择 PyTorch wheel。

```bash
deploy_commit='填入已验收的部署提交 SHA'
deploy_checkout="$HOME/gym_dog-urdf4-lzc2"
git fetch origin
git show --no-patch "$deploy_commit"
git worktree add --detach "$deploy_checkout" "$deploy_commit"

source /opt/ros/humble/setup.bash
cd "$deploy_checkout/zhenji/mydog_ros2_ws"
python3 -c 'import numpy, rclpy, spidev'
python3 -m pip install 'onnxruntime==1.20.1'
python3 -c 'import onnxruntime, torch, YbImuLib; print(onnxruntime.get_available_providers())'
python3 -m colcon build --packages-select mydog_policy
source install/setup.bash
export PYTHONPATH="$deploy_checkout/zhenji/jetson_motor_service${PYTHONPATH:+:$PYTHONPATH}"
```

使用同一个 Python 环境构建和运行。通过 `ros2 launch mydog_policy urdf4_lzc2_motion.launch.py --show-args` 查看主动入口参数。

## 全向 ONNX 模型启动

安装后的模型合同检查读取 `student.onnx`，核对权重身份与 1029→12 的接口。将实测关节标定和已验收的状态话题写入模板 `resource/urdf4_lzc2/motion_profile.example.json`，启动时先持续发送零速度并保持在初始姿态范围。字段说明见[实机信号](URDF4_LZC2_SIGNALS.md)。

```bash
ros2 launch mydog_policy urdf4_lzc2.launch.py mode:=check
profile="$HOME/urdf4-motion-profile.json"
ros2 launch mydog_policy urdf4_lzc2_motion.launch.py \
  enable_motion:=true mode:=policy profile:="$profile"
```

正式模式使能两板的 `0x3f` 掩码。每周期按最新对齐反馈推理一次，通过现有双分片 PREPARE、双 COMMIT 和 MCU 定时 CAN 下发。两板发送掩码与所选 12 颗电机的 TX 序号均匹配后推进动作历史。终止报告给出确认周期数、最后确认的两板掩码、最大主机控制耗时和最小主机 COMMIT 应答余量。该余量以主机收到提交应答的时间计算，板端调度时序仍需 NX 复测。

## 纯本体模型接口

仓库内第 4900 轮模型位于 `artifacts/urdf4_blind_4900/`，同目录保存训练配置和可续训检查点。在装好 Isaac Gym、MuJoCo 和 ONNX Runtime 的训练环境中，从仓库根目录运行以下命令即可同时播放两个平地仿真。

```bash
PYTHONPATH=unitree_rl_gym:rsl_rl:mujoko/urdf4_amp python tools/urdf4_amp/play_blind_4900.py
```

主动入口的 `mode:=blind` 使用 `model_dir` 指向外部导出目录，读取同目录的 `student.onnx` 与 `model_contract.json`。模型合同为 `urdf4_blind_v1`，图输入 `public_obs[1,900]`，输出 `action[1,12]`。模型文件与合同需来自同一次导出。可在装好部署包且已配置上述 `PYTHONPATH` 的终端离线检查导出目录，无需接入电机。

```bash
python3 -c 'from mydog_policy.urdf4_lzc2_blind import BlindOnnxPolicy; import sys; print(BlindOnnxPolicy(sys.argv[1]).contract["model_id"])' "$model_dir"
```

在标定文件中填入该导出的 `model_id`，沿用 12 路零位、方向、限位、IMU 安装旋转与偏置、零速启动姿态以及倾角保护。纯本体模式只订阅 `~/cmd_vel` 和 `~/stop`，可省略 `policy.state_topic`、`policy.state_skew_ms` 和 `policy.rough`。零速起步时依然核对标定站姿，低姿起立仅在仿真验证。

每个周期按时间对齐的 IMU 和关节反馈、速度指令及上一拍已确认动作构成 45 维观测。最新帧放在最前，第一帧复制 20 次。双板确认后推进历史、动作和限速器状态。通信异常时执行现有 LIVE 保护逻辑。机上的推理路径只使用 NumPy 和 ONNX Runtime。

## 无标定时直接点动电机

从现有接线记录确认物理电机的板上 ID，释放旧服务占用的 SPI。双板使用 LZC2 LIVE `0x01fe` 固件并处于 `DISARMED`。将机器人支撑好，为所选关节留出点动空间。两个终端均需 source 同一个 ROS 环境与安装目录，并配置上述 `PYTHONPATH`。

```bash
# 终端 1，持续发布初始零位移，等待终端 2 显示 ARM。
ros2 run mydog_policy mydog_urdf4_lzc2_jog

# 终端 2，0x11 是示例，请换成现场要点动的电机 ID。
ros2 launch mydog_policy urdf4_lzc2_motion.launch.py \
  enable_motion:=true mode:=jog motor_id:=0x11
```

看到 `ARM` 后在终端 1 输入 `0.02`，所选电机相对初始真实位置走 `+0.02 rad`。输入 `-0.02` 反向，`0` 回初始位置，`q` 停机。该模式只使能所选 ID，目标最大相对行程 0.05 rad，使用台架的 0.003 rad 每周期步幅、Kp 3、Kd 0.15 和 1 N·m 配置上限。协议建链仍校验全部 12 路反馈。

## 12 路关节控制和全向策略

在部署包的 `resource/urdf4_lzc2/motion_profile.example.json` 填入这台机器实测的工作范围、反馈速度界限和增益。`joint` 模式使用原始电机角坐标，无需策略关节映射。驱动订阅私有 `~/joint_targets`，接收 `sensor_msgs/msg/JointState`，`name` 必须列全 12 个电机 ID（如 `0x11`），`position` 是对应的弧度位置。节点在配置的超时窗口内持续等新指令，进入控制后按测得位置和速率更新位置帧。

```bash
profile="$HOME/urdf4-motion-profile.json"
ros2 launch mydog_policy urdf4_lzc2_motion.launch.py \
  enable_motion:=true mode:=joint profile:="$profile"
```

全向速度命令通过私有 `~/cmd_vel` 的 `geometry_msgs/msg/Twist` 发布。节点根据实机反馈运行原路径、相位、横移纠偏和拖滑恢复公式，再运行 ONNX。

主动节点的私有话题前缀为 `/mydog_urdf4_lzc2_motion/`。发布 `std_msgs/msg/Empty` 到 `stop` 可显式停机。命令或反馈超时、板间确认不全时控制循环退出，对运行中的故障使用固件 FAULT_HOLD。人工停机请求与实际停机确认分别报告。旧会话退出后，在现场确认安全再运行 `python3 -m closed_loop.bench --mode recover --without-imu --output "$HOME/lzc2-recover-logs"`，该入口显式停止并核对双板恢复到 `DISARMED`，再重新启动驱动。

单板链路错误返回后仍会尝试向另一板发送保护。若共用 SPI 工作进程被 ioctl 卡住，后续板也可能收不到 STOP 或 HOLD，报告会保留未确认状态。此时使用现场独立急停，板端动作看门狗与 FAULT_HOLD 的实际效果须在有机械支撑时复核。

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
