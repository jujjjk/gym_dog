# URDF4 Graceful `model_2400` + V3 方向修正 + 新版 50 μs 双板 SPI 通信实机部署说明

## 1. 部署栈与模型冻结信息

本部署包将**永久冻结的 `model_2400`（纯本体 MLP 900→12）+ V3 方向/航向修正模块**完整接入最新实机通信与起立控制栈：

| 组件 | 版本 / 关键特性 |
|---|---|
| 底层通信栈 | **新版双板并行 SPI (`zhenji/jetson_motor_service/closed_loop/`)**：`gap_us=50`、双板 `ThreadPoolExecutor(2)` 并行 `PREPARE/COMMIT/confirm/sample`、`SpiProcess` 隔离、`SUBMIT_RESERVE_US=8000`、`apply_us-18ms` 唤醒、`deadline=apply-300us`、3 连跳匹配 105 ms STM32 看门狗、1 s 时钟锁 + 200 ms 对时、`ClockMapper` 离群点剔除、REPHASE 6.1 ms/10 ms、`os.nice(-10)` + CPU 绑核 `{1,2}` |
| 自主起立状态机 | **四阶段自主起立**：`STAND_PREP`（零水平滑移背展蓄力）→ `STAND_RISE`（垂直蹬起）→ `STAND_HOLD`（`kp=55, kd=2.8` 保姿待命）→ `~/start_policy` 热切 `POLICY`（15 帧平滑切回 `kp=40, kd=1.0`） |
| 推理隔离 | **`_BlindInferenceProcess` 独立 OS 子进程**（高核绑核 + 单线程 ORT CPU），彻底消除 50 Hz SPI 与 ONNX 之间的 Python GIL 争抢 |
| 冻结步态策略 | `urdf4_graceful_20261213_run2/model_2400` (`model_id: urdf4_blind_2400_9d3f4e52e29c`) |
| ONNX SHA-256 | `9d3f4e52e29c57e4df434ca63d44543d2790a9f0ac830d9a4208133eb3d0d11b` |
| 方向修正 | **V3 纯本体外围修正**（左右独立前馈补偿 + 三轴 IMU 投影航向保持 `bias_adapt_enabled=false`）；`direction_corrector:=off` 可一键完全旁路恢复原始 `model_2400` |
| 手柄遥控 | `mydog_urdf4_lzc2_teleop`（直读 Xbox 360 XInput/libusb，支持死人开关、LB+A 起立、START 切策略、B/BACK 急停） |

## 2. 打包内容与拷贝到 Jetson

完整覆盖包位于 `nszb`：
`/home/nszb/gym-lzc2-deploy.8B2wFc/artifacts/urdf4_graceful_2400_deploy/urdf4_graceful_2400_jetson_overlay.tar.gz`

该包同时包含 **`zhenji/jetson_motor_service/closed_loop/`（新版 SPI 通信栈）** 与 **`zhenji/mydog_ros2_ws/src/mydog_policy/`（新版节点、起立、手柄、冻结 `model_2400` 与 V3 配置）**。在 Jetson 仓库根目录解压并编译：

```bash
tar -xzf urdf4_graceful_2400_jetson_overlay.tar.gz -C <JETSON_REPO_ROOT>
cd <JETSON_REPO_ROOT>/zhenji/mydog_ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select mydog_policy --symlink-install
```

## 3. 实机上电启动流程（保守限幅 `motion_profile.real_rs01.json`）

1. **安全前提**：将狗子平趴于防滑地面（四腿自然收拢），确认急停开关在手边，确认 IMU 已静止校准零偏（`imu_gyro_bias_rad_s`）。
2. **启动主动运动节点（默认 `gap_us:=50`、`enable_motion:=false` 安全门控）**：
   ```bash
   source /opt/ros/humble/setup.bash
   source <JETSON_REPO_ROOT>/zhenji/mydog_ros2_ws/install/setup.bash
   ros2 launch mydog_policy urdf4_graceful_2400.launch.py enable_motion:=true
   ```
   - 节点自动完成 `STAND_PREP` → `STAND_RISE` → `STAND_HOLD`（`kp=55, kd=2.8`），站稳后打印：
     `URDF4 BLIND STAND_HOLD settled; publish ~/start_policy to enter ONNX policy.`
   - 默认 `command_timeout_action="zero"`，未发速度指令时原地零速保姿，不会超时误停机。
3. **热切入冻结 `model_2400` + V3 方向修正闭环**（或按手柄 `START`）：
   ```bash
   ros2 topic pub --once /mydog_urdf4_lzc2_motion/start_policy std_msgs/msg/Empty '{}'
   ```
   - 首拍保持起立增益，随后 15 帧线性切回 `kp=40, kd=1.0`，同时由独立子进程 50 Hz 驱动 `model_2400` + V3 方向修正。
4. **发送速度指令或使用手柄遥控**：
   ```bash
   # 手柄遥控（推荐）
   ros2 run mydog_policy mydog_urdf4_lzc2_teleop --profile <BUNDLE>/motion_profile.real_rs01.json
   # 或命令行测试低速直行
   ros2 topic pub -r 20 /mydog_urdf4_lzc2_motion/cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.25, y: 0.0, z: 0.0}, angular: {z: 0.0}}'
   ```
5. **随时软停机**：
   ```bash
   ros2 topic pub --once /mydog_urdf4_lzc2_motion/stop std_msgs/msg/Empty '{}'
   ```
6. **可选参数**：
   - 关闭 V3 方向修正对照原始 `model_2400`：`direction_corrector:=off`
   - 切换全速包络（测试稳妥后）：`profile:=<INSTALL_SHARE>/models/urdf4_graceful_2400/motion_profile.real_rs01_full.json`

## 4. `nszb` 离线复验命令

```bash
cd /home/nszb/gym-lzc2-deploy.8B2wFc
# 1) 全套 mydog_policy 单元测试（含四阶段自主起立 + 独立子进程 + V3 方向修正 + 手柄）
PYTHONPATH=zhenji/jetson_motor_service:zhenji/mydog_ros2_ws/src/mydog_policy:zhenji/mydog_ros2_ws/src/mydog_policy/test \
  /home/nszb/gym/unitree-rl/bin/python -m unittest \
  test_urdf4_lzc2_blind test_urdf4_lzc2_blind_standup test_urdf4_lzc2_control \
  test_urdf4_lzc2_direction test_urdf4_lzc2_estimator test_urdf4_lzc2_onnx \
  test_urdf4_lzc2_policy test_urdf4_lzc2_runtime test_urdf4_lzc2_standup -v
PYTHONPATH=zhenji/jetson_motor_service:zhenji/mydog_ros2_ws/src/mydog_policy \
  python3 -m pytest -v zhenji/mydog_ros2_ws/src/mydog_policy/test/test_urdf4_lzc2_teleop.py

# 2) 生产类 BlindControl（含趴地自主起立 + 独立子进程 + V3 15s/9s/3s 全向）MuJoCo 闭环核验
/home/nszb/gym/unitree-rl/bin/python \
  zhenji/mydog_ros2_ws/src/mydog_policy/tools/verify_urdf4_graceful_2400_deploy.py
```
