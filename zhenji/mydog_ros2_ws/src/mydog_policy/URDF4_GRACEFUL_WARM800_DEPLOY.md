# URDF4 Graceful Warm 800（Real-ID 真机对齐版）部署说明

- **模型标识**：`urdf4_blind_800_fe16c3f48da6`
- **ONNX SHA-256**：`fe16c3f48da693c023c6c3931fbf266e7ed674d2bfc72a64610ca8f8cd6eb954`
- **训练来源**：`logs/urdf4_graceful_real_id_20261217_warm2400/model_800.pt`（基于 2026-12-17 四组 50 Hz 真机双 SPI 日志辨识动力学对齐）
- **结构与契约**：纯 7 算子 MLP（`900 -> 512 -> 256 -> 128 -> 12`，`urdf4_blind_v1`），限速 `{hip: 4.0, thigh: 6.0, calf: 8.5} rad/s`，力矩限幅 `14.0 Nm`。
- **方向修正与零偏标定**：
  - 已针对 Warm 800 在 `real_id` 下重标专属 V3 前馈表与三轴 IMU 投影航向锁；
  - 新增 **`STAND_HOLD` 静止期自动陀螺仪 Z 零偏标定**（至少 10 拍静止中位数，切入 `POLICY` 时自动传入 `DirectionCorrector` 并打印实测零偏值与 `model_id`）。
- **与现役 `urdf4_graceful_2400` 共存**：完全独立资源目录，支持通过 `urdf4-use-model` 一键切换手柄 `LB+A` 默认模型。

## 文件清单
- `mydog_policy/urdf4_lzc2_blind.py`（含 `STAND_HOLD` 静止零偏自动标定与 `model_id` 启动日志）
- `resource/urdf4_graceful_warm800/student.onnx`
- `resource/urdf4_graceful_warm800/model_contract.json`
- `resource/urdf4_graceful_warm800/direction_corrector.json`
- `resource/urdf4_graceful_warm800/motion_profile.real_rs01.json`（保守限速：`vx [-0.35, 0.60], vy ±0.25, wz ±0.60`，推荐首跑）
- `resource/urdf4_graceful_warm800/motion_profile.real_rs01_full.json`（全速域：`vx [-0.50, 0.80], vy ±0.35, wz ±1.00`）
- `launch/urdf4_graceful_warm800.launch.py`
- `tools/verify_urdf4_graceful_warm800_deploy.py`

## Jetson 快捷命令（`install_on_jetson.sh` 自动生成，纯离线可用）
- 自主起立待命（保守限速）：`urdf4-warm800-stand`
- 自主起立待命（全速域）：`urdf4-warm800-stand-full`
- 进入 ONNX 策略行走（ROS2 Topic `~/start_policy`）：`urdf4-warm800-start`（或手柄按 **`START`**）
- 切换手柄 `LB+A`（`~/bin/urdf4-run`）绑定模型：`urdf4-use-model warm800` / `urdf4-use-model warm800-full` / `urdf4-use-model 2400`
- 运动结束安全回零：手柄 **`LB + X`** 或 `urdf4-return-zero`
