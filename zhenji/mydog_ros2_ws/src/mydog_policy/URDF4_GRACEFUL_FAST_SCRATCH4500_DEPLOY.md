# URDF4 Graceful Fast Scratch 4500 真机部署指南

- **模型标识**：`urdf4_blind_4500_7a44b0af58df`（纯 MLP `[512, 256, 128, 12]`，900 维纯本体历史输入）
- **训练特性**：Real-ID 50 µs 双 SPI 辨识 + RS01 真实高速反电动势包络（`17 Nm / 33 rad/s`，含压降随机化）+ 速度自适应步频（`2.45 → 3.20 Hz`）+ 强去外八
- **共存策略**：与 `urdf4_graceful_warm800`、`urdf4_graceful_2400` 完全目录隔离，不覆盖、不清除原有 800/2400 代码与模型。

## 速度档位

| 配置 | 前进 (`vx`) | 后退 (`vx`) | 横移 (`vy`) | 转向 (`wz`) | 力矩上限 |
|---|---:|---:|---:|---:|---:|
| `motion_profile.real_rs01.json`（默认日常档） | `1.50 m/s` (`LB 0.75`) | `-0.60 m/s` | `±0.35 m/s` | `±1.20 rad/s` | `15.5 Nm` |
| `motion_profile.real_rs01_full.json`（全速训练包络） | **`2.00 m/s`** (`LB 1.00`) | **`-0.80 m/s`** | **`±0.45 m/s`** | **`±1.40 rad/s`** | `15.5 Nm` |

## Jetson 一键安装与切换

```bash
bash install_on_jetson.sh
```

安装后可用快捷命令（全离线，同步切换 `LB+A` 起立模型与手柄速度上限）：

```bash
urdf4-use-model scratch4500       # 切换到 Scratch 4500 日常档（1.50 m/s，默认）
urdf4-use-model scratch4500-full  # 切换到 Scratch 4500 全速档（2.00 m/s）
urdf4-use-model warm800           # 一键切回 Warm 800（保留原样，未清除）
urdf4-use-model warm800-full      # 一键切回 Warm 800 全速档
urdf4-use-model 2400              # 一键切回 2400
urdf4-use-model status            # 查看当前激活模型与手柄 profile
```

手动命令：
- `urdf4-scratch4500-stand` / `urdf4-scratch4500-stand-full`：起立并等待策略启动
- `urdf4-scratch4500-start`：通过 ROS2 Topic (`std_msgs/msg/Empty`) 进入 ONNX 行走
