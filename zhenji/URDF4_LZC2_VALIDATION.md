# URDF4 LZC2 离线验收记录

基线是 Gym 仓库 `578d609e1ce2bb87ce2ba0d0dfabde2bfa5a4acf` 和固件仓库 `651fec3fd619c5e19abd78b877917441b461e329`。选用 `urdf4_settled_train_20261202_195258/model_250.pt` 的权重。横移修复版 `model_0.pt` 是仅用于重存控制合同的检查点，训练模型参数逐项精确一致。训练和部署文件身份见 `resource/urdf4_lzc2/model_contract.json` 与 [MANIFEST](URDF4_LZC2_MANIFEST.json)。仿真 URDF 质量总计 12.370 kg。链路协议和板端保护语义沿用基线。

## 模型选择与回放

种子 1、平地、每段 6 秒。相同权重下，快退切左移的最大前后偏移在 Isaac Gym 从 23.1 降至 9.4 cm，在 MuJoCo 从 23.9 降至 9.9 cm。左移结束时距离目标线分别 1.8 cm、1.7 cm。两套仿真 20 段均无摔倒或重置，快右移仍有约 4–5° 的瞬时偏航。以上是选用这个版本的平地依据。

包内 `test/data/urdf4_lzc2_flat_omni.npz` 是 MuJoCo 原实现录制的 20 段 6,000 帧。录制保留关节位置速度、IMU、相位、上一帧裁剪动作和过渡控制输出。部署侧重建最近帧在前的 1029 维观测、运行 student 和重建限速关节目标。公开观测、模型原始动作、历史动作和策略关节目标的最大绝对误差均为 0，通过 `2e-5` 阈值。录制包含真实仿真输出，控制器输入使用仿真量，验证范围止于策略坐标。[已安装入口的实际报告](URDF4_LZC2_PARITY.json)

训练机可用已准备好的 Sim2Sim bundle 重新录制。命令中 `training_root` 是包含 Gym/MuJoCo 环境与原实验数据的训练仓库，`bundle` 是当前模型的 Sim2Sim bundle 根目录。

```bash
training_root='/home/nszb/gym'
bundle="$training_root/artifacts/urdf4_drag_recovery_KWiMkb/lateral_fix_3uYBio/bundle"
policy_pkg='zhenji/mydog_ros2_ws/src/mydog_policy'
run_dir=$(mktemp -d)
PATH="$training_root/unitree-rl/bin:$PATH" "$training_root/unitree-rl/bin/python" \
  "$policy_pkg/tools/urdf4_lzc2_parity.py" --gym-root "$training_root" --bundle "$bundle" \
  --model "$policy_pkg/resource/urdf4_lzc2/student.pt" \
  --contract "$policy_pkg/resource/urdf4_lzc2/model_contract.json" \
  --capture "$run_dir/flat_omni.npz" --report "$run_dir/parity.json"
```

## 通信回归和边界

使用训练机实际固件源码，通信回归 104 项通过，包含分包校验、时间回绕与对时、单板 COMMIT 故障、HOLD/Stop 和只读传输白名单。已有 Web 服务测试出现 4 个生命周期弃用警告。测试 `test_urdf4_lzc2_native_run.py` 运行固件 C 核心 30,000 个离线 50 Hz 周期，包含 60,000 个板级节拍和 360,000 次合成 CAN 发送事件，微秒计数跨越 `uint32` 回绕，最终确认序号 30,000，截止失败 0。该试验使用固定合成运动事务和 C 核心，SPI 双板实时时序、真实电机反馈与策略输出并未放在同一次试验中。

```bash
export CLOSED_LOOP_FIRMWARE='/home/nszb/gym/zhenjiDog/zhenji_dog/DOG_0.1A'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q zhenji/jetson_motor_service/tests
PYTHONPATH=zhenji/mydog_ros2_ws/src/mydog_policy \
  python3 -m unittest discover -s zhenji/mydog_ros2_ws/src/mydog_policy/test -p test_urdf4_lzc2_policy.py
```

部署侧策略回归 4 项通过。ROS 2 Humble `colcon build` 安装成功，已安装的默认模型核验、影子回放通过。实测 `ros2 launch mydog_policy urdf4_lzc2.launch.py mode:=motion` 触发拒绝并返回 1。x86_64 上以 PyTorch 2.3.1 CPU 单线程执行，首帧 47.75 ms，预热后 P99 0.92 ms。

现场待验证两板实际固件版本、SPI 占用、IMU 安装变换、关节映射、反馈可信度、定位与接触估计、端到端时延、故障保持和独立急停。桌面 CPU 推理的首帧与预热后分位数见报告，实际 Jetson 时序须在目标环境复测。

## 主动电机入口

独立过渡运行器对照 MuJoCo 原控制器。种子 1，平地共 20 段、6,000 帧，缓坡共 5 段、1,500 帧。重建观测、策略动作和限速后策略关节目标的最大绝对误差均为 0。平地横移修正在 1,200 帧中启用。两组自然回放中拖滑恢复触发次数为 0，另用合成有载拖滑输入覆盖恢复分支。训练机单线程的平地控制器 P99 为 1.94 ms，该数字仅包含观测和过渡控制计算。

ROS 2 Humble 构建和安装成功。通过已安装键盘程序和控制节点，模拟 SPI 协调器让 `0x32` 从 `0.20 rad` 点动到 `0.22 rad`，其余电机目标保持不变。测试收到 7 帧确认；输入 `q` 后两板模拟 STOP 得到确认。停止信号到来时有一帧待确认，报告保留该标记。未显式启用和无效电机 ID 的 ROS launch 均返回 1。

## ONNX 正式推理

`student.onnx` 由 `tools/urdf4_lzc2_export_onnx.py` 从合同中的 TorchScript 导出，SHA-256 为 `9790f8d66b5c5d85809ea1d26170a1d77510eb8d0998d90bbb054a486de54458`。图中 6 处 atan2 均使用保留 PyTorch 坐标轴定义的实现，x 为零时不产生 NaN，测试覆盖全零输入和时钟、航向 cos 为零的输入。

ONNX Runtime 1.19.2 与 1.20.1 CPU 单线程回放 6,000 帧，动作最大绝对误差 `4.12e-5`，低于 `1e-4`。从同一限幅器状态出发，ONNX 动作得到的关节目标与 TorchScript 最大相差 `1.03e-5 rad`。训练限幅器在一步到达目标时由剩余量符号决定是否保留目标速度，该剩余量在这些帧只是 float32 舍入。两个后端各自运行限幅器时出现 852 次状态分叉，分叉处单步剩余量最大 `3.7e-9 rad`，最长 9 个周期后重新一致，期间最大目标差 `0.0288 rad`，两侧均满足目标速度上限。`shadow_replay` 与测试使用同一判据。部署限幅器保持与训练公式一致。

通信回归 133 项通过，仍有 4 个既有 Web 服务弃用提醒。新的测试覆盖单电机掩码、启动反馈、绝对 50 Hz 计划、双板确认、部分提交、首板报错时的另一板保护、工作进程 SIGINT 和持续卡死。若共用工作进程确实被堵塞，测试要求诚实报告两板的发送结果未知。策略、运行器和控制接口回归 12 项通过。上述为离线测试，无 NX 或真机运动数据。
