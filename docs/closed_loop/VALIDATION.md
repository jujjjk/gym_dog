# 离线验证记录：2026-11-29

此记录只覆盖代码、编译和模拟；没有运行带负载真机，也没有验证实际双板同步。
完整协议、运行命令、分阶段状态与回退路径见 [README.md](README.md)。

## 结果与证据

|验证|结果|范围|
|---|---|---|
|服务新测试|57 passed|包含编译并调用真实 C 核心的 Python 测试和独立 C harness|
|B36100 原有模型/映射测试|4 passed|真实 ONNX Runtime CPU；不能据此证明 NX staging 控制层已同步|
|原 RT 客户端测试|2 passed|假 socket，无 Unix socket 或硬件访问|
|IMU 时间戳测试|3 passed|缺少本地 YbImuLib，以禁止设备初始化的替身运行；不代表串口实测|
|模型及导出 JSON 哈希|16 个保持一致|对比本次初始只读审计 SHA256|
|训练工作区 diff|无训练改动|未重训，未改观测维数和动作契约|
|用户 RTE 修改|保留|与建立临时构建副本时的输入逐字节一致|
|git diff --check|通过|Git 另提示 Windows LF/CRLF 转换，未作为编译或功能错误|

Python 3.10.9，pytest 9.1.1，GCC 15.2.0。原生 C 构建开启
`-std=c99 -O2 -Wall -Wextra -Werror -pedantic`，测试不使用替代 C 状态机的 Python 假实现。
`rclpy` 不可用，完整 ROS 图和 common_time_alignment 模块未作为通过项统计。

Keil 使用 ARMCC 5.06 update 7，在临时复制工程上编译，不改用户当前工程宏，也不下载：

|构建|结果|Code / RO / RW / ZI，字节|日志|
|---|---|---|---|
|默认 legacy B|0 errors，3 warnings|15224 / 812 / 80 / 2568|legacy_b.log|
|shadow B 完整构建|0 errors，4 warnings|17992 / 812 / 104 / 3088|shadow_b.log|
|shadow B 最后 port 修正增量构建|0 errors，0 warnings|17992 / 812 / 104 / 3088|shadow_b_final.log|
|shadow A 完整构建|0 errors，4 warnings|17992 / 812 / 104 / 3088|shadow_a.log|

3 条原有 warning 为 fdcan.c 两个未使用过滤器变量、末尾缺换行；shadow 另有 main.c
跳过旧路径后不可达语句 warning。增量构建的 0 warnings 不代表完整工程零警告。
最后 port 修正避免 CAN IRQ 在读取 now 与复制反馈时间之间到达时造成无符号年龄下溢误报。
ARMCLANG Cortex-M7 syntax-only 检查也通过，但正式链接证据来自上述 ARMCC 构建。

证据目录：`D:/nnuzc_3.0/inspection_results/closed_loop_20261129/`，包含四个编译日志、
`pytest_service.xml`、`pytest_model_rt.xml`、`pytest_imu_stub.xml`、`verification.json`、
`mock_ab.csv` 与 `mock_ab_summary.json`。verification.json 保存模型和新增核心源码 SHA256。

## 故障注入与预期行为

|场景|实际断言|
|---|---|
|CRC、截断 0..95 字节、版本、padding、错板、非 shadow|拒绝；已有会话锁存 FAULT；无 shadow dispatch|
|重复/乱序片段、错误摘要、电机 ID、错误周期/session|拒绝；不发布完整 pending|
|seq 0xFFFFFFFF→0→1、32 位时钟回绕|合法回绕通过；旧 seq 和倒退时钟拒绝|
|MCU 重启、旧 OPEN、重连|旧 boot/session 拒绝；显式 DISARM 后新 session 才能重新 OPEN|
|单板丢 PREPARE/COMMIT/ACK|协调器故障锁存；COMMIT 阶段置 uncertain；尽力 DISARM|
|A 已 COMMIT、B 丢 COMMIT、A 也丢 DISARM|测试明确观察 A dispatch、B 未 dispatch；证明软件方案不具备原子性|
|SPI 挂起代理|host link 抛有界 TimeoutError，协调器锁存；物理 SPI 截断/abort 恢复尚未测试|
|超时、晚 tick、长时间无指令|无补发；miss 计数；watchdog 不因 STATUS/NOP 刷新|
|反馈过期/缺电机、bus-off、时钟失锁|进入 FAULT，无新 dispatch|
|第三索引处模拟 CAN 队列失败|只保留前 3 条 enqueue_mask=7，不推进 dispatched；不假称全量成功|
|陈旧流水线回复/缺一个板的时钟映射|拒绝继续准备或创建协调器|
|错误观测、重复时间、错 session、插值无边界|拒绝；不伪造状态，不外推未来观测|
|策略账本|精确保留动作/相位/previous_action，已发送未确认不盲目回滚，两板确认才提交|
|日志队列满/文件已存在|计数丢日志或禁用记录，不阻塞控制，不覆盖旧日志|

固件的 fault 和 HOLD 在当前代码中是 **shadow 状态**，不能据此声称物理受控停止已经生效。
实际单板失联后的共同保护仍是阻塞项。

## A/B 假时钟回放

30,000 周期，模拟时长 600 秒，seed=42。两种模式使用相同合成推理耗时和命令。
A 是数学模拟的“收到即发”时间；B 调用编译后的 C 核心。没有真实策略、Linux 压力、SPI 或 CAN 负载。

|指标，us|P50|P95|P99|P99.9|max|
|---|---:|---:|---:|---:|---:|
|A 合成周期|19999|21035|21303.04|21428.004|21491|
|B 假时钟周期|20000|20000|20000|20000|20000|
|B 假时钟跨板偏差|0|0|0|0|0|
|合成观测年龄|6000|6000|6000|6000|6000|

模拟 miss=0、有效 shadow 更新率=50 Hz。B 偏差为 0 来自精确共享假时钟，
不是实体同步性能。真实 CAN 负载、CAN TX skew、反馈年龄为 null；模拟报告明确标记
`model_parity_verified=false`。本数据只证明固定周期算法在给定输入下的回归表现，不能用来宣称实机改善或验收通过。

## 重跑 IMU 替身测试

在仓库上层工作区执行，确保每次使用独立 Python 进程，避免替身污染其他测试：

```powershell
$env:PYTHONPATH = 'D:/nnuzc_3.0/gym_dog/zhenji/mydog_ros2_ws/src/mydog_policy'
@'
import sys, types, pytest
m = types.ModuleType('YbImuLib')
class YbImuSerial:
    def __init__(self, *a, **k):
        raise AssertionError('No hardware access in this test')
    def _parse_data(self, *a, **k):
        pass
m.YbImuSerial = YbImuSerial
sys.modules['YbImuLib'] = m
raise SystemExit(pytest.main([
    'gym_dog/zhenji/mydog_ros2_ws/src/mydog_policy/test/test_rs01_timestamped_imu.py', '-q']))
'@ | & 'D:/software/python/3.10.9/python.exe' -
```

实际 vendor parser、串口、ROS executor 和新 IMU 字段在 NX 上仍需独立集成验证。
