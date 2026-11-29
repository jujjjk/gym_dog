# P0：闭环基线，2026-11-29

初始提交：gym_dog `bb210d4601566398361b99f92bf1883d774ee445`；
zhenji_dog `4af95331883828006e5eaab8d0e5c7d4733faeb3`。
后者已有用户修改 `MDK-ARM/RTE/_DOG_0.1/RTE_Components.h`，保留。

权威修改位置是 gym_dog 的 `zhenji/jetson_motor_service` 和 ROS 工作区，
以及 zhenji_dog 的 `DOG_0.1A`；不修改 zhenji_dog/text 和其旧 ROS 副本。
NX 实际服务位于 `/home/jetson/text`，用户级 systemd 服务。当前无策略进程。
NX B36100 staging 有本地未同步的控制层修改；此次不会用本地整目录覆盖它。
模型选择和实体同步接线仍待用户确认，通信核心先独立于模型。

## 当前调用链及确认语义

1. B36100 继承 B18000/B6850/B930 控制循环。策略计算和异步发送是不同线程，
   `_pending_target` 是最新目标槽。B18000 `_dispatch_pending_send` 调用
   `MotorRtClient.exchange`，40 ms 超时，无客户端重发/HTTP 降级。
2. `MotorRtServer._dispatch` 使用命令锁；`app._execute_motion_batch_fast`
   使用事务锁；`send_motion_control_batch` 在一把 SPI 锁内依次访问 A/B。
   后台缓存配置 100 Hz；忙时让行，不能视为无抖动 100 Hz 实测。
3. `SPITransport._xfer_to_one` 默认 4 MHz、Mode 0、96 字节、软件全双工。
   旧驱动异常时重开并重试，存在重复命令的不确定性；新协议不复用这条重试路径。
4. STM32 主循环先生成快照，再阻塞 `HAL_SPI_TransmitReceive(...,0xFFFF)`，
   然后解析命令、CAN 入队。原返回值未检查。报告修复有 HAL_Delay。
5. CAN 发送函数成功只表示 HAL 入队；未启用 TX event FIFO，不能认定总线发送、
   更不能认定电机已经应用目标。电机协议未提供匹配 action_seq 的执行 ACK。
6. CAN RX 反馈时间使用 HAL_GetTick 到达时间，非电机真实采样时间；NX IMU 是
   `/dev/myimu` 串口（当前解析到 ttyUSB1），独立于电机链。

## 硬件配置证据

- A: SPI(0,0)，0x11..13 / FDCAN1，0x21..23 / FDCAN2。
- B: SPI(1,0)，0x31..33 / FDCAN1，0x41..43 / FDCAN2。
- 两板 STM32H750；工程默认 BOARD_IS_A=0，没有 A target override。
- FDCAN 时钟 120 MHz，prescaler=5，seg1=15，seg2=8：1 Mbit/s；经典扩展帧，
  自动重发关闭，RX FIFO 32、TX FIFO 16、TX events 0。
- SPI PA5/6/7，NSS=SOFT；未发现实体 NSS 或公共同步 GPIO 配置。
- 电机主动报告 code=1，源码定义为 10 ms；尚未测得实际反馈周期分布。
- 96 字节快照没有 action_seq、CRC、提交/调度确认；seq 是快照序号。

## 已有只读现场证据

两次缓存查询相隔约 54 秒，A/B seq 都推进，9 电机在线，B/FDCAN1 的
0x31/32/33 离线。缓存年龄约 11.08 / 7.40 ms。此数据不是闭环运动基线，
没有推理、CAN TX 或同步误差实测。不能引用旧的 47 Hz / 28 ms 作为本次结果。

## 诊断改动

新增 `chain_diagnostics.py`。默认关闭；设置 `LINGZU_CHAIN_TRACE` 为新的 CSV
路径才启用。控制线程只做有界队列 put_nowait，文件写入在后台线程；满队列丢日志并计数。
记录请求序号、会话、A/B 主机 SPI 起止；明确标记为 host_transfer_complete，
不称为 MCU ACK。该序号只是 v1 IPC 请求序号，不代表跨板 action_seq。
没有部署或重启 NX 服务。完整运动 baseline 需要现场按后续验收文档采集。

## 模型契约边界

B36100 元数据 task=rs01_v22_guard5_robust，61 观测、12 动作、policy_dt=0.02，
decimation=8。训练 rs01_go2_straight_env.step 先投影/限速目标，再调用基础 step；
基础 step 保存 clipped actions 并在物理子步后构造下一观测。任务已有目标延迟缓存。
previous_action 不是目标位置或关节反馈。旧 fixed 节点的 send_ok 后提交与失败回滚
仅证明原 HTTP 语义；不移植到新 ACK 流程，也不修改模型历史定义。

新模式先实现协议、时钟误差界、单槽状态机、双板协调与事务账本的离线测试。
没有经验证的共同触发和保护执行器前，新模式禁止实机输出。
