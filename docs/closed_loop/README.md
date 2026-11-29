# LZC2/2：离线闭环核心与 shadow 台架入口

2026-11-29。配套固件在 `zhenji_dog/DOG_0.1A`。协议标识 `LZC2`，版本 2，
capabilities=3（仅 shadow、两片 PREPARE）。两仓库必须按此版本配对。

本次完成的是可编译、可测试的通信闭环核心及默认关闭的诊断，**不是可直接驱动真机的闭环升级**。
没有向 NX 部署文件、重启服务、烧录固件、使能电机或提交远程。
旧服务、旧协议、现有策略节点仍为原运行路径；不会静默切换 v2 或降级。
初始对比及硬件证据见 [P0_BASELINE.md](P0_BASELINE.md)。

## 阶段计划与实际交付

|阶段|实施顺序|已完成|尚未完成的实机工作|
|---|---|---|---|
|P0|先追调用链，再加入可关闭的日志|NX/本地差异审计；有界异步 CSV；主机耗时分析|同一策略运动下完整 baseline；诊断开销测量|
|P1|先验证绝对周期和时钟误差，再接入板级入口|20 ms 绝对时间算法；跳过过期周期；offset 区间与 drift 上界；TIM2/SPI IT 编译通过|实测时钟漂移/锁定；SPI 软件 NSS 分帧与恢复；Linux 调度误差|
|P2|先定义字节协议，再测试两板协调|C/Python 编解码、CRC、session、两片 PREPARE、COMMIT、流水线 ACK、单 pending 槽|公共同步/保护互锁；物理 transport；CAN TX 事件采集|
|P3|先分离时间和动作语义，再建独立组件|IMU monotonic_ns；MCU 接收时间；有界观测缓存；策略事务账本|逐电机时间戳的线上传输与真实 q/dq 对齐；确定当前模型并接入策略节点|
|P4|先故障锁存，再验证取消失败|核心反馈/动作 watchdog；失锁、掉线、bus-off 保护状态；物理输出互锁|现场验证的保持/受控停止执行器，跨板共同保护|
|P5|先 C/Python/mock，再编译板级代码|黄金向量、故障注入、原编码对照、模型回归、30,000 周期假时钟回放|支架限力实测、压力测试、真实 A/B 验收|

## 变更位置

`gym_dog`：

- `zhenji/jetson_motor_service/chain_diagnostics.py`，及 `lingzu_motor.py`、`motor_rt_server.py` 的可选日志包装。
- `zhenji/jetson_motor_service/closed_loop/`：协议、原生 C harness 绑定、时钟、两板协调、观测缓存、账本、模拟与分析。
- `zhenji/jetson_motor_service/tests/`：自动化测试和固定 `golden_v2.json`。
- `zhenji/mydog_ros2_ws/src/mydog_policy/mydog_policy/rs01_timestamped_imu.py` 与对应测试：新增接收单调时间字段；现有观测接口不变。
- `docs/closed_loop/`：基线、本说明与验收结果。

`zhenji_dog`：

- `DOG_0.1A/Core/Inc/closed_loop{,_port}.h`、`Core/Src/closed_loop{,_port}.c`：可移植核心与可选 shadow 板级入口。
- `Core/Src/main.c`：接收时间 hook、编译期开关；`MDK-ARM/DOG_0.1.uvprojx`：加入两个 C 源文件。
- `tests/closed_loop_test.c`：独立 C 测试。

未修改训练、模型、关节映射、PD、扭矩/位置限制和急停语义，也未同步修改旧副本。
原有 `RTE_Components.h` 用户修改保留。

## 字节协议

固定 96 字节，显式序列化，无结构体内存直接传输。除已有 RS01 CAN 数据区外，多字节整数均 little-endian。

|偏移|长度|字段|说明|
|---:|---:|---|---|
|0|4|magic|ASCII `LZC2`|
|4|1|version|2|
|5|1|op|HELLO=1 OPEN=2 PREPARE=3 COMMIT=4 CANCEL=5 STATUS=6 DISARM=7；状态回复=0x86|
|6|1|board|A=0xA1，B=0xB1|
|7|1|flags|必须为 1：SHADOW；物理输出请求被拒绝|
|8|8|session|非零 uint64，同一 boot 下必须严格递增|
|16|4|seq|uint32，同 session 按半范围规则递增，允许回绕|
|20|4|cycle|目标周期；OPEN 从 1 开始|
|24|4|apply_us|板上 1 MHz 单调时钟目标 tick；回复中为请求接收时间|
|28|4|deadline_us|准备/提交截止时间；回复中为回复生成时间|
|32|2|length|有效 payload 字节数，最大 52|
|34|1|part|PREPARE 为 0/1|
|35|1|parts|PREPARE 为 2，其他请求为 0|
|36|4|digest|完整 78 字节动作负载的 CRC32|
|40|52|payload|有效数据后必须补零|
|92|4|CRC32|覆盖 0..91 字节，结果 little-endian|

CRC 为 CRC-32/ISO-HDLC：反射多项式 0xEDB88320、init=0xFFFFFFFF、xorout=0xFFFFFFFF；
`123456789` → 0xCBF43926。固定 A/B 两片黄金向量存放于测试目录，C 与 Python 同时校验。

每板六条 CAN 指令，每条 13 字节：port u8 + ext_id u32 LE + 8 字节既有 RS01 数据。
总计 78 字节，两片各 39 字节。每板完整校验六个 ID、CAN 口、指令类型和整体摘要后才 PREPARED。
CAN ext_id 保留 `(1 << 24) | (torque_uint16 << 8) | motor_id`；8 字节数据按 BE u16
顺序存 position/speed/kp/kd。范围依次为 torque ±17、position ±12.57、speed ±44、kp 0..500、kd 0..5，
量化保留原公式；非有限值或越界值拒绝，不代替已有策略侧保护。
1200 条随机命令已与原 `build_motion_control_command` 逐字节比较。

OPEN payload 是 8 字节 boot nonce。固件板级默认 boot hook 返回 0，故 OPEN 默认失败；
必须提供复位后不复用的 boot nonce，不能用常量或单独 MCU UID 代替。
时间/seq 比较距离必须小于 2^31；主机需先按 boot 解包 32 位时钟，重启后重新握手。

状态 payload（以下偏移相对 payload 起点）：

|偏移|字段|
|---:|---|
|0|boot u64|
|8,9,10|state u8、fault u8、capabilities u16|
|12,16,20,24|last_received / prepared / committed / dispatched seq，各 u32|
|28,32|next_cycle、next_tick，各 u32|
|36,40|rejected、missed，各 u32|
|44,46|enqueue_mask、tx_mask，各 u16；低六位对应负载条目顺序|
|48|feedback_max_age_us u32；无完整有效反馈为 0xFFFFFFFF|

`received` 表示接受的候选序号；`prepared` 表示分片完整；`committed` 表示定时等待；
`dispatched` 仅表示六条 **shadow callback** 成功。物理 CAN TX 尚未接线，tx_mask 默认 0。
没有电机目标应用 ACK，禁止将以上字段命名为“电机执行成功”。当前状态包不包含六电机 q/dq/时间戳；
P3 的实际反馈遥测需要另行定义分页/帧类型，不能把本状态包当作完整观测输入。

## 时序和状态

```mermaid
sequenceDiagram
    participant NX
    participant A as MCU A
    participant B as MCU B
    NX->>A: PREPARE part 0 / part 1
    NX->>A: STATUS（取前一事务的回复）
    A-->>NX: PREPARED + seq + digest
    NX->>B: PREPARE part 0 / part 1
    NX->>B: STATUS
    B-->>NX: PREPARED + seq + digest
    NX->>A: COMMIT + 下个事务取确认
    NX->>B: COMMIT + 下个事务取确认
    Note over A,B: 各自本地 T_k，存在单板 COMMIT 丢失窗口
    A->>A: 六条 shadow enqueue
    B->>B: 六条 shadow enqueue
    NX->>A: STATUS
    NX->>B: STATUS
    Note over NX: 两板证据齐全后才提交策略账本
```

```mermaid
stateDiagram-v2
    [*] --> DISARMED
    DISARMED --> READY: 新 boot/session OPEN
    READY --> PREPARING: 第一片
    ACTIVE --> PREPARING: 下一周期第一片
    HOLD --> PREPARING: 有效新动作
    PREPARING --> PREPARED: 完整校验
    PREPARED --> COMMITTED: 截止前 COMMIT
    COMMITTED --> ACTIVE: T_k 六条 shadow enqueue 成功
    ACTIVE --> HOLD: 本周期无新提交
    PREPARING --> FAULT: 错帧或超时
    PREPARED --> FAULT: 过期
    COMMITTED --> FAULT: 迟到或入队失败
    HOLD --> FAULT: watchdog
    ACTIVE --> FAULT: 健康检查失败
    FAULT --> DISARMED: 显式 DISARM
```

任意有 session 的活动状态都可能因反馈过期、失锁、bus-off 或错误命令进入 FAULT。
CANCEL 只允许取消未提交候选；COMMIT 后取消不代表撤销成功。DISARM 是核心状态操作，
不是已经验证的电机卸力指令。故障后的旧会话不可重新 OPEN；需新 session、重新同步和显式授权。

`T_k=T_0+k*20000 us`。迟到超过 200 us 默认故障，跳过漏掉的周期，不突发补发。
当前 40 ms 动作 watchdog、60 ms 反馈年龄、250 us 映射误差、200 ppm drift 均为**离线候选参数**，
未认定为真机安全阈值。ClockMapper 保存最多 16 次交换的 offset 区间，至少四样本，100 ms 失效；
不用 RTT/2 假定链路对称。假时钟 coordinator 使用调用者提供的 now_us；没有适用于实机的有界 I/O transport。

TIM2 1 MHz 比较中断只记录时间/标志并推进比较点；前台持续检查单调时间、watchdog 并运行核心，
实际 callback 在前台执行，仍需测量 IRQ 到前台的延迟。SPI 使用 96 字节静态收发缓冲与 IT，
不引入未经验证的 DMA/D-cache 假设；超过 40 ms 或错误则异步 abort，主循环继续检查保护。
软件 NSS、半帧、SPI 时钟间隙和 abort 后重新对齐尚需示波器验证。

## 观测与模型契约

IMU 新字段为解析成功后的 `frame_receive_monotonic_ns`，MCU hook 为 CAN 解析接收时间，
都不声称是传感器采样时间。Observations 每通道最多 64 样本，只在有有效左右样本时插值，
四元数使用最短路径 SLERP；过期、错 session、重复时间、不可靠时钟或未包围参考时刻均拒绝。
输出包含原始时间跨度与不确定度；未直接接入现行 ROS 推理。

PolicyLedger 独立保存 raw_action、filtered_action、target、filter_state、phase、
observation_previous_action、last_sent 和 last_confirmed_dispatch。它必须由模型专用适配器
提供完整提交/恢复逻辑；当前没有改写 fixed/B36100 策略循环。
已发送而结果不明时锁存保护，不能盲目回滚；提交 callback 失败也不自动重试。

|参照|previous_action 和提交语义|本次处理|
|---|---|---|
|B36100 元数据与训练|61 obs / 12 action / 20 ms，保存 clipped policy action；目标投影不是 action 本身|权重、维数、映射保持；已有 ONNX/映射测试通过|
|旧 fixed 节点|send_ok 后推进滤波/相位，失败回滚；这是旧服务确认语义|未直接复用到异步 v2；账本保留模型提供的准确历史|
|实际 NX 策略|审计时没有运行策略进程；staging 有本地未同步改动|不得默认 B36100 就是当前启用模型；生产策略接入待确认|

## 离线运行

在本工作区 PowerShell 中：

```powershell
$py = 'D:/software/python/3.10.9/python.exe'
$env:CC = 'C:/msys64/mingw64/bin/gcc.exe'
& $py -m pytest gym_dog/zhenji/jetson_motor_service/tests -q
$env:PYTHONPATH = 'D:/nnuzc_3.0/gym_dog/zhenji/jetson_motor_service'
& $py -m closed_loop.simulate --firmware D:/nnuzc_3.0/zhenji/zhenji_dog/DOG_0.1A --cc $env:CC --cycles 30000 --output D:/nnuzc_3.0/inspection_results/closed_loop_replay
& $py -m closed_loop.analyze D:/path/to/new_host_trace.csv --output D:/path/to/host_summary.json
```

模拟命令是 dry-run，完全不打开 SPI/CAN。Linux 可使用 `python3`、`CC=gcc`，将
`PYTHONPATH` 与 `CLOSED_LOOP_FIRMWARE` 指向对应服务和 `DOG_0.1A` 绝对路径。
没有 `--enable-output` 实机启动参数，`ShadowCoordinator(enable_output=True)` 必定拒绝。

Keil 5.06 update 7，工程 `DOG_0.1A/MDK-ARM/DOG_0.1.uvprojx`，target `DOG_0.1`：

```text
UV4.exe -b <临时副本>/MDK-ARM/DOG_0.1.uvprojx -t DOG_0.1 -o <日志路径>
```

本次仅在临时副本更改 Defines 并编译：默认=legacy B；shadow A 增加
`CL_SHADOW_BENCH=1,BOARD_IS_A=1`；shadow B 增加 `CL_SHADOW_BENCH=1,BOARD_IS_A=0`。
源码工程默认不添加这些宏。A 板不可误用默认 B 板号。
shadow 模式跳过原电机/报告配置，只进行模拟入队计数；即使编译成功，默认 boot/clock hooks
仍返回 0，不能进入可调度状态。没有现场信息时不得填常量绕过这些检查。

## 诊断、验收与回退

设置 `LINGZU_CHAIN_TRACE` 为一个**尚不存在**的 CSV 路径才启用旧服务诊断；本次没有更改 NX 环境。
字段：session、sequence、board、stage、start_ns、end_ns、status、age_us、detail。
queue=4096，满队列丢日志；尾行记录 dropped。进程异常退出可能无尾行，此时不得把丢日志记为 0。
CSV 是 NX 主机单调时钟；没有映射的 MCU 时间不得直接相减。日志不能证明 CAN 总线发送完成。
`closed_loop.analyze` 给出 P50/P95/P99/P99.9/max；未知的物理指标写 null。
模拟 CSV 使用另外的 `fake_common_us` 字段格式，汇总由 simulate 生成，不交给 host analyze。

硬件验收前必须解决：boot nonce 和 measured clock_locked hooks、公共同步或互锁方案、
非阻塞 SPI 分帧验证、CAN TX 证据、逐电机遥测时间映射、实际模型策略提交适配、现场验证的受控保护。
还需排查当前 B/FDCAN1 的 0x31/32/33 离线。不能通过清除有效位检查继续运动。

用户现场测试顺序：无电机通信 → 支架限力 → 站立 → 低速；急停有效且明确授权后再执行。
每工况建议至少 10 分钟，以相同模型、命令、硬件和负载比较原协议 A 与新模式 B，含 CPU/IO 压力、
断联、单板丢帧、bus-off、重启。需采集 obs/inference/SPI/MCU RX/prepare/commit/schedule/
CAN enqueue/CAN TX（若可用）/反馈 RX/IMU RX 的同会话证据，以及逐电机年龄、跨板 skew、漏帧、CAN 负载。
建议候选指标：20 ms 调度周期，P99 偏差 ≤0.2 ms，跨板 P99 ≤0.5 ms，miss ≤0.1%；
目前均未通过真实硬件验收，也不等同于安全阈值。

当前无需 NX/固件回退，因为未部署/烧录。关闭诊断可去掉 `LINGZU_CHAIN_TRACE`；
取消 `CL_SHADOW_BENCH` 可构建原模式，但任何实际换固件仍须用户现场操作。
撤销本地补丁时先保存工作区，逐文件撤销本次改动，不使用整仓库 reset/clean，保留原 RTE 用户修改。
不能把旧模式重新解释为具备本次核心中的 watchdog、CRC 或原子提交保证。
