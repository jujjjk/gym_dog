LZC2 LIVE 只读监视页

网页：http://172.19.60.64:8000/static/state_monitor.html
数据：GET /api/state（本监视页专用结构，不兼容旧策略服务数据契约）
NX部署目录：/home/jetson/lzc2_bench/closed_loop/
systemd用户服务：lzc2-monitor.service

仅发送 HELLO/STATUS/DIAG/MOTOR；无会话且未使能时发送 REPORTS 开启主动反馈。
没有使能、运动、恢复、参数修改HTTP接口。不自动清除MCU故障。
使用独占SPI锁，不可与台架测试或原Legacy服务同时运行。
网页约2.5Hz刷新，后端约10Hz采集；不能用这个页面验收50Hz控制性能。
协议失败后停止采集并显示错误，不自动重连掩盖故障。缓存超过500ms标记过期。
缺失反馈显示空值；时间戳异常保留无效，不伪造同步后的观测。

测试前：systemctl --user stop lzc2-monitor.service
测试后：systemctl --user start lzc2-monitor.service
查看状态：systemctl --user status lzc2-monitor.service

原 lingzu-motor.service 已 disable --now；原代码 /home/jetson/text 保留。
仅在用户烧录Legacy固件后才可回退：
systemctl --user disable --now lzc2-monitor.service
systemctl --user enable --now lingzu-motor.service
LIVE固件上不可启动旧服务。

2026-12-01验证：本地缺失/陈旧/回绕/负年龄测试与HTTP路由检查通过。
NX网页HTTP200、API非陈旧并持续更新，10电机反馈，0x23/0x33无反馈。
浏览器自动化被本机Codex网络策略配置阻止，未完成浏览器视觉验收。
