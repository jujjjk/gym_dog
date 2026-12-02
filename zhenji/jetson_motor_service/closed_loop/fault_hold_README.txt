LZC2 fault HOLD release — 2026-12-01

This is a bench-validation release, not a validated fall-prevention controller.
A: live_a.hex, BOARD_IS_A=1, CL_LIVE_BENCH=1.
B: live_b.hex, BOARD_IS_A=0, CL_LIVE_BENCH=1.
Flash base 0x08000000. Do not swap board images. No training/model/mapping changes.

Changed behavior
- Faults latch CL_FAULT but do not request CAN Type 4 disable.
- Motion: capture a fresh position once, zero velocity target, preserve the last
  user Kp/Kd and feedforward torque; MCU attempts CAN hold every 20 ms.
- Invalid/stale feedback: last target fallback and hold_unavailable_mask is set.
  Missing motion target / Kp=0 cannot provide position support. No gains invented.
- PP: write 0 to parameter 0x7024 (PP speed); manual documents in-place pause.
- Current/speed run modes are rejected in this release: no validated support
  transition exists. Motion with zero Kp is rejected for the same reason.
- Web DEBUG_CAN commands stay immediate. A web heartbeat (op 19) is independent
  of policy commits. Missing web heartbeat >100 ms latches local HOLD.
- Policy timing/feedback/CRC/CAN faults latch HOLD. No policy automatic resume.
- Device CAN timeout 0x7028 is set to 0 before Enable, with NX zero readback.
  Policy commissioning also writes/verifies 0. Motor internal protections remain.
- Explicit operator Stop / Type 4 / protocol ESTOP (14) still disables motors.
  Zero calibration with stop_first and checked Auto Stop remain explicit stops.
- New FAULT_HOLD (18) is used for NX faults; never confuse it with ESTOP.
- Stop all held motors explicitly, then use Recover; no automatic recovery while held.

Limits
- Holding enable does not prove enough support torque or stable whole-body posture.
- MCU reset/hang and CAN disconnection cannot deliver a new hold target. With the
  motor timeout disabled, the motor may retain its last command. This is NOT an
  unconditional freeze guarantee. MCU software cannot replace a motor-local
  fault-hold feature. No hardware interlock or distributed atomic stop is claimed.
- A/B HOLD onset may differ; new software rejects mixed HOLD/non-HOLD firmware.
- Hold CAN enqueue is not bus transmission or motor execution confirmation.
- Existing gains, torque/current limits and mechanical loading determine support.
  Commissioning/regain/zero operations must be tested supported, not standing free.

Protocol extension (same 96-byte LZC2 v2 LIVE framing/CRC)
Capability bit 0x0100; expected total capability 0x01fe (510).
18 FAULT_HOLD: empty payload, latch fault without disabling.
19 WEB_HEARTBEAT: empty payload, accepted only no policy session and DISARMED.
20 HOLD_DIAG: empty request; reply op 0x94, 52-byte payload:
  offset 0 uint16 hold_mask; 2 uint16 hold_unavailable_mask;
  4 uint32 CAN enqueue failures; 8 uint32 last hold attempt MCU us;
  remaining bytes zero. Masks index the unchanged six motors on each board.
Normal DIAG armed_mask now includes enabled web motors to block implicit recovery.

Build / automated checks
Both Keil targets: 0 errors; 4 existing warnings (unused FDCAN filters, missing
fdcan.c final newline, unreachable legacy main branch). See live_a.log/live_b.log.
Manifest records source SHA256, HEX/BIN SHA256, macros, vectors, size and false
hardware_tested flag. Full NX service suite: 81 passed, 1 skipped locally;
NX staged web tests: 8 passed (mock transport; no actual motor motion).
C HAL double tests cover A/B fault hold, frozen target, PP pause, enqueue failure,
explicit stop, fault latching, SPI recovery and original scheduling checks.
Actual A/B flash, motor hold/stop response, bus-off behavior, sustained load,
thermal behavior and whole-body support have NOT been validated in this release.

Flash (PowerShell, ST-Link attached to ONE intended board at a time)
First mechanically support the robot. Stop the NX service before MCU reset/flash:
ssh jetson@172.19.60.64 'systemctl --user stop lzc2-monitor.service'
python -m pyocd list
A board:
python -m pyocd flash -t stm32h750vbtx -e sector D:/nnuzc_3.0/zhenji/zhenji_dog/builds/lzc2-fault-hold-20261201/live_a.hex
B board (move ST-Link to B first):
python -m pyocd flash -t stm32h750vbtx -e sector D:/nnuzc_3.0/zhenji/zhenji_dog/builds/lzc2-fault-hold-20261201/live_b.hex
Flash command resets/runs by default. If needed, on the currently attached board:
python -m pyocd reset -t stm32h750vbtx
If multiple probes are attached, add -u PROBE_ID to each command; get IDs from list.
No debug probe was connected when this release was prepared; flashing not performed.

Matching NX software (already staged, not started)
/home/jetson/lzc2_hold_20261201
After BOTH boards are flashed, activate:
ssh jetson@172.19.60.64 'ln -sfn /home/jetson/lzc2_hold_20261201 /home/jetson/lzc2_bench && systemctl --user restart lzc2-monitor.service'
Read-only check: http://172.19.60.64:8000/api/live/state
Both boards must report capabilities=510, fault=0; feedback must be fresh.
Then select ONE motor in Motion mode; test user Enable and explicit Stop first.
With independent support, test missing NX heartbeat: expect CL_FAULT and hold_mask,
NOT a claim that the real robot is mechanically supported. Motor mode/current and
position drift must be checked, then explicitly Stop and Recover. Test PP separately.
Do not use old NX bench clients with new firmware: their fault ESTOP still disables.

Rollback
Only after explicit Stop and mechanical support, restore the previous A/B pair
from builds/lzc2-spi-final-20261130 and the previous NX release together:
/home/jetson/deploy_staging/lzc2-bench-c602480-20261130
Old firmware retains timeout-disable behavior. Do not mix firmware versions.

Files changed this task
zhenji_dog: Core/Src/closed_loop_live.c; tests/live_adapter_test.c;
  tests/build_bench.py (all under DOG_0.1A); builds/lzc2-fault-hold-20261201.
gym_dog: zhenji/jetson_motor_service/closed_loop/{live_protocol.py,live.py,
  debug_bridge.py,web_app.py,bench.py,fault_hold_README.txt}; tests/test_web_app.py.
Other existing working-tree changes were preserved, not attributed to this task.
