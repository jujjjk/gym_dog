# Copyright (c) 2026-2027 zh
"""零抖动 50 Hz 运动黑匣子日志记录器（后台线程落盘，绝不阻塞 SPI 实时循环）。

每次主动运动会话在 `<log_root>/motion_YYYYMMDD_HHMMSS/` 下自动生成：
1. `telemetry.csv`：50 Hz 逐帧记录（时间、周期、阶段、提交余量、指令/V3 纠偏指令、IMU 姿态角速度、
   全部 12 路电机的目标/实测位置、速度、力矩、温度、模式、故障码、反馈帧龄 age_ms、帧计数 cnt）。
2. `summary.json`：会话元数据、最终 `run_motion()` 证据、异常信息、各电机统计（峰值力矩、最高温度、
   最大反馈延迟、收帧增量、丢帧/停滞拍数、故障位汇总）。
3. `fault_snapshot.json`（仅故障退出时生成）：崩溃瞬间全部 12 路电机与双板状态的完整快照。
同时维护 `/tmp/urdf4_motion_latest` 软链接指向最新一次日志目录，并每秒在后台线程打印一行精简状态摘要。
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import time
from typing import Iterable, Optional

import numpy as np


_SENTINEL = None


def _quat_to_roll_pitch_deg(quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))
    return roll, pitch


def _safe_float(value, default=float('nan')):
    try:
        return float(value)
    except Exception:
        return default


class MotionTelemetryLogger:
    """50 Hz 非阻塞运动遥测记录器：实时线程仅做内存浅拷贝入队，磁盘写入与 1 Hz 状态打印全部在后台线程执行。"""

    def __init__(
        self,
        log_root: str | Path,
        motor_ids: Iterable[int],
        *,
        metadata: Optional[dict] = None,
        console_heartbeat_s: float = 1.0,
        latest_link: Optional[str | Path] = '/tmp/urdf4_motion_latest',
    ):
        self.motor_ids = tuple(int(m) for m in motor_ids)
        self.motor_hex = tuple(f'{m:02X}' for m in self.motor_ids)
        self.metadata = dict(metadata or {})
        self.console_heartbeat_s = float(console_heartbeat_s)

        root = Path(log_root).expanduser()
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        run_dir = root / f'motion_{stamp}'
        suffix = 1
        while run_dir.exists():
            run_dir = root / f'motion_{stamp}_{suffix}'
            suffix += 1
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = run_dir
        self.csv_path = run_dir / 'telemetry.csv'
        self.summary_path = run_dir / 'summary.json'
        self.fault_path = run_dir / 'fault_snapshot.json'

        if latest_link:
            try:
                link = Path(latest_link)
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(self.run_dir)
            except OSError:
                pass

        self._queue: SimpleQueue = SimpleQueue()
        self._t0_us: Optional[float] = None
        self._closed = False
        self._fault_info: Optional[dict] = None
        self._final_evidence: Optional[dict] = None
        self._rows_written = 0
        self._last_heartbeat_t = 0.0
        self._motor_stats = {
            mid: {
                'first_cnt': None,
                'last_cnt': None,
                'stalled_ticks': 0,
                'max_abs_q': 0.0,
                'max_abs_dq': 0.0,
                'max_abs_tau': 0.0,
                'max_temp_c': -999.0,
                'max_age_ms': -999.0,
                'fault_or_mask': 0,
                'non_running_after_10': 0,
            }
            for mid in self.motor_ids
        }

        self._columns = self._build_columns()
        self._csv_file = self.csv_path.open('w', newline='', encoding='utf-8')
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow(self._columns)
        self._csv_file.flush()

        self._thread = Thread(target=self._worker, name='urdf4-motion-logger', daemon=True)
        self._thread.start()

    def _build_columns(self):
        cols = [
            't_rel_s', 'cycle', 'seq', 'phase', 'skipped_cycles',
            'proposal_us', 'commit_margin_us', 'kp', 'kd',
            'cmd_vx', 'cmd_vy', 'cmd_wz', 'eff_vx', 'eff_vy', 'eff_wz',
            'yaw_est_rad', 'yaw_ref_rad',
            'imu_gx', 'imu_gy', 'imu_gz', 'imu_qw', 'imu_qx', 'imu_qy', 'imu_qz',
            'roll_deg', 'pitch_deg',
        ]
        for h in self.motor_hex:
            cols.extend([
                f'target_{h}', f'q_{h}', f'dq_{h}', f'tau_{h}', f'temp_{h}',
                f'mode_{h}', f'fault_{h}', f'age_ms_{h}', f'cnt_{h}',
            ])
        return cols

    def record_cycle(
        self,
        *,
        cycle: int,
        seq: int,
        sample_us: float,
        proposal_us: float,
        commit_margin_us: float,
        skipped_cycles: int,
        step_kp: float,
        step_kd: float,
        targets: dict,
        observed: Optional[dict],
        latest: dict,
        controller,
    ) -> None:
        """由 50 Hz 控制循环在 confirm() 后调用；仅做极轻内存提取并入队，零磁盘 I/O。"""
        if self._closed:
            return
        if self._t0_us is None:
            self._t0_us = float(sample_us)
        t_rel_s = (float(sample_us) - self._t0_us) * 1e-6

        phase = getattr(controller, 'phase', '') or ''
        inputs = getattr(controller, 'inputs', None)
        cmd = (0.0, 0.0, 0.0)
        if inputs is not None:
            raw_cmd = getattr(inputs, 'command', None)
            if raw_cmd is not None and len(raw_cmd) >= 3:
                cmd = (float(raw_cmd[0]), float(raw_cmd[1]), float(raw_cmd[2]))

        eff_raw = getattr(controller, 'last_effective_cmd', None)
        eff = (
            (float(eff_raw[0]), float(eff_raw[1]), float(eff_raw[2]))
            if (eff_raw is not None and len(eff_raw) >= 3)
            else cmd
        )
        corrector = getattr(controller, 'corrector', None)
        yaw_est = float(getattr(corrector, 'yaw_est', 0.0)) if corrector is not None else 0.0
        yaw_ref = float(getattr(corrector, 'yaw_ref', 0.0)) if corrector is not None else 0.0

        imu_gyro = (0.0, 0.0, 0.0)
        imu_quat = (1.0, 0.0, 0.0, 0.0)
        if observed and 'imu' in observed and observed['imu']:
            vals = observed['imu'].get('values') or {}
            g = vals.get('gyro')
            q = vals.get('quat')
            if g is not None and len(g) >= 3:
                imu_gyro = (float(g[0]), float(g[1]), float(g[2]))
            if q is not None and len(q) >= 4:
                imu_quat = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

        motors = []
        for mid in self.motor_ids:
            m = latest.get(mid)
            tgt = float(targets.get(mid, float('nan')))
            if m is None:
                motors.append((tgt, float('nan'), float('nan'), float('nan'), float('nan'), -1, -1, float('nan'), -1))
            else:
                age_ms = m.get('feedback_age_ms')
                if age_ms is None:
                    h_us = m.get('host_stamp_us')
                    age_ms = (float(sample_us) - float(h_us)) / 1000.0 if h_us is not None else float('nan')
                motors.append((
                    tgt,
                    float(m.get('q', float('nan'))),
                    float(m.get('dq', float('nan'))),
                    float(m.get('torque', float('nan'))),
                    float(m.get('temperature', float('nan'))),
                    int(m.get('mode', -1)),
                    int(m.get('fault', 0)),
                    float(age_ms),
                    int(m.get('count', -1)),
                ))

        self._queue.put_nowait((
            t_rel_s, int(cycle), int(seq), str(phase), int(skipped_cycles),
            float(proposal_us), float(commit_margin_us), float(step_kp), float(step_kd),
            cmd, eff, yaw_est, yaw_ref, imu_gyro, imu_quat, motors,
        ))

    def record_fault(self, *, error: BaseException, latest: dict, statuses: dict, evidence: dict) -> None:
        """在异常发生瞬间保存全部电机与双板快照到 fault_snapshot.json。"""
        snap = {
            'timestamp': datetime.now().isoformat(timespec='milliseconds'),
            'error_type': type(error).__name__,
            'error': str(error),
            'evidence': evidence,
            'boards': {f'0x{b:02X}': st for b, st in (statuses or {}).items()},
            'motors': {f'0x{mid:02X}': dict(m) for mid, m in sorted((latest or {}).items())},
        }
        self._fault_info = {'error_type': snap['error_type'], 'error': snap['error']}
        try:
            self.fault_path.write_text(json.dumps(snap, indent=2, default=str, ensure_ascii=False) + '\n', encoding='utf-8')
        except OSError:
            pass

    def _process_item(self, item) -> None:
        (
            t_rel_s, cycle, seq, phase, skipped_cycles,
            proposal_us, commit_margin_us, step_kp, step_kd,
            cmd, eff, yaw_est, yaw_ref, imu_gyro, imu_quat, motors,
        ) = item
        roll_deg, pitch_deg = _quat_to_roll_pitch_deg(imu_quat)

        row = [
            f'{t_rel_s:.4f}', cycle, seq, phase, skipped_cycles,
            f'{proposal_us:.1f}', f'{commit_margin_us:.1f}', f'{step_kp:.2f}', f'{step_kd:.2f}',
            f'{cmd[0]:.4f}', f'{cmd[1]:.4f}', f'{cmd[2]:.4f}',
            f'{eff[0]:.4f}', f'{eff[1]:.4f}', f'{eff[2]:.4f}',
            f'{yaw_est:.5f}', f'{yaw_ref:.5f}',
            f'{imu_gyro[0]:.5f}', f'{imu_gyro[1]:.5f}', f'{imu_gyro[2]:.5f}',
            f'{imu_quat[0]:.5f}', f'{imu_quat[1]:.5f}', f'{imu_quat[2]:.5f}', f'{imu_quat[3]:.5f}',
            f'{roll_deg:.2f}', f'{pitch_deg:.2f}',
        ]

        max_tau = 0.0
        max_tau_hex = '--'
        max_age = -999.0
        max_age_hex = '--'
        max_temp = -999.0
        max_temp_hex = '--'

        for mid, h, m in zip(self.motor_ids, self.motor_hex, motors):
            tgt, q, dq, tau, temp, mode, fault, age_ms, cnt = m
            row.extend([
                f'{tgt:.4f}', f'{q:.4f}', f'{dq:.3f}', f'{tau:.3f}', f'{temp:.1f}',
                mode, fault, f'{age_ms:.1f}', cnt,
            ])
            st = self._motor_stats[mid]
            if cnt >= 0:
                if st['first_cnt'] is None:
                    st['first_cnt'] = cnt
                elif cnt == st['last_cnt']:
                    st['stalled_ticks'] += 1
                st['last_cnt'] = cnt
            if math.isfinite(q):
                st['max_abs_q'] = max(st['max_abs_q'], abs(q))
            if math.isfinite(dq):
                st['max_abs_dq'] = max(st['max_abs_dq'], abs(dq))
            if math.isfinite(tau):
                atau = abs(tau)
                st['max_abs_tau'] = max(st['max_abs_tau'], atau)
                if atau >= max_tau:
                    max_tau = atau
                    max_tau_hex = h
            if math.isfinite(temp):
                st['max_temp_c'] = max(st['max_temp_c'], temp)
                if temp >= max_temp:
                    max_temp = temp
                    max_temp_hex = h
            if math.isfinite(age_ms):
                st['max_age_ms'] = max(st['max_age_ms'], age_ms)
                if age_ms >= max_age:
                    max_age = age_ms
                    max_age_hex = h
            if fault > 0:
                st['fault_or_mask'] |= fault
            if cycle > 10 and mode != 2:
                st['non_running_after_10'] += 1

        self._writer.writerow(row)
        self._rows_written += 1
        if self._rows_written % 50 == 0:
            self._csv_file.flush()

        if self.console_heartbeat_s > 0.0 and (t_rel_s - self._last_heartbeat_t >= self.console_heartbeat_s or self._rows_written == 1):
            self._last_heartbeat_t = t_rel_s
            print(
                f'[LOG t={t_rel_s:5.1f}s cyc={cycle} ph={phase or "-"}] '
                f'cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}) '
                f'tilt=({roll_deg:+.1f},{pitch_deg:+.1f})deg '
                f'max|tau|={max_tau:.2f}Nm(0x{max_tau_hex}) '
                f'max_age={max_age:.1f}ms(0x{max_age_hex}) '
                f'max_T={max_temp:.1f}C(0x{max_temp_hex}) '
                f'margin={commit_margin_us/1000.0:.2f}ms',
                flush=True,
            )

    def _worker(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.5)
            except Empty:
                continue
            if item is _SENTINEL:
                break
            try:
                self._process_item(item)
            except Exception:
                pass
        try:
            self._csv_file.flush()
            self._csv_file.close()
        except OSError:
            pass

    def close(self, evidence: Optional[dict] = None) -> None:
        if self._closed:
            return
        self._closed = True
        if evidence is not None:
            self._final_evidence = evidence
        self._queue.put(_SENTINEL)
        self._thread.join(timeout=5.0)

        motor_summary = {}
        for mid, h in zip(self.motor_ids, self.motor_hex):
            st = self._motor_stats[mid]
            cnt_delta = (
                int(st['last_cnt'] - st['first_cnt'])
                if (st['first_cnt'] is not None and st['last_cnt'] is not None)
                else 0
            )
            motor_summary[f'0x{h}'] = {
                'count_delta': cnt_delta,
                'stalled_ticks': st['stalled_ticks'],
                'max_abs_q_rad': round(st['max_abs_q'], 4),
                'max_abs_dq_rad_s': round(st['max_abs_dq'], 3),
                'max_abs_tau_nm': round(st['max_abs_tau'], 3),
                'max_temp_c': round(st['max_temp_c'], 1) if st['max_temp_c'] > -900 else None,
                'max_age_ms': round(st['max_age_ms'], 1) if st['max_age_ms'] > -900 else None,
                'fault_or_mask': f'0x{st["fault_or_mask"]:04X}',
                'non_running_after_10': st['non_running_after_10'],
            }

        summary = {
            'run_dir': str(self.run_dir),
            'rows_logged': self._rows_written,
            'metadata': self.metadata,
            'fault': self._fault_info,
            'evidence': self._final_evidence,
            'motors': motor_summary,
        }
        try:
            self.summary_path.write_text(
                json.dumps(summary, indent=2, default=str, ensure_ascii=False) + '\n',
                encoding='utf-8',
            )
        except OSError:
            pass
