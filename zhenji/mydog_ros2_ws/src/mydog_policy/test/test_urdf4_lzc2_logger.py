# Copyright (c) 2026-2027 zh
"""验证 50 Hz 后台异步运动日志记录器的低开销、逐帧 CSV、电机丢帧统计与故障快照。"""

import csv
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np

from mydog_policy.urdf4_lzc2_logger import MotionTelemetryLogger
from mydog_policy.urdf4_lzc2_motion_config import MOTOR_IDS


class MotionTelemetryLoggerTests(unittest.TestCase):
    def test_async_50hz_csv_per_motor_stats_and_fault_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = MotionTelemetryLogger(
                tmp,
                MOTOR_IDS,
                metadata={'mode': 'blind', 'gap_us': 50},
                console_heartbeat_s=0.0,
                latest_link=None,
            )
            ctrl = SimpleNamespace(
                phase='POLICY',
                inputs=SimpleNamespace(command=np.array([0.25, 0.0, 0.0], dtype=np.float32)),
                last_effective_cmd=np.array([0.25, -0.01, 0.02], dtype=np.float32),
                corrector=SimpleNamespace(yaw_est=0.012, yaw_ref=0.0),
            )
            observed = {
                'imu': {'values': {'gyro': [0.01, -0.02, 0.03], 'quat': [1.0, 0.0, 0.0, 0.0]}},
            }
            targets = {m: 0.1 for m in MOTOR_IDS}

            t_enq = []
            for cyc in range(1, 31):
                latest = {}
                for m in MOTOR_IDS:
                    # Simulate motor 0x42 stalling its counter for 4 ticks and having higher age
                    cnt = 100 + (cyc if m != 0x42 else (cyc if cyc <= 20 else 20))
                    age = 5.0 if m != 0x42 else (12.0 if cyc <= 20 else 12.0 + (cyc - 20) * 20.0)
                    latest[m] = {
                        'q': 0.1,
                        'dq': 0.2,
                        'torque': 3.5 if m != 0x42 else 6.8,
                        'temperature': 28.0,
                        'mode': 2,
                        'fault': 0 if (m != 0x42 or cyc < 30) else 0x0004,
                        'feedback_age_ms': age,
                        'count': cnt,
                    }
                t0 = time.perf_counter_ns()
                logger.record_cycle(
                    cycle=cyc,
                    seq=cyc,
                    sample_us=1_000_000.0 + cyc * 20_000.0,
                    proposal_us=450.0,
                    commit_margin_us=5200.0,
                    skipped_cycles=0,
                    step_kp=40.0,
                    step_kd=1.0,
                    targets=targets,
                    observed=observed,
                    latest=latest,
                    controller=ctrl,
                )
                t_enq.append((time.perf_counter_ns() - t0) / 1e3)

            logger.record_fault(
                error=RuntimeError('motor 0x42: invalid/stale feedback (valid=1, fault=0x0004, age_ms=+212.0)'),
                latest=latest,
                statuses={0xA1: {'state': 4, 'fault': 0}, 0xB1: {'state': 4, 'fault': 0}},
                evidence={'confirmed_cycles': 30},
            )
            logger.close(evidence={'confirmed_cycles': 30})

            self.assertTrue(logger.csv_path.is_file())
            self.assertTrue(logger.summary_path.is_file())
            self.assertTrue(logger.fault_path.is_file())

            # Verify enqueue stays lightweight (non-blocking)
            self.assertLess(float(np.median(t_enq)), 500.0)

            with logger.csv_path.open('r', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 30)
            self.assertEqual(rows[-1]['phase'], 'POLICY')
            self.assertEqual(rows[-1]['fault_42'], '4')
            self.assertEqual(rows[-1]['cnt_42'], '120')

            summary = json.loads(logger.summary_path.read_text(encoding='utf-8'))
            self.assertEqual(summary['rows_logged'], 30)
            self.assertEqual(summary['motors']['0x42']['count_delta'], 19)
            self.assertEqual(summary['motors']['0x42']['stalled_ticks'], 10)
            self.assertEqual(summary['motors']['0x42']['fault_or_mask'], '0x0004')
            self.assertAlmostEqual(summary['motors']['0x42']['max_age_ms'], 212.0, places=1)
            self.assertEqual(summary['motors']['0x41']['count_delta'], 29)
            self.assertEqual(summary['motors']['0x41']['stalled_ticks'], 0)

            fault = json.loads(logger.fault_path.read_text(encoding='utf-8'))
            self.assertIn('0x42', fault['error'])
            self.assertIn('0x42', fault['motors'])


if __name__ == '__main__':
    unittest.main()
