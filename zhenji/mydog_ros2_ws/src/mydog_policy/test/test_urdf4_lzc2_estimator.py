# Copyright (c) 2026-2027 zh
"""验证 URDF4 进程内本体状态估计器的运动学、雅可比、重力补偿、触力/里程计与配置边界。"""

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from mydog_policy.observation_pipeline import mount_rotation, quaternion_matrix
from mydog_policy.urdf4_lzc2_estimator import (
    FOOT_ORDER,
    GRAVITY_M_S2,
    URDF4_LEG_SPECS,
    OnboardStateEstimator,
    Urdf4LegKinematics,
    rotation_to_quat_xyzw,
)
from mydog_policy.urdf4_lzc2_motion_config import MOTOR_IDS, MotionProfile


PACKAGE = Path(__file__).resolve().parents[1]
MODELS = PACKAGE / "resource/urdf4_lzc2"
URDF_PATH = Path(__file__).resolve().parents[5] / "unitree_rl_gym/resources/robots/urdf4/urdf/urdf4_rs01.urdf"


class Urdf4OnboardEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads((MODELS / "model_contract.json").read_text(encoding="utf-8"))
        self.default_q = np.array(
            [self.contract["default_joint_angles"][name] for name in self.contract["joint_order"]],
            dtype=np.float64,
        )
        self.kin = Urdf4LegKinematics()

    def test_embedded_leg_specs_match_urdf4_rs01_xml(self):
        root = ET.parse(URDF_PATH).getroot()
        joints = {j.get("name"): j for j in root.findall("./joint")}
        links = {l.get("name"): l for l in root.findall("./link")}
        for leg in FOOT_ORDER:
            spec = URDF4_LEG_SPECS[leg]
            j_names = (f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint", f"{leg}_foot_fixed")
            l_names = (f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint", f"{leg}_foot")
            for idx, j_name in enumerate(j_names):
                xyz = tuple(float(v) for v in joints[j_name].find("origin").get("xyz").split())
                np.testing.assert_allclose(spec["origins"][idx], xyz, atol=1e-12)
                if idx < 3:
                    axis = tuple(float(v) for v in joints[j_name].find("axis").get("xyz").split())
                    np.testing.assert_allclose(spec["axes"][idx], axis, atol=1e-12)
            for idx, l_name in enumerate(l_names):
                iner = links[l_name].find("inertial")
                mass = float(iner.find("mass").get("value"))
                com = tuple(float(v) for v in iner.find("origin").get("xyz").split())
                self.assertAlmostEqual(spec["masses"][idx], mass, places=12)
                np.testing.assert_allclose(spec["coms"][idx], com, atol=1e-12)

    def test_default_standing_pose_is_symmetric_under_all_four_hips(self):
        expected_xy = {
            "FL": (0.215, 0.1475),
            "FR": (0.215, -0.1475),
            "RL": (-0.215, 0.1475),
            "RR": (-0.215, -0.1475),
        }
        for idx, leg in enumerate(FOOT_ORDER):
            pos, _, _ = self.kin.leg_kinematics(leg, self.default_q[3 * idx : 3 * (idx + 1)])
            self.assertAlmostEqual(pos[0], expected_xy[leg][0], places=4)
            self.assertAlmostEqual(pos[1], expected_xy[leg][1], places=4)
            self.assertAlmostEqual(pos[2], -0.2600, places=3)

    def test_jacobian_and_gravity_torque_match_numerical_derivatives(self):
        rng = np.random.default_rng(7)
        rot = mount_rotation(8.0, -11.0, 25.0)
        gravity_body = -rot[2]
        eps = 1e-6

        def potential_energy(leg, q_leg):
            # Reconstruct link COM positions via tiny forward kinematics helper
            from mydog_policy.urdf4_lzc2_estimator import axis_rotation

            origins, axes, masses, coms = self.kin._legs[leg]
            p0 = origins[0]
            r0 = axis_rotation(axes[0], float(q_leg[0]))
            c0 = p0 + r0 @ coms[0]
            p1 = p0 + r0 @ origins[1]
            r1 = r0 @ axis_rotation(axes[1], float(q_leg[1]))
            c1 = p1 + r1 @ coms[1]
            p2 = p1 + r1 @ origins[2]
            r2 = r1 @ axis_rotation(axes[2], float(q_leg[2]))
            c2 = p2 + r2 @ coms[2]
            c3 = p2 + r2 @ origins[3]
            g_vec = gravity_body * GRAVITY_M_S2
            return -sum(m * float(np.dot(g_vec, c)) for m, c in zip(masses, (c0, c1, c2, c3)))

        for idx, leg in enumerate(FOOT_ORDER):
            q_base = self.default_q[3 * idx : 3 * (idx + 1)] + rng.uniform(-0.25, 0.25, 3)
            _, jac, tau_g = self.kin.leg_kinematics(leg, q_base, gravity_body)
            num_jac = np.empty((3, 3), dtype=np.float64)
            num_tau_g = np.empty(3, dtype=np.float64)
            for j in range(3):
                dq = np.zeros(3)
                dq[j] = eps
                p_plus, _, _ = self.kin.leg_kinematics(leg, q_base + dq)
                p_minus, _, _ = self.kin.leg_kinematics(leg, q_base - dq)
                num_jac[:, j] = (p_plus - p_minus) / (2.0 * eps)
                num_tau_g[j] = (potential_energy(leg, q_base + dq) - potential_energy(leg, q_base - dq)) / (2.0 * eps)
            np.testing.assert_allclose(jac, num_jac, atol=1e-6)
            np.testing.assert_allclose(tau_g, num_tau_g, atol=1e-6)

    def test_rotation_to_quat_xyzw_roundtrip(self):
        for rpy in ((0.0, 0.0, 0.0), (15.0, -10.0, 42.0), (180.0, 0.0, 0.0), (0.0, 90.0, -35.0), (-25.0, 30.0, 175.0)):
            rot = mount_rotation(*rpy)
            q_xyzw = rotation_to_quat_xyzw(rot)
            self.assertAlmostEqual(float(np.linalg.norm(q_xyzw)), 1.0, places=6)
            q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
            np.testing.assert_allclose(quaternion_matrix(q_wxyz), rot, atol=1e-5)

    def test_static_contact_force_recovery_and_unloaded_air_rejection(self):
        rot = mount_rotation(4.0, -3.0, 35.0)
        gravity_body = -rot[2]
        true_loads = np.array([30.3, 30.3, 30.3, 30.3])
        tau_stand = np.zeros(12, dtype=np.float64)
        tau_air = np.zeros(12, dtype=np.float64)
        for idx, leg in enumerate(FOOT_ORDER):
            sl = slice(3 * idx, 3 * (idx + 1))
            _, jac, tau_g = self.kin.leg_kinematics(leg, self.default_q[sl], gravity_body)
            f_world = np.array([1.5, -1.0, true_loads[idx]])
            f_body = rot.T @ f_world
            tau_stand[sl] = tau_g - jac.T @ f_body
            tau_air[sl] = tau_g

        est = OnboardStateEstimator()
        stand_sensors = est.reset(self.default_q, np.zeros(12), tau_stand, rot, np.zeros(3))
        self.assertTrue(stand_sensors[7].all())
        np.testing.assert_allclose(stand_sensors[9], true_loads, atol=0.1)

        air_sensors = est.reset(self.default_q, np.zeros(12), tau_air, rot, np.zeros(3))
        self.assertFalse(air_sensors[7].any())
        np.testing.assert_allclose(air_sensors[9], np.zeros(4), atol=1e-3)

    def test_odometry_slip_rejection_zupt_and_preview_commit_isolation(self):
        rot = mount_rotation(0.0, 0.0, 30.0)
        gravity_body = -rot[2]
        true_vel_world = np.array([0.28, -0.12, 0.0], dtype=np.float64)
        gyro = np.array([0.0, 0.0, 0.15], dtype=np.float64)

        tau = np.zeros(12, dtype=np.float64)
        dq = np.zeros(12, dtype=np.float64)
        for idx, leg in enumerate(FOOT_ORDER):
            sl = slice(3 * idx, 3 * (idx + 1))
            pos, jac, tau_g = self.kin.leg_kinematics(leg, self.default_q[sl], gravity_body)
            tau[sl] = tau_g - jac.T @ (rot.T @ np.array([0.0, 0.0, 30.0]))
            # Consistent no-slip joint velocity: J * dq + omega x p = -R^T * v_world
            v_rel_body = -(rot.T @ true_vel_world) - np.cross(gyro, pos)
            dq[sl] = np.linalg.solve(jac, v_rel_body)

        est = OnboardStateEstimator(velocity_filter_alpha=0.5, force_filter_tau_s=0.0)
        est.reset(self.default_q, np.zeros(12), tau, rot, np.zeros(3))

        # ZUPT keeps position at zero while standing still
        sensors_still, snap_still = est.preview(self.default_q, np.zeros(12), tau, rot, np.zeros(3), dt=0.02)
        est.commit(snap_still)
        np.testing.assert_allclose(sensors_still[0], np.zeros(2), atol=1e-9)
        np.testing.assert_allclose(sensors_still[2], np.zeros(3), atol=1e-9)

        # Inject heavy slip on RR (index 3) while FL/FR/RL remain planted; median filter rejects RR
        dq_with_slip = dq.copy()
        dq_with_slip[9:12] += np.array([0.0, 6.0, -6.0])
        for _ in range(15):
            sensors, snap = est.preview(self.default_q, dq_with_slip, tau, rot, gyro, dt=0.02)
            est.commit(snap)
        np.testing.assert_allclose(sensors[2][:2], true_vel_world[:2], atol=0.01)
        self.assertGreater(float(sensors[0][0]), 0.05)
        self.assertLess(float(sensors[0][1]), -0.02)

        # Preview without commit must not mutate estimator state
        before_xy = est.state.position_xy.copy()
        before_vel = est.state.velocity_world.copy()
        est.preview(self.default_q, dq_with_slip, tau, rot, gyro, dt=0.02)
        np.testing.assert_array_equal(est.state.position_xy, before_xy)
        np.testing.assert_array_equal(est.state.velocity_world, before_vel)

    def test_motion_profile_onboard_config_and_torque_fault_margin(self):
        data = json.loads((MODELS / "motion_profile.example.json").read_text(encoding="utf-8"))
        data.update(
            calibration_reference="onboard unit fixture",
            kp=25.0,
            kd=1.0,
            torque_limit_nm=6.0,
            temperature_limit_c=60.0,
        )
        data["policy"].update(
            imu_mount_rpy_deg=[0.0, 0.0, 0.0],
            imu_gyro_bias_rad_s=[0.0, 0.0, 0.0],
            command_min=[-0.2, -0.1, -0.4],
            command_max=[0.3, 0.1, 0.4],
            max_tilt_rad=0.35,
            start_tolerance_rad=0.15,
        )
        for joint, motor in zip(self.contract["joint_order"], data["motors"].values()):
            motor.update(
                joint=joint,
                sign=1,
                zero_rad=0.0,
                minimum_rad=-2.5,
                maximum_rad=2.5,
                max_speed_rad_s=15.0,
                max_tracking_error_rad=0.5,
            )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "onboard.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            profile = MotionProfile(path, "policy", self.contract)
            self.assertEqual(profile.state_source, "onboard")
            self.assertEqual(profile.state_topic, "")
            self.assertAlmostEqual(profile.fault_torque_limit_nm, 7.5)

            # Torque ripple slightly above 0x700B limit (6.0 Nm) stays allowed below 7.5 Nm
            observed = {"values": {str(m): [0.0, 0.0] for m in MOTOR_IDS}}
            latest = {m: {"q": 0.0, "dq": 0.0, "torque": 6.8, "temperature": 35.0} for m in MOTOR_IDS}
            profile.observations(observed, latest)
            np.testing.assert_allclose(profile.motor_torques(latest), np.full(12, 6.8, dtype=np.float32))

            # Exceeding fault_torque_limit_nm still triggers protection
            latest[MOTOR_IDS[0]]["torque"] = 7.6
            with self.assertRaisesRegex(RuntimeError, "torque"):
                profile.observations(observed, latest)

            # Invalid fault_torque_limit_nm (< torque_limit_nm) is rejected
            data["fault_torque_limit_nm"] = 5.0
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Fault torque"):
                MotionProfile(path, "policy", self.contract)

            # Unknown onboard_estimator key is rejected
            data["fault_torque_limit_nm"] = 8.0
            data["policy"]["onboard_estimator"]["bogus_key"] = 1.0
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown onboard_estimator"):
                MotionProfile(path, "policy", self.contract)


if __name__ == "__main__":
    unittest.main()
