# Copyright (c) 2026-2027 zh
"""基于 urdf4_rs01.urdf 的进程内本体状态估计器（纯 NumPy）。

利用 12 路电机位置/速度/力矩与 IMU 姿态/角速度，实时解算 URDF4 过渡控制器所需的
世界系机身位置、姿态、线速度、四足触地状态、四足世界平面速度与法向载荷。
支持 preview()/commit() 双阶段提交，与双板 CAN TX 确认机制严格对齐。
"""

from dataclasses import dataclass
import math

import numpy as np


FOOT_ORDER = ("FL", "FR", "RL", "RR")
GRAVITY_M_S2 = 9.81
URDF4_TOTAL_MASS_KG = 12.369865

# 几何与惯性参数逐项取自 unitree_rl_gym/resources/robots/urdf4/urdf/urdf4_rs01.urdf
# （SHA-256: 6e66765a5f2f633480ff5902fff5891a586147867436c6a41433659b12f7ee7f，所有关节 rpy = 0）。
URDF4_LEG_SPECS = {
    "FL": {
        "origins": (
            (0.215, 0.06, 0.01),
            (0.0, 0.0875, 0.0),
            (-0.16579, 0.0, -0.070098),
            (0.186, 0.0, 0.004),
        ),
        "axes": (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
        ),
        "masses": (0.611558171335228, 0.80838560653821, 0.207260014918475, 0.01),
        "coms": (
            (-0.00324462876162739, 0.00104385460168954, 0.000610559442209973),
            (-0.032795928734902, -0.0197875655450689, -0.00870238302310629),
            (0.102242063745997, -1.43221369130753e-5, 0.01256793264961),
            (0.0, 0.0, 0.0),
        ),
    },
    "FR": {
        "origins": (
            (0.215, -0.06, 0.01),
            (0.0, -0.0875, 0.0),
            (-0.16579, 0.0, -0.070098),
            (0.186, 0.0, 0.004),
        ),
        "axes": (
            (1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, -1.0, 0.0),
        ),
        "masses": (0.532099079677959, 0.808385606538209, 0.207260014918475, 0.01),
        "coms": (
            (-0.00372741112765512, -0.00168880482592739, 0.000711617538031781),
            (-0.0327959287349019, 0.019787565545069, -0.00870238302310643),
            (0.102242063745997, -1.43221369130753e-5, 0.0125679326496105),
            (0.0, 0.0, 0.0),
        ),
    },
    "RL": {
        "origins": (
            (-0.215, 0.06, 0.01),
            (0.0, 0.0875, 0.0),
            (-0.16579, 0.0, -0.070098),
            (0.186, 0.0, 0.004),
        ),
        "axes": (
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
        ),
        "masses": (0.532099079677959, 0.80838560653821, 0.207260014918475, 0.01),
        "coms": (
            (0.00372741112765512, 0.00168880482592741, 0.000711617538031791),
            (-0.0327959287349018, -0.019787565545069, -0.00870238302310626),
            (0.102242063745997, -1.43221369130475e-5, 0.01256793264961),
            (0.0, 0.0, 0.0),
        ),
    },
    "RR": {
        "origins": (
            (-0.215, -0.06, 0.01),
            (0.0, -0.0875, 0.0),
            (-0.165789672480304, 0.0, -0.0700983915569642),
            (0.186, 0.0, 0.004),
        ),
        "axes": (
            (-1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, -1.0, 0.0),
        ),
        "masses": (0.611558171335229, 0.808385606538211, 0.207260014918475, 0.01),
        "coms": (
            (0.00324462876162751, -0.00104385460168952, 0.000610559442209968),
            (-0.0327959287349019, 0.0197875655450689, -0.00870238302310628),
            (0.102242063745997, -1.43221369130753e-5, 0.0125679326496099),
            (0.0, 0.0, 0.0),
        ),
    },
}

DEFAULT_ONBOARD_ESTIMATOR_CONFIG = {
    "contact_on_force_n": 10.0,
    "contact_off_force_n": 5.0,
    "force_filter_tau_s": 0.02,
    "velocity_filter_alpha": 0.35,
    "no_stance_velocity_decay": 0.85,
    "slip_residual_threshold_m_s": 0.30,
    "zupt_speed_threshold_m_s": 0.02,
    "zupt_joint_speed_rad_s": 0.08,
    "max_planar_speed_m_s": 1.5,
    "gravity_compensation": True,
}


def _cross3(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rot_vec(r, v):
    return (
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    )


def _mul3(a, b):
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ),
        (
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ),
    )


def _axis_rot_tuple(axis, angle):
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    one_c = 1.0 - c
    return (
        (c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s),
        (y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s),
        (z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c),
    )


def axis_rotation(axis, angle):
    """绕单位坐标轴旋转 angle 弧度的 3x3 旋转矩阵。"""
    return np.array(_axis_rot_tuple(axis, angle), dtype=np.float64)


def rotation_to_quat_xyzw(rotation):
    """用 Shepperd 方法将 3x3 旋转矩阵转换为单位四元数 (x, y, z, w)。"""
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError("Expected a finite 3x3 rotation matrix")
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] >= r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    if quat[3] < 0.0:
        quat = -quat
    norm = float(np.linalg.norm(quat))
    if not math.isfinite(norm) or norm < 1.0e-8:
        raise ValueError("Degenerate rotation matrix")
    return (quat / norm).astype(np.float32)


class Urdf4LegKinematics:
    """URDF4 四条腿的正运动学、足端雅可比、连杆重力力矩与静力学足端反力解算。"""

    def __init__(self, jacobian_damping_m=1.0e-3):
        if not (0.0 <= jacobian_damping_m <= 0.05):
            raise ValueError("Jacobian damping must be in [0, 0.05] m")
        self.damping_sq = float(jacobian_damping_m) ** 2
        self._legs = {}
        self._legs_tuple = {}
        for leg in FOOT_ORDER:
            spec = URDF4_LEG_SPECS[leg]
            origins_t = tuple(tuple(float(c) for c in v) for v in spec["origins"])
            axes_t = tuple(tuple(float(c) for c in a) for a in spec["axes"])
            masses_t = tuple(float(m) for m in spec["masses"])
            coms_t = tuple(tuple(float(c) for c in v) for v in spec["coms"])
            self._legs_tuple[leg] = (origins_t, axes_t, masses_t, coms_t)
            self._legs[leg] = (
                tuple(np.asarray(v, dtype=np.float64) for v in origins_t),
                axes_t,
                masses_t,
                tuple(np.asarray(v, dtype=np.float64) for v in coms_t),
            )

    def _leg_kinematics_raw(self, leg, q0, q1, q2, g_vec):
        origins, axes, masses, coms = self._legs_tuple[leg]

        # Joint 0 (hip)
        p0 = origins[0]
        a0 = axes[0]
        r0 = _axis_rot_tuple(a0, q0)
        rc0 = _rot_vec(r0, coms[0])
        c0 = (p0[0] + rc0[0], p0[1] + rc0[1], p0[2] + rc0[2])

        # Joint 1 (thigh)
        ro1 = _rot_vec(r0, origins[1])
        p1 = (p0[0] + ro1[0], p0[1] + ro1[1], p0[2] + ro1[2])
        a1 = _rot_vec(r0, axes[1])
        r1 = _mul3(r0, _axis_rot_tuple(axes[1], q1))
        rc1 = _rot_vec(r1, coms[1])
        c1 = (p1[0] + rc1[0], p1[1] + rc1[1], p1[2] + rc1[2])

        # Joint 2 (calf)
        ro2 = _rot_vec(r1, origins[2])
        p2 = (p1[0] + ro2[0], p1[1] + ro2[1], p1[2] + ro2[2])
        a2 = _rot_vec(r1, axes[2])
        r2 = _mul3(r1, _axis_rot_tuple(axes[2], q2))
        rc2 = _rot_vec(r2, coms[2])
        c2 = (p2[0] + rc2[0], p2[1] + rc2[1], p2[2] + rc2[2])

        # Fixed foot
        ro3 = _rot_vec(r2, origins[3])
        fp = (p2[0] + ro3[0], p2[1] + ro3[1], p2[2] + ro3[2])

        j0 = _cross3(a0, (fp[0] - p0[0], fp[1] - p0[1], fp[2] - p0[2]))
        j1 = _cross3(a1, (fp[0] - p1[0], fp[1] - p1[1], fp[2] - p1[2]))
        j2 = _cross3(a2, (fp[0] - p2[0], fp[1] - p2[1], fp[2] - p2[2]))
        jac = (
            (j0[0], j1[0], j2[0]),
            (j0[1], j1[1], j2[1]),
            (j0[2], j1[2], j2[2]),
        )

        if g_vec is None:
            tg = (0.0, 0.0, 0.0)
        else:
            gx, gy, gz = g_vec
            jps = (p0, p1, p2)
            jas = (a0, a1, a2)
            cs = (c0, c1, c2, fp)
            t_list = [0.0, 0.0, 0.0]
            for j in range(3):
                pj = jps[j]
                aj = jas[j]
                acc = 0.0
                for k in range(j, 4):
                    ck = cs[k]
                    cr = _cross3(aj, (ck[0] - pj[0], ck[1] - pj[1], ck[2] - pj[2]))
                    acc -= masses[k] * (cr[0] * gx + cr[1] * gy + cr[2] * gz)
                t_list[j] = acc
            tg = (t_list[0], t_list[1], t_list[2])
        return fp, jac, tg

    def leg_kinematics(self, leg, q_leg, gravity_body=None):
        """返回机身系下的足端位置 (3,)、足端雅可比 (3,3) 及重力平衡力矩 (3,)。"""
        q0, q1, q2 = (float(x) for x in np.asarray(q_leg, dtype=np.float64).reshape(3))
        g_vec = None
        if gravity_body is not None:
            gb = np.asarray(gravity_body, dtype=np.float64).reshape(3)
            g_vec = (float(gb[0]) * GRAVITY_M_S2, float(gb[1]) * GRAVITY_M_S2, float(gb[2]) * GRAVITY_M_S2)
        fp, jac, tg = self._leg_kinematics_raw(leg, q0, q1, q2, g_vec)
        return np.array(fp, dtype=np.float64), np.array(jac, dtype=np.float64), np.array(tg, dtype=np.float64)

    def foot_grf_body(self, jacobian, tau_leg, gravity_torque):
        """由关节实测力矩反算地面对足端的反作用力 f_GRF（机身系，站立时 Z>0）。"""
        residual = -(np.asarray(tau_leg, dtype=np.float64).reshape(3) - gravity_torque)
        if self.damping_sq == 0.0:
            return np.linalg.solve(jacobian.T, residual)
        lhs = jacobian @ jacobian.T + self.damping_sq * np.eye(3, dtype=np.float64)
        return np.linalg.solve(lhs, jacobian @ residual)


@dataclass(frozen=True)
class EstimatorSnapshot:
    position_xy: np.ndarray
    velocity_world: np.ndarray
    foot_load: np.ndarray
    contacts: np.ndarray


class OnboardStateEstimator:
    """用 URDF4 本体传感（IMU + 12 路电机）估计 TransitionSensors 所需的 10 项量。"""

    def __init__(
        self,
        *,
        contact_on_force_n=10.0,
        contact_off_force_n=5.0,
        force_filter_tau_s=0.02,
        velocity_filter_alpha=0.35,
        no_stance_velocity_decay=0.85,
        slip_residual_threshold_m_s=0.30,
        zupt_speed_threshold_m_s=0.02,
        zupt_joint_speed_rad_s=0.08,
        max_planar_speed_m_s=1.5,
        gravity_compensation=True,
    ):
        if not (0.0 < contact_off_force_n <= contact_on_force_n <= 100.0):
            raise ValueError("Contact hysteresis thresholds must satisfy 0 < off <= on <= 100 N")
        if not (0.0 <= force_filter_tau_s <= 0.5):
            raise ValueError("Force filter tau must be in [0, 0.5] s")
        if not (0.0 < velocity_filter_alpha <= 1.0 and 0.0 <= no_stance_velocity_decay <= 1.0):
            raise ValueError("Velocity filter alpha must be in (0, 1] and decay in [0, 1]")
        if not (0.0 < slip_residual_threshold_m_s <= 2.0 and 0.0 <= zupt_speed_threshold_m_s <= 0.2):
            raise ValueError("Invalid slip residual or ZUPT speed threshold")
        if not (0.0 <= zupt_joint_speed_rad_s <= 1.0 and 0.2 <= max_planar_speed_m_s <= 5.0):
            raise ValueError("Invalid ZUPT joint speed or max planar speed")
        if type(gravity_compensation) is not bool:
            raise ValueError("gravity_compensation must be boolean")

        self.contact_on = float(contact_on_force_n)
        self.contact_off = float(contact_off_force_n)
        self.force_tau = float(force_filter_tau_s)
        self.vel_alpha = float(velocity_filter_alpha)
        self.no_stance_decay = float(no_stance_velocity_decay)
        self.slip_threshold = float(slip_residual_threshold_m_s)
        self.zupt_speed = float(zupt_speed_threshold_m_s)
        self.zupt_dq = float(zupt_joint_speed_rad_s)
        self.max_planar_speed = float(max_planar_speed_m_s)
        self.gravity_compensation = gravity_compensation

        self.kinematics = Urdf4LegKinematics()
        self.state = EstimatorSnapshot(
            position_xy=np.zeros(2, dtype=np.float64),
            velocity_world=np.zeros(3, dtype=np.float64),
            foot_load=np.zeros(4, dtype=np.float64),
            contacts=np.zeros(4, dtype=bool),
        )

    def _compute_feet(self, q_policy, dq_policy, tau_policy, rotation_wb, gyro_body):
        q = np.asarray(q_policy, dtype=np.float64).reshape(12)
        dq = np.asarray(dq_policy, dtype=np.float64).reshape(12)
        tau = np.asarray(tau_policy, dtype=np.float64).reshape(12)
        rot = np.asarray(rotation_wb, dtype=np.float64).reshape(3, 3)
        omega = np.asarray(gyro_body, dtype=np.float64).reshape(3)
        gravity_body = -rot[2]
        g_vec = (
            (float(gravity_body[0]) * GRAVITY_M_S2, float(gravity_body[1]) * GRAVITY_M_S2, float(gravity_body[2]) * GRAVITY_M_S2)
            if self.gravity_compensation else None
        )

        foot_pos_body = np.empty((4, 3), dtype=np.float64)
        jacs = np.empty((4, 3, 3), dtype=np.float64)
        tau_g = np.empty((4, 3), dtype=np.float64)
        q_list = q.tolist()
        for index, leg in enumerate(FOOT_ORDER):
            base = 3 * index
            fp, jac, tg = self.kinematics._leg_kinematics_raw(leg, q_list[base], q_list[base + 1], q_list[base + 2], g_vec)
            foot_pos_body[index] = fp
            jacs[index] = jac
            tau_g[index] = tg

        dq4 = dq.reshape(4, 3, 1)
        foot_vel_rel_body = (jacs @ dq4).reshape(4, 3) + np.cross(omega, foot_pos_body)
        residual = -(tau.reshape(4, 3) - tau_g)
        damping_sq = self.kinematics.damping_sq
        if damping_sq == 0.0:
            f_body = np.linalg.solve(np.swapaxes(jacs, 1, 2), residual[:, :, None]).reshape(4, 3)
        else:
            lhs = jacs @ np.swapaxes(jacs, 1, 2)
            lhs[:, 0, 0] += damping_sq
            lhs[:, 1, 1] += damping_sq
            lhs[:, 2, 2] += damping_sq
            rhs = jacs @ residual[:, :, None]
            f_body = np.linalg.solve(lhs, rhs).reshape(4, 3)
        raw_load = np.maximum(0.0, f_body @ rot[2])
        return gravity_body, foot_pos_body, foot_vel_rel_body, raw_load

    def _pack(self, snapshot, quaternion_xyzw, gyro_body, gravity_body, q_policy, dq_policy, foot_vel_world_xy):
        return (
            snapshot.position_xy.astype(np.float32),
            quaternion_xyzw.astype(np.float32),
            snapshot.velocity_world.astype(np.float32),
            np.asarray(gyro_body, dtype=np.float32).reshape(3),
            np.asarray(gravity_body, dtype=np.float32).reshape(3),
            np.asarray(q_policy, dtype=np.float32).reshape(12),
            np.asarray(dq_policy, dtype=np.float32).reshape(12),
            snapshot.contacts.astype(bool),
            foot_vel_world_xy.astype(np.float32),
            snapshot.foot_load.astype(np.float32),
        )

    def preview_reset(self, q_policy, dq_policy, tau_policy, rotation_wb, gyro_body):
        """推演静止站立快照，等待 CAN TX 确认后再提交。"""
        rot = np.asarray(rotation_wb, dtype=np.float64).reshape(3, 3)
        gravity_body, _, foot_vel_rel_body, raw_load = self._compute_feet(
            q_policy, dq_policy, tau_policy, rot, gyro_body
        )
        contacts = raw_load >= self.contact_on
        snapshot = EstimatorSnapshot(
            position_xy=np.zeros(2, dtype=np.float64),
            velocity_world=np.zeros(3, dtype=np.float64),
            foot_load=raw_load.copy(),
            contacts=contacts.copy(),
        )
        foot_vel_world = (rot @ foot_vel_rel_body.T).T
        quat_xyzw = rotation_to_quat_xyzw(rot)
        sensors = self._pack(snapshot, quat_xyzw, gyro_body, gravity_body, q_policy, dq_policy, foot_vel_world[:, :2])
        return sensors, snapshot

    def reset(self, q_policy, dq_policy, tau_policy, rotation_wb, gyro_body):
        """以当前静止站立快照初始化估计器，不引入滤波滞后。"""
        sensors, snapshot = self.preview_reset(q_policy, dq_policy, tau_policy, rotation_wb, gyro_body)
        self.commit(snapshot)
        return sensors

    def preview(self, q_policy, dq_policy, tau_policy, rotation_wb, gyro_body, dt=0.02):
        """推演下一帧本体估计结果，不直接写回内部状态；确认 CAN TX 后再调用 commit()。"""
        if not (0.0 < dt <= 0.1):
            raise ValueError("Estimator dt must be in (0, 0.1] s")
        rot = np.asarray(rotation_wb, dtype=np.float64).reshape(3, 3)
        gravity_body, _, foot_vel_rel_body, raw_load = self._compute_feet(
            q_policy, dq_policy, tau_policy, rot, gyro_body
        )
        prev = self.state
        if self.force_tau == 0.0:
            foot_load = raw_load.copy()
        else:
            alpha_f = dt / (self.force_tau + dt)
            foot_load = prev.foot_load + alpha_f * (raw_load - prev.foot_load)
        contacts = np.where(prev.contacts, foot_load >= self.contact_off, foot_load >= self.contact_on)

        # 每条腿由无滑移条件反算的世界系机身速度候选值
        foot_vel_rel_world = (rot @ foot_vel_rel_body.T).T
        base_vel_candidates = -foot_vel_rel_world

        stance_indices = np.flatnonzero(contacts)
        if stance_indices.size > 0:
            candidates = base_vel_candidates[stance_indices]
            if candidates.shape[0] >= 2:
                median_vel = np.median(candidates, axis=0)
                residuals = np.linalg.norm(candidates - median_vel, axis=1)
                inliers = residuals <= self.slip_threshold
                if np.any(inliers):
                    raw_velocity = np.mean(candidates[inliers], axis=0)
                else:
                    raw_velocity = candidates[int(np.argmin(residuals))]
            else:
                raw_velocity = candidates[0]
            velocity_world = prev.velocity_world + self.vel_alpha * (raw_velocity - prev.velocity_world)
        else:
            velocity_world = prev.velocity_world * self.no_stance_decay

        planar_speed = float(np.hypot(velocity_world[0], velocity_world[1]))
        if planar_speed > self.max_planar_speed:
            scale = self.max_planar_speed / planar_speed
            velocity_world[0] *= scale
            velocity_world[1] *= scale

        # 四脚触地且静止时执行零速更新（ZUPT），抑制静止位置积分漂移
        max_dq = float(np.max(np.abs(np.asarray(dq_policy, dtype=np.float64))))
        if contacts.all() and max_dq < self.zupt_dq and planar_speed < self.zupt_speed:
            velocity_world = np.zeros(3, dtype=np.float64)
            position_xy = prev.position_xy.copy()
        else:
            position_xy = prev.position_xy + 0.5 * (prev.velocity_world[:2] + velocity_world[:2]) * dt

        foot_vel_world = velocity_world[None, :] + foot_vel_rel_world
        snapshot = EstimatorSnapshot(
            position_xy=position_xy,
            velocity_world=velocity_world,
            foot_load=foot_load,
            contacts=contacts,
        )
        quat_xyzw = rotation_to_quat_xyzw(rot)
        sensors = self._pack(snapshot, quat_xyzw, gyro_body, gravity_body, q_policy, dq_policy, foot_vel_world[:, :2])
        return sensors, snapshot

    def commit(self, snapshot):
        self.state = snapshot
