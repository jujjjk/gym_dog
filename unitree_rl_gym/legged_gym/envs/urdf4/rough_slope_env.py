# Copyright (c) 2026-2027 zh
"""URDF4 盲走粗糙地面 + 20度持续长坡/横坡 + 矮台阶 10 级地形课程与非对称高程图 Critic 环境（V2）。

V2 修复与升级（针对 run1 审查全部 5 项 P0/P1 缺陷）：
1. 课程晋级/降级改用回合内沿指令方向的累计有效位移（progress_ratio）+ 速度/航向追踪精度 + 存活率，
   且晋级与降级严格互斥，彻底消除多段指令来回抵消导致的误降级。
2. 地形单元扩至 12m × 12m（10×10 格，h_scale=0.06m），每步按机器人实时 (x, y) 同步所属地形列与难度，
   并记录分地形（平地 / 柏油 / 碎石 / 持续坡 / 金字塔坡 / 障碍 / 台阶）实时追踪与存活指标。
3. Col 0 在全部 10 级（Lv.0-9）永久保持 100% 纯平地，Col 1 为柏油微糙；rough_env 仅按当前脚下
   实际所在列（col >= 2）实时判定，绝不在平地或柏油路上虚增 +18 mm 抬腿高度，锁死 Scratch 4500 优雅步态。
4. 新增 2 列直接斜坡出生（Col 4 光滑长坡 0->20°、Col 5 粗糙长坡 0->18°），出生姿态对齐坡面法向 + 随机航向，
   强制覆盖上坡、下坡、左/右横坡上的低速行走、停车、转向与下坡制动；金字塔坡中心平台缩至 1.2 m。
5. slope_threshold = 10.0 关闭顶点水平推移，使 PhysX 碰撞三角网与 ground_height_at / Critic 高程图 0 mm 误差对齐。
"""

import math
import numpy as np
import torch
from isaacgym import gymapi, terrain_utils

from .amp_cts_env import yaw_from_quat
from .blind_config import GracefulFastRealIdCfg, GracefulFastRealIdPPO, GracefulFastRealIdWarm800PPO
from .blind_env import GracefulFastRealIdRobot
from .disturbances import pulse_envelope, quat_rotate_inverse
from .gait_clock import CycleMean


TERRAIN_COL_GROUPS = {
    'flat': (0, 1),
    'asphalt': (2,),
    'gravel': (3,),
    'planar_slope': (4, 5),
    'obstacles_pyr': (6,),
    'stairs_up': (7, 8),
    'stairs_down': (9,),
}


def _fill_constant_roof_slope(t, max_deg, h_scale, v_scale, d):
    """Build a 12m x 12m constant-grade pitched roof ramp:
    - Strictly constant slope = tan(max_deg * d) across the entire 10.8 m central width (y in [0.6, 11.4] m),
      ZERO angle decay off-center!
    - Smoothly zero at all 4 outer edges (x=0, 12m and y=0, 12m) -> 0.000 m boundary cliffs!
    """
    nx, ny = t.height_field_raw.shape
    xs = np.arange(nx, dtype=np.float32) * h_scale
    ys = np.arange(ny, dtype=np.float32) * h_scale
    Lx = (nx - 1) * h_scale
    Ly = (ny - 1) * h_scale
    slope = math.tan(math.radians(float(max_deg) * float(d)))
    edge = 0.60
    crest_half = 0.30
    mid_x = 0.5 * Lx
    # Piecewise linear roof along X: 0 -> ramp up -> flat crest -> ramp down -> 0
    x_dist = np.minimum(xs - edge, (Lx - edge) - xs)
    x_dist = np.clip(x_dist, 0.0, max(0.0, mid_x - crest_half - edge))
    z_x = x_dist * slope
    # Constant 1.0 across central 10.8 m along Y, smooth 0.6 m taper at side edges
    y_fade = np.clip(np.minimum(ys, Ly - ys) / edge, 0.0, 1.0)
    z = z_x[:, None] * y_fade[None, :]
    t.height_field_raw[:] = np.round(z / v_scale).astype(np.int16)


def _stair_params(difficulty, col=8):
    """Return (step_h, tread_m, plat_half_m, n_steps, outer_r_m) for true 90-deg 12m x 12m stairs.
    Smooth Lv.0..9 curriculum: 2.5 cm -> 16.0 cm (eliminates Lv.0 deadlock!).
    Compact center platform (first riser at r = 0.64 m -> meets Step 1 in 1 stride):
      Col 7 (stairs_up short):   6 steps + 3.76 m wide outer flat landing (flat recovery!)
      Col 8 (stairs_up long):   15 steps + 0.88 m outer flat rim (sustained continuous climbing!)
      Col 9 (stairs_down med):   9 steps + 2.80 m wide outer flat landing (flat recovery!)
    """
    step_h = 0.025 + 0.135 * float(difficulty)  # 2.5 cm (Lv.0) -> 16.0 cm (Lv.9)
    tread_m = 0.32
    plat_half_m = 0.32  # inner flat spawn platform extends to plat_half_m + tread_m = 0.64 m (1.28 m x 1.28 m)
    n_steps = 6 if int(col) == 7 else (15 if int(col) == 8 else 9)
    outer_r_m = plat_half_m + n_steps * tread_m
    return step_h, tread_m, plat_half_m, n_steps, outer_r_m


def _fill_analytic_stairs_hf(t, h_scale, v_scale, difficulty, climb_up_outward: bool, col=8):
    """Fill heightfield with EXACT analytic 90-deg stair heights (matching the box trimesh 100%).
    climb_up_outward=True (Col 7,8 stairs_up): center is sunken (-n_steps*step_h), walking outward climbs UP to z=0.
    climb_up_outward=False (Col 9 stairs_down): center is raised (+n_steps*step_h), walking outward climbs DOWN to z=0.
    """
    step_h, tread_m, plat_half_m, n_steps, outer_r_m = _stair_params(difficulty, col=col)
    sign = -1.0 if climb_up_outward else 1.0
    nx, ny = t.height_field_raw.shape
    xs = (np.arange(nx, dtype=np.float32) + 0.5) * h_scale - 0.5 * nx * h_scale
    ys = (np.arange(ny, dtype=np.float32) + 0.5) * h_scale - 0.5 * ny * h_scale
    r_inf = np.maximum(np.abs(xs)[:, None], np.abs(ys)[None, :])
    z = np.zeros((nx, ny), dtype=np.float32)
    inside = r_inf < outer_r_m
    k = np.floor((outer_r_m - r_inf) / tread_m).astype(np.int32) + 1
    k = np.clip(k, 1, n_steps)
    z[inside] = sign * k[inside].astype(np.float32) * step_h
    z[r_inf <= plat_half_m] = sign * float(n_steps) * step_h
    t.height_field_raw[:] = np.round(z / v_scale).astype(np.int16)


def _append_quad(verts, faces, p0, p1, p2, p3):
    """Append a counter-clockwise quad (p0, p1, p2, p3) as two triangles."""
    base = len(verts)
    verts.extend((p0, p1, p2, p3))
    faces.append((base, base + 1, base + 2))
    faces.append((base, base + 2, base + 3))


def _build_vertical_stair_cell_mesh(lx0, ly0, cell_len, cell_wid, difficulty, climb_up_outward: bool, col=8):
    """Build exact 90.000-deg vertical-riser concentric pyramid stair trimesh on [lx0, lx0+L] x [ly0, ly0+W].
    All treads are exact 0.0-deg flat, all risers are exact 90.0-deg vertical walls, outer rim sits at z=0.000 m.
    """
    step_h, tread_m, plat_half_m, n_steps, outer_r_m = _stair_params(difficulty, col=col)
    sign = -1.0 if climb_up_outward else 1.0
    cx = lx0 + 0.5 * cell_len
    cy = ly0 + 0.5 * cell_wid
    half_x = 0.5 * cell_len
    half_y = 0.5 * cell_wid

    verts = []
    faces = []

    def add_ring_top(r_out_x, r_out_y, r_in, z):
        # 4 non-overlapping horizontal strips (CCW viewed from +Z -> normal = +Z)
        # Bottom strip (-Y): [cx-r_out_x, cx+r_out_x] x [cy-r_out_y, cy-r_in]
        _append_quad(verts, faces,
                     (cx - r_out_x, cy - r_out_y, z), (cx + r_out_x, cy - r_out_y, z),
                     (cx + r_out_x, cy - r_in, z), (cx - r_out_x, cy - r_in, z))
        # Top strip (+Y): [cx-r_out_x, cx+r_out_x] x [cy+r_in, cy+r_out_y]
        _append_quad(verts, faces,
                     (cx - r_out_x, cy + r_in, z), (cx + r_out_x, cy + r_in, z),
                     (cx + r_out_x, cy + r_out_y, z), (cx - r_out_x, cy + r_out_y, z))
        # Left strip (-X): [cx-r_out_x, cx-r_in] x [cy-r_in, cy+r_in]
        _append_quad(verts, faces,
                     (cx - r_out_x, cy - r_in, z), (cx - r_in, cy - r_in, z),
                     (cx - r_in, cy + r_in, z), (cx - r_out_x, cy + r_in, z))
        # Right strip (+X): [cx+r_in, cx+r_out_x] x [cy-r_in, cy+r_in]
        _append_quad(verts, faces,
                     (cx + r_in, cy - r_in, z), (cx + r_out_x, cy - r_in, z),
                     (cx + r_out_x, cy + r_in, z), (cx + r_in, cy + r_in, z))

    def add_riser_wall(r, z_out, z_in):
        # Exact 90.0-deg vertical wall at square radius r connecting z_out (outside) to z_in (inside).
        # Winding oriented so triangle normal always points toward the open-air side!
        if z_in > z_out:
            # Raised step (stairs_down): open air is OUTSIDE (normals face -Y, +Y, -X, +X)
            _append_quad(verts, faces, (cx - r, cy - r, z_out), (cx + r, cy - r, z_out), (cx + r, cy - r, z_in), (cx - r, cy - r, z_in))
            _append_quad(verts, faces, (cx + r, cy + r, z_out), (cx - r, cy + r, z_out), (cx - r, cy + r, z_in), (cx + r, cy + r, z_in))
            _append_quad(verts, faces, (cx - r, cy + r, z_out), (cx - r, cy - r, z_out), (cx - r, cy - r, z_in), (cx - r, cy + r, z_in))
            _append_quad(verts, faces, (cx + r, cy - r, z_out), (cx + r, cy + r, z_out), (cx + r, cy + r, z_in), (cx + r, cy - r, z_in))
        else:
            # Sunken step (stairs_up): open air is INSIDE (normals face +Y, -Y, +X, -X)
            _append_quad(verts, faces, (cx + r, cy - r, z_in), (cx - r, cy - r, z_in), (cx - r, cy - r, z_out), (cx + r, cy - r, z_out))
            _append_quad(verts, faces, (cx - r, cy + r, z_in), (cx + r, cy + r, z_in), (cx + r, cy + r, z_out), (cx - r, cy + r, z_out))
            _append_quad(verts, faces, (cx - r, cy - r, z_in), (cx - r, cy + r, z_in), (cx - r, cy + r, z_out), (cx - r, cy - r, z_out))
            _append_quad(verts, faces, (cx + r, cy + r, z_in), (cx + r, cy - r, z_in), (cx + r, cy - r, z_out), (cx + r, cy + r, z_out))

    # Outer flat rim at z = 0.0 connecting seamlessly to cell border
    add_ring_top(half_x, half_y, outer_r_m, 0.0)
    z_prev = 0.0
    for k in range(1, n_steps + 1):
        r_out = outer_r_m - (k - 1) * tread_m
        r_in = outer_r_m - k * tread_m
        z_cur = sign * float(k) * step_h
        add_riser_wall(r_out, z_prev, z_cur)
        add_ring_top(r_out, r_out, r_in, z_cur)
        z_prev = z_cur
    # Center flat spawn platform
    z_center = sign * float(n_steps) * step_h
    _append_quad(
        verts, faces,
        (cx - plat_half_m, cy - plat_half_m, z_center),
        (cx + plat_half_m, cy - plat_half_m, z_center),
        (cx + plat_half_m, cy + plat_half_m, z_center),
        (cx - plat_half_m, cy + plat_half_m, z_center),
    )
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.uint32)


def _make_subterrain(width_px, length_px, h_scale, v_scale, col, difficulty):
    """Build one 12m x 12m boundary-zero subterrain cell (0.000 m cliff across ALL X/Y boundaries)."""
    t = terrain_utils.SubTerrain(
        'sub',
        width=width_px,
        length=length_px,
        vertical_scale=v_scale,
        horizontal_scale=h_scale,
    )
    d = float(difficulty)
    # 10 columns (ALL cell boundaries strictly at z=0 -> ZERO cliffs anywhere on the 10x10 map!):
    #   0,1 (20%): 100% PURE FLAT across ALL levels Lv.0..9 (tall upright speed-graded 302->290mm stance)
    #   2   (10%): Fine asphalt micro-roughness (±3 mm -> ±15 mm, 12 cm bumps, same tall 300->290mm stance)
    #   3   (10%): Dual-frequency sharp gravel (20 cm undulation ±0.8..2.4 cm + 6 cm sharp stone spikes ±0.6..3.0 cm)
    #   4   (10%): Constant-grade 20.0° smooth roof ramp (10.8 m constant-angle width, DIRECT MID-SLOPE SPAWN!)
    #   5   (10%): Constant-grade 18.0° rough roof ramp (+ ±6..20 mm roughness, DIRECT MID-SLOPE SPAWN!)
    #   6   (10%): Alternating discrete obstacles (1.5 -> 6.0 cm) & pyramid slopes (20° up / 18° down)
    #   7,8 (20%): TRUE UP stairs (90.0° vertical box risers, 4.0 -> 16.0 cm, center sunken -> DOUBLE sample density!)
    #   9   (10%): TRUE DOWN stairs (90.0° vertical box risers, 4.0 -> 16.0 cm, center raised -> climbs DOWN outward!)
    if col in (0, 1):
        pass  # Always 100% flat at every difficulty level (20% permanent flat)
    elif col == 2:
        amp = 0.003 + 0.012 * d
        terrain_utils.random_uniform_terrain(
            t, min_height=-amp, max_height=amp, step=0.002, downsampled_scale=0.12
        )
    elif col == 3:
        # Dual-frequency sharp gravel: macro undulation (20 cm) + fine sharp stone-scale spikes (6 cm grid)
        amp_macro = 0.008 + 0.016 * d
        terrain_utils.random_uniform_terrain(
            t, min_height=-amp_macro, max_height=amp_macro, step=0.004, downsampled_scale=0.20
        )
        t_fine = terrain_utils.SubTerrain(
            'gravel_fine', width=width_px, length=length_px,
            vertical_scale=v_scale, horizontal_scale=h_scale,
        )
        amp_fine = 0.006 + 0.024 * d
        terrain_utils.random_uniform_terrain(
            t_fine, min_height=-amp_fine, max_height=amp_fine, step=0.004, downsampled_scale=h_scale
        )
        t.height_field_raw = np.clip(
            t.height_field_raw.astype(np.int32) + t_fine.height_field_raw.astype(np.int32),
            -30000, 30000,
        ).astype(np.int16)
    elif col == 4:
        _fill_constant_roof_slope(t, 20.0, h_scale, v_scale, d)
    elif col == 5:
        _fill_constant_roof_slope(t, 18.0, h_scale, v_scale, d)
        t_r = terrain_utils.SubTerrain(
            'slope_rough', width=width_px, length=length_px,
            vertical_scale=v_scale, horizontal_scale=h_scale,
        )
        amp = 0.006 + 0.014 * d
        terrain_utils.random_uniform_terrain(
            t_r, min_height=-amp, max_height=amp, step=0.003, downsampled_scale=0.18
        )
        t.height_field_raw = np.clip(
            t.height_field_raw.astype(np.int32) + t_r.height_field_raw.astype(np.int32),
            -30000, 30000,
        ).astype(np.int16)
    elif col == 6:
        lv_idx = int(round(d * 9))
        if lv_idx % 3 == 0:
            max_h = 0.015 + 0.045 * d
            terrain_utils.discrete_obstacles_terrain(
                t, max_height=max_h, min_size=0.48, max_size=1.40, num_rects=28, platform_size=1.4
            )
        elif lv_idx % 3 == 1:
            slope = math.tan(math.radians(20.0 * d))
            terrain_utils.pyramid_sloped_terrain(t, slope=slope, platform_size=1.2)
        else:
            slope = -math.tan(math.radians(18.0 * d))
            terrain_utils.pyramid_sloped_terrain(t, slope=slope, platform_size=1.2)
            amp = 0.006 + 0.014 * d
            terrain_utils.random_uniform_terrain(
                t, min_height=-amp, max_height=amp, step=0.003, downsampled_scale=0.18
            )
    elif col in (7, 8):
        _fill_analytic_stairs_hf(t, h_scale, v_scale, d, climb_up_outward=True, col=col)
    else:
        _fill_analytic_stairs_hf(t, h_scale, v_scale, d, climb_up_outward=False, col=col)
    # Smoothly fade outermost 4 pixels (24 cm) to z=0 for heightfield cols 0..6 (stairs cols 7..9 already have 72 cm z=0 rim).
    if col < 7:
        margin = 4
        w = np.ones_like(t.height_field_raw, dtype=np.float32)
        for k in range(margin):
            alpha = float(k) / float(margin)
            w[k, :] = np.minimum(w[k, :], alpha)
            w[-1 - k, :] = np.minimum(w[-1 - k, :], alpha)
            w[:, k] = np.minimum(w[:, k], alpha)
            w[:, -1 - k] = np.minimum(w[:, -1 - k], alpha)
        t.height_field_raw[:] = np.round(t.height_field_raw.astype(np.float32) * w).astype(np.int16)
    return t


def build_rough_slope_heightfield(tcfg):
    """Build deterministic (tot_rows, tot_cols) float32 heightfield (meters) + cell centers."""
    np_state = np.random.get_state()
    np.random.seed(int(tcfg.seed))
    try:
        h_scale = float(tcfg.horizontal_scale)
        v_scale = float(tcfg.vertical_scale)
        num_rows = int(tcfg.num_rows)
        num_cols = int(tcfg.num_cols)
        cell_len_px = int(round(float(tcfg.sub_length_m) / h_scale))
        cell_wid_px = int(round(float(tcfg.sub_width_m) / h_scale))
        border_px = int(round(float(tcfg.border_m) / h_scale))

        tot_rows = num_rows * cell_len_px + 2 * border_px
        tot_cols = num_cols * cell_wid_px + 2 * border_px
        hf_int = np.zeros((tot_rows, tot_cols), dtype=np.int16)
        origins = np.zeros((num_rows, num_cols, 3), dtype=np.float32)

        for col in range(num_cols):
            for row in range(num_rows):
                diff = row / max(1, num_rows - 1)
                sub = _make_subterrain(cell_len_px, cell_wid_px, h_scale, v_scale, col, diff)
                sx = border_px + row * cell_len_px
                sy = border_px + col * cell_wid_px
                hf_int[sx:sx + cell_len_px, sy:sy + cell_wid_px] = sub.height_field_raw

                cx = (row + 0.5) * float(tcfg.sub_length_m)
                cy = (col + 0.5) * float(tcfg.sub_width_m)
                c_x1 = max(0, cell_len_px // 2 - int(round(0.4 / h_scale)))
                c_x2 = min(cell_len_px, cell_len_px // 2 + int(round(0.4 / h_scale)))
                c_y1 = max(0, cell_wid_px // 2 - int(round(0.4 / h_scale)))
                c_y2 = min(cell_wid_px, cell_wid_px // 2 + int(round(0.4 / h_scale)))
                cz = float(np.max(sub.height_field_raw[c_x1:c_x2, c_y1:c_y2])) * v_scale
                origins[row, col] = (cx, cy, cz)
    finally:
        np.random.set_state(np_state)

    height_m = hf_int.astype(np.float32) * v_scale
    origin_xy = (-float(tcfg.border_m), -float(tcfg.border_m))
    return height_m, origins, origin_xy


def _quat_from_normal_and_yaw(normal_w, yaw_rad):
    """Construct xyzw IsaacGym quaternion whose body +Z aligns with normal_w and heading aligns with yaw_rad."""
    n = normal_w / normal_w.norm(dim=1, keepdim=True).clamp(min=1e-6)
    hx = torch.cos(yaw_rad)
    hy = torch.sin(yaw_rad)
    h = torch.stack((hx, hy, torch.zeros_like(hx)), dim=1)
    # Project horizontal heading onto slope tangent plane: x_axis = normalize(h - (h·n)*n)
    x_axis = h - (h * n).sum(dim=1, keepdim=True) * n
    x_axis = x_axis / x_axis.norm(dim=1, keepdim=True).clamp(min=1e-6)
    y_axis = torch.cross(n, x_axis, dim=1)
    y_axis = y_axis / y_axis.norm(dim=1, keepdim=True).clamp(min=1e-6)

    # Rotation matrix columns = [x_axis, y_axis, n] -> convert to xyzw quaternion (Shepperd/trace form)
    r00, r10, r20 = x_axis[:, 0], x_axis[:, 1], x_axis[:, 2]
    r01, r11, r21 = y_axis[:, 0], y_axis[:, 1], y_axis[:, 2]
    r02, r12, r22 = n[:, 0], n[:, 1], n[:, 2]
    tr = r00 + r11 + r22
    # Since n_z > 0.90 (<=25 deg slope), handle both general trace > 0 and yaw near +-pi cleanly
    s_w = torch.sqrt((tr + 1.0).clamp(min=1e-8)) * 2.0
    q_w = torch.stack(((r21 - r12) / s_w, (r02 - r20) / s_w, (r10 - r01) / s_w, 0.25 * s_w), dim=1)

    s_z = torch.sqrt((1.0 + r22 - r00 - r11).clamp(min=1e-8)) * 2.0
    q_z = torch.stack(((r02 + r20) / s_z, (r12 + r21) / s_z, 0.25 * s_z, (r10 - r01) / s_z), dim=1)

    q = torch.where((tr > 0.0)[:, None], q_w, q_z)
    q = q / q.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return q


class RoughSlopeCfg(GracefulFastRealIdCfg):
    """URDF4 盲走粗糙地面 + 20° 持续长坡/横坡 + 矮台阶（V2：修复课程、永久平地、实时格归属、零顶移）。"""

    class env(GracefulFastRealIdCfg.env):
        # 93 (原特权状态) + 121 (11x11 局部高程图) + 3 (局部地形法向量) = 217
        num_privileged_obs = 217
        episode_length_s = 20.

    class terrain(GracefulFastRealIdCfg.terrain):
        # 地面摩擦降至 0.05，配合对数均匀足底摩擦 [0.15, 3.95] 经 PhysX Average 后得真实 μ_eff ∈ [0.10, 2.00]
        static_friction = 0.05
        dynamic_friction = 0.05
        restitution = 0.0

    class rough_slope_terrain:
        seed = 20261222
        num_rows = 10          # 难度 0..9 (0.0 -> 1.0)
        num_cols = 10          # 0-1 纯平地(20%), 2 柏油, 3 双频尖锐碎石, 4-5 20°持续长坡, 6 金字塔坡, 7 障碍, 8 上台阶(4->16cm), 9 下台阶(4->16cm)
        sub_length_m = 12.0
        sub_width_m = 12.0
        border_m = 4.0
        horizontal_scale = 0.06
        vertical_scale = 0.002
        # slope_threshold=None 完全关闭 convert_heightfield_to_trimesh 的顶点水平推移，
        # 保证 PhysX 碰撞面与 ground_height_at / Critic 高程图 0.000 mm 误差一致！
        slope_threshold = None
        curriculum_enabled = True
        initial_max_level = 2  # 初始分布在难度 0..2，随追踪达标平滑晋级至 9 (16 cm 台阶 / 20° 陡坡)
        promote_progress_ratio = 0.72
        demote_progress_ratio = 0.45
        promote_max_vel_err = 0.26
        promote_max_yaw_err = 0.35
        # 台阶专享晋级门槛：Lv.0=2.5cm 平滑起步，消除死锁直通 Lv.9 (16 cm)
        stair_initial_max_level = 2
        stair_promote_progress_ratio = 0.50
        stair_demote_progress_ratio = 0.25
        stair_promote_max_vel_err = 0.48
        stair_promote_max_yaw_err = 0.45
        min_eval_moving_s = 2.0
        spawn_jitter_m = 0.40
        planar_slope_spawn_jitter_m = 1.20
        # 11x11 车身局部高程采样点（仅 Critic 可见，扩至 +-0.65 m 提前看清前方 2 级 16 cm 台阶）
        scan_x = [-0.65, -0.52, -0.39, -0.26, -0.13, 0.0, 0.13, 0.26, 0.39, 0.52, 0.65]
        scan_y = [-0.40, -0.32, -0.24, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24, 0.32, 0.40]

    class commands(GracefulFastRealIdCfg.commands):
        stand_probability = .10
        resampling_time = 5.
        single_axis_probability = .55
        frontier_probability = .15
        axis_replay_probability = .25
        diagonal_fraction = .25
        forward_speeds = [.20, .35, .55, .80, 1.10, 1.45, 1.80]
        lateral_speeds = [.15, .25, .40]

        class ranges(GracefulFastRealIdCfg.commands.ranges):
            lin_vel_x = [-.65, 1.80]
            lin_vel_y = [-.40, .40]
            ang_vel_yaw = [-1.25, 1.25]

    class command_curriculum(GracefulFastRealIdCfg.command_curriculum):
        enabled = True
        initial_level = .55
        level_step = .08
        min_linear_tracking = .68
        min_yaw_tracking = .60
        min_timeout_fraction = .80
        ema_rate = .12

    class domain_rand(GracefulFastRealIdCfg.domain_rand):
        # 配合地面 static_friction=0.05 + 对数均匀采样，真实有效摩擦 μ_eff ∈ [0.10, 2.00]
        # 完整覆盖湿滑瓷砖/冰面 (0.10-0.25)、松碎石 (0.30-0.55)、水泥 (0.6-1.0) 与高抓地柏油 (1.2-2.0)
        friction_range = [0.15, 3.95]
        effective_friction_range = [0.10, 2.00]
        randomize_restitution = True
        restitution_range = [0.0, 0.25]

    class push(GracefulFastRealIdCfg.push):
        enabled = True
        peak_force_n = [10., 32.]
        duration_s = [0.12, 0.25]
        interval_s = [5.0, 9.0]
        first_delay_s = [2.0, 5.0]
        initial_strength = 0.25
        ramp_s = 120.0

    class gait(GracefulFastRealIdCfg.gait):
        # 平地（col 0..1）恢复轻盈高抬腿（0.30m/s ~66mm, 0.80m/s ~83mm, 1.50m/s ~107mm），告别 40mm 小碎步！
        # 16 cm 直角台阶（col 7..9）按难度平滑升至 85-195 mm 净空目标（相对每腿自己的起跳踏面）
        walking_peak_m = .056
        forward_peak_gain = .034
        rough_extra_m = .018
        stairs_extra_base_m = .045
        stairs_extra_level_m = .095
        clearance_speed_max = 1.8
        max_peak_m = .115
        max_peak_stairs_m = .195
        air_time_slow_s = .21
        air_time_fast_s = .150
        air_time_speed_max = 1.8
        flight_allow_speed_start = 1.15
        flight_allow_speed_full = 1.55

    class rewards(GracefulFastRealIdCfg.rewards):
        tracking_sigma = .15
        yaw_tracking_sigma = .15
        # 碎石/斜坡/台阶灵活 270 mm 基准，允许爬楼与崎岖地形自由下蹲/重心转移
        base_height_target = .270
        # 纯平地（Col 0,1）回归 URDF4 最舒展挺拔的黄金区间：慢走 286 mm -> 高速 276 mm（不塌腰、不踩高跷！）
        flat_base_height_slow = .286
        flat_base_height_fast = .276
        asphalt_base_height_slow = .282
        asphalt_base_height_fast = .274
        min_base_height_m = .125
        max_contact_force = 95.0
        max_contact_force_fast = 125.0

        class scales(GracefulFastRealIdCfg.rewards.scales):
            tracking_lin_vel = 2.8
            tracking_ang_vel = 1.20
            orientation = -6.5
            lin_vel_z = -2.2
            ang_vel_xy = -.22
            base_height = -42.0
            # 纯平地轻度辅助高姿奖励（绝不压过抬脚与速度追踪，且绝不在楼梯格发分！）
            flat_height_bonus = .45
            diagonal_support = .85
            feet_clearance = 1.85
            swing_peak_balance = 1.00
            feet_air_time = 2.00
            swing_knee_fold = -2.0
            # 轻度立面碰撞惩罚（-0.35）：避免吓退第 1 阶探索，同时自然淘汰反复踢墙
            feet_stumble = -.35
            # 做减法：关闭互相打架的遇阻冷却/静音状态机，靠纯粹速度追踪 + 每腿独立高净空自然学会连续盲爬！
            stumble_lift_reflex = .0
            stair_clean_climb = .0
            feet_slip = -.40
            collision = -1.2
            hip_deviation = -4.0
            foot_x_center = -25.0
            soft_landing = -2.2
            feet_contact_forces = -.015
            electrical_load = -.032
            action_rate = -.014
            raw_torque_over_peak = -.60
            line_tracking = .45
            flat_a3600_ac_anchor = .0


class RoughSlopeWarm4500PPO(GracefulFastRealIdPPO):
    """方案 A：纯 MLP 从头训练（不继承低趴旧模型，彻底释放平地 290-300mm 昂首高姿与 16cm 连续爬楼能力）+ 217 维高程图 Critic。"""

    class policy(GracefulFastRealIdPPO.policy):
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        init_noise_std = .65

    class algorithm(GracefulFastRealIdPPO.algorithm):
        learning_rate = 1.0e-3
        schedule = 'adaptive'
        desired_kl = .01
        entropy_coef = .0030
        num_learning_epochs = 5
        num_mini_batches = 4
        clip_param = .2

    class runner(GracefulFastRealIdPPO.runner):
        experiment_name = 'urdf4_rough_slope_mlp_scratch'
        source_checkpoint = None
        critic_warmup_iters = 0
        min_std = .05
        max_std = .75
        save_interval = 100
        max_iterations = 5000


class RoughSlopeHIMLocoPPO(GracefulFastRealIdPPO):
    """方案 B：HIMLoco（对比学习混合内部模型 + 速度估计 + 217 维特权高程图 Critic，从头训练不继承低趴模型）。"""

    class policy(GracefulFastRealIdPPO.policy):
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        encoder_hidden_dims = [256, 128]
        latent_dim = 16
        init_noise_std = .65

    class algorithm(GracefulFastRealIdPPO.algorithm):
        learning_rate = 1.0e-3
        him_learning_rate = 1.0e-3
        vel_loss_coef = 1.0
        swap_loss_coef = 1.0
        him_temperature = 0.1
        schedule = 'adaptive'
        desired_kl = .01
        entropy_coef = .0030
        num_learning_epochs = 5
        num_mini_batches = 4
        clip_param = .2

    class runner(GracefulFastRealIdPPO.runner):
        experiment_name = 'urdf4_rough_slope_himloco'
        anchor_checkpoint = None
        min_std = .05
        max_std = .75
        save_interval = 100
        max_iterations = 5000


class RoughSlopeRobot(GracefulFastRealIdRobot):
    """10 级粗糙地形/恒定 20° 屋脊坡/90° 直角 16cm 台阶 + 分段宽摩擦 + 单次 GPU 写入 + 平地 AC 步态锚定。"""

    def _terrain_friction(self, mu_eff):
        col0 = np.arange(self.num_envs) % self.cfg.rough_slope_terrain.num_cols == 0
        mu_eff[col0] = np.random.uniform(0.55, 1.35, int(col0.sum()))

    def _process_rigid_shape_props(self, props, env_id):
        dr = self.cfg.domain_rand
        if env_id == 0:
            if dr.randomize_friction:
                g_fric = float(self.cfg.terrain.static_friction)
                # 实用分段有效摩擦分布 μ_eff ∈ [0.10, 2.00]：
                #   5% 极滑 [0.10, 0.25] | 15% 湿滑 [0.25, 0.50] | 55% 常态 [0.50, 1.20]
                #   20% 高抓地 [1.20, 1.60] | 5% 极高抓地 [1.60, 2.00]
                # 且 Col 0（纯平地主锚点列）锁定常态 [0.55, 1.35]，Col 1 保留全分段覆盖平地极滑恢复！
                u = np.random.random(self.num_envs)
                mu_eff = np.empty(self.num_envs, dtype=np.float64)
                bins = [
                    (0.00, 0.05, 0.10, 0.25),
                    (0.05, 0.20, 0.25, 0.50),
                    (0.20, 0.75, 0.50, 1.20),
                    (0.75, 0.95, 1.20, 1.60),
                    (0.95, 1.01, 1.60, 2.00),
                ]
                for p0, p1, lo, hi in bins:
                    m = (u >= p0) & (u < p1)
                    if m.any():
                        mu_eff[m] = np.random.uniform(lo, hi, int(m.sum()))
                self._terrain_friction(mu_eff)
                self._shape_friction = np.clip(2.0 * mu_eff - g_fric, dr.friction_range[0], dr.friction_range[1])
            else:
                self._shape_friction = np.full(self.num_envs, self.cfg.terrain.static_friction)
            restitution = dr.restitution_range if dr.randomize_restitution else [self.cfg.terrain.restitution] * 2
            self._shape_restitution = np.random.uniform(restitution[0], restitution[1], self.num_envs)
        for shape in props:
            shape.friction = float(self._shape_friction[env_id])
            shape.restitution = float(self._shape_restitution[env_id])
        return props

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        if len(env_ids) and self.command_override is None and hasattr(self, 'current_terrain_col'):
            # 楼梯格（Col 7,8,9）80% 采样有效前进爬梯速度 (0.35..0.85 m/s)，确保狗子主动迈出平台攀爬而非原地打转
            on_stairs = self.current_terrain_col[env_ids] >= 7
            if on_stairs.any():
                s_ids = env_ids[on_stairs]
                n_s = len(s_ids)
                fwd_mask = torch.rand(n_s, device=self.device) < 0.80
                vx_fwd = torch.empty(n_s, device=self.device).uniform_(0.35, 0.85)
                vy_fwd = torch.empty(n_s, device=self.device).uniform_(-0.12, 0.12)
                wy_fwd = torch.empty(n_s, device=self.device).uniform_(-0.30, 0.30)
                self.commands[s_ids, 0] = torch.where(fwd_mask, vx_fwd, self.commands[s_ids, 0].clamp(-0.45, 0.85))
                self.commands[s_ids, 1] = torch.where(fwd_mask, vy_fwd, self.commands[s_ids, 1].clamp(-0.25, 0.25))
                self.commands[s_ids, 2] = torch.where(fwd_mask, wy_fwd, self.commands[s_ids, 2].clamp(-0.80, 0.80))

    def _create_ground_plane(self):
        tcfg = self.cfg.rough_slope_terrain
        height_m, origins, origin_xy = build_rough_slope_heightfield(tcfg)
        self.terrain_origin_xy = origin_xy
        self.terrain_grid_m = float(tcfg.horizontal_scale)
        self.terrain_sub_len_m = float(tcfg.sub_length_m)
        self.terrain_sub_wid_m = float(tcfg.sub_width_m)
        self.terrain_cell_origins = torch.as_tensor(origins, device=self.device, dtype=torch.float32)
        self.terrain_num_rows = int(tcfg.num_rows)
        self.terrain_num_cols = int(tcfg.num_cols)
        self.terrain_x_bounds = (
            origin_xy[0] + 0.5,
            origin_xy[0] + (height_m.shape[0] - 1) * self.terrain_grid_m - 0.5,
        )
        self.terrain_y_bounds = (
            origin_xy[1] + 0.5,
            origin_xy[1] + (height_m.shape[1] - 1) * self.terrain_grid_m - 0.5,
        )

        st = None if tcfg.slope_threshold is None else float(tcfg.slope_threshold)
        vertices, faces = terrain_utils.convert_heightfield_to_trimesh(
            height_m, self.terrain_grid_m, 1.0, st
        )
        # Replace heightfield triangles inside stair columns (Col 7, 8 & 9) with EXACT 90.000-deg vertical box-stair trimesh!
        b_m = float(tcfg.border_m)
        s_len = self.terrain_sub_len_m
        s_wid = self.terrain_sub_wid_m
        stair_y_lo = b_m + 7.0 * s_wid
        stair_y_hi = b_m + 10.0 * s_wid
        stair_x_lo = b_m
        stair_x_hi = b_m + self.terrain_num_rows * s_len
        centroids = vertices[faces].mean(axis=1)
        in_stairs = (
            (centroids[:, 0] > stair_x_lo) & (centroids[:, 0] < stair_x_hi)
            & (centroids[:, 1] > stair_y_lo) & (centroids[:, 1] < stair_y_hi)
        )
        faces_keep = faces[~in_stairs]

        mesh_verts = [vertices]
        mesh_faces = [faces_keep]
        v_offset = len(vertices)
        for col in (7, 8, 9):
            climb_up = (col in (7, 8))
            for row in range(self.terrain_num_rows):
                diff = row / max(1, self.terrain_num_rows - 1)
                lx0 = b_m + row * s_len
                ly0 = b_m + col * s_wid
                sv, sf = _build_vertical_stair_cell_mesh(lx0, ly0, s_len, s_wid, diff, climb_up_outward=climb_up, col=col)
                mesh_verts.append(sv)
                mesh_faces.append(sf + v_offset)
                v_offset += len(sv)
        all_vertices = np.concatenate(mesh_verts, axis=0).astype(np.float32)
        all_faces = np.concatenate(mesh_faces, axis=0).astype(np.uint32)

        params = gymapi.TriangleMeshParams()
        params.nb_vertices, params.nb_triangles = len(all_vertices), len(all_faces)
        params.transform.p.x, params.transform.p.y = origin_xy
        params.static_friction = self.cfg.terrain.static_friction
        params.dynamic_friction = self.cfg.terrain.dynamic_friction
        params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, all_vertices.flatten(), all_faces.flatten(), params)
        self.terrain_heights = torch.as_tensor(height_m, device=self.device, dtype=torch.float32)
        self.terrain_xy_offset = self.terrain_heights.new_tensor(origin_xy)

    def ground_height_at(self, xy):
        """Exact height lookup: bilinear trimesh on Col 0..6 + EXACT analytic 90.000-deg step height on Col 7,8,9 (0.000 mm edge error!)."""
        z = super().ground_height_at(xy)
        x = xy[..., 0]
        y = xy[..., 1]
        s_len = self.terrain_sub_len_m
        s_wid = self.terrain_sub_wid_m
        in_stairs = (
            (x >= 0.0) & (x < self.terrain_num_rows * s_len)
            & (y >= 7.0 * s_wid) & (y < 10.0 * s_wid)
        )
        if not bool(in_stairs.any()):
            return z
        row = torch.floor(x / s_len).long().clamp(0, self.terrain_num_rows - 1)
        col = torch.floor(y / s_wid).long().clamp(7, 9)
        cx = (row.float() + 0.5) * s_len
        cy = (col.float() + 0.5) * s_wid
        r_inf = torch.maximum((x - cx).abs(), (y - cy).abs())
        diff = row.float() / max(1.0, float(self.terrain_num_rows - 1))
        step_h = 0.025 + 0.135 * diff
        sign = torch.where(col <= 8, torch.full_like(step_h, -1.0), torch.ones_like(step_h))
        # Exact match to _stair_params(col): plat_half=0.32, Col 7=6 steps (outer_r=2.24), Col 8=15 (5.12), Col 9=9 (3.20)
        n_steps_t = torch.where(
            col == 7, torch.full_like(step_h, 6.0),
            torch.where(col == 8, torch.full_like(step_h, 15.0), torch.full_like(step_h, 9.0)),
        )
        outer_r_t = 0.32 + n_steps_t * 0.32
        k = torch.floor((outer_r_t - r_inf) / 0.32).clamp(min=0.0)
        k = torch.minimum(k, n_steps_t - 1.0) + 1.0
        z_stair = torch.where(
            r_inf >= outer_r_t,
            torch.zeros_like(z),
            torch.where(r_inf <= 0.32, sign * n_steps_t * step_h, sign * k * step_h),
        )
        return torch.where(in_stairs, z_stair, z)

    def _cell_coords_from_xy(self, xy):
        row = torch.floor(xy[:, 0] / self.terrain_sub_len_m).long().clamp(0, self.terrain_num_rows - 1)
        col = torch.floor(xy[:, 1] / self.terrain_sub_wid_m).long().clamp(0, self.terrain_num_cols - 1)
        return row, col

    def _get_env_origins(self):
        self.custom_origins = True
        tcfg = self.cfg.rough_slope_terrain
        ids = torch.arange(self.num_envs, device=self.device)
        self.terrain_types = ids % self.terrain_num_cols
        if tcfg.curriculum_enabled and not self.cfg.env.test:
            init_max = min(int(tcfg.initial_max_level), self.terrain_num_rows - 1)
            self.terrain_levels = torch.randint(0, init_max + 1, (self.num_envs,), device=self.device)
            st_max = min(int(getattr(tcfg, 'stair_initial_max_level', 3)), self.terrain_num_rows - 1)
            on_st = self.terrain_types >= 7
            if on_st.any():
                self.terrain_levels[on_st] = torch.randint(0, st_max + 1, (int(on_st.sum().item()),), device=self.device)
        else:
            self.terrain_levels = torch.randint(0, self.terrain_num_rows, (self.num_envs,), device=self.device)
        self.current_terrain_level = self.terrain_levels.clone()
        self.current_terrain_col = self.terrain_types.clone()
        self.terrain_family = self.terrain_types
        # 严格只对碎石/坡/障碍/台阶（col >= 3）启用 rough_env 净空加成，永久保护纯平地(0,1)与柏油(2)步态！
        self.rough_env = self.current_terrain_col >= 3
        self.env_origins = torch.zeros(self.num_envs, 3, device=self.device)
        self._refresh_spawn_origins(ids)

    def _refresh_spawn_origins(self, env_ids):
        tcfg = self.cfg.rough_slope_terrain
        origins = self.terrain_cell_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]].clone()
        if not self.cfg.env.test:
            is_planar = (self.terrain_types[env_ids] == 4) | (self.terrain_types[env_ids] == 5)
            j_std = float(tcfg.spawn_jitter_m)
            # On Col 4 & 5 (constant-grade 20° roof ramps, 10.8 m wide), spawn DIRECTLY on the middle
            # of either the uphill or downhill constant-grade face (x = +-2.8 ± 0.7 m, y = +-2.5 m),
            # giving 100% constant 20° uphill, downhill, and cross-slope traversal with ZERO cliffs!
            if is_planar.any():
                n_p = int(is_planar.sum().item())
                side = torch.where(torch.rand(n_p, device=self.device) < 0.5, -2.8, 2.8)
                dx = side + torch.empty(n_p, device=self.device).uniform_(-0.7, 0.7)
                dy = torch.empty(n_p, device=self.device).uniform_(-2.5, 2.5)
                origins[is_planar, 0] += dx
                origins[is_planar, 1] += dy
            is_stair_s = self.terrain_types[env_ids] >= 7
            other_mask = (~is_planar) & (~is_stair_s)
            if is_stair_s.any():
                n_st = int(is_stair_s.sum().item())
                origins[is_stair_s, :2] += torch.empty((n_st, 2), device=self.device).uniform_(-0.16, 0.16)
            if other_mask.any():
                n_s = int(other_mask.sum().item())
                origins[other_mask, :2] += torch.empty((n_s, 2), device=self.device).uniform_(-j_std, j_std)
        origins[:, 2] = self.ground_height_at(origins[:, :2])
        self.env_origins[env_ids] = origins

    def _init_buffers(self):
        super()._init_buffers()
        tcfg = self.cfg.rough_slope_terrain
        xs = torch.tensor(tcfg.scan_x, device=self.device, dtype=torch.float32)
        ys = torch.tensor(tcfg.scan_y, device=self.device, dtype=torch.float32)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')
        self.scan_points_local = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=1)  # [121, 2]
        self.local_terrain_normal = torch.zeros(self.num_envs, 3, device=self.device)
        self.local_terrain_normal[:, 2] = 1.0
        # 沿指令方向的累计有效进展指标（抗多段指令折返抵消）
        self.episode_cmd_distance = torch.zeros(self.num_envs, device=self.device)
        self.episode_cmd_progress = torch.zeros(self.num_envs, device=self.device)
        self.episode_vel_err_sum = torch.zeros(self.num_envs, device=self.device)
        self.episode_yaw_err_sum = torch.zeros(self.num_envs, device=self.device)
        self.episode_moving_time = torch.zeros(self.num_envs, device=self.device)
        self.anchor_action = torch.zeros_like(self.actions)
        self.has_anchor = False
        # 1-cycle (25 steps = 0.50 s) rolling DC buffers for AC-only flat A3600 gait waveform anchoring
        self.act_dc_buf = CycleMean(self.num_envs, self.num_actions, 25, self.device)
        self.anc_dc_buf = CycleMean(self.num_envs, self.num_actions, 25, self.device)
        # Per-leg anti-hack stumble-lift reflex + per-leg stance takeoff height + event-driven stair mode (0.80 s)
        self.stumble_timer = torch.zeros(self.num_envs, 4, device=self.device)
        self.stumble_cooldown = torch.zeros(self.num_envs, 4, device=self.device)
        self.stumble_z0 = torch.zeros(self.num_envs, 4, device=self.device)
        self.stumble_gz0 = torch.zeros(self.num_envs, 4, device=self.device)
        self.last_stance_gz = torch.zeros(self.num_envs, 4, device=self.device)
        self.stair_mode_timer = torch.zeros(self.num_envs, device=self.device)
        self.stair_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.recent_kick_timer = torch.zeros(self.num_envs, device=self.device)
        # All-4-feet vertical stair progress trackers (for real >=4-step all-feet curriculum & clean climb reward)
        self.episode_start_gz = torch.zeros(self.num_envs, device=self.device)
        self.episode_max_gz = torch.zeros(self.num_envs, device=self.device)
        self.episode_min_gz = torch.zeros(self.num_envs, device=self.device)
        self.prev_feet_gz_mean = torch.zeros(self.num_envs, device=self.device)
        self.feet_gz_mean = torch.zeros(self.num_envs, device=self.device)
        self.prev_ground_z = torch.zeros(self.num_envs, device=self.device)
        self.ground_z = torch.zeros(self.num_envs, device=self.device)

    def _terrain_normal_at(self, xy):
        """World-frame local terrain unit normal: finite differences on Col 0..6, and SMOOTH MACRO SLOPE NORMAL on Col 7..9 stairs!
        Allows natural nose-up pitch (+15..26 deg) when climbing UP stairs and nose-down (-15..26 deg) when descending!
        """
        d = 0.20
        dx = xy.new_tensor([d, 0.0])
        dy = xy.new_tensor([0.0, d])
        dz_dx = (self.ground_height_at(xy + dx) - self.ground_height_at(xy - dx)) / (2.0 * d)
        dz_dy = (self.ground_height_at(xy + dy) - self.ground_height_at(xy - dy)) / (2.0 * d)
        n = torch.stack((-dz_dx, -dz_dy, torch.ones_like(dz_dx)), dim=1)
        n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)

        x = xy[:, 0]
        y = xy[:, 1]
        s_len = self.terrain_sub_len_m
        s_wid = self.terrain_sub_wid_m
        in_stairs = (
            (x >= 0.0) & (x < self.terrain_num_rows * s_len)
            & (y >= 7.0 * s_wid) & (y < 10.0 * s_wid)
        )
        if not bool(in_stairs.any()):
            return n
        row = torch.floor(x / s_len).long().clamp(0, self.terrain_num_rows - 1)
        col = torch.floor(y / s_wid).long().clamp(7, 9)
        cx = (row.float() + 0.5) * s_len
        cy = (col.float() + 0.5) * s_wid
        rx = x - cx
        ry = y - cy
        r_inf = torch.maximum(rx.abs(), ry.abs())
        # Smooth macro slope active strictly on stair rings (0.62 m < r_inf < outer_r - 0.02 m); exact vertical (0,0,1) on start platform & outer flat landings!
        n_steps_t = torch.where(
            col == 7, torch.full_like(r_inf, 6.0),
            torch.where(col == 8, torch.full_like(r_inf, 15.0), torch.full_like(r_inf, 9.0)),
        )
        outer_r_t = 0.32 + n_steps_t * 0.32
        on_steps = in_stairs & (r_inf > 0.62) & (r_inf < (outer_r_t - 0.02))
        diff = row.float() / max(1.0, float(self.terrain_num_rows - 1))
        step_h = 0.025 + 0.135 * diff
        macro_slope = step_h / 0.32  # up to tan(26.6 deg) = 0.50 at Lv.9 (16 cm / 32 cm)
        # On Col 7,8 (stairs_up): outward climbs UP -> upward normal tilts INWARD (-ux, -uy)
        # On Col 9 (stairs_down): outward climbs DOWN -> upward normal tilts OUTWARD (+ux, +uy)
        dir_sign = torch.where(col <= 8, torch.full_like(macro_slope, -1.0), torch.ones_like(macro_slope))
        x_dom = rx.abs() >= ry.abs()
        ux = torch.where(x_dom, torch.sign(rx), torch.zeros_like(rx))
        uy = torch.where(x_dom, torch.zeros_like(ry), torch.sign(ry))
        nx_st = dir_sign * macro_slope * ux
        ny_st = dir_sign * macro_slope * uy
        n_st = torch.stack((nx_st, ny_st, torch.ones_like(nx_st)), dim=1)
        n_st = n_st / n_st.norm(dim=1, keepdim=True).clamp(min=1e-6)
        n_flat = n_st.new_tensor([0.0, 0.0, 1.0]).expand_as(n_st)
        n_stair_all = torch.where(on_steps.unsqueeze(1), n_st, n_flat)
        return torch.where(in_stairs.unsqueeze(1), n_stair_all, n)

    def _measure_local_heights(self):
        """11x11 yaw-aligned terrain height scan around base (meters below trunk), clipped to [-1, 1]."""
        yaw = yaw_from_quat(self.root_states[:, 3:7])
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        lx = self.scan_points_local[None, :, 0]
        ly = self.scan_points_local[None, :, 1]
        wx = self.root_states[:, 0:1] + cy[:, None] * lx - sy[:, None] * ly
        wy = self.root_states[:, 1:2] + sy[:, None] * lx + cy[:, None] * ly
        pts = torch.stack((wx, wy), dim=-1)  # [N, 121, 2]
        gz = self.ground_height_at(pts)
        rel = (self.root_states[:, 2:3] - gz - self.cfg.rewards.base_height_target).clamp(-1.0, 1.0)
        return rel

    def _update_terrain_curriculum(self, env_ids):
        tcfg = self.cfg.rough_slope_terrain
        if not (tcfg.curriculum_enabled and not self.cfg.env.test) or len(env_ids) == 0:
            return
        moving_s = self.episode_moving_time[env_ids]
        cmd_dist = self.episode_cmd_distance[env_ids].clamp(min=0.5)
        prog_ratio = self.episode_cmd_progress[env_ids] / cmd_dist
        mean_vel_err = self.episode_vel_err_sum[env_ids] / moving_s.clamp(min=1e-3)
        mean_yaw_err = self.episode_yaw_err_sum[env_ids] / moving_s.clamp(min=1e-3)
        survived = self.time_out_buf[env_ids]
        has_motion = moving_s >= float(tcfg.min_eval_moving_s)

        # 只对真正跑过至少 2 拍的回合做课程更新（跳过 env.reset() 初始化时的空重置误降级）
        valid_ep = self.episode_steps[env_ids] >= 2
        t_col = self.terrain_types[env_ids]
        is_stair_up = (t_col == 7) | (t_col == 8)
        is_stair_dn = (t_col == 9)
        is_stair = is_stair_up | is_stair_dn
        diff_e = self.terrain_levels[env_ids].float() / max(1.0, float(self.terrain_num_rows - 1))
        step_h_e = 0.025 + 0.135 * diff_e
        steps_up = (self.episode_max_gz[env_ids] - self.episode_start_gz[env_ids]) / step_h_e.clamp(min=0.02)
        steps_dn = (self.episode_start_gz[env_ids] - self.episode_min_gz[env_ids]) / step_h_e.clamp(min=0.02)
        steps_done = torch.where(is_stair_up, steps_up, steps_dn)

        # 非台阶：沿指令方向进度 + 速度/航向误差；台阶：全四足真实跨过 >= 2.8 级即晋级，仅当摔倒或大距离指令仍跨不过 1 级才降级！
        normal_up = (
            valid_ep & (~is_stair) & survived & has_motion
            & (prog_ratio >= float(tcfg.promote_progress_ratio))
            & (mean_vel_err <= float(tcfg.promote_max_vel_err))
            & (mean_yaw_err <= float(tcfg.promote_max_yaw_err))
        )
        stair_up_ok = (
            valid_ep & is_stair & survived & has_motion
            & (steps_done >= 2.8)
            & (prog_ratio >= 0.45)
        )
        move_up = normal_up | stair_up_ok

        normal_dn = valid_ep & (~is_stair) & (~move_up) & (
            (~survived) | (has_motion & (prog_ratio < float(tcfg.demote_progress_ratio)))
        )
        stair_dn_bad = valid_ep & is_stair & (~move_up) & (
            (~survived) | (has_motion & (cmd_dist >= 2.2) & (steps_done < 1.0))
        )
        move_down = normal_dn | stair_dn_bad

        levels = self.terrain_levels[env_ids] + move_up.long() - move_down.long()
        mastered = levels >= self.terrain_num_rows
        random_lvl = torch.randint(0, self.terrain_num_rows, (len(env_ids),), device=self.device)
        levels = torch.where(mastered, random_lvl, levels.clamp(0, self.terrain_num_rows - 1))
        self.terrain_levels[env_ids] = levels
        self._refresh_spawn_origins(env_ids)

    def _initial_heading(self, env_ids):
        return self._uniform((len(env_ids),), [-math.pi, math.pi])

    def _reset_root_states(self, env_ids):
        """Unified SINGLE-CALL root state reset (combining low_start + yaw/vel + Col 4/5 slope normal alignment).
        Strictly complies with Isaac Gym Tensor API: set_actor_root_state_tensor_indexed called ONCE per step!
        """
        if len(env_ids) == 0:
            return
        from isaacgym import gymtorch
        low_ids = env_ids[self.low_start[env_ids]]
        self.env_origins[env_ids, 2] = self.ground_height_at(self.env_origins[env_ids, :2])
        self.env_origins[low_ids, 2] += self.cfg.init_state.low_height - self.cfg.init_state.pos[2]

        count, init = len(env_ids), self.cfg.init_state
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        if not self.cfg.env.test:
            if init.randomize_yaw:
                yaw = self._initial_heading(env_ids)
                self.root_states[env_ids, 3:5] = 0.0
                self.root_states[env_ids, 5] = torch.sin(0.5 * yaw)
                self.root_states[env_ids, 6] = torch.cos(0.5 * yaw)
            linear, angular = init.reset_linear_velocity_m_s, init.reset_angular_velocity_rad_s
            self.root_states[env_ids, 7:9] = self._uniform((count, 2), [-linear, linear])
            self.root_states[env_ids, 10:13] = self._uniform((count, 3), [-angular, angular])

            # Align Col 4 & 5 constant-slope spawns directly to local slope normal before the single GPU write
            on_planar_mask = (self.terrain_types[env_ids] == 4) | (self.terrain_types[env_ids] == 5)
            if on_planar_mask.any():
                p_ids = env_ids[on_planar_mask]
                normals = self._terrain_normal_at(self.root_states[p_ids, :2])
                rand_yaw = torch.empty(len(p_ids), device=self.device).uniform_(-math.pi, math.pi)
                self.root_states[p_ids, 3:7] = _quat_from_normal_and_yaw(normals, rand_yaw)
                ground_z = self.ground_height_at(self.root_states[p_ids, :2])
                target_h = torch.where(
                    self.low_start[p_ids],
                    torch.full((len(p_ids),), float(self.cfg.init_state.low_height), device=self.device),
                    torch.full((len(p_ids),), float(self.cfg.init_state.pos[2]), device=self.device),
                )
                self.root_states[p_ids, 2] = ground_z + target_h / normals[:, 2].clamp(min=0.80)

        ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(ids_int32), len(ids_int32)
        )

    def _apply_push(self):
        """Unified SINGLE-CALL rigid-body force tensor combining external pushes + Col 3 gravel rolling-slip micro-impulses."""
        from isaacgym import gymtorch
        c = self.cfg.push
        has_force = False
        self.push_force_tensor.zero_()
        self.push_torque_tensor.zero_()
        if c.enabled:
            dt = self.physics_dt
            self.push_wait -= dt
            start = (self.push_wait <= 0.0).nonzero().flatten()
            if len(start):
                angle = self._uniform((len(start),), [0.0, 2.0 * math.pi])
                peak = self._push_strength() * self._uniform((len(start),), c.peak_force_n)
                self.push_vector[start, 0] = peak * torch.cos(angle)
                self.push_vector[start, 1] = peak * torch.sin(angle)
                self.push_duration[start] = self._uniform((len(start),), c.duration_s)
                self.push_elapsed[start] = 0.0
                self.push_wait[start] = self.push_duration[start] + self._uniform((len(start),), c.interval_s)
                self.push_count[start] += 1.0
            envelope = pulse_envelope(self.push_elapsed + 0.5 * dt, self.push_duration)
            self.push_force = self.push_vector * envelope.unsqueeze(1)
            self.push_elapsed += dt
            if bool((envelope > 0.0).any()):
                self.push_force_tensor[:, 0] = self.push_force
                self.push_torque_tensor[:, 0, 0] = -c.application_height_m * self.push_force[:, 1]
                self.push_torque_tensor[:, 0, 1] = c.application_height_m * self.push_force[:, 0]
                has_force = True

        # Gravel (Col 3) granular rolling-slip micro-impulse via force/torque tensor (zero root-state rewrite!)
        if not self.cfg.env.test and hasattr(self, 'current_terrain_col'):
            moving_any = (self.commands[:, :2].norm(dim=1) > 0.05) | (self.commands[:, 2].abs() > 0.1)
            on_gravel = (self.current_terrain_col == 3) & moving_any & self.get_foot_contact_mask().any(dim=1)
            if on_gravel.any():
                lvl_frac = (self.current_terrain_level.float() / max(1.0, float(self.terrain_num_rows - 1))).clamp(0.1, 1.0)
                trigger = on_gravel & (torch.rand(self.num_envs, device=self.device) < (0.015 * lvl_frac))
                if trigger.any():
                    t_ids = trigger.nonzero(as_tuple=False).flatten()
                    sc = lvl_frac[t_ids].unsqueeze(1)
                    self.push_force_tensor[t_ids, 0, :2] += torch.empty((len(t_ids), 2), device=self.device).uniform_(-24.0, 24.0) * sc
                    self.push_torque_tensor[t_ids, 0, :2] += torch.empty((len(t_ids), 2), device=self.device).uniform_(-4.0, 4.0) * sc
                    has_force = True

        if has_force:
            self.gym.apply_rigid_body_force_tensors(
                self.sim,
                gymtorch.unwrap_tensor(self.push_force_tensor),
                gymtorch.unwrap_tensor(self.push_torque_tensor),
                gymapi.ENV_SPACE,
            )

    def reset_idx(self, env_ids):
        if len(env_ids) > 0 and self.common_step_counter > 0:
            self._update_terrain_curriculum(env_ids)
        super().reset_idx(env_ids)
        if len(env_ids) > 0:
            self.episode_cmd_distance[env_ids] = 0.0
            self.episode_cmd_progress[env_ids] = 0.0
            self.episode_vel_err_sum[env_ids] = 0.0
            self.episode_yaw_err_sum[env_ids] = 0.0
            self.episode_moving_time[env_ids] = 0.0
            self.act_dc_buf.reset(env_ids)
            self.anc_dc_buf.reset(env_ids)
            self.stumble_timer[env_ids] = 0.0
            self.stumble_cooldown[env_ids] = 0.0
            self.stumble_z0[env_ids] = 0.0
            self.stumble_gz0[env_ids] = 0.0
            self.stair_mode_timer[env_ids] = 0.0
            self.stair_active[env_ids] = False
            self.recent_kick_timer[env_ids] = 0.0
            gz0 = self.ground_height_at(self.root_states[env_ids, :2])
            self.last_stance_gz[env_ids] = gz0[:, None]
            self.episode_start_gz[env_ids] = gz0
            self.episode_max_gz[env_ids] = gz0
            self.episode_min_gz[env_ids] = gz0
            self.prev_feet_gz_mean[env_ids] = gz0
            self.feet_gz_mean[env_ids] = gz0
            self.prev_ground_z[env_ids] = gz0
            self.ground_z[env_ids] = gz0
            row, col = self._cell_coords_from_xy(self.root_states[env_ids, :2])
            self.current_terrain_level[env_ids] = row
            self.current_terrain_col[env_ids] = col
            self.rough_env[env_ids] = (col >= 3) & (col < 7)
            self.local_terrain_normal[env_ids] = self._terrain_normal_at(self.root_states[env_ids, :2])

    def _stair_zone(self, row, col):
        cx_st = (row.float() + 0.5) * self.terrain_sub_len_m
        cy_st = (col.float() + 0.5) * self.terrain_sub_wid_m
        r_inf_st = torch.maximum((self.root_states[:, 0] - cx_st).abs(), (self.root_states[:, 1] - cy_st).abs())
        n_steps_st = torch.where(
            col == 7, torch.full_like(r_inf_st, 6.0),
            torch.where(col == 8, torch.full_like(r_inf_st, 15.0), torch.full_like(r_inf_st, 9.0)),
        )
        outer_r_st = 0.32 + n_steps_st * 0.32
        return (col >= 7) & (r_inf_st < (outer_r_st + 0.35))

    def _post_physics_step_callback(self):
        # 1) 更新实时地形格、四足踏面高度、全足跨级进度与事件驱动楼梯状态（确保后续 _foot_clearance 立刻使用最新值！）
        self.prev_ground_z = self.ground_z.clone()
        self.ground_z = self.ground_height_at(self.root_states[:, :2])
        feet_gz = self.ground_height_at(self.feet_pos[:, :, :2])
        self.prev_feet_gz_mean = self.feet_gz_mean.clone()
        self.feet_gz_mean = feet_gz.mean(dim=1)
        # 所有 4 条腿全部到达的最高/最低踏面高度（确保前后腿都完成跨阶才算晋级！）
        self.episode_max_gz = torch.maximum(self.episode_max_gz, feet_gz.amin(dim=1))
        self.episode_min_gz = torch.minimum(self.episode_min_gz, feet_gz.amax(dim=1))

        row, col = self._cell_coords_from_xy(self.root_states[:, :2])
        self.current_terrain_level = row
        self.current_terrain_col = col
        self.local_terrain_normal = self._terrain_normal_at(self.root_states[:, :2])

        # 2) 防刷分遇阻反射 + 每腿独立记录上次有效向上支撑踏面高度 last_stance_gz + 事件驱动 stair_mode_timer (0.80 s)
        self.stumble_timer = (self.stumble_timer - self.dt).clamp(min=0.0)
        self.stumble_cooldown = (self.stumble_cooldown - self.dt).clamp(min=0.0)
        self.recent_kick_timer = (self.recent_kick_timer - self.dt).clamp(min=0.0)
        self.stair_mode_timer = (self.stair_mode_timer - self.dt).clamp(min=0.0)

        f_feet = self.contact_forces[:, self.feet_indices, :]
        f_xy = torch.norm(f_feet[:, :, :2], dim=-1)
        f_z_up = f_feet[:, :, 2]
        hit_wall = (f_xy > 2.5 * f_z_up.abs()) & (f_xy > 3.0) & self._moving().unsqueeze(1)
        # 仅当足端真正受到向上支撑力（非竖直立面撞击）时，才更新该腿自己的起跳踏面高度 last_stance_gz
        upward_support = (f_z_up > 3.0) & (~hit_wall)
        step_changed = upward_support & ((feet_gz - self.last_stance_gz).abs() >= 0.030)
        self.last_stance_gz = torch.where(upward_support, feet_gz, self.last_stance_gz)

        # 几何无死锁楼梯区域判定（零鸡生蛋开关！）：
        # - 楼梯格起跑与台阶区 (r_inf < outer_r + 0.35)：直接激活楼梯高净空引导、关闭平地高姿白嫖；
        # - 全部四腿走出最后一级进入末端超宽平地 (r_inf >= outer_r + 0.35)：自动关闭 stair_active，恢复优雅平地步态！
        self.stair_active = self._stair_zone(row, col)
        self.stair_mode_timer = torch.where(self.stair_active, torch.full_like(self.stair_mode_timer, 0.80), torch.zeros_like(self.stair_mode_timer))
        # 仅在碎石/斜坡/障碍(Col 3..6)或楼梯区启用 rough_env，楼梯末端超宽平地完全恢复纯平地！
        self.rough_env = ((col >= 3) & (col < 7)) | self.stair_active

        if bool(hit_wall.any()):
            self.recent_kick_timer = torch.where(
                hit_wall.any(dim=1), torch.full_like(self.recent_kick_timer, 0.30), self.recent_kick_timer
            )
        new_hit = hit_wall & (self.stumble_cooldown <= 0.0)
        if bool(new_hit.any()):
            self.stumble_timer = torch.where(new_hit, torch.full_like(self.stumble_timer, 0.40), self.stumble_timer)
            self.stumble_cooldown = torch.where(new_hit, torch.full_like(self.stumble_cooldown, 0.70), self.stumble_cooldown)
            self.stumble_z0 = torch.where(new_hit, self.feet_pos[:, :, 2], self.stumble_z0)
            self.stumble_gz0 = torch.where(new_hit, feet_gz, self.stumble_gz0)

        super()._post_physics_step_callback()
        # 更新 1 周期滚动动作均值（供平地去均值交流 AC 步态锚定使用）
        self.act_dc_buf.push(self.actions)
        if getattr(self, 'has_anchor', False):
            self.anc_dc_buf.push(self.anchor_action)

        # 累计沿指令方向的有效运动位移与追踪误差（用于无误判课程晋级）
        cmd_xy = self.commands[:, :2]
        cmd_speed = cmd_xy.norm(dim=1)
        moving_lin = cmd_speed > 0.05
        cmd_dir = cmd_xy / cmd_speed.clamp(min=1e-4)[:, None]
        vel_along = (self.base_lin_vel[:, :2] * cmd_dir).sum(dim=1).clamp(min=-0.5)
        self.episode_cmd_distance += torch.where(moving_lin, cmd_speed * self.dt, torch.zeros_like(cmd_speed))
        self.episode_cmd_progress += torch.where(moving_lin, vel_along * self.dt, torch.zeros_like(vel_along))
        vel_err = (self.base_lin_vel[:, :2] - cmd_xy).norm(dim=1)
        yaw_err = (self.base_ang_vel[:, 2] - self.commands[:, 2]).abs()
        moving_any = moving_lin | (self.commands[:, 2].abs() > 0.1)
        self.episode_vel_err_sum += torch.where(moving_any, vel_err * self.dt, torch.zeros_like(vel_err))
        self.episode_yaw_err_sum += torch.where(moving_any, yaw_err * self.dt, torch.zeros_like(yaw_err))
        self.episode_moving_time += moving_any.float() * self.dt

    def _episode_timeout(self):
        return self.episode_length_buf >= self.max_episode_length

    def check_termination(self):
        trunk = self.contact_forces[:, self.termination_contact_indices].norm(dim=-1).amax(dim=1)
        self.ground_z = self.ground_height_at(self.root_states[:, :2])
        feet_gz_mean = self.ground_height_at(self.feet_pos[:, :, :2]).mean(dim=1)
        # 台阶边缘防止躯干刚越过 16 cm 立面瞬间 ground_z 阶跃导致误判跌倒（仍保留 trunk 碰撞硬终止！）
        ref_gz = torch.where(self.current_terrain_col >= 7, torch.minimum(self.ground_z, feet_gz_mean), self.ground_z)
        self.height = self.root_states[:, 2] - ref_gz
        self.time_out_buf[:] = self._episode_timeout()
        x0, x1 = self.terrain_x_bounds
        y0, y1 = self.terrain_y_bounds
        outside = (
            (self.root_states[:, 0] < x0) | (self.root_states[:, 0] > x1)
            | (self.root_states[:, 1] < y0) | (self.root_states[:, 1] > y1)
        )
        self.reset_buf = (
            self.time_out_buf | outside | (trunk > 1.0)
            | (self.projected_gravity[:, 2] > -0.55)
            | (self.height < self.cfg.rewards.min_base_height_m)
        )

    def compute_observations(self):
        super().compute_observations()
        base_ground = self.ground_height_at(self.root_states[:, :2])
        self.height = self.root_states[:, 2] - base_ground
        base_rel_h = (self.height.unsqueeze(1) - self.cfg.rewards.base_height_target) * 5.0
        feet_ground = self.ground_height_at(self.feet_pos[:, :, :2])
        feet_rel_h = ((self.feet_pos[:, :, 2] - feet_ground) * 10.0).clamp(-3.0, 5.0)
        base_priv = self.privileged_obs_buf.clone()
        base_priv[:, 48:49] = base_rel_h
        base_priv[:, 57:61] = feet_rel_h
        scan = self._measure_local_heights()
        self.privileged_obs_buf = torch.cat((base_priv, scan, self.local_terrain_normal), dim=1)

    def terrain_group_metrics(self):
        """Per-terrain snapshot (mean level, live linear tracking error, swing peak mm) for runner logging."""
        out = {}
        vel_err = (self.base_lin_vel[:, :2] - self.commands[:, :2]).norm(dim=1)
        peaks_mm = self.clearance.amax(dim=1).mean(dim=1) * 1000.0
        moving = self._moving()
        for name, cols in TERRAIN_COL_GROUPS.items():
            mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            for c in cols:
                mask |= (self.current_terrain_col == c)
            if not mask.any():
                continue
            m_move = mask & moving
            entry = {
                'n': int(mask.sum().item()),
                'lvl': round(float(self.terrain_levels[mask].float().mean().item()), 2),
                'vel_err': round(float(vel_err[mask].mean().item()), 3),
                'pk_mm': round(float(peaks_mm[m_move].mean().item()), 1) if m_move.any() else 0.0,
            }
            if name in ('stairs_up', 'stairs_down'):
                diff_m = self.terrain_levels[mask].float() / max(1.0, float(self.terrain_num_rows - 1))
                sh_m = (0.025 + 0.135 * diff_m).clamp(min=0.02)
                if name == 'stairs_up':
                    st_m = (self.episode_max_gz[mask] - self.episode_start_gz[mask]) / sh_m
                else:
                    st_m = (self.episode_start_gz[mask] - self.episode_min_gz[mask]) / sh_m
                entry['steps'] = round(float(st_m.mean().item()), 2)
            out[name] = entry
        return out

    def flat_posture_metrics(self):
        """Live flat-ground posture telemetry (height mm, mean pitch deg, front-rear foot spread mm)."""
        flat = (self.current_terrain_col <= 1) & self._moving()
        if not flat.any():
            return {}
        h_mm = float(self.height[flat].mean().item() * 1000.0)
        # projected_gravity[:, 0] > 0 means nose down; positive pitch_deg here = nose up
        gx = self.projected_gravity[flat, 0].clamp(-1.0, 1.0)
        pitch_deg = float((-torch.asin(gx) * (180.0 / math.pi)).mean().item())
        fx = self.foot_x_rel_hip[flat]
        front_mm = float(fx[:, :2].mean().item() * 1000.0)
        rear_mm = float(fx[:, 2:].mean().item() * 1000.0)
        return {
            'flat_h_mm': round(h_mm, 1),
            'flat_pitch_deg': round(pitch_deg, 2),
            'flat_front_x_mm': round(front_mm, 1),
            'flat_rear_x_mm': round(rear_mm, 1),
            'flat_spread_mm': round(front_mm - rear_mm, 1),
        }

    # ----------------------------------------------------- slope & rough rewards
    def _is_flat_surface(self):
        """True on pure flat (Col 0,1) AND on stair start/end flat landings once stair_mode_timer expires!"""
        return (self.current_terrain_col <= 1) | ((self.current_terrain_col >= 7) & (~self.stair_active))

    def _target_base_height(self):
        # 严格分地形身高目标：纯平地及楼梯起止平地 302->288mm（昂首挺胸）、柏油 292->282mm、碎石/斜坡/激活楼梯 275mm（允许自由下蹲）
        spd_frac = (self.commands[:, :2].norm(dim=1) / 1.8).clamp(0.0, 1.0)
        h_fl = float(getattr(self.cfg.rewards, 'flat_base_height_slow', 0.302)) - (
            float(getattr(self.cfg.rewards, 'flat_base_height_slow', 0.302)) - float(getattr(self.cfg.rewards, 'flat_base_height_fast', 0.288))
        ) * spd_frac
        h_asp = float(getattr(self.cfg.rewards, 'asphalt_base_height_slow', 0.292)) - (
            float(getattr(self.cfg.rewards, 'asphalt_base_height_slow', 0.292)) - float(getattr(self.cfg.rewards, 'asphalt_base_height_fast', 0.282))
        ) * spd_frac
        base_h = torch.full((self.num_envs,), float(self.cfg.rewards.base_height_target), device=self.device)
        return torch.where(
            self._is_flat_surface(),
            h_fl,
            torch.where(self.current_terrain_col == 2, h_asp, base_h),
        )

    def _stair_clearance(self):
        gait = self.cfg.gait
        lvl_frac = (self.current_terrain_level.float() / max(1.0, float(self.terrain_num_rows - 1))).clamp(0., 1.)
        is_up = (self.current_terrain_col == 7) | (self.current_terrain_col == 8)
        step_h = 0.025 + 0.135 * lvl_frac
        stair_up_des = (step_h + 0.045).clamp(0.085, float(gait.max_peak_stairs_m))
        stair_dn_des = (0.075 + 0.035 * lvl_frac).clamp(0.075, 0.110)
        return torch.where(is_up, stair_up_des, stair_dn_des)

    def _desired_peak_clearance(self):
        gait = self.cfg.gait
        speed = (self.commands[:, :2].norm(dim=1) + .30 * self.commands[:, 2].abs()).clamp(0., float(gait.clearance_speed_max))
        base_des = gait.walking_peak_m + gait.forward_peak_gain * speed
        on_stairs = self.stair_active
        stair_des = self._stair_clearance()
        non_stair = torch.minimum(
            base_des + self.rough_env.float() * float(gait.rough_extra_m),
            torch.full_like(base_des, float(gait.max_peak_m)),
        )
        return torch.where(on_stairs, stair_des, non_stair)

    def _foot_clearance(self, paired=False):
        # 坡面法向机身高度扣除虚高；激活楼梯模式下，每条腿严格相对【自己上次支撑踏面高度 last_stance_gz】计算抬脚净空（零高低差白嫖！）
        trunk_ground = self.ground_height_at(self.root_states[:, :2])
        feet_all_gz = self.ground_height_at(self.feet_pos[:, :, :2])
        ref_trunk_gz = torch.where(self.stair_active, feet_all_gz.mean(dim=1), trunk_ground)
        trunk_h_normal = (self.root_states[:, 2] - ref_trunk_gz) * self.local_terrain_normal[:, 2].clamp(min=0.80)
        target_h = self._target_base_height()
        excess_base_h = (trunk_h_normal - target_h).clamp(min=0.)
        feet = self.feet_pos[:, self.paired_ids] if paired else self.feet_pos
        ground = self.ground_height_at(feet[:, :, :2])
        own_stance = self.last_stance_gz[:, self.paired_ids] if paired else self.last_stance_gz
        eff_ground = torch.where(self.stair_active.unsqueeze(1), own_stance, ground)
        world_clr = ((feet[:, :, 2] - eff_ground) * self.local_terrain_normal[:, 2:3].clamp(min=0.80) - self.cfg.gait.foot_radius_m).clamp(min=0.)
        return (world_clr - excess_base_h[:, None]).clamp(min=0.)

    def _reward_feet_clearance(self):
        """Flat & stair landings keep crisp Graceful bell-curve; ACTIVE stairs use unblocked monotonic ramp (no v_xy=0 zeroing!)."""
        base_rew = super()._reward_feet_clearance()
        on_stairs = self.stair_active
        if not bool(on_stairs.any()):
            return base_rew
        contact = self.get_foot_contact_mask()
        height = self._foot_clearance(paired=False)
        v_xy = self.feet_vel[:, :, :2].norm(dim=2)
        swing_w = (~contact).float() * (0.40 + 0.60 * torch.tanh(v_xy / .20))
        desired = self._desired_peak_clearance().clamp(min=0.08)
        ramp = (height / desired[:, None]).clamp(0.0, 1.15)
        stair_rew = 0.65 * (ramp * swing_w).sum(dim=1) * self._moving().float()
        return torch.where(on_stairs, stair_rew, base_rew)

    def _reward_swing_peak_balance(self):
        """Flat & stair landings keep Graceful peak balance; ACTIVE stairs use wide monotonic ramp!"""
        base_rew = super()._reward_swing_peak_balance()
        on_stairs = self.stair_active
        if not bool(on_stairs.any()):
            return base_rew
        peaks = self.clearance.amax(dim=1)
        desired = self._desired_peak_clearance().clamp(min=0.08)
        per_leg = (peaks / desired[:, None]).clamp(0.0, 1.10)
        stair_rew = (0.5 * per_leg.mean(dim=1) + 0.5 * per_leg.amin(dim=1)) * self._moving().float()
        return torch.where(on_stairs, stair_rew, base_rew)

    def _reward_stumble_lift_reflex(self):
        """Anti-hack incremental stumble-lift reflex:
        - Uses per-leg recorded collision foot Z (`stumble_z0`), NEVER minimum foot ground (standing on a 16cm step gives 0.000!).
        - Requires genuine upward lift increment `delta_z = feet_z - stumble_z0` (> 15 mm deadband) while airborne (`~contact`).
        - One-shot step-over completion bonus when the lifted leg lands on a higher tread (`feet_gz > stumble_gz0 + 0.03`), then clears timer.
        """
        active = self.stumble_timer > 0.0
        if not bool(active.any()):
            return torch.zeros(self.num_envs, device=self.device)
        contact = self.get_foot_contact_mask()
        # 1) Genuine upward lift increment above recorded collision height (standing still -> 0.000!)
        delta_z = (self.feet_pos[:, :, 2] - self.stumble_z0 - 0.015).clamp(0.0, 0.165)
        lift_frac = (delta_z / 0.165) * (~contact).float() * active.float()
        # 2) One-shot step-over landing bonus when the foot successfully lands on a higher tread (+3 cm above hit ground)
        feet_gz = self.ground_height_at(self.feet_pos[:, :, :2])
        landed_higher = active & contact & (feet_gz > self.stumble_gz0 + 0.03)
        if bool(landed_higher.any()):
            self.stumble_timer = torch.where(landed_higher, torch.zeros_like(self.stumble_timer), self.stumble_timer)
        per_leg = 0.60 * lift_frac + 1.50 * landed_higher.float()
        # Clamp per-env max to 1.0 so reflex can NEVER exceed tracking_lin_vel or incentivize farming!
        return per_leg.sum(dim=1).clamp(max=1.0) * self._moving().float()

    def _reward_stair_clean_climb(self):
        """Proactive continuous stair climbing (event-driven, per-leg takeoff clearance, zero free lunch!):
        - Active ONLY while `stair_active` is True (0.80 s timer refreshed by each vertical step / straddle).
        - Uses per-leg `last_stance_gz` via `_foot_clearance()` so a front foot standing on +16 cm MUST lift +19 cm above its OWN tread!
        - Turns OFF automatically on start platform (before first step) and 0.80 s after exiting onto flat end landing!
        """
        on_stairs = self.stair_active
        if not bool(on_stairs.any()):
            return torch.zeros(self.num_envs, device=self.device)
        clean = on_stairs & self._moving() & (self.recent_kick_timer <= 0.0)
        # Real all-4-feet average vertical progress along intended stair direction (up on Col 7,8; down on Col 9)
        dz = self.feet_gz_mean - self.prev_feet_gz_mean
        is_up = (self.current_terrain_col == 7) | (self.current_terrain_col == 8)
        prog_step = torch.where(is_up, dz.clamp(0.0, 0.20), (-dz).clamp(0.0, 0.20))
        # Proactive high swing clearance above EACH LEG'S OWN last stance tread (19 cm up; 6.5..11 cm down)
        diff = self.current_terrain_level.float() / max(1.0, float(self.terrain_num_rows - 1))
        req_up = (0.040 + 0.120 * diff + 0.030).clamp(0.07, 0.195)
        req_dn = (0.065 + 0.045 * diff).clamp(0.065, 0.110)
        req_clr = torch.where(is_up, req_up, req_dn)
        contact = self.get_foot_contact_mask()
        clr = self._foot_clearance(paired=False)
        proactive_lift = ((clr / req_clr[:, None]).clamp(0.0, 1.0) * (~contact).float()).mean(dim=1)
        return (0.65 * proactive_lift + 3.0 * prog_step) * clean.float()

    def _reward_base_height(self):
        """Strict tall upright height on pure flat & stair landings (2.5x under-height -> -120); soft on asphalt; flexible 275mm on rough/slopes (0.50x) & active stairs (0.25x)."""
        feet_gz_mean = self.ground_height_at(self.feet_pos[:, :, :2]).mean(dim=1)
        ref_gz = torch.where(self.stair_active, feet_gz_mean, self.ground_z)
        h_normal = (self.root_states[:, 2] - ref_gz) * self.local_terrain_normal[:, 2].clamp(min=0.80)
        target_h = self._target_base_height()
        under = (target_h - h_normal).clamp(min=0.0).square()
        over = (h_normal - target_h).clamp(min=0.0).square()
        is_flat = self._is_flat_surface()
        is_asp = self.current_terrain_col == 2
        on_stairs = self.stair_active
        w_under = torch.where(
            is_flat, torch.full_like(under, 1.60),
            torch.where(is_asp, torch.full_like(under, 1.10),
                        torch.where(on_stairs, torch.full_like(under, 0.20), torch.full_like(under, 0.50)))
        )
        w_over = torch.where(
            is_flat, torch.full_like(over, 1.35),
            torch.where(is_asp, torch.full_like(over, 0.90),
                        torch.where(on_stairs, torch.full_like(over, 0.20), torch.full_like(over, 0.45)))
        )
        return under * w_under + over * w_over

    def _reward_flat_height_bonus(self):
        """Gentle upright bonus ONLY on pure flat (Col 0,1: 1.0x) & asphalt (Col 2: 0.4x) — NEVER on stairs!"""
        h_normal = self.height * self.local_terrain_normal[:, 2].clamp(min=0.80)
        target_h = self._target_base_height()
        bonus = torch.exp(-((h_normal - target_h) / 0.040).square())
        w = torch.where(
            self.current_terrain_col <= 1, torch.ones_like(bonus),
            torch.where(self.current_terrain_col == 2, torch.full_like(bonus, 0.40), torch.zeros_like(bonus)),
        )
        return bonus * w

    def _reward_foot_x_center(self):
        """Full -25.0 centering on flat/landings/asphalt/slopes; 0.55x on gravel/obs; 0.30x on active stairs; relaxed during stumble reflex."""
        raw = super()._reward_foot_x_center()
        on_stairs = self.stair_active
        on_rough_obs = (self.current_terrain_col == 3) | (self.current_terrain_col == 6)
        in_reflex = (self.stumble_timer > 0.0).any(dim=1)
        w = torch.where(
            in_reflex,
            torch.full_like(raw, 0.20),
            torch.where(on_stairs, torch.full_like(raw, 0.30), torch.where(on_rough_obs, torch.full_like(raw, 0.55), torch.ones_like(raw))),
        )
        return raw * w

    def _reward_swing_knee_fold(self):
        """Require true calf folding for swing clearance; allow deeper fold up to 0.95 rad on 16cm stairs & reflex."""
        contact = self.get_foot_contact_mask()
        height = self._foot_clearance(paired=False)
        calf_fold = (self.default_dof_pos[:, self.calf_dof_ids] - self.dof_pos[:, self.calf_dof_ids]) * self.calf_sign
        deep_ok = self.stair_active.unsqueeze(1) | (self.stumble_timer > 0.0)
        max_fold = torch.where(
            deep_ok,
            torch.full((self.num_envs, 4), 0.95, device=self.device),
            torch.full((self.num_envs, 4), 0.60, device=self.device),
        )
        required_fold = torch.minimum(height / self.cfg.gait.swing_knee_fold_ratio, max_fold)
        shortfall = (required_fold - calf_fold).clamp(min=0.)
        return (shortfall.square() * (~contact).float()).sum(dim=1) * self._moving().float()

    def _reward_flat_a3600_ac_anchor(self):
        """Pure-flat-only AC (mean-removed) gait waveform anchor to frozen A3600.
        Subtracts 1-cycle DC mean so standing +35mm taller has ZERO resistance, while preserving A3600 rhythm,
        frequency, swing amplitude & diagonal phasing on flat ground. Strictly 0 on rough/slopes/stairs or push!
        """
        if not getattr(self, 'has_anchor', False):
            return torch.zeros(self.num_envs, device=self.device)
        flat_clean = (self.current_terrain_col <= 1) & (self.push_force.norm(dim=1) < 0.5) & (self.episode_steps >= 25)
        act_ac = self.actions - self.act_dc_buf.mean()
        anc_ac = self.anchor_action - self.anc_dc_buf.mean()
        mse_ac = (act_ac - anc_ac).square().mean(dim=1)
        return torch.exp(-mse_ac / 0.25) * flat_clean.float()

    def _reward_orientation(self):
        """Align trunk Z-axis with local terrain normal (flat -> world vertical; 20° slope -> parallel to slope)."""
        quat = self.root_states[:, 3:7]
        n_body = quat_rotate_inverse(quat, self.local_terrain_normal)
        return n_body[:, 0].square() + n_body[:, 1].square()

    def _reward_lin_vel_z(self):
        """Penalize bouncing perpendicular to local terrain surface, never penalizing climbing up/down slopes."""
        v_normal = (self.root_states[:, 7:10] * self.local_terrain_normal).sum(dim=1)
        return v_normal.square()

    def _reward_feet_stumble(self):
        """Penalize horizontal foot collisions (> 4x vertical contact force) to elicit stumble-lift reflex."""
        f = self.contact_forces[:, self.feet_indices, :]
        f_xy = torch.norm(f[:, :, :2], dim=-1)
        f_z = f[:, :, 2].abs()
        stumble = (f_xy > 4.0 * f_z) & (f_xy > 5.0)
        return stumble.any(dim=1).float()

    def _reward_hip_deviation(self):
        """Keep legs straight/non-splayed on flat ground; relax smoothly on cross-slopes or balance recovery."""
        hip_pos_err = (self.dof_pos[:, self.hip_by_foot_ids] - self.default_dof_pos[:, self.hip_by_foot_ids]).square()
        swing_weight = 1.0 + 0.6 * (~self.get_foot_contact_mask()).float()
        total_err = (hip_pos_err * swing_weight).sum(dim=1)
        lateral_need = ((self.commands[:, 1].abs() / .40) + .35 * (self.commands[:, 2].abs() / 1.25)).clamp(0., 1.)
        n_body = quat_rotate_inverse(self.root_states[:, 3:7], self.local_terrain_normal)
        slope_tilt = (n_body[:, 1].abs() / 0.30 + self.projected_gravity[:, 1].abs() / 0.35).clamp(0., 0.80)
        relax = torch.maximum(lateral_need, slope_tilt)
        return total_err * (1.0 - relax)
