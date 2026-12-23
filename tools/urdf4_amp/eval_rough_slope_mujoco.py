#!/usr/bin/env python3
"""多地形 Real-ID MuJoCo 自动化盲走验收脚本（统一支持方案 A 纯 MLP、方案 B HIMLoco 与历史优雅模型）。

覆盖 9 个真机核心户外场景（全部使用 Real-ID 执行器辨识 + RS01 反电动势 + mj_setConst）：
  1. flat_030       : 平地慢走 0.30 m/s（验证低速优雅步态与不外八）
  2. flat_080       : 平地中速 0.80 m/s
  3. flat_150       : 平地高速 1.50 m/s（验证高速能力保留）
  4. asphalt_060    : 粗糙柏油路（±1.2 cm 高频微糙 + 高摩擦 μ=1.35）0.60 m/s
  5. gravel_050     : 粗糙碎石路（±3.2 cm 起伏 + μ=0.65）0.50 m/s
  6. uphill_15      : 持续 15° 上坡 0.50 m/s
  7. uphill_20      : 持续 20° 陡坡上坡 0.45 m/s
  8. downhill_15    : 持续 15° 下坡 0.50 m/s
  9. cross_slope_12 : 持续 12° 横坡（侧倾坡直行）0.50 m/s
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import mujoco
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools/urdf4_amp", ROOT / "mujoko/urdf4_amp", ROOT / "unitree_rl_gym", ROOT / "rsl_rl"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_real_id_gait import RealIdEvalSim as RealIdSim, URDF, load_or_export_bundle
from sim2sim import prepare_scene


class MultiTerrainEvalSim(RealIdSim):
    """Extends RealIdEvalSim with 3-class contact separation:
      1) Effective upward support (`contacts`, `load`): contact normal n_up >= 0.50 (flat & slopes up to 60 deg)
      2) Vertical riser / obstacle wall collision (`riser_contacts`, `riser_load`): n_up < 0.50 (e.g. 90 deg stair riser)
      3) Airborne swing: neither contact active
    """

    def __init__(self, *args, **kwargs):
        self.riser_load = np.zeros(4, dtype=np.float64)
        self.riser_contacts = np.zeros(4, dtype=bool)
        self._sub_riser_contact = []
        super().__init__(*args, **kwargs)

    def refresh_contacts(self):
        self.load[:] = 0.0
        self.riser_load[:] = 0.0
        self.trunk_contact = False
        for ci, c in enumerate(self.d.contact):
            g1, g2 = c.geom1, c.geom2
            if g1 in self.support_geoms:
                other = g2
                n_up = float(c.frame[2])   # normal points support(g1) -> foot(g2)
            elif g2 in self.support_geoms:
                other = g1
                n_up = -float(c.frame[2])  # normal points support(g2) -> foot(g1)
            else:
                continue
            body = self.m.geom_bodyid[other]
            if body == self.trunk:
                self.trunk_contact = True
            for j, foot in enumerate(self.feet):
                if body == foot:
                    force = np.zeros(6)
                    self.mj.mj_contactForce(self.m, self.d, ci, force)
                    fn = max(0.0, float(force[0]))
                    if n_up >= 0.50:
                        self.load[j] += fn
                    else:
                        self.riser_load[j] += fn
        self.contacts = np.where(self.contacts, self.load > 1.5, self.load >= 3.0)
        self.riser_contacts = np.where(self.riser_contacts, self.riser_load > 1.5, self.riser_load >= 3.0)
        if hasattr(self, "_sub_riser_contact"):
            self._sub_riser_contact.append(self.riser_contacts.copy())


def _quat_from_euler(roll, pitch, yaw):
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    # MuJoCo wxyz
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


STAIR_HALF_WIDTH_M = 3.0


def _ground_z_for_scenario(scenario: dict, x: float, y: float, *, half_width=STAIR_HALF_WIDTH_M) -> float:
    kind = scenario["kind"]
    if kind == "flat":
        return 0.0
    if kind == "slope":
        nx, ny, nz = scenario["plane_normal"]
        return float(-(nx * x + ny * y) / nz)
    if kind == "box_stairs":
        x_start = float(scenario.get("x_start", 0.80))
        tread = float(scenario["tread"])
        step_h = float(scenario["step_h"])
        n_up = int(scenario.get("n_up", 4))
        landing = float(scenario.get("landing_m", 0.96))
        if x < x_start or abs(y) > half_width:
            return 0.0
        dx = x - x_start
        up_len = n_up * tread
        if dx < up_len:
            return (int(dx / tread) + 1) * step_h
        if dx < up_len + landing:
            return n_up * step_h
        dx_down = dx - (up_len + landing)
        if dx_down < (n_up - 1) * tread:
            return (n_up - 1 - int(dx_down / tread)) * step_h
        return 0.0
    if kind == "rough":
        # Deterministic multi-frequency heightfield evaluated at (x, y)
        hf = scenario["hf"]
        half_x, half_y = scenario["half_x"], scenario["half_y"]
        nrow, ncol = hf.shape
        u = np.clip((x + half_x) / (2.0 * half_x) * (ncol - 1), 0.0, ncol - 1.0001)
        v = np.clip((y + half_y) / (2.0 * half_y) * (nrow - 1), 0.0, nrow - 1.0001)
        c0, r0 = int(u), int(v)
        return float(hf[r0, c0])
    return 0.0


def _build_rough_hfield(amp_m: float, spacing_m: float, seed: int, half_xy: float = 10.0, n: int = 201):
    rng = np.random.default_rng(seed)
    xs = np.linspace(-half_xy, half_xy, n)
    ys = np.linspace(-half_xy, half_xy, n)
    cx = np.linspace(-half_xy, half_xy, max(5, int(round(2.0 * half_xy / spacing_m)) + 1))
    cy = np.linspace(-half_xy, half_xy, max(5, int(round(2.0 * half_xy / spacing_m)) + 1))
    coarse = rng.uniform(-amp_m, amp_m, (len(cy), len(cx)))
    # Smoothly zero near origin so spawn is flat
    mid_y = np.stack([np.interp(xs, cx, row) for row in coarse])
    hf = np.stack([np.interp(ys, cy, mid_y[:, j]) for j in range(n)], axis=1)
    gx, gy = np.meshgrid(xs, ys)
    r = np.hypot(gx, gy)
    fade = np.clip((r - 0.45) / 0.40, 0.0, 1.0)
    hf = (hf * fade).astype(np.float32)
    return hf


def _build_sharp_gravel_hfield(amp_macro: float, amp_fine: float, seed: int, half_xy: float = 10.0, n: int = 201):
    """Dual-frequency sharp gravel: 20 cm macro undulation + single-pixel ~10 cm sharp stone spikes, flat near spawn."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(-half_xy, half_xy, n)
    ys = np.linspace(-half_xy, half_xy, n)
    cx = np.linspace(-half_xy, half_xy, int(round(2.0 * half_xy / 0.20)) + 1)
    cy = np.linspace(-half_xy, half_xy, int(round(2.0 * half_xy / 0.20)) + 1)
    coarse = rng.uniform(-amp_macro, amp_macro, (len(cy), len(cx)))
    mid_y = np.stack([np.interp(xs, cx, row) for row in coarse])
    macro = np.stack([np.interp(ys, cy, mid_y[:, j]) for j in range(n)], axis=1)
    fine = rng.uniform(-amp_fine, amp_fine, (n, n))
    gx, gy = np.meshgrid(xs, ys)
    r = np.hypot(gx, gy)
    fade = np.clip((r - 0.50) / 0.40, 0.0, 1.0)
    return ((macro + fine) * fade).astype(np.float32)


def _build_obstacles_hfield(max_h: float, seed: int, half_xy: float = 10.0, n: int = 161):
    """Discrete speed bumps & depressions (+-max_h), flat near origin spawn."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(-half_xy, half_xy, n)
    ys = np.linspace(-half_xy, half_xy, n)
    gx, gy = np.meshgrid(xs, ys)
    hf = np.zeros((n, n), dtype=np.float32)
    for _ in range(90):
        cx = rng.uniform(-half_xy + 1.0, half_xy - 1.0)
        cy = rng.uniform(-half_xy + 1.0, half_xy - 1.0)
        if math.hypot(cx, cy) < 0.85:
            continue
        wx = rng.uniform(0.25, 0.70)
        wy = rng.uniform(0.25, 0.70)
        h = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.45 * max_h, max_h))
        mask = (np.abs(gx - cx) <= wx) & (np.abs(gy - cy) <= wy)
        hf[mask] = h
    r = np.hypot(gx, gy)
    hf[r < 0.70] = 0.0
    return hf


def _build_stairs_hfield(step_h: float, tread_m: float, half_xy: float = 10.0, n: int = 201):
    """Repeating up-then-down low stairs along +X starting at x=0.80 m (flat spawn near origin)."""
    xs = np.linspace(-half_xy, half_xy, n)
    ys = np.linspace(-half_xy, half_xy, n)
    gx, _ = np.meshgrid(xs, ys)
    hf = np.zeros((n, n), dtype=np.float32)
    # 4 steps up, 2-tread landing, 4 steps down, repeating
    for i in range(n):
        x = xs[i]
        if x < 0.80:
            z = 0.0
        else:
            idx = int((x - 0.80) / tread_m) % 10
            if idx < 4:
                z = (idx + 1) * step_h
            elif idx < 6:
                z = 4 * step_h
            else:
                z = max(0, (9 - idx)) * step_h
        hf[:, i] = z
    return hf


SCENARIOS = [
    dict(name="flat_030", kind="flat", cmd=(0.30, 0.0, 0.0), dur=4.0, mu=0.80),
    dict(name="flat_080", kind="flat", cmd=(0.80, 0.0, 0.0), dur=4.0, mu=0.80),
    dict(name="flat_150", kind="flat", cmd=(1.50, 0.0, 0.0), dur=4.0, mu=0.85),
    dict(name="slippery_050", kind="flat", cmd=(0.50, 0.0, 0.0), dur=5.0, mu=0.18),
    dict(name="asphalt_060", kind="rough", cmd=(0.60, 0.0, 0.0), dur=5.0, mu=1.35, amp=0.012, spacing=0.14, seed=101),
    dict(name="gravel_050", kind="rough", subkind="sharp_gravel", cmd=(0.50, 0.0, 0.0), dur=5.0, mu=0.45, amp_macro=0.020, amp_fine=0.024, solref="0.018 0.85", seed=202),
    dict(name="uphill_15", kind="slope", cmd=(0.50, 0.0, 0.0), dur=5.0, mu=0.85, uphill_deg=15.0, cross_deg=0.0),
    dict(name="uphill_20", kind="slope", cmd=(0.45, 0.0, 0.0), dur=5.0, mu=0.90, uphill_deg=20.0, cross_deg=0.0),
    dict(name="downhill_15", kind="slope", cmd=(0.50, 0.0, 0.0), dur=5.0, mu=0.85, uphill_deg=-15.0, cross_deg=0.0),
    dict(name="cross_slope_12", kind="slope", cmd=(0.50, 0.0, 0.0), dur=5.0, mu=0.85, uphill_deg=0.0, cross_deg=12.0),
    dict(name="obstacles_050", kind="rough", subkind="obstacles", cmd=(0.50, 0.0, 0.0), dur=5.0, mu=0.80, max_h=0.048, seed=303),
    dict(name="stairs_12cm", kind="box_stairs", cmd=(0.40, 0.0, 0.0), dur=16.0, mu=0.85, step_h=0.120, tread=0.32, x_start=0.80, n_up=4, landing_m=0.96),
    dict(name="stairs_16cm", kind="box_stairs", cmd=(0.35, 0.0, 0.0), dur=16.0, mu=0.85, step_h=0.160, tread=0.32, x_start=0.80, n_up=4, landing_m=0.96),
    dict(name="stairs_dn_16cm", kind="box_stairs", start_on_landing=True, cmd=(0.35, 0.0, 0.0), dur=10.0, mu=0.85, step_h=0.160, tread=0.32, x_start=0.80, n_up=4, landing_m=0.96),
]


def run8_stairs():
    """复测七组起距，另测不同踏深、级数、速度和入梯角。"""
    base = dict(kind="box_stairs", cmd=(.35, 0., 0.), dur=18., mu=.85,
                step_h=.16, tread=.32, n_up=4, landing_m=.96)
    for cm in range(68, 93, 4):
        yield dict(base, name=f"run8_start_{cm}", x_start=cm / 100)
    for count, height, tread, start, speed in (
        (4, .06, .25, .40, .85), (8, .12, .40, 1.50, .50), (12, .16, .32, .80, .35),
    ):
        distance = start + (2 * count - 1) * tread + base["landing_m"]
        for angle in (-10, 0, 10):
            yield dict(base, name=f"run8_long_{count}x_{angle:+d}", n_up=count, step_h=height,
                       tread=tread, x_start=start, cmd=(speed, 0., 0.), entry_deg=angle,
                       dur=math.ceil((distance + 1.) / speed * 1.35))


def _make_sim_for_scenario(scene_dir: Path, actor: ort.InferenceSession, scenario: dict, tmp_dir: Path, *, half_width=STAIR_HALF_WIDTH_M) -> MultiTerrainEvalSim:
    """Create a MultiTerrainEvalSim whose ground geom matches the requested flat/slope/rough/box_stairs scenario."""
    sim = MultiTerrainEvalSim(scene_dir, actor)
    kind = scenario["kind"]
    sim.setup_env("real_id", seed=1)
    sim.m.geom_friction[:, 0] = float(scenario["mu"])

    # Locate floor geom (id 0 is the ground plane in prepare_scene)
    floor_id = 0
    for gid in range(sim.m.ngeom):
        name = mujoco.mj_id2name(sim.m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if sim.m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE or "floor" in name or "ground" in name:
            floor_id = gid
            break

    if kind == "flat":
        sim.m.geom_friction[:, 0] = float(scenario["mu"])
        scenario["plane_normal"] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    elif kind == "slope":
        p_rad = math.radians(scenario.get("uphill_deg", 0.0))
        r_rad = math.radians(scenario.get("cross_deg", 0.0))
        # Rotate plane by pitch=-p_rad around Y (+X goes UPHILL) and roll=-r_rad around X (+Y goes DOWNHILL).
        q_plane = _quat_from_euler(-r_rad, -p_rad, 0.0)
        import xml.etree.ElementTree as ET
        xml_src = scene_dir / "scene.xml"
        tree = ET.parse(xml_src)
        root = tree.getroot()
        g_el = root.find(".//worldbody/geom[@name='ground']")
        assert g_el is not None, "ground geom not found in scene.xml"
        g_el.set("quat", " ".join(f"{v:.12g}" for v in q_plane))
        g_el.set("friction", f"{float(scenario['mu'])} 0 0")
        xml_path = tmp_dir / f"scene_{scenario['name']}.xml"
        tree.write(xml_path)
        m_new = mujoco.MjModel.from_xml_path(str(xml_path))
        d_new = mujoco.MjData(m_new)
        sim.m = m_new
        sim.d = d_new
        sim.ground = mujoco.mj_name2id(m_new, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        sim.support_geoms = (sim.ground,)
        sim.base_body_mass = m_new.body_mass.copy()
        sim.base_body_inertia = m_new.body_inertia.copy()
        sim.base_body_ipos = m_new.body_ipos.copy()
        sim.base_geom_friction = m_new.geom_friction.copy()
        sim.setup_env("real_id", seed=1)
        sim.m.geom_friction[:, 0] = float(scenario["mu"])
        gid = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        n_vec = sim.d.geom_xmat[gid].reshape(3, 3)[:, 2].copy()
        assert n_vec[2] > 0.5, f"invalid slope normal {n_vec}"
        if abs(p_rad) > 1e-4:
            assert (n_vec[0] * p_rad) < 0.0, f"slope sign mismatch: p={p_rad}, n={n_vec}"
        scenario["plane_normal"] = n_vec
        # Align initial robot body parallel to slope surface at (0, 0), perpendicular height 0.285 m
        sim.d.qpos[3:7] = q_plane
        sim.d.qpos[:3] = 0.285 * n_vec
        mujoco.mj_forward(sim.m, sim.d)
        sim.refresh_contacts()
        sim.observe()
        sim.history = np.zeros((20, 45), dtype=np.float32)
        sim.stale = True
        sim.held = False
    elif kind == "box_stairs":
        # True 90.000-deg vertical-riser MuJoCo <geom type="box"> staircase (4 steps up + landing + 3 steps down + flat)
        import xml.etree.ElementTree as ET
        x_start = float(scenario.get("x_start", 0.80))
        tread = float(scenario["tread"])
        step_h = float(scenario["step_h"])
        n_up = int(scenario.get("n_up", 4))
        landing = float(scenario.get("landing_m", 0.96))
        half_w = half_width
        xml_src = scene_dir / "scene.xml"
        tree = ET.parse(xml_src)
        root = tree.getroot()
        world = root.find("worldbody")
        assert world is not None
        g_el = world.find("geom[@name='ground']")
        if g_el is not None:
            g_el.set("friction", f"{float(scenario['mu'])} 0 0")
        common = dict(
            type="box", contype="1", conaffinity="2", condim="3",
            friction=f"{float(scenario['mu'])} 0 0",
            solref=".0065 1", solimp=".99 .999 .0001 .5 2",
        )
        # Steps 1..n_up going UP
        for k in range(1, n_up + 1):
            h = k * step_h
            cx = x_start + (k - 0.5) * tread
            rgba = "0.62 0.65 0.70 1" if k % 2 == 1 else "0.42 0.46 0.52 1"
            ET.SubElement(world, "geom", name=f"step_up_{k}", pos=f"{cx:.6f} 0 {0.5*h:.6f}",
                          size=f"{0.5*tread:.6f} {half_w:.6f} {0.5*h:.6f}", rgba=rgba, **common)
        # Flat top landing at height n_up * step_h
        h_top = n_up * step_h
        cx_land = x_start + n_up * tread + 0.5 * landing
        ET.SubElement(world, "geom", name="step_landing", pos=f"{cx_land:.6f} 0 {0.5*h_top:.6f}",
                      size=f"{0.5*landing:.6f} {half_w:.6f} {0.5*h_top:.6f}", rgba="0.55 0.60 0.52 1", **common)
        # Steps (n_up-1)..1 going DOWN back to z=0
        x_down0 = x_start + n_up * tread + landing
        for j in range(n_up - 1):
            k = (n_up - 1) - j
            h = k * step_h
            cx = x_down0 + (j + 0.5) * tread
            rgba = "0.62 0.65 0.70 1" if k % 2 == 1 else "0.42 0.46 0.52 1"
            ET.SubElement(world, "geom", name=f"step_dn_{k}", pos=f"{cx:.6f} 0 {0.5*h:.6f}",
                          size=f"{0.5*tread:.6f} {half_w:.6f} {0.5*h:.6f}", rgba=rgba, **common)
        xml_path = tmp_dir / f"scene_{scenario['name']}.xml"
        tree.write(xml_path)
        m_new = mujoco.MjModel.from_xml_path(str(xml_path))
        d_new = mujoco.MjData(m_new)
        sim.m = m_new
        sim.d = d_new
        # Register ground + ALL box stair & landing geoms in support_geoms so foot contacts & loads on stairs are exact!
        sim.ground = mujoco.mj_name2id(m_new, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        stair_gids = [sim.ground]
        for gid in range(m_new.ngeom):
            gname = mujoco.mj_id2name(m_new, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("step_"):
                stair_gids.append(gid)
        sim.support_geoms = tuple(stair_gids)
        sim.base_body_mass = m_new.body_mass.copy()
        sim.base_body_inertia = m_new.body_inertia.copy()
        sim.base_body_ipos = m_new.body_ipos.copy()
        sim.base_geom_friction = m_new.geom_friction.copy()
        sim.setup_env("real_id", seed=1)
        sim.m.geom_friction[:, 0] = float(scenario["mu"])
        scenario["plane_normal"] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if "entry_deg" in scenario:
            sim.d.qpos[3:7] = _quat_from_euler(0., 0., math.radians(scenario["entry_deg"]))
        if scenario.get("start_on_landing", False):
            # Spawn directly on the top landing (x = cx_land, z = h_top + 0.285) to test pure 16cm downstairs independently!
            sim.d.qpos[0] = cx_land
            sim.d.qpos[2] = h_top + 0.285
        else:
            sim.d.qpos[2] = 0.285
        mujoco.mj_forward(sim.m, sim.d)
        sim.refresh_contacts()
        sim.observe()
        sim.history = np.zeros((20, 45), dtype=np.float32)
        sim.stale = True
        sim.held = False
    elif kind == "rough":
        # Rebuild clean MJCF with native MuJoCo <hfield>, preserving exact ground contype/conaffinity/solref.
        subkind = scenario.get("subkind", "uniform")
        half_xy = 10.0
        if subkind == "obstacles":
            n = 161
            hf = _build_obstacles_hfield(float(scenario["max_h"]), int(scenario["seed"]), half_xy=half_xy, n=n)
        elif subkind == "stairs":
            n = 201
            hf = _build_stairs_hfield(float(scenario["step_h"]), float(scenario["tread"]), half_xy=half_xy, n=n)
        elif subkind == "sharp_gravel":
            n = 201
            hf = _build_sharp_gravel_hfield(float(scenario["amp_macro"]), float(scenario["amp_fine"]), int(scenario["seed"]), half_xy=half_xy, n=n)
        else:
            amp = float(scenario["amp"])
            spacing = float(scenario["spacing"])
            n = 161
            hf = _build_rough_hfield(amp, spacing, scenario["seed"], half_xy=half_xy, n=n)
        scenario["hf"] = hf
        scenario["half_x"] = half_xy
        scenario["half_y"] = half_xy
        scenario["plane_normal"] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        import xml.etree.ElementTree as ET
        xml_src = scene_dir / "scene.xml"
        tree = ET.parse(xml_src)
        root = tree.getroot()
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        h_min = float(hf.min())
        h_max = float(hf.max())
        h_span = max(1e-4, h_max - h_min)
        ET.SubElement(
            asset, "hfield", name="rough_hf",
            nrow=str(n), ncol=str(n),
            size=f"{half_xy} {half_xy} {h_span:.6f} 0.05",
        )
        g_el = root.find(".//worldbody/geom[@name='ground']")
        assert g_el is not None, "ground geom not found in scene.xml"
        g_el.set("type", "hfield")
        g_el.set("hfield", "rough_hf")
        g_el.set("pos", f"0 0 {h_min:.6f}")
        g_el.set("friction", f"{float(scenario['mu'])} 0 0")
        if "solref" in scenario:
            g_el.set("solref", str(scenario["solref"]))
        g_el.attrib.pop("size", None)
        xml_path = tmp_dir / f"scene_{scenario['name']}.xml"
        tree.write(xml_path)
        m_new = mujoco.MjModel.from_xml_path(str(xml_path))
        # Populate normalized [0, 1] hfield_data
        m_new.hfield_data[:] = ((hf - h_min) / h_span).reshape(-1)
        d_new = mujoco.MjData(m_new)
        sim.m = m_new
        sim.d = d_new
        sim.ground = mujoco.mj_name2id(m_new, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        sim.support_geoms = (sim.ground,)
        sim.base_body_mass = m_new.body_mass.copy()
        sim.base_body_inertia = m_new.body_inertia.copy()
        sim.base_body_ipos = m_new.body_ipos.copy()
        sim.base_geom_friction = m_new.geom_friction.copy()
        sim.setup_env("real_id", seed=1)
        sim.m.geom_friction[:, 0] = float(scenario["mu"])
        sim.d.qpos[2] = 0.285 + _ground_z_for_scenario(scenario, 0.0, 0.0)
        mujoco.mj_forward(sim.m, sim.d)
        sim.refresh_contacts()
        sim.observe()
        sim.history = np.zeros((20, 45), dtype=np.float32)
        sim.stale = True
        sim.held = False
    return sim


def prepare_eval_scene(source: Path, tmp: Path):
    """统一构造评测场景和单线程 CPU 推理会话。"""
    label, bundle = load_or_export_bundle(source, tmp)
    contract = json.loads((bundle / "model_contract.json").read_text())
    init = contract["training_settings"]["init_state"]
    x, y, z, w = init["rot"]
    contract.update(
        urdf=str(URDF),
        initial_root=init["pos"] + [w, x, y, z],
        physics_dt_s=contract["actuator"]["control_dt_s"] / contract["control"]["decimation"],
    )
    scene_dir = tmp / f"scene_{bundle.name}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    prepare_scene(scene_dir)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    actor = ort.InferenceSession((bundle / "student.onnx").read_bytes(), opts, providers=["CPUExecutionProvider"])
    return label, scene_dir, actor


def eval_model_multi_terrain(source: Path, flat_min_h: float = 275.0, flat_max_h: float = 285.0, extended=False):
    tmp = Path(tempfile.mkdtemp(prefix="eval_rough_slope_"))
    try:
        label, scene_dir, actor = prepare_eval_scene(source, tmp)
        results = {}
        print(f"\n==================== {label} ====================")
        print(
            f"{'Scenario':14s} | {'Surv':4s} | {'vx':5s} | {'err%':5s} | {'H_mm':5s} | {'pitMn':6s} | {'pitSd':5s} | {'sprd':5s} | {'prbFL':5s} | {'prbFR':5s} | {'diagMs':6s} | {'clr':5s} | {'hip':5s} | {'latCm':5s}"
        )
        print("-" * 121)
        scenarios = SCENARIOS + list(run8_stairs()) if extended else SCENARIOS
        for sc in scenarios:
            sc_copy = dict(sc)
            sim = _make_sim_for_scenario(scene_dir, actor, sc_copy, tmp)
            sim._sub_xyz, sim._sub_contact, sim._sub_loads, sim._sub_feet_body = [], [], [], []
            sim._sub_riser_contact = []
            # Warmup 0.6 s standing
            sim.set_user_command((0.0, 0.0, 0.0))
            for _ in range(30):
                sim.advance()
            sim._sub_xyz.clear(); sim._sub_contact.clear(); sim._sub_loads.clear(); sim._sub_feet_body.clear()
            sim._sub_riser_contact.clear()
            origin_xy = sim.d.qpos[:2].copy()
            yaw0 = float(sim.yaw())
            c0, s0 = math.cos(yaw0), math.sin(yaw0)
            sim.set_user_command(sc_copy["cmd"])
            steps = int(round(sc_copy["dur"] / 0.02))
            vxs, hs, rolls, pitches, hips, taus, clrs, lats = [], [], [], [], [], [], [], []
            front_xs, rear_xs = [], []
            peak_yaw = 0.
            is_stairs = sc_copy["kind"] == "box_stairs"
            metric_start = 0 if is_stairs else 40
            left_stairs = False
            max_x = 0.0
            max_z = 0.0
            max_steps_climbed = 0
            start_on_land = bool(sc_copy.get("start_on_landing", False))
            landing_reached = start_on_land
            max_steps_descended = 0
            fell = False
            for k in range(steps):
                sim.advance()
                delta_yaw = math.remainder(float(sim.yaw()) - yaw0, 2 * math.pi)
                peak_yaw = max(peak_yaw, abs(delta_yaw))
                tx, tz = float(sim.d.qpos[0]), float(sim.d.qpos[2])
                max_x = max(max_x, tx)
                max_z = max(max_z, tz)
                if sc_copy["kind"] == "box_stairs":
                    xs0 = float(sc_copy.get("x_start", 0.80))
                    tr = float(sc_copy["tread"])
                    sh = float(sc_copy["step_h"])
                    nup = int(sc_copy.get("n_up", 4))
                    land_m = float(sc_copy.get("landing_m", 0.96))
                    feet_x = [float(sim.d.xpos[fid][0]) for fid in sim.feet]
                    if xs0 <= tx <= xs0 + (2 * nup - 1) * tr + land_m:
                        left_stairs |= abs(float(sim.d.qpos[1])) > STAIR_HALF_WIDTH_M
                    for st_k in range(1, nup + 1):
                        if tx >= xs0 + (st_k - 0.5) * tr and tz >= st_k * sh + 0.14:
                            max_steps_climbed = max(max_steps_climbed, st_k)
                    x_land0 = xs0 + nup * tr
                    if tx >= x_land0 and min(feet_x) >= x_land0 - 0.05 and tz >= nup * sh + 0.14:
                        landing_reached = True
                    if landing_reached:
                        x_dn0 = x_land0 + land_m
                        for dn_k in range(1, nup):
                            if tx >= x_dn0 + (dn_k - 0.5) * tr:
                                max_steps_descended = max(max_steps_descended, dn_k)
                        if tx >= x_dn0 + (nup - 1) * tr + 0.20 and min(feet_x) >= x_dn0 + (nup - 1) * tr:
                            max_steps_descended = nup
                n_vec = sc_copy["plane_normal"]
                R_body = sim.d.xmat[sim.trunk].reshape(3, 3)
                if sc_copy["kind"] == "slope":
                    rel_h = float(np.dot(sim.d.qpos[:3], n_vec))
                    body_up = R_body[:, 2]
                    cos_tilt = float(np.dot(body_up, n_vec))
                else:
                    gz = _ground_z_for_scenario(sc_copy, float(sim.d.qpos[0]), float(sim.d.qpos[1]))
                    rel_h = float(sim.d.qpos[2]) - gz
                    cos_tilt = -float(sim.gravity[2])
                if k >= metric_start:
                    dxy = sim.d.qpos[:2] - origin_xy
                    lats.append(abs(-s0 * float(dxy[0]) + c0 * float(dxy[1])) * 100.0)
                if rel_h < 0.115 or cos_tilt < 0.55:
                    fell = True
                    break
                if k >= metric_start:
                    vxs.append(float(sim.velocity[0]))
                    hs.append(rel_h * 1000.0)
                    # Pitch relative to local surface normal: nose-up is POSITIVE
                    n_body = R_body.T @ n_vec
                    rolls.append(math.degrees(math.atan2(float(n_body[1]), float(n_body[2]))))
                    pitches.append(math.degrees(math.asin(max(-1.0, min(1.0, float(n_body[0]))))))
                    q = sim.d.qpos[sim.qa]
                    hips.append(float(np.mean(np.abs(q[[0, 3, 6, 9]]))))
                    taus.append(float(np.max(np.abs(sim.applied))))
                    fpos = np.array([sim.d.xpos[fid] for fid in sim.feet])
                    if sc_copy["kind"] == "slope":
                        f_clrs = [max(0.0, float(np.dot(fp, n_vec)) - 0.022) for fp in fpos]
                    else:
                        f_clrs = [max(0.0, float(fp[2]) - _ground_z_for_scenario(sc_copy, float(fp[0]), float(fp[1])) - 0.022) for fp in fpos]
                    clrs.append(max(f_clrs) * 1000.0)
                    # Stance foot X relative to hip in body frame
                    fb = (fpos - sim.d.xpos[sim.trunk]) @ R_body
                    fx_rel = fb[:, 0] - sim.hip_ref_x
                    for leg in (0, 1):
                        if sim.contacts[leg]:
                            front_xs.append(float(fx_rel[leg]) * 1000.0)
                    for leg in (2, 3):
                        if sim.contacts[leg]:
                            rear_xs.append(float(fx_rel[leg]) * 1000.0)
            # True swing-touchdown analysis (requires continuous airborne >= 80 ms before contact, eliminating stance chatter!)
            dt_sub = float(sim.dt)
            min_air_steps = max(1, int(round(0.080 / dt_sub)))
            win_100 = max(1, int(round(0.100 / dt_sub)))
            win_30 = max(1, int(round(0.030 / dt_sub)))
            leg_tds = {0: [], 1: [], 2: [], 3: []}
            probe_by_leg = {0: [], 1: []}
            max_reach_by_leg = {0: [], 1: []}
            retract_vx_by_leg = {0: [], 1: []}
            hover_ms_by_leg = {0: [], 1: []}
            sub_start = metric_start * sim.decimation
            if len(sim._sub_contact) > sub_start:
                sub_c = np.asarray(sim._sub_contact)[sub_start:]
                sub_fb = np.asarray(sim._sub_feet_body)[sub_start:]
                sub_xyz = np.asarray(sim._sub_xyz)[sub_start:]
                n_sub = len(sub_c)
                for leg in range(4):
                    c_leg = sub_c[:, leg]
                    air_run = 0
                    for idx in range(n_sub):
                        if not c_leg[idx]:
                            air_run += 1
                        else:
                            if air_run >= min_air_steps:
                                leg_tds[leg].append(idx)
                                if leg in (0, 1):
                                    swing_start = max(0, idx - air_run)
                                    # 1) Forward travel in last 100 ms of real swing
                                    i0 = max(swing_start, idx - win_100)
                                    dx_mm = float((sub_fb[idx, leg, 0] - sub_fb[i0, leg, 0]) * 1000.0)
                                    probe_by_leg[leg].append(dx_mm)
                                    # 2) Peak forward reach relative to hip during this swing
                                    swing_x = sub_fb[swing_start:idx + 1, leg, 0] - float(sim.hip_ref_x[leg])
                                    max_reach_by_leg[leg].append(float(np.max(swing_x) * 1000.0))
                                    # 3) Horizontal retraction velocity in final 30 ms before touchdown
                                    i30 = max(swing_start, idx - win_30)
                                    dt30 = max(dt_sub, (idx - i30) * dt_sub)
                                    retract_vx_by_leg[leg].append(float((sub_fb[idx, leg, 0] - sub_fb[i30, leg, 0]) / dt30))
                                    # 4) Low-air hover duration in second half of swing (clr < 25 mm & |vz| < 0.15 m/s)
                                    half = swing_start + (idx - swing_start) // 2
                                    hover_cnt = 0
                                    for j in range(max(half, 1), idx):
                                        fp = sub_xyz[j, leg]
                                        if sc_copy["kind"] == "slope":
                                            clr_j = float(np.dot(fp, sc_copy["plane_normal"])) - 0.022
                                        else:
                                            clr_j = float(fp[2]) - _ground_z_for_scenario(sc_copy, float(fp[0]), float(fp[1])) - 0.022
                                        vz_j = abs(float(sub_xyz[j, leg, 2] - sub_xyz[j - 1, leg, 2]) / dt_sub)
                                        if clr_j < 0.025 and vz_j < 0.15:
                                            hover_cnt += 1
                                    hover_ms_by_leg[leg].append(hover_cnt * dt_sub * 1000.0)
                            air_run = 0
            # Count distinct vertical-riser / wall kick events per leg (debounced >= 40 ms gap)
            riser_kicks_by_leg = [0, 0, 0, 0]
            if len(sim._sub_riser_contact) > sub_start:
                sub_rc = np.asarray(sim._sub_riser_contact)[sub_start:]
                gap_steps = max(1, int(round(0.040 / dt_sub)))
                for leg in range(4):
                    rc = sub_rc[:, leg]
                    off_run = gap_steps
                    for v in rc:
                        if v:
                            if off_run >= gap_steps:
                                riser_kicks_by_leg[leg] += 1
                            off_run = 0
                        else:
                            off_run += 1
            riser_kicks_total = int(sum(riser_kicks_by_leg))
            # Diagonal true touchdown lag: (FL=0, RR=3) and (FR=1, RL=2)
            diag_lags_ms = []
            max_match_steps = int(round(0.080 / dt_sub))
            for a, b in ((0, 3), (1, 2)):
                tb = leg_tds[b]
                if not tb:
                    continue
                for ta in leg_tds[a]:
                    nearest = min(tb, key=lambda x: abs(x - ta))
                    if abs(nearest - ta) <= max_match_steps:
                        diag_lags_ms.append(abs(nearest - ta) * dt_sub * 1000.0)
            vx_cmd = sc_copy["cmd"][0]
            vx_act = float(np.mean(vxs)) if vxs else 0.0
            verr_pct = abs(vx_act - vx_cmd) / max(0.1, abs(vx_cmd)) * 100.0
            h_mm = float(np.mean(hs)) if hs else 0.0
            r_sd = float(np.std(rolls)) if rolls else 99.0
            p_mean = float(np.mean(pitches)) if pitches else 99.0
            p_sd = float(np.std(pitches)) if pitches else 99.0
            f_x = float(np.mean(front_xs)) if front_xs else 0.0
            r_x = float(np.mean(rear_xs)) if rear_xs else 0.0
            spread_mm = f_x - r_x
            prb_fl = float(np.mean(probe_by_leg[0])) if probe_by_leg[0] else 0.0
            prb_fr = float(np.mean(probe_by_leg[1])) if probe_by_leg[1] else 0.0
            reach_fl = float(np.mean(max_reach_by_leg[0])) if max_reach_by_leg[0] else 0.0
            reach_fr = float(np.mean(max_reach_by_leg[1])) if max_reach_by_leg[1] else 0.0
            hover_ms = float(np.mean(hover_ms_by_leg[0] + hover_ms_by_leg[1])) if (hover_ms_by_leg[0] or hover_ms_by_leg[1]) else 0.0
            retract_vx = float(np.mean(retract_vx_by_leg[0] + retract_vx_by_leg[1])) if (retract_vx_by_leg[0] or retract_vx_by_leg[1]) else 0.0
            diag_ms = float(np.mean(diag_lags_ms)) if diag_lags_ms else 99.0
            clr_p90 = float(np.percentile(clrs, 90)) if clrs else 0.0
            hip_deg = math.degrees(float(np.mean(hips))) if hips else 99.0
            tau_pk = float(np.max(taus)) if taus else 0.0
            lat_cm = float(np.max(lats)) if lats else 999.0
            nup_req = int(sc_copy.get("n_up", 4))
            if is_stairs and start_on_land:
                stuck = (not fell) and (max_steps_descended < nup_req)
                extra_s = f" [D{max_steps_descended}/4 kick={riser_kicks_total}]"
            elif is_stairs:
                stuck = (not fell) and (max_steps_climbed < nup_req or not landing_reached or max_steps_descended < nup_req)
                extra_s = f" [U{max_steps_climbed} L{int(landing_reached)} D{max_steps_descended} kick={riser_kicks_total}]"
            else:
                stuck = (not fell) and (vx_cmd > 0.15 and vx_act < 0.45 * vx_cmd)
                extra_s = ""
            stuck = stuck or (left_stairs and not fell)
            surv = "FALL" if fell else ("STCK" if stuck else "OK")
            print(
                f"{sc_copy['name']:14s} | {surv:4s} | {vx_act:5.2f} | {verr_pct:4.1f}% | {h_mm:5.1f} | {p_mean:+5.2f}° | {p_sd:4.2f}° | {spread_mm:5.1f} | {prb_fl:+5.1f} | {prb_fr:+5.1f} | {diag_ms:6.1f} | {clr_p90:5.1f} | {hip_deg:4.2f}° | {lat_cm:5.1f}{extra_s}"
            )
            results[sc_copy["name"]] = dict(
                survived=not fell, stuck=stuck, passed=(not fell and not stuck),
                vx_cmd=vx_cmd, vx_act=round(vx_act, 3), verr_pct=round(verr_pct, 1),
                max_x_m=round(max_x, 3), max_z_mm=round(max_z * 1000.0, 1),
                steps_climbed=max_steps_climbed if is_stairs else None,
                landing_reached=landing_reached if is_stairs else None,
                steps_descended=max_steps_descended if is_stairs else None,
                left_stairs=left_stairs, yaw_end_deg=round(math.degrees(delta_yaw), 2), yaw_peak_deg=round(math.degrees(peak_yaw), 2),
                riser_kicks=riser_kicks_total,
                riser_kicks_by_leg=riser_kicks_by_leg,
                body_h_mm=round(h_mm, 1), pitch_mean_deg=round(p_mean, 2),
                roll_sd=round(r_sd, 2), pitch_sd=round(p_sd, 2),
                front_x_mm=round(f_x, 1), rear_x_mm=round(r_x, 1),
                foot_spread_mm=round(spread_mm, 1),
                front_probe_fl_mm=round(prb_fl, 1), front_probe_fr_mm=round(prb_fr, 1),
                front_max_reach_fl_mm=round(reach_fl, 1), front_max_reach_fr_mm=round(reach_fr, 1),
                front_hover_ms=round(hover_ms, 1), front_retract_vx=round(retract_vx, 3),
                true_td_counts=[len(leg_tds[i]) for i in range(4)],
                diag_td_lag_ms=round(diag_ms, 1),
                clr_p90_mm=round(clr_p90, 1), hip_abs_deg=round(hip_deg, 2),
                tau_peak_nm=round(tau_pk, 2), max_lat_cm=round(lat_cm, 1),
            )
        # Strict two-tier gate: FLAT_POSTURE_GATE (speed-graded tall height!) + MULTI_TERRAIN_GATE (real 4-step climb!)
        # 新增长梯压力测试独立计分，原有 14 场景仍可与 run7 横向对比。
        n_ok = sum(results[case["name"]]["passed"] for case in SCENARIOS)
        if extended:
            for group, prefix in (("start", "run8_start_"), ("extended", "run8_long_")):
                cases = [row for name, row in results.items() if name.startswith(prefix)]
                peak = max(row["yaw_peak_deg"] for row in cases)
                completed = sum(row["passed"] for row in cases)
                results[f"_run8_{group}_pass"] = completed == len(cases) and peak <= 10.
                print(f"Run8 {group}: {completed}/{len(cases)} completed, max yaw={peak:.2f} deg")
        f03, f08, f15 = results["flat_030"], results["flat_080"], results["flat_150"]
        u15, u20, d15, cs12 = results["uphill_15"], results["uphill_20"], results["downhill_15"], results["cross_slope_12"]
        asp, grv = results["asphalt_060"], results["gravel_050"]
        s12, s16, sdn16 = results["stairs_12cm"], results["stairs_16cm"], results["stairs_dn_16cm"]
        posture_ok = (
            all(r["passed"] and r["verr_pct"] <= 12.0 for r in (f03, f08, f15))
            and (flat_min_h <= f03["body_h_mm"] <= flat_max_h)
            and ((flat_min_h - 5.0) <= f08["body_h_mm"] <= flat_max_h - 5.0)
            and ((flat_min_h - 15.0) <= f15["body_h_mm"] <= flat_max_h - 15.0)
            and 55. <= f03["clr_p90_mm"] <= 65.
            and 75. <= f08["clr_p90_mm"] <= 90.
            and 95. <= f15["clr_p90_mm"] <= 110.
            and all(abs(r["pitch_mean_deg"]) <= 0.85 and r["pitch_sd"] <= 0.90 for r in (f03, f08, f15))
            and f03["foot_spread_mm"] <= 45.0 and f08["foot_spread_mm"] <= 45.0
            and f03["hip_abs_deg"] <= 3.5 and f08["hip_abs_deg"] <= 3.5
            and all(r["max_lat_cm"] <= 12.0 for r in (f03, f08, f15))
            and f03["diag_td_lag_ms"] <= 28.0 and f08["diag_td_lag_ms"] <= 28.0
            and f03["front_hover_ms"] <= 45.0
        )
        terrain_ok = (
            n_ok == len(SCENARIOS)
            and results["slippery_050"]["passed"]
            and all(r["verr_pct"] <= 18.0 for r in (u15, u20, d15))
            and cs12["max_lat_cm"] <= 25.0
            and asp["pitch_sd"] <= 1.2 and grv["pitch_sd"] <= 2.3
            and s12["steps_climbed"] >= 4 and s12["landing_reached"] and s12["steps_descended"] >= 4
            and s16["steps_climbed"] >= 4 and s16["landing_reached"] and s16["steps_descended"] >= 4
            and sdn16["steps_descended"] >= 4
        )
        full_ok = posture_ok and terrain_ok
        print(
            f"[GATE FULL={'PASS' if full_ok else 'FAIL'} | POSTURE={'PASS' if posture_ok else 'FAIL'} | TERRAIN={'PASS' if terrain_ok else 'FAIL'}] "
            f"pass={n_ok}/{len(SCENARIOS)} | flat030/080/150 H={f03['body_h_mm']:.0f}/{f08['body_h_mm']:.0f}/{f15['body_h_mm']:.0f}mm pit080={f08['pitch_mean_deg']:+.2f}° "
            f"spread={f08['foot_spread_mm']:.1f}mm | u20={u20['verr_pct']:.1f}% s12=U{s12['steps_climbed']}D{s12['steps_descended']} s16=U{s16['steps_climbed']}D{s16['steps_descended']} dn16=D{sdn16['steps_descended']}/4"
        )
        results["_posture_gate_pass"] = posture_ok
        results["_terrain_gate_pass"] = terrain_ok
        results["_gate_pass"] = full_ok
        return label, results
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", type=Path, help="Checkpoint .pt or exported bundle directories")
    ap.add_argument("--run8-stairs", action="store_true", help="Include 7 start distances and 9 extended stair cases")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--flat-min-h", type=float, default=275.0)
    ap.add_argument("--flat-max-h", type=float, default=285.0)
    args = ap.parse_args()
    summary = {}
    for src in args.sources:
        label, res = eval_model_multi_terrain(src, flat_min_h=args.flat_min_h, flat_max_h=args.flat_max_h, extended=args.run8_stairs)
        summary[label] = res
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
