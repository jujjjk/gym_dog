# Copyright (c) 2026-2027 zh
"""在共享三角网格上训练 URDF4 的平地、波状地面、随机起伏和缓坡变速。"""

import numpy as np
import torch
from isaacgym import gymapi, terrain_utils

from .amp_rough_env import rough_height_samples
from .amp_transition_training import Urdf4AMPTransitionTrainingCfg, Urdf4AMPTransitionTrainingRobot


class MixedTerrainCfg(Urdf4AMPTransitionTrainingCfg):
    class mixed_terrain:
        names = ('flat', 'wave', 'random', 'slope')
        origins_xy = ((38., 0.), (0., -12.), (0., 0.), (0., 12.))
        rough_band_half_width_m = 6.
        blend_width_m = 1.
        random_seed = 18052
        random_amp_m = .012
        random_spacing_m = .40
        slope_deg = 4.
        slope_period_m = 8.


def mixed_height_samples(rough, mixed):
    """在原网格上沿 Y 放置地形带，在相邻带之间线性过渡。"""
    height = rough_height_samples(rough)
    x = np.linspace(-20., 60., height.shape[0])
    y = np.linspace(-20., 20., height.shape[1])
    coarse_x = np.linspace(x[0], x[-1], round(np.ptp(x) / mixed.random_spacing_m) + 1)
    coarse_y = np.linspace(y[0], y[-1], round(np.ptp(y) / mixed.random_spacing_m) + 1)
    rng = np.random.default_rng(mixed.random_seed)
    coarse = rng.uniform(-mixed.random_amp_m, mixed.random_amp_m, (len(coarse_x), len(coarse_y)))
    along_y = np.stack([np.interp(y, coarse_y, row) for row in coarse])
    random = np.stack([np.interp(x, coarse_x, column) for column in along_y.T], axis=1)

    phase = 2. * np.pi / mixed.slope_period_m
    slope = np.tan(np.deg2rad(mixed.slope_deg)) / phase * np.sin(phase * x)
    # 缓坡在进入原平地区域前平滑回到零高程。
    slope_fade = np.clip((20. - x) / 4., 0., 1.)
    profile_fade = np.clip(20. - x, 0., 1.)
    for family, profile, fade in ((2, random, profile_fade), (3, slope[:, None], slope_fade)):
        center_y = mixed.origins_xy[family][1]
        blend = np.clip((mixed.rough_band_half_width_m - np.abs(y - center_y)) / mixed.blend_width_m, 0., 1.)
        height[:] = height * (1. - blend) + profile * fade[:, None] * blend
    return height


class MixedTerrainRobot(Urdf4AMPTransitionTrainingRobot):
    def _create_ground_plane(self):
        self.terrain_origin_xy = (-20., -20.)
        self.terrain_grid_m = float(self.cfg.rough.grid_m)
        height = mixed_height_samples(self.cfg.rough, self.cfg.mixed_terrain)
        vertices, faces = terrain_utils.convert_heightfield_to_trimesh(height, self.terrain_grid_m, 1.)
        params = gymapi.TriangleMeshParams()
        params.nb_vertices, params.nb_triangles = len(vertices), len(faces)
        params.transform.p.x, params.transform.p.y = self.terrain_origin_xy
        params.static_friction = self.cfg.terrain.static_friction
        params.dynamic_friction = self.cfg.terrain.dynamic_friction
        params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, vertices.flatten(), faces.flatten(), params)
        self.terrain_heights = torch.as_tensor(height, device=self.device)
        self.terrain_xy_offset = self.terrain_heights.new_tensor(self.terrain_origin_xy)

    def _get_env_origins(self):
        self.custom_origins = False
        origins = self.terrain_heights.new_tensor(self.cfg.mixed_terrain.origins_xy)
        ids = torch.arange(self.num_envs, device=self.device)
        # 每四个环境循环放置四类地形，兼顾学生、教师与随机化分组。
        self.terrain_family = ids % len(origins)
        self.rough_env = self.terrain_family != 0
        xy = origins[self.terrain_family]
        self.env_origins = torch.cat((xy, self.ground_height_at(xy)[:, None]), dim=1)
