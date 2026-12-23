# Copyright (c) 2026-2027 zh
"""Run9 常规地形和长楼梯。每条路线由同一参数表生成碰撞、地面查询与课程信息。"""

from copy import copy

from isaacgym import gymapi, terrain_utils
import numpy as np
import torch

from .amp_rough_env import Urdf4AMPRoughRobot
from .rough_slope_env import RoughSlopeCfg, build_rough_slope_heightfield


class Run9TerrainCfg(RoughSlopeCfg.rough_slope_terrain):
    # 每 20 个环境分配一组，保持逻辑列 0..9。
    allocation = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 3, 4, 5, 7, 7, 8, 9, 9]
    high_stair_fraction = .7
    start_distance = [.3, 2.5]
    # 前十项为常规楼梯，随后为邻近尺寸、宽矮楼梯和困难楼梯。
    stair_sizes_cm = [[16, 30]] * 10 + [
        [14, 30], [15, 32], [16, 28], [16, 34], [17, 30],
        [6, 40], [10, 38], [12, 35], [18, 30], [16, 25],
    ]


# 24 级双段、最大踏深 40 cm、平台 3 m、进出各留至少 4 m。
LENGTH = 32.
PITCH = 6.
VARIANTS = 20
FIELDS = ('first', 'end', 'y', 'width', 'h', 'tread', 'n', 'sign', 'second')


def route_table(cfg):
    """高难度保留标准楼梯占比，低难度逐级延长楼梯、提高台阶。"""
    rng = np.random.default_rng(cfg.seed)
    table = np.empty((cfg.num_rows, 3 * VARIANTS, len(FIELDS)), dtype=np.float32)
    for level in range(cfg.num_rows):
        first = level * LENGTH + 4.
        for lane in range(3 * VARIANTS):
            kind, index = divmod(lane, VARIANTS)
            h, tread = cfg.stair_sizes_cm[index]
            h = min(h, 6 + 2 * level) / 100.
            tread /= 100.
            n = min(4 + 4 * level, 20 if index < 10 or level == 9 else (4, 8, 12, 16, 20, 24)[(index + level) % 6])
            width = (1.2, 1.5, 1.8, 2., 2.5, 3., 4.)[(index + level) % 7]
            y = cfg.sub_width_m * 7 + cfg.border_m + (lane + .5) * PITCH
            sign = 1 if kind == 0 or (kind == 1 and index % 2 == 0) else -1
            end = first + (n - 1) * tread
            second = end + 100.
            if kind == 1:
                landing = 1.6 if index < 10 else rng.uniform(1., 3.)
                second = first + n * tread + landing
                end = second + (n - 1) * tread
            table[level, lane] = first, end, y, width, h, tread, n, sign, second
    return table


def route_mesh(table):
    """沿纵向折线挤出踏面及立面，两侧不延伸地板。"""
    parts = []
    faces = []
    offset = 0
    for first, end, y, width, h, tread, n, sign, second in table.reshape(-1, len(FIELDS)):
        steps = np.arange(int(n), dtype=np.float32)
        x = first + steps * tread
        z = sign * h * (steps + 1)
        if second < end:
            x = np.concatenate((x, second + steps * tread))
            z = np.concatenate((z, sign * h * (n - 1 - steps)))
        # 第一行是起步平台，最后一行给越阶后的步态恢复留出空间。
        xs = np.r_[first - 4., np.repeat(x, 2), first - 4. + LENGTH]
        zs = np.repeat(np.r_[0., z], 2)
        vertices = np.empty((len(xs), 2, 3), dtype=np.float32)
        vertices[:, :, 0] = xs[:, None]
        vertices[:, :, 1] = [y - width / 2, y + width / 2]
        vertices[:, :, 2] = zs[:, None]
        parts.append(vertices.reshape(-1, 3))
        base = offset + 2 * np.arange(len(xs) - 1)
        faces.append((base[:, None] + [0, 2, 3, 0, 3, 1]).reshape(-1, 3))
        offset += len(xs) * 2
    return np.concatenate(parts), np.concatenate(faces).astype(np.uint32)


def regular_ground(cfg):
    """复用原坡面与碎石，原第六列全部替换为带平坦起点的离散障碍。"""
    regular = copy(cfg)
    regular.num_cols = 7
    heights, origins, corner = build_rough_slope_heightfield(regular)
    scale = cfg.horizontal_scale
    border = round(cfg.border_m / scale)
    size = round(cfg.sub_length_m / scale)
    y = border + 6 * size
    rng = np.random.default_rng(cfg.seed)
    for level in range(cfg.num_rows):
        x = border + level * size
        cell = heights[x:x+size, y:y+size]
        cell.fill(0.)
        for _ in range(28):
            i, j = rng.integers(4, size - 28, size=2)
            a, b = rng.integers(8, 24, size=2)
            cell[i:i+a, j:j+b] = rng.choice([-.5, .5, 1.]) * (.015 + .005 * level)
        center, pad = size // 2, round(.7 / scale)
        cell[center-pad:center+pad, center-pad:center+pad] = 0.
        origins[level, 6, 2] = 0.
    return heights, origins, corner


class Run9Terrain:
    def _create_ground_plane(self):
        cfg = self.cfg.rough_slope_terrain
        heights, origins, corner = regular_ground(cfg)
        self.terrain_grid_m = cfg.horizontal_scale
        self.terrain_origin_xy = corner
        self.terrain_heights = torch.as_tensor(heights, device=self.device)
        self.terrain_xy_offset = self.terrain_heights.new_tensor(corner)
        self.terrain_cell_origins = self.terrain_heights.new_tensor(origins)
        self.terrain_sub_len_m, self.terrain_sub_wid_m = cfg.sub_length_m, cfg.sub_width_m
        self.terrain_num_rows, self.terrain_num_cols = cfg.num_rows, cfg.num_cols
        self.lane_origin = 7 * cfg.sub_width_m + cfg.border_m
        table = route_table(cfg)
        self.routes = self.terrain_heights.new_tensor(table)
        self.terrain_x_bounds = (corner[0] + .5, cfg.num_rows * LENGTH)
        self.terrain_y_bounds = (corner[1] + .5, self.lane_origin + table.shape[1] * PITCH)
        vertices, faces = terrain_utils.convert_heightfield_to_trimesh(heights, cfg.horizontal_scale, 1., None)
        vertices[:, :2] += corner
        self._add_terrain_mesh(vertices, faces)
        self._add_terrain_mesh(*route_mesh(table))

    def _add_terrain_mesh(self, vertices, faces):
        params = gymapi.TriangleMeshParams()
        params.nb_vertices, params.nb_triangles = len(vertices), len(faces)
        params.static_friction = self.cfg.terrain.static_friction
        params.dynamic_friction = self.cfg.terrain.dynamic_friction
        params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, vertices.ravel(), faces.ravel(), params)

    def _lane_indices(self, xy):
        level = (xy[..., 0] / LENGTH).floor().long().clamp(0, self.terrain_num_rows - 1)
        lane = ((xy[..., 1] - self.lane_origin) / PITCH).floor().long().clamp(0, self.routes.shape[1] - 1)
        return level, lane

    def _cell_coords_from_xy(self, xy):
        row, col = super()._cell_coords_from_xy(xy)
        level, lane = self._lane_indices(xy)
        stairs = xy[:, 1] >= self.lane_origin
        return torch.where(stairs, level, row), torch.where(stairs, 7 + lane // VARIANTS, col.clamp_max(6))

    def ground_height_at(self, xy):
        height = Urdf4AMPRoughRobot.ground_height_at(self, xy)
        x, y = xy.unbind(-1)
        first, _, center, width, h, tread, n, sign, second = self.routes[self._lane_indices(xy)].unbind(-1)
        up = torch.minimum(((x - first) / tread).floor().add(1).clamp_min(0), n)
        back = torch.minimum(((x - second) / tread).floor().add(1).clamp_min(0), n)
        # 末端与侧边外没有踏面，向特权高度图报告下方空隙。
        support = torch.where((y - center).abs() <= width / 2, sign * h * (up - back), -6.)
        return torch.where(y >= self.lane_origin, support, height)

    def _terrain_normal_at(self, xy):
        dx = xy.new_tensor([.2, 0.])
        dy = xy.new_tensor([0., .2])
        sx = (self.ground_height_at(xy + dx) - self.ground_height_at(xy - dx)) / .4
        sy = (self.ground_height_at(xy + dy) - self.ground_height_at(xy - dy)) / .4
        x, y = xy.unbind(1)
        first, _, _, _, h, tread, n, sign, second = self.routes[self._lane_indices(xy)].unbind(1)
        span = (n - 1) * tread
        a = (x >= first) & (x <= first + span)
        b = (x >= second) & (x <= second + span)
        slope = sign * h / tread * (a.float() - b.float())
        sx = torch.where(y >= self.lane_origin, slope, sx)
        sy = torch.where(y >= self.lane_origin, 0., sy)
        return torch.nn.functional.normalize(torch.stack((-sx, -sy, torch.ones_like(sx)), dim=1), dim=1)

    def _get_env_origins(self):
        self.custom_origins = True
        cfg = self.cfg.rough_slope_terrain
        ids = torch.arange(self.num_envs, device=self.device)
        self.terrain_types = ids.new_tensor(cfg.allocation)[ids % len(cfg.allocation)]
        self.terrain_levels = torch.randint(self.terrain_num_rows, (self.num_envs,), device=self.device)
        if cfg.curriculum_enabled and not self.cfg.env.test:
            high = torch.rand(self.num_envs, device=self.device) < cfg.high_stair_fraction
            level = torch.randint(5, (self.num_envs,), device=self.device) + 5 * high.long()
            self.terrain_levels = torch.where(self.terrain_types >= 7, level, self.terrain_levels % (cfg.initial_max_level + 1))
        self.current_terrain_level = self.terrain_levels.clone()
        self.current_terrain_col = self.terrain_types.clone()
        self.terrain_family = self.terrain_types
        self.rough_env = self.current_terrain_col >= 3
        self.env_origins = self.routes.new_zeros(self.num_envs, 3)
        for name in FIELDS:
            setattr(self, 'route_' + name, self.routes.new_empty(self.num_envs))
        self._refresh_spawn_origins(ids)

    def _refresh_spawn_origins(self, env_ids):
        cfg = self.cfg.rough_slope_terrain
        kinds = self.terrain_types[env_ids]
        regular = env_ids[kinds < 7]
        # 继承平地、斜坡出生点扰动，长梯始终沿 +X 放置。
        super()._refresh_spawn_origins(regular)
        ids = env_ids[kinds >= 7]
        variants = torch.randint(VARIANTS, (len(ids),), device=self.device)
        lane = (self.terrain_types[ids] - 7) * VARIANTS + variants
        routes = self.routes[self.terrain_levels[ids], lane]
        for j, name in enumerate(FIELDS):
            values = vars(self)['route_' + name]
            values[regular] = 1.
            values[ids] = routes[:, j]
        distance = torch.empty(len(ids), device=self.device).uniform_(*cfg.start_distance)
        self.env_origins[ids, 0] = self.route_first[ids] - distance
        self.env_origins[ids, 1] = self.route_y[ids]
        self.env_origins[ids, 2] = 0.
