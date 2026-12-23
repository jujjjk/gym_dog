# Copyright (c) 2026-2027 zh
"""在 CPU 核对长楼梯解析高度、三角碰撞与混合出生分布。
用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python unitree_rl_gym/tests/urdf4/test_run9_terrain.py
"""
import unittest

import isaacgym
import numpy as np
import torch
from legged_gym.envs.urdf4.run8_env import Run8Robot, Run8Cfg
from legged_gym.envs.urdf4.run9_terrain import Run9Terrain, Run9TerrainCfg, route_mesh


class Terrain(Run9Terrain, Run8Robot):
    def _add_terrain_mesh(self, vertices, faces):
        assert faces.max() < len(vertices)


class TestLongTerrain(unittest.TestCase):
    def test_top_level(self):
        from legged_gym.envs.urdf4.run9_terrain import route_table
        routes = route_table(Run9TerrainCfg())[-1]
        self.assertTrue((routes[:, 6] == 20).all())
        for rise, depth in ((.18, .30), (.16, .28), (.16, .30)):
            self.assertTrue(np.isclose(routes[:, 4:6], [rise, depth]).all(axis=1).any())

    def setUp(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        e = self.env = Terrain.__new__(Terrain)
        e.cfg, e.device, e.num_envs = Run8Cfg(), 'cpu', 20000
        e.cfg.rough_slope_terrain = Run9TerrainCfg()
        e._create_ground_plane()
        e._get_env_origins()

    def test_mesh(self):
        e = self.env
        v, f = route_mesh(e.routes.numpy())
        tri = v[f]
        normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        surfaces = normals[:, 2] > 0
        self.assertTrue(np.all(np.abs(normals[~surfaces, 0]) > 0))
        centers = torch.from_numpy(tri[surfaces].mean(axis=1))
        torch.testing.assert_close(e.ground_height_at(centers[:, :2]), centers[:, 2], atol=1e-5, rtol=0.)
        self.assertLess(len(f), 100000)
        self.assertTrue((e.routes[..., 1] - e.routes[..., 0] < 25).all())

    def test_spawn(self):
        e = self.env
        self.assertEqual(e.terrain_types.bincount().tolist(), [2000, 2000, 1000, 2000, 2000, 2000, 1000, 3000, 2000, 3000])
        stairs = e.terrain_types >= 7
        self.assertAlmostEqual(float((e.terrain_levels[stairs] >= 5).float().mean()), .7, delta=.02)
        torch.testing.assert_close(e.ground_height_at(e.env_origins[:, :2]), e.env_origins[:, 2])
        row, col = e._cell_coords_from_xy(e.env_origins[:, :2])
        self.assertTrue(torch.equal(row, e.terrain_levels) and torch.equal(col, e.terrain_types))
        high = stairs & (row >= 5)
        standard = (e.route_h == .16) & (e.route_tread == .30) & (e.route_n == 20)
        self.assertAlmostEqual(float(standard[high].float().mean()), .5, delta=.025)
        self.assertTrue((e.terrain_heights[:, 1267:1467].abs().amax(1) > .0).any())

    def test_landings(self):
        e = self.env
        ids = torch.where(e.terrain_types == 8)[0]
        e.terrain_levels[ids] = 9
        e._refresh_spawn_origins(ids)
        x, y, t = e.route_first[ids], e.route_y[ids], e.route_tread[ids]
        side = e.route_width[ids] / 2 + .01
        xy = torch.stack((x + .5*t, y), dim=1)
        sample = torch.stack((xy, torch.stack((e.route_end[ids]+.1, y), dim=1),
                              torch.stack((x, y+side), dim=1)), dim=1)
        z = e.ground_height_at(sample)
        torch.testing.assert_close(z[:, 0], e.route_sign[ids] * e.route_h[ids])
        self.assertTrue((z[:, 1] == 0).all() and (z[:, 2] == -6.).all())
        n1 = e._terrain_normal_at(xy)
        xy[:, 0] = e.route_second[ids] + .5*t
        n2 = e._terrain_normal_at(xy)
        torch.testing.assert_close(n1[:, 0], -n2[:, 0])
        self.assertTrue((n1[:, 0] * e.route_sign[ids] < 0).all())


if __name__ == '__main__':
    unittest.main()
