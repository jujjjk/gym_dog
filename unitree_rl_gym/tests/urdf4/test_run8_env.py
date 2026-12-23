# Copyright (c) 2026-2027 zh
"""在 CPU 检查精修环境的采样、奖励和位移统计，不执行训练。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python unitree_rl_gym/tests/urdf4/test_run8_env.py
"""

import unittest

import isaacgym
import torch

from legged_gym.envs.urdf4.gait_clock import CycleMean
from legged_gym.envs.urdf4.run8_env import Run8Cfg, Run8Robot
from legged_gym.utils.helpers import class_to_dict


class Run8Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        e = self.env = Run8Robot.__new__(Run8Robot)
        e.cfg, e.device, e.num_envs = Run8Cfg(), 'cpu', 50000
        n = e.num_envs
        e.terrain_num_cols = e.terrain_num_rows = 10
        e.terrain_sub_len_m = e.terrain_sub_wid_m = 12.
        e.terrain_cell_origins = torch.zeros(10, 10, 3)
        e.terrain_cell_origins[:, :, 1] = (torch.arange(10) + .5) * 12
        e.terrain_cell_origins[:, :, 0] = (torch.arange(10)[:, None] + .5) * 12
        e.ground_height_at = lambda xy: xy[:, 0] * 0.
        e._get_env_origins()
        e.root_states = torch.zeros(n, 13)
        e.root_states[:, :3] = e.env_origins
        e.root_states[:, 6] = 1.
        e.commands = torch.zeros(n, 4)
        e.command_level, e.command_override = 1., None
        c = e.cfg.commands
        e.command_ranges = class_to_dict(c.ranges)
        e.forward_speeds = torch.tensor(c.forward_speeds)
        e.lateral_speeds = torch.tensor(c.lateral_speeds)
        e.command_cdf = torch.tensor([c.flat_mix, c.slope_mix, c.stair_mix]).cumsum(1)
        e.line_origin, e.line_heading = torch.zeros(n, 2), torch.zeros(n)
        e.velocity_error, e.line_motion = [CycleMean(n, 3, 2, e.device) for _ in range(2)]
        e.velocity_drift, e.last_line_pose = torch.ones(n, 3), torch.ones(n, 3)
        e.direction_totals = torch.zeros(2, 4)
        e.episode_length_buf = torch.ones(n, dtype=torch.long)
        e.command_resample_steps, e.dt = 250, .02

    def test_commands(self):
        e = self.env
        stairs = e.terrain_types >= 7
        self.assertAlmostEqual((e.terrain_levels[stairs] >= 5).float().mean().item(), .70, delta=.015)
        self.assertTrue(torch.equal(e.terrain_levels, e.current_terrain_level))
        e.current_terrain_col.zero_()
        ids = torch.arange(e.num_envs)
        e._resample_commands(ids)
        for cols, ratio in [([0, 1, 2], [.30, .20, .10, .25, .15]),
                            ([4, 5, 6], [.40, .20, .05, .25, .10]),
                            ([7, 8, 9], [.50, .05, .05, .35, .05])]:
            cmd = e.commands[torch.isin(e.terrain_types, torch.tensor(cols)), :3]
            active = cmd.ne(0)
            count = active.sum(1)
            actual = torch.cat((active[count == 1].sum(0), (count > 1).sum()[None], (count == 0).sum()[None]))
            torch.testing.assert_close(actual / len(cmd), torch.tensor(ratio), rtol=0., atol=.015)
            for axis in (1, 2):
                sample = cmd[active[:, axis], axis]
                self.assertLess(sample.sign().mean().abs().item(), .06)
        vx = e.commands[stairs, 0]
        self.assertTrue(((vx == 0) | ((vx >= .35) & (vx <= .85))).all())
        self.assertFalse(e.last_line_pose.any() or e.velocity_drift.any())
        self.assertTrue(torch.equal(e.line_origin, e.root_states[:, :2]))
        e.command_override = torch.rand(e.num_envs, 3)
        e._resample_commands(ids)
        self.assertTrue(torch.equal(e.commands[:, :3], e.command_override))

    def test_rewards_and_direction(self):
        e = self.env
        r = e.cfg.rewards
        self.assertEqual((r.scales.tracking_ang_vel, r.yaw_tracking_sigma, r.scales.line_tracking), (1.65, .10, .85))
        e.local_terrain_normal = torch.tensor([.6, 0., .8]).expand(e.num_envs, 3)
        scaled = e._reward_orientation()[:10] * r.scales.orientation
        torch.testing.assert_close(scaled, torch.tensor([-10., -10., -9.] + [-6.5] * 7) * .36)
        e.command_override = torch.zeros(e.num_envs, 3)
        e.command_override[0, 0] = .5
        e.command_override[1, 1] = -.2
        e._resample_commands(torch.arange(e.num_envs))
        e.root_states[0, 1] += .002
        e.root_states[1, 0] -= .004
        e._update_line_tracking()
        m = e.run8_direction_metrics()
        self.assertAlmostEqual(m['forward_vy_m_s'], .1, delta=.001)
        self.assertAlmostEqual(m['lateral_vx_m_s'], .2, delta=.001)
        self.assertAlmostEqual(m['cross_track_m'], .003, delta=.00001)
        self.assertEqual(m['samples']['heading_rad'], 2)
        self.assertEqual(e.run8_direction_metrics()['heading_rad'], 0.)


if __name__ == '__main__':
    unittest.main()
