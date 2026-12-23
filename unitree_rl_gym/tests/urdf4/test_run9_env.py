# Copyright (c) 2026-2027 zh
"""核对长梯定时、全足跨级与航向闭环。
用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python unitree_rl_gym/tests/urdf4/test_run9_env.py
"""
import unittest
import isaacgym
import torch

from legged_gym.envs.urdf4.run9_env import Run9Cfg, Run9Robot, HeadingHold, route_budget, crossed_steps


class Run9Test(unittest.TestCase):
    def test_heading(self):
        cmd = torch.tensor([[.4, 0., 0.]] * 2)
        cfg = Run9Cfg()
        hold = HeadingHold(cmd, .02, cfg.heading)
        ids = torch.arange(2)
        hold.reset(ids)
        hold.enabled[0] = True
        gyro = torch.tensor([[0., .12, .16]] * 2)
        gravity = torch.tensor([[0., -.6, -.8]] * 2)
        for _ in range(50):
            wz = hold.step(cmd, gyro, gravity)
        lim = hold.max_delta[0].item()
        self.assertTrue(.14 <= lim <= .20)
        self.assertTrue(-(lim + .001) < wz[0] < -(lim - .01))
        self.assertEqual(wz[1], 0.)
        self.assertAlmostEqual(hold.error[0].item(), -.196, places=5)
        cmd[:, 2] = .3
        torch.testing.assert_close(hold.step(cmd, gyro, gravity), cmd[:, 2])
        self.assertEqual(hold.error[0], 0.)
        hold.reset(ids)
        self.assertFalse(hold.enabled.any())

    def test_route(self):
        env = Run9Robot.__new__(Run9Robot)
        env.on_route = torch.tensor([True, True, False])
        env.low_start = torch.tensor([False, True, False])
        env.command_resample_steps = 250
        env.episode_length_buf = torch.full((3,), 250)
        self.assertEqual(env._commands_due().tolist(), [False, True, True])
        env.episode_length_buf += 250
        self.assertEqual(env._commands_due().tolist(), [False, False, True])
        self.assertEqual(env._line_elapsed_ticks().tolist(), [500, 250, 250])
        self.assertGreater(route_budget(15., torch.tensor(.3), torch.tensor(True)), 50.)
        steps = crossed_steps(torch.tensor([.9, 1.1, 1.5, 8.]), 1., .3, torch.tensor(20.))
        self.assertEqual(steps.tolist(), [0, 1, 2, 20])

    def test_descent(self):
        env = Run9Robot.__new__(Run9Robot)
        env.root_states = torch.tensor([[1.], [7.5], [10.], [10.]])
        env.route_sign = torch.tensor([1., 1., 1., -1.])
        env.on_route = torch.ones(4, dtype=torch.bool)
        env.route_first, env.route_second, env.route_end = 1., 8.6, 14.3
        env.route_n, env.route_tread = 20., .3
        active = env._stair_zone(0, 8)
        self.assertEqual(active.tolist(), [True, False, True, True])
        self.assertEqual(env.descending.tolist(), [False, False, True, False])


if __name__ == '__main__':
    unittest.main()
