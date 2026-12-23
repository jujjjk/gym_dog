# Copyright (c) 2026-2027 zh
"""
内容：
    用已导出的 Mirror 5500 在 CPU 核对窄梯碰撞、解析高度和越界判定。

用法：
    python unitree_rl_gym/tests/urdf4/test_run9_stairs.py
"""

from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools/urdf4_amp'))
import eval_run9_stairs as stairs


class Run9StairsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.tmp = Path(folder.name)
        cls.args = SimpleNamespace(steps=20, height=.16, tread=.30, width=1.20, landing=1.6, friction=.85)
        source = stairs.ROOT / 'logs/run8_selection_20261223/mirror_5500'
        _, cls.scene, cls.actor = stairs.prepare_eval_scene(source, cls.tmp)

    def test_width_and_heights(self):
        sc = stairs.scenario_for(self.args, 'down', .72)
        sim = stairs._make_sim_for_scenario(self.scene, self.actor, sc, self.tmp, half_width=.60)
        for name in ('step_up_1', 'step_landing', 'step_dn_1'):
            geom = sim.m.geom(name)
            self.assertAlmostEqual(geom.size[1], .60)
            inside = stairs._ground_z_for_scenario(sc, geom.pos[0], .59, half_width=.60)
            self.assertAlmostEqual(inside, geom.pos[2] + geom.size[2])
            self.assertEqual(stairs._ground_z_for_scenario(sc, geom.pos[0], .61, half_width=.60), 0.)
        first_down = sc['x_start'] + 20 * sc['tread'] + sc['landing_m']
        self.assertAlmostEqual(first_down - sim.d.qpos[0], .72)

    def test_crossing_and_edge(self):
        bare, hold = [stairs.trial(self.args, 'both', .8, .4, mode, self.scene, self.actor, self.tmp)
                      for mode in ('bare', 'hold')]
        self.assertFalse(bare['passed'])
        self.assertTrue(bare['foot_out'])
        self.assertLess(bare['max_body_y_m'], .60)
        self.assertTrue(hold['passed'])
        self.assertLessEqual(hold['max_foot_y_m'], .60)
        self.assertGreaterEqual(hold['recovery_s'], 1.)
        self.assertGreater(hold['down_roll_sd_deg'], 0.)


if __name__ == '__main__':
    unittest.main()
