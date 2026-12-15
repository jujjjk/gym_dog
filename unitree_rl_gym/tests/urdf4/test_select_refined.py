# Copyright (c) 2026-2027 zh
"""
内容：
    用构造的仿真报告验证选模拒绝条件、通过条件和排序，不加载训练环境。
用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python -m unittest discover -s unitree_rl_gym/tests/urdf4 -p test_select_refined.py
"""
from copy import deepcopy
import unittest

from tools.urdf4_amp.select_refined import assess, select


def reports():
    commands = [[.8, 0., 0.], [0., .2, 0.], [0., -.2, 0.], [0., 0., .6]]
    data = {}
    for name in ('gym', 'mj', 'seq'):
        data[name] = [
            dict(status='ok', cmd=cmd, vel=cmd[:], actual_twist_last_second=cmd[:], flight_s=0.,
                 diagonal_fraction=.75, diagonal_alternations=24, bad=1., saturation_fraction=.001,
                 heading_end_deg=5., cross_peak_m=.10, roll_pitch_ptp_deg=[2., 3.], stride=300.,
                 yaw_rate_rms_error_rad_s=.15, landing_force_p95_n=110., peaks=[30., 28., 25., 24.],
                 up_p95=35., down_p95=30., down=20.)
            for cmd in commands]
    return data


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.base = reports()
        self.candidate = deepcopy(self.base)
        for name in ('gym', 'mj'):
            for case in self.candidate[name]:
                case.update(heading_end_deg=-3., cross_peak_m=.07)

    def test_both_signs_and_no_pass(self):
        self.assertEqual(assess(self.candidate, self.base)['reasons'], [])
        self.candidate['mj'][2]['cross_peak_m'] = .11
        row = assess(self.candidate, self.base)
        self.assertIn('worst_lateral_cm', row['reasons'])
        self.assertIsNone(select([row]))

    def test_reject_direction_improvement_at_expense_of_gait(self):
        for name, key, value in [('gym', 'status', 'reset'), ('seq', 'status', 'fall'),
                                 ('mj', 'stride', 250.), ('gym', 'vel', [.5, 0., 0.]),
                                 ('gym', 'diagonal_fraction', .1), ('seq', 'diagonal_alternations', 0),
                                 ('seq', 'flight_s', .0025), ('mj', 'down_p95', 100.),
                                 ('mj', 'landing_force_p95_n', 160.), ('gym', 'peaks', [25., 20., 25., 15.]),
                                 ('mj', 'peaks', [24., 24., 24., 24.]), ('mj', 'heading_end_deg', -10.),
                                 ('gym', 'roll_pitch_ptp_deg', [6., 2.]), ('mj', 'saturation_fraction', .1)]:
            with self.subTest(name=name, key=key):
                bad = deepcopy(self.candidate)
                bad[name][1 if name == "seq" else 0][key] = value
                self.assertTrue(assess(bad, self.base)['reasons'])

    def test_ranking(self):
        first = dict(iteration=3750, **assess(self.candidate, self.base))
        self.candidate['gym'][0]['cross_peak_m'] = .04
        second = dict(iteration=3800, **assess(self.candidate, self.base))
        self.assertEqual(select([first, second]), 3800)
        second['reasons'] = ['flight']
        self.assertEqual(select([first, second]), 3750)
