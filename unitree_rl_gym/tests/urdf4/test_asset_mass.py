# Copyright (c) 2026-2027 zh
"""
内容：
    检查 URDF4 重建结果、整机质量及原始关节和动力学参数。

用法：
    python unitree_rl_gym/tests/urdf4/test_asset_mass.py
"""

import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from decimal import Decimal
from pathlib import Path


GYM = Path(__file__).resolve().parents[2]
ASSET = GYM / "resources/robots/urdf4"


class AssetMassTest(unittest.TestCase):
    def test_only_trunk_mass_changes(self):
        original = ET.parse(ASSET / "urdf/urdf4_rs01_no_battery_legacy.urdf")
        active = ET.parse(ASSET / "urdf/urdf4_rs01.urdf")
        mass = sum(Decimal(node.attrib["value"]) for node in active.findall("link/inertial/mass"))
        self.assertEqual(mass, Decimal("13.25"))
        path = "link[@name='trunk']/inertial/mass"
        active.find(path).attrib["value"] = original.find(path).attrib["value"]
        for tree in (original, active):
            for node in tree.iter():
                node.text = node.tail = None
        self.assertEqual(ET.tostring(active.getroot()), ET.tostring(original.getroot()))

    def test_regenerate_from_solidworks(self):
        with tempfile.TemporaryDirectory() as target:
            subprocess.run([sys.executable, str(GYM / "legged_gym/scripts/prepare_urdf4_asset.py"),
                            "--target", target], check=True)
            asset = "urdf/urdf4_rs01.urdf"
            self.assertEqual((Path(target) / asset).read_bytes(), (ASSET / asset).read_bytes())
            self.assertEqual(json.loads((Path(target) / "source.json").read_text()),
                             json.loads((ASSET / "source.json").read_text()))


if __name__ == "__main__":
    unittest.main()
