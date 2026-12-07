# Copyright (c) 2026-2027 zh
"""
内容：
    从共享训练源码提取与物理引擎无关的过渡公式，导出参考动作统计。

用法：
    python3 zhenji/mydog_ros2_ws/src/mydog_policy/tools/urdf4_lzc2_export_runtime.py \
        --gym-root . --output zhenji/mydog_ros2_ws/src/mydog_policy/mydog_policy/urdf4_lzc2_formulas.py
"""

import argparse
import ast
import io
import json
from pathlib import Path
import tokenize

import numpy as np


SOURCES = (
    ("gait_clock.py", ("LEG_PHASE_OFFSETS", "leg_phase", "CycleMean")),
    ("path_tracking.py", ("wrap", "rotate_xy", "PathGains", "PlanarPathController")),
    ("amp_v3_env.py", ("V3PathController",)),
    ("amp_v4_env.py", ("V4PathController",)),
    ("amp_rough_env.py", ("RoughPathController",)),
    ("amp_cts_env.py", ("yaw_from_quat",)),
    ("amp_transition_env.py", ("TransitionPathController", "LateralDirectionTracking", "SettledDiagonalSupport", "LoadedSwingRecovery")),
)
METHODS = (
    ("urdf4_omni_env.py", "Urdf4OmniRobot", ("_leg_phase", "_frame")),
    ("amp_cts_env.py", "Urdf4AMPCTSRobot", ("_scheduled_stance",)),
    ("amp_v3_env.py", "Urdf4AMPV3Robot", ("_select_reference", "_stance_ratio")),
    ("amp_transition_env.py", "Urdf4AMPTransitionRobot", ("_init_transition_control", "_contact_cadence", "_pure_fast",
        "_command_ramp", "_transition_torque_cap", "_update_transition_command", "_transition_amplitude")),
)
# 发布合同在入口一次性提供这些参数，缺失参数直接报错。
REQUIRED_CONFIG = (
    ("self.gains=gains or PathGains()", "self.gains=gains"),
    ("self.speed_settings=speed_settings or {}", "self.speed_settings=speed_settings"),
    ("getattr(self.cfg, 'transition_control', None)", "self.cfg.transition_control"),
    ("self.transition_control or {}", "self.transition_control"),
    ("control.get('torque_burst')", "control['torque_burst'] if 'torque_burst' in control else None"),
    ("self.transition_control.get('contact_phase_offset_cycles', 0.)", "self.transition_control['contact_phase_offset_cycles']"),
    ("control.get('brake_s', 1.8)", "control['brake_s']"),
    ("control.get('accelerate_s', 3.2)", "control['accelerate_s']"),
    ("control.get('brake_start_phase', control['ramp_start_phase'])", "control['brake_start_phase']"),
    ("control.get('ramp_waypoint_fraction', .42)", "control['ramp_waypoint_fraction']"),
    ("control.get('ramp_waypoint_hold_s', .25)", "control['ramp_waypoint_hold_s']"),
    ("control.get('entry_goal_lead_m_s', .10)", "control['entry_goal_lead_m_s']"),
    ("control.get('settled_bias_ramp_s', 1.)", "control['settled_bias_ramp_s']"),
)
HEADER = '''# Copyright (c) 2026-2027 zh
"""URDF4 的路径与过渡公式，由 tools/urdf4_lzc2_export_runtime.py 从项目训练源码生成。"""

from dataclasses import asdict, dataclass
import math

import torch

'''


class FormulaSource:
    """按静态定义提取源码，去除英文说明并保留原始数学表达式。"""

    def __init__(self, path):
        source = path.read_text(encoding="utf-8")
        self.tree = ast.parse(source, filename=str(path))
        self.lines = source.splitlines()
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT and token.string.isascii():
                line, column = token.start
                self.lines[line - 1] = self.lines[line - 1][:column].rstrip()
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                docstring = ast.get_docstring(node)
                if docstring is not None and docstring.isascii():
                    doc = node.body[0]
                    self.lines[doc.lineno - 1:doc.end_lineno] = [""] * (doc.end_lineno - doc.lineno + 1)
        self.definitions = {node.name: node for node in self.tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
        self.definitions.update((node.targets[0].id, node) for node in self.tree.body
                                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name))

    def snippet(self, node):
        decorators = node.decorator_list if isinstance(node, (ast.ClassDef, ast.FunctionDef)) else []
        start = min([node.lineno, *(decorator.lineno for decorator in decorators)])
        return "\n".join(self.lines[start - 1:node.end_lineno]).rstrip()


def generate(source_dir):
    sections = [HEADER.rstrip()]
    for filename, names in SOURCES:
        source = FormulaSource(source_dir / filename)
        sections.append("# 来源：" + filename)
        sections.extend(source.snippet(source.definitions[name]) for name in names)
    methods = ["class TransitionFormulas:", '    """仅依赖张量状态的过渡控制共享方法。"""']
    for filename, classname, names in METHODS:
        source = FormulaSource(source_dir / filename)
        members = {node.name: node for node in source.definitions[classname].body if isinstance(node, ast.FunctionDef)}
        methods.append("    # 来源：" + filename + " 中的 " + classname)
        methods.extend(source.snippet(members[name]) for name in names)
    code = "\n\n\n".join([*sections, "\n\n".join(methods)]) + "\n"
    for upstream, required in REQUIRED_CONFIG:
        if upstream not in code:
            raise ValueError(f"Training formula changed, review the deployment export: {upstream}")
        code = code.replace(upstream, required)
    return code


def reference_statistics(reference):
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    duties, phases = [], []
    for clip in manifest["clips"]:
        with np.load(reference / (clip["clip"] + ".npz"), allow_pickle=False) as record:
            load = record["contact"]
            duties.append(float(load.mean()))
            contact = load.astype(bool)
            phase = record["leg_phase"][:, 0]
        touchdown = []
        for legs in ((0, 3), (1, 2)):
            loaded = contact[:, legs].all(1)
            events = phase[1:][loaded[1:] & ~loaded[:-1]]
            touchdown.append(float(np.angle(np.exp(2j * np.pi * events).mean()) / (2 * np.pi)) if len(events) else 0.)
        phases.append(touchdown)
    return dict(reference_duties=duties, reference_touchdown_phases=phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-output", type=Path)
    args = parser.parse_args()
    if (args.reference is None) != (args.reference_output is None):
        parser.error("Specify both --reference and --reference-output")
    code = generate(args.gym_root / "unitree_rl_gym/legged_gym/envs/urdf4")
    compile(code, str(args.output), "exec")
    args.output.write_text(code, encoding="utf-8")
    if args.reference is not None:
        arrays = reference_statistics(args.reference)
        args.reference_output.write_text(json.dumps(arrays, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
