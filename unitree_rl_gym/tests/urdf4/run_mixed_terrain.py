# Copyright (c) 2026-2027 zh
"""
内容：
    以 URDF4 第 500 轮协调模型为种子，在四类地形做闭环基线或短训练及导出检查。

用法：
    unitree-rl/bin/python unitree_rl_gym/tests/urdf4/run_mixed_terrain.py --output /tmp/urdf4_mixed_smoke
    unitree-rl/bin/python unitree_rl_gym/tests/urdf4/run_mixed_terrain.py --baseline --output /tmp/urdf4_mixed_baseline
"""

import argparse
import json
from pathlib import Path
import sys

import isaacgym
import torch

import legged_gym.envs
from legged_gym.algorithms.urdf4_amp_transition_training import Urdf4AMPTransitionTrainingRunner
from legged_gym.envs.urdf4.amp_mixed_terrain import MixedTerrainCfg, MixedTerrainRobot
from legged_gym.envs.urdf4.amp_transition_training import (
    Urdf4AMPTransitionTrainingPPO,
    restore_transition_contract,
)
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict


ROOT = Path(__file__).resolve().parents[3]
SEED = ROOT / "artifacts/urdf4_gait_coordination/long30k_2048/model_500.pt"
TASK = "urdf4_mixed_terrain_experiment"


class MixedTerrainRunner(Urdf4AMPTransitionTrainingRunner):
    def __init__(self, env, train_cfg, log_dir, device):
        super().__init__(env, train_cfg, log_dir, device)
        self.contract["mixed_terrain"] = class_to_dict(env.cfg.mixed_terrain)
        if log_dir:
            (Path(log_dir) / "experiment_contract.json").write_text(
                json.dumps(self.experiment, indent=2) + "\n")

    def _after_update(self, metrics):
        metrics = super()._after_update(metrics)
        for index, name in enumerate(self.env.cfg.mixed_terrain.names):
            count = (self.env.terrain_family == index).sum().item()
            metrics[f"mixed_terrain/{name}/samples"] = count * self.num_steps_per_env
        if self.env.settled_handoff is not None:
            allowed, delayed = self.env.settled_handoff.decisions.tolist()
            self.env.settled_handoff.decisions.zero_()
            metrics.update(settled_handoff_allowed=allowed, settled_handoff_delayed=delayed)
        return metrics

    def export_student(self, path):
        super().export_student(path)
        metadata = Path(str(path) + ".json")
        contract = json.loads(metadata.read_text())
        contract["mixed_terrain"] = self.contract["mixed_terrain"]
        metadata.write_text(json.dumps(contract, indent=2) + "\n")


@torch.no_grad()
def measure_baseline(env, actor):
    commands = (.18, .50, .25, -.15, 0.)
    steps = round(6. / env.dt)
    seconds = round(1. / env.dt)
    rows = []
    for index, vx in enumerate(commands):
        command = env.base_lin_vel.new_tensor([vx, 0., 0.]).expand(env.num_envs, -1)
        env.set_command_override(command)
        if index == 0:
            obs, _ = env.reset()
        samples = []
        for _ in range(steps):
            obs, _, _, done, _ = env.step(actor.act_inference(obs))
            contacts = env.get_foot_contact_mask()
            count = contacts.sum(1)
            fl, fr, rl, rr = (contacts[:, env.foot_legs.index(leg)] for leg in ("FL", "FR", "RL", "RR"))
            diagonal = (fl & rr) | (fr & rl)
            illegal = (count < 2) | ((count == 2) & ~diagonal)
            samples.append(torch.stack((env.base_lin_vel[:, 0], done.float(), illegal.float(),
                                        env.motor_torques.abs().amax(1)), dim=1))
        values = torch.stack(samples)
        for terrain, name in enumerate(env.cfg.mixed_terrain.names):
            group = values[:, env.terrain_family == terrain]
            rows.append(dict(terrain=name, command_vx_m_s=vx, duration_s=6.,
                             vx_last_second_m_s=float(group[-seconds:, :, 0].mean()),
                             resets=int(group[:, :, 1].sum()),
                             max_illegal_support_s=float(group[:, :, 2].sum(0).max()) * env.dt,
                             motor_peak_at_control_tick_nm=float(group[:, :, 3].max())))
    return rows


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--initialize-from", type=Path, default=SEED)
    parser.add_argument("--settled-handoff", action="store_true")
    parser.add_argument("--drag-recovery", action="store_true")
    parser.add_argument("--lateral-tracking", action="store_true")
    parser.add_argument("--prepare", action="store_true",
                        help="Export the initialized model without launching training.")
    parser.add_argument("--start-forward-speed", type=float, choices=(.38, .50))
    parser.add_argument("--preflight", type=Path)
    options, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    args = get_args()
    args.task, args.headless = TASK, True
    args.num_envs = args.num_envs or (4 if options.baseline else 64)
    args.seed = 1 if args.seed is None else args.seed
    iterations = args.max_iterations or 40
    if options.prepare and options.baseline:
        parser.error("Select either preparation or baseline evaluation.")
    if args.num_envs < 4 or args.num_envs % 4 or iterations < 1:
        parser.error("Use a positive iteration count and an environment count divisible by four.")
    task_registry.register(TASK, MixedTerrainRobot, MixedTerrainCfg(), Urdf4AMPTransitionTrainingPPO())
    cfg, train = task_registry.get_cfgs(TASK)
    seed_checkpoint = options.initialize_from.resolve()
    saved = torch.load(seed_checkpoint, map_location="cpu")
    for key, value in saved["contract"]["rough_ground"].items():
        setattr(cfg.rough, key, value)
    if "mixed_terrain" in saved["contract"]:
        for key, value in saved["contract"]["mixed_terrain"].items():
            setattr(cfg.mixed_terrain, key, value)
    restore_transition_contract(cfg, train, saved)
    if options.settled_handoff:
        cfg.transition_control["settled_handoff"] = dict(
            max_foot_speed_m_s=.08, min_normal_force_n=3., dwell_s=.04, recent_touchdown_s=.16)
    if options.drag_recovery:
        cfg.transition_control["drag_recovery"] = dict(
            min_foot_speed_m_s=.08, min_normal_force_n=3., dwell_s=.06, hold_s=.22,
            forward_cap_m_s=.34, min_drag_distance_m=.055)
    if options.lateral_tracking:
        cfg.transition_control["lateral_direction_tracking"] = dict(
            longitudinal_brake_accel_m_s2=1.2, position_gain=1.2, velocity_damping=.20, correction_limit_m_s=.08)
    if options.start_forward_speed is not None:
        cfg.transition_control["training_start_forward_m_s"] = options.start_forward_speed
    if options.preflight is not None:
        train.runner.v3_preflight = str(options.preflight.resolve())
    train.algorithm.learning_rate = saved["experiment"]["train"]["algorithm"]["learning_rate"]
    train.runner.encoder_learning_rate = saved["experiment"]["train"]["runner"]["encoder_learning_rate"]
    train.runner.save_interval = min(250, iterations)
    cfg.env.test = options.baseline
    if options.baseline:
        cfg.env.episode_length_s = 40.
    options.output.mkdir(parents=True, exist_ok=False)
    env, _ = task_registry.make_env(TASK, args=args, env_cfg=cfg)
    runner = MixedTerrainRunner(env, class_to_dict(train), None if options.baseline else str(options.output),
                                args.rl_device)
    runner.warm_start(seed_checkpoint)
    runner.loaded_checkpoint_sha256 = runner.seed_migration["sha256"]
    actor = runner.alg.actor_critic
    if options.prepare:
        for name, value in actor.state_dict().items():
            torch.testing.assert_close(value.cpu(), saved["model_state_dict"][name], atol=0., rtol=0.)
        runner.save(str(options.output / "model_0.pt"))
        print(f"Checkpoint prepared without training: {options.output}", flush=True)
        return
    if options.baseline:
        actor.eval()
        report = dict(checkpoint=str(seed_checkpoint), seed=args.seed, num_envs=args.num_envs, rows=measure_baseline(env, actor))
        (options.output / "baseline.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Baseline saved to {options.output}", flush=True)
        return
    before = actor.actor[-1].weight.detach().clone()
    with torch.no_grad():
        actor.std.clamp_(max=train.runner.transition_sampling_std_max)
    initial_discriminator_updates = runner.style.transition_updates
    runner.learn(iterations, init_at_random_ep_len=False)
    path = options.output / f"model_{iterations}.pt"
    final = torch.load(path, map_location="cpu")
    assert final["iter"] == iterations
    assert not torch.equal(before, actor.actor[-1].weight)
    rows = [json.loads(row) for row in (options.output / "metrics.jsonl").read_text().splitlines()]
    coverage = {name: sum(row[f"mixed_terrain/{name}/samples"] for row in rows)
                for name in cfg.mixed_terrain.names}
    assert len(set(coverage.values())) == 1 and all(coverage.values())
    with torch.no_grad():
        obs = env.obs_buf
        assert torch.isfinite(obs).all() and torch.isfinite(env.rew_buf).all()
        exported = torch.jit.load(str(options.output / "exported" / f"student_{iterations}.pt"))
        reference = actor.act_inference(obs).cpu()
        actual = exported(obs[:, :actor.public_size].cpu())
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)
    report = dict(checkpoint=str(path), seed_checkpoint=str(seed_checkpoint), seed=args.seed, iterations=iterations,
                  terrain_samples=coverage, transition_samples=sum(row["transition_samples"] for row in rows),
                  fast_transition_samples=sum(row["fast_transition_samples"] for row in rows),
                  transition_accel_replay=rows[-1]["transition_accel_replay"],
                  transition_brake_replay=rows[-1]["transition_brake_replay"],
                  transition_discriminator_updates=runner.style.transition_updates - initial_discriminator_updates,
                  update_seconds=sum(row["seconds"] for row in rows),
                  max_export_abs_error=float((actual - reference).abs().max()))
    if options.start_forward_speed == .50:
        assert min(report["transition_accel_replay"], report["transition_brake_replay"]) > 0
        assert report["transition_discriminator_updates"] > 0
    if env.settled_handoff is not None:
        allowed = sum(row["settled_handoff_allowed"] for row in rows)
        delayed = sum(row["settled_handoff_delayed"] for row in rows)
        assert allowed > 0 and delayed > 0
        report.update(settled_handoff_allowed=allowed, settled_handoff_delayed=delayed)
    (options.output / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Mixed terrain training smoke passed: {options.output}", flush=True)


if __name__ == "__main__":
    main()
