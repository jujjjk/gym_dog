# Copyright (c) 2026-2027 zh
"""
内容：
    同时播放第 4900 轮的 Gym 和 MuJoCo 平地变速全向运动，两个仿真共用同一份 ONNX。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl:mujoko/urdf4_amp python tools/urdf4_amp/play_blind_4900.py
"""

import argparse
import multiprocessing
from pathlib import Path
import sys
import tempfile
import time


def play(mode, barrier, seconds):
    bundle = Path(__file__).resolve().parents[2] / "artifacts/urdf4_blind_4900"
    if mode == "gym":
        from isaacgym import gymapi
        import torch, onnxruntime as ort
        import legged_gym.envs
        from legged_gym.envs.urdf4.blind_config import BlindCfg, BlindPPO
        from legged_gym.envs.urdf4.blind_env import BlindRobot
        from legged_gym.utils import get_args, task_registry

        sys.argv = [sys.argv[0], "--sim_device", "cpu", "--rl_device", "cpu", "--pipeline", "cpu"]
        a = get_args()
        a.task = "urdf4_blind"
        a.headless = False
        a.num_envs = 1
        cfg = BlindCfg()
        cfg.seed = 1
        cfg.env.test = True
        cfg.env.episode_length_s = 180.0
        cfg.init_state.low_probability = 0.0
        cfg.terrain.static_friction = cfg.terrain.dynamic_friction = 0.8
        dr = cfg.domain_rand
        dr.randomize_base_mass = dr.randomize_base_com = dr.randomize_link_mass = dr.randomize_armature = (
            dr.randomize_friction
        ) = False
        cfg.noise.add_noise = cfg.push.enabled = False
        task_registry.register(a.task, BlindRobot, cfg, BlindPPO())
        e, _ = task_registry.make_env(a.task, args=a, env_cfg=cfg)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        actor = ort.InferenceSession(str(bundle / "student.onnx"), opts, providers=["CPUExecutionProvider"])
        e.render = lambda: None

        def draw():
            x, y = e.root_states[0, :2].tolist()
            e.gym.viewer_camera_look_at(
                e.viewer, None, gymapi.Vec3(x + 0.72, y - 1.24, 0.65), gymapi.Vec3(x, y, 0.19)
            )
            e.gym.step_graphics(e.sim)
            e.gym.draw_viewer(e.viewer, e.sim, False)
            if e.gym.query_viewer_has_closed(e.viewer):
                sys.exit()

        obs = e.get_observations()

        def reset():
            nonlocal obs
            e.set_command_override(torch.zeros(1, 3))
            obs, _ = e.reset()

        def tick(cmd):
            nonlocal obs
            e.set_command_override(torch.tensor([cmd]))
            obs[:, 6:9] = e.commands[:, :3] * e.commands_scale
            act = actor.run(None, {"public_obs": obs.numpy()})[0]
            obs, _, _, done, _ = e.step(torch.from_numpy(act))
            draw()
            return e.base_lin_vel[0, 0].item(), e.root_states[0, 2].item(), bool(done)
    else:
        import glfw, mujoco as mj
        from sim2sim_blind import prepare, BlindSim

        temp = tempfile.TemporaryDirectory()
        folder = Path(temp.name) / "mj"
        sim = BlindSim(folder, policy=prepare(bundle, folder, "flat"))
        assert glfw.init()
        w = glfw.create_window(1190, 810, "MuJoCo | URDF4 4900", None, None)
        width, height = glfw.get_video_mode(glfw.get_primary_monitor()).size
        glfw.set_window_pos(w, max(0, width - 1210), max(0, (height - 810) // 2))
        glfw.make_context_current(w)
        glfw.swap_interval(0)
        cam = mj.MjvCamera()
        cam.azimuth = 120
        cam.elevation = -18
        cam.distance = 1.48
        opt = mj.MjvOption()
        sc = mj.MjvScene(sim.m, maxgeom=2000)
        ctx = mj.MjrContext(sim.m, mj.mjtFontScale.mjFONTSCALE_150)

        def reset():
            sim.initialize("flat", False, False, 1)

        def draw():
            cam.lookat[:] = [*sim.d.qpos[:2], 0.19]
            mj.mjv_updateScene(sim.m, sim.d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, sc)
            rect = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(w))
            mj.mjr_render(rect, sc, ctx)
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_TOPLEFT,
                rect,
                "URDF4  /  4900     50 Hz     Flat\nCommand   vx  %+.2f    vy  %+.2f    yaw  %+.2f" % cmd,
                "",
                ctx,
            )
            glfw.swap_buffers(w)
            glfw.poll_events()
            if glfw.window_should_close(w) or glfw.get_key(w, glfw.KEY_ESCAPE):
                sys.exit()

        def tick(cmd):
            sim.command[:] = cmd
            sim.advance()
            draw()
            return sim.velocity[0], sim.d.qpos[2], sim.fallen()

    from sim2sim_transition import OMNI

    cmd = (0.0, 0.0, 0.0)
    seq = (
        [cmd]
        + OMNI[:2]
        + [(0.8, 0, 0), (0.5, 0, 0)]
        + OMNI[2:5]
        + [(-0.5, 0, 0), cmd]
        + OMNI[5:7]
        + [(0, 0.35, 0)]
        + OMNI[7:9]
        + [(0, -0.35, 0), cmd]
        + OMNI[9:11]
        + [(0, 0, 1.0)]
        + OMNI[11:13]
        + [(0, 0, -1.0), cmd]
        + OMNI[13:]
    )
    reset()
    draw()
    print("Ready", mode, len(seq), flush=True)
    barrier.wait(timeout=90)
    t = time.monotonic()
    end = t + seconds
    while True:
        reset()
        for cmd in seq:
            for i in range(150 if any(cmd) else 80):
                if seconds and t >= end:
                    return
                time.sleep(max(0, t - time.monotonic()))
                vx, z, done = tick(cmd)
                if i == 0 or done:
                    print(mode, cmd, round(time.monotonic() - t, 3), round(vx, 3), round(z, 3), done, flush=True)
                t += 0.02


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seconds", type=float, default=0.0, help="Playback duration in seconds, zero loops until closed."
    )
    args = parser.parse_args()
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    workers = [ctx.Process(target=play, args=(mode, barrier, args.seconds)) for mode in ("gym", "mj")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    sys.exit(int(any(worker.exitcode for worker in workers)))
