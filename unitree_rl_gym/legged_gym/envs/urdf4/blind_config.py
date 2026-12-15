# Copyright (c) 2026-2027 zh
"""URDF4 纯本体历史策略、四地形和 50 Hz 通信扰动配置。"""

from .amp_mixed_terrain import MixedTerrainCfg
from .amp_rough_config import Urdf4AMPRoughCfg
from .urdf4_omni_config import Urdf4OmniCfg, Urdf4OmniCfgPPO


class BlindCfg(Urdf4OmniCfg):
    class env(Urdf4OmniCfg.env):
        history_length = 20
        frame_size = 45
        num_observations = frame_size * history_length
        num_privileged_obs = 93
        episode_length_s = 24.

    class rough(Urdf4AMPRoughCfg.rough):
        amplitude_m = .003

    class mixed_terrain(MixedTerrainCfg.mixed_terrain):
        pass

    class commands(Urdf4OmniCfg.commands):
        stand_probability = .18
        resampling_time = 4.
        single_axis_probability = .65
        frontier_probability = .15

        class ranges(Urdf4OmniCfg.commands.ranges):
            lin_vel_x = [-.5, .8]
            lin_vel_y = [-.35, .35]
            ang_vel_yaw = [-1., 1.]

    class command_curriculum(Urdf4OmniCfg.command_curriculum):
        initial_level = .5
        level_step = .1
        ema_rate = .2

    class init_state(Urdf4OmniCfg.init_state):
        low_probability = .20
        low_height = .212
        low_pose = [0., -.16428, .78031, 0., .16428, -.78031] * 2
        reset_dof_position_noise_rad = .025
        reset_linear_velocity_m_s = .04
        reset_angular_velocity_rad_s = .12

    class domain_rand(Urdf4OmniCfg.domain_rand):
        # PhysX 对两个表面取平均值，地面 0.6 与足底 0~1.8 合成 0.3~1.2。
        friction_range = [0., 1.8]
        added_mass_range = [-.5, .5]
        base_com_offset_m = [.01, .01, .01]
        link_mass_scale_range = [.97, 1.03]
        armature_range_kg_m2 = [0., .001]
        randomize_restitution = False
        stiffness_scale_range = [.875, 1.125]
        damping_scale_range = [.8, 1.5]
        rs01_delay_step_offset_range = [-4, 0]
        hold_probability = [.01, .03]

    class terrain(Urdf4OmniCfg.terrain):
        static_friction = .6
        dynamic_friction = .6

    class imu(Urdf4OmniCfg.imu):
        gyro_bias_rad_s = .011
        gyro_bias_limit_rad_s = .016
        latency_range_s = [0., .01]

    class joint_sensor(Urdf4OmniCfg.joint_sensor):
        zero_offset_rad = .03

    class push(Urdf4OmniCfg.push):
        peak_force_n = [8., 20.]

    class normalization(Urdf4OmniCfg.normalization):
        clip_actions = 4.

    class rewards(Urdf4OmniCfg.rewards):
        base_height_target = .28

        class scales:
            tracking_lin_vel = 1.5
            tracking_ang_vel = .75
            cycle_lin_vel = .5
            cycle_ang_vel = .5
            diagonal_support = .45
            line_tracking = .4
            feet_slip = -.25
            stand_still = -.35
            orientation = -3.
            base_height = -15.
            lin_vel_z = -2.
            ang_vel_xy = -.08
            raw_torque_over_peak = -.5
            electrical_load = -.08
            action_rate = -.015
            collision = -1.
            dof_pos_limits = -5.
            termination = -100.


class BlindPPO(Urdf4OmniCfgPPO):
    class policy(Urdf4OmniCfgPPO.policy):
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [256, 128, 64]
        init_noise_std = .08

    class algorithm(Urdf4OmniCfgPPO.algorithm):
        learning_rate = .0003
        num_learning_epochs = 3
        entropy_coef = 0.

    class runner(Urdf4OmniCfgPPO.runner):
        experiment_name = "urdf4_blind"
        num_steps_per_env = 32
        save_interval = 100
