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


class CoordinatedCfg(BlindCfg):
    class commands(BlindCfg.commands):
        axis_replay_probability = .50
        diagonal_fraction = .25
        lateral_speeds = [.10, .20, .20, .35]
        forward_speeds = [.18, .25, .50, .65, .70, .75, .80]

    class command_curriculum(BlindCfg.command_curriculum):
        initial_level = 1.

    class gait(BlindCfg.gait):
        peak_window = 26
        walking_peak_m = .030
        forward_peak_gain = .008
        rough_extra_m = .005
        peak_tolerance_m = .008
        pair_tolerance_m = .010
        pair_deadband_m = .004
        soft_landing_height_m = .015
        soft_landing_vel_m_s = .15

    class rewards(BlindCfg.rewards):
        line_tolerance_m = .05
        heading_tolerance_rad = .08
        correction_fraction = .25
        cross_correction_m = .02
        yaw_correction_rad = .06

        class scales(BlindCfg.rewards.scales):
            line_tracking = .60
            diagonal_support = .65
            soft_landing = -2.0
            orientation = -4.0
            lin_vel_z = -2.5
            ang_vel_xy = -.10
            action_rate = -.020


class CoordinatedPPO(BlindPPO):
    class policy(BlindPPO.policy):
        init_noise_std = .06

    class algorithm(BlindPPO.algorithm):
        schedule = 'fixed'
        learning_rate = .00003

    class runner(BlindPPO.runner):
        experiment_name = 'urdf4_coordinated'
        save_interval = 50


class DirectionalPPO(CoordinatedPPO):
    class runner(CoordinatedPPO.runner):
        experiment_name = 'urdf4_directional'
        anchor = 'logs/urdf4_line_20261213/model_3700.pt'
        guide = 'logs/urdf4_line_20261213/model_2100.pt'
        blend = dict(forward=.10, fast=.08, turn=.30, side=.55, gain=.25, right_anchor=.50)


class GracefulCfg(CoordinatedCfg):
    """纯 MLP 去查表、解锁安全关节限速的 Go2 风格舒展高抬腿全向配置。"""

    class commands(CoordinatedCfg.commands):
        stand_probability = .14
        resampling_time = 4.
        single_axis_probability = .65
        frontier_probability = .15
        axis_replay_probability = .35
        diagonal_fraction = .25
        lateral_speeds = [.15, .20, .35]
        forward_speeds = [.18, .25, .50, .80, 1.00]

        class ranges(CoordinatedCfg.commands.ranges):
            lin_vel_x = [-.5, 1.0]
            lin_vel_y = [-.35, .35]
            ang_vel_yaw = [-1., 1.]

    class command_curriculum(CoordinatedCfg.command_curriculum):
        enabled = True
        initial_level = .5
        level_step = .1
        min_linear_tracking = .72
        min_yaw_tracking = .65
        min_timeout_fraction = .85
        ema_rate = .10

    class rs01_actuator(CoordinatedCfg.rs01_actuator):
        # 解锁安全软件限速（<26% RS01 33 rad/s 空载转速），使摆动相可在 0.22s 内折膝达到 80-100mm 净空。
        # 硬件峰值力矩保护 14 Nm（低于 17 Nm 峰值）与通信延迟/滞后参数保持真机实测不变。
        target_rate_limit_rad_s = {"hip": 4.0, "thigh": 6.0, "calf": 8.5}
        target_acceleration_limit_rad_s2 = {"hip": 120.0, "thigh": 180.0, "calf": 240.0}

    class gait(CoordinatedCfg.gait):
        period_s = .50
        peak_window = 30
        walking_peak_m = .042
        forward_peak_gain = .050
        rough_extra_m = .006
        max_peak_m = .098
        peak_tolerance_m = .018
        pair_tolerance_m = .015
        pair_deadband_m = .006
        soft_landing_height_m = .030
        soft_landing_vel_m_s = .15
        air_time_slow_s = .23
        air_time_fast_s = .20
        air_time_sigma_s = .06
        max_air_time_s = .36
        foot_x_base_reach_m = .040
        foot_x_vel_reach_s = .090
        foot_x_yaw_reach_m_per_rad = .025
        swing_knee_fold_ratio = .175

    class rewards(CoordinatedCfg.rewards):
        only_positive_rewards = False
        tracking_sigma = .12
        yaw_tracking_sigma = .12
        cycle_lin_vel_sigma_m_s = .04
        cycle_yaw_rate_sigma_rad_s = .05
        base_height_target = .275
        max_contact_force = 85.0

        class scales:
            # 速度与直行跟踪
            tracking_lin_vel = 2.0
            tracking_ang_vel = 1.0
            cycle_lin_vel = .50
            cycle_ang_vel = .50
            line_tracking = .45
            # Go2 风格：对角同步 + 机身相对净空高折腿 + 四腿等高 + 速度自适应步频
            diagonal_support = .85
            feet_clearance = 1.60
            swing_peak_balance = .90
            feet_air_time = 2.00
            # 机身锁定微蹲蓄力姿态 + 落脚轻柔缓冲
            base_height = -45.0
            orientation = -4.5
            lin_vel_z = -2.5
            ang_vel_xy = -.10
            soft_landing = -3.2
            feet_contact_forces = -.015
            feet_slip = -.30
            # 封死 A 字劈叉/后腿驴踢/螃蟹外八，引导真折膝收腿 + 硬件安全
            hip_deviation = -2.5
            foot_x_center = -25.0
            swing_knee_fold = -1.5
            stand_still = -.40
            action_rate = -.012
            dof_acc = -1.5e-7
            raw_torque_over_peak = -.60
            electrical_load = -.05
            dof_pos_limits = -5.0
            collision = -1.0
            termination = -100.0


class GracefulPPO(BlindPPO):
    class policy(BlindPPO.policy):
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = 'elu'
        init_noise_std = .65

    class algorithm(BlindPPO.algorithm):
        learning_rate = 1.0e-3
        schedule = 'adaptive'
        desired_kl = .01
        entropy_coef = .004
        num_learning_epochs = 5
        num_mini_batches = 4
        gamma = .99
        lam = .95
        clip_param = .2

    class runner(BlindPPO.runner):
        experiment_name = 'urdf4_graceful'
        num_steps_per_env = 24
        save_interval = 100
        max_iterations = 3500


class GracefulDirectionalCfg(GracefulCfg):
    """锁定 run2 model_2400 步态，专项压低横移/倒退/斜走全向偏移与偏航的高精度微调配置。"""

    class commands(GracefulCfg.commands):
        stand_probability = .10
        resampling_time = 3.5
        single_axis_probability = .68
        frontier_probability = .0
        axis_replay_probability = .65
        diagonal_fraction = .55
        single_axis_weights = [.38, .42, .20]
        forward_speeds = [.18, .25, .50, .65, .80, 1.00]
        backward_speeds = [.15, .30, .50]
        lateral_speeds = [.10, .20, .35]
        diagonal_replay_probability = .50
        diagonal_speeds = [(.15, .08), (.25, .12), (.35, .18)]

    class command_curriculum(GracefulCfg.command_curriculum):
        enabled = False
        initial_level = 1.0

    class rewards(GracefulCfg.rewards):
        line_tolerance_m = .018
        heading_tolerance_rad = .025
        cross_correction_m = .010
        yaw_correction_rad = .025
        cycle_lin_vel_sigma_m_s = .020
        cycle_yaw_rate_sigma_rad_s = .025
        ortho_vel_sigma_m_s = .015
        ortho_pos_sigma_m = .020
        ortho_heading_sigma_rad = .025
        gait_anchor_forward_weight = 2.5

        class scales(GracefulCfg.rewards.scales):
            # 强化全向直线追踪、周期零漂移与非指令正交漂移抑制
            line_tracking = 2.20
            cycle_lin_vel = 1.60
            cycle_ang_vel = 1.40
            ortho_drift = -.10
            # 冻结 2400 步态锚定 + 压平横移机身俯仰与起伏
            gait_anchor = -.35
            orientation = -6.5
            lin_vel_z = -3.0


class GracefulDirectionalPPO(GracefulPPO):
    class policy(GracefulPPO.policy):
        init_noise_std = .075

    class algorithm(GracefulPPO.algorithm):
        learning_rate = 1.0e-4
        schedule = 'fixed'
        entropy_coef = .0002
        num_learning_epochs = 4
        num_mini_batches = 4
        clip_param = .15

    class runner(GracefulPPO.runner):
        experiment_name = 'urdf4_graceful_dir'
        source_checkpoint = 'logs/urdf4_graceful_20261213_run2/model_2400.pt'
        critic_warmup_iters = 20
        critic_warmup_lr = 3.0e-4
        min_std = .035
        max_std = .12
        num_steps_per_env = 24
        save_interval = 50
        max_iterations = 1200


class GracefulRealIdCfg(GracefulCfg):
    """基于 2026-12-17 真机 4 组 50 Hz 日志（9,904 帧双 SPI + 异步推理）系统辨识对齐的 Go2 风格训练配置。

    真机实测与旧仿真核心差异：
    1. 新通信（50 us 双 SPI + 1-tick 异步推理）实测执行器闭环延迟 ~20-25 ms、时间常数 ~5-6 ms、
       MIT PD 增益 1.00、库仑摩擦 <=0.06 Nm（开放回路 R^2=0.9807，旧模型 R^2=-0.7899）。
    2. 真机实测有效阻尼偏小（kd_eff ≈ 0.72-0.85），总质量约 ~12.1 kg（比 URDF4 13.25 kg 轻约 1.0 kg），
       存在约 +-2 deg 机械零位偏置与前后质心偏差。
    3. 保留 GracefulCfg 折膝高抬腿骨架，收紧机身俯仰/横滚与角速度惩罚、锁紧直行髋外展、
       并将 soft_landing 改为贴地 18 mm 利落着地，消除真机俯仰翘翘板、外八甩腿与落地犹豫。
    """

    class rs01_actuator(GracefulCfg.rs01_actuator):
        # 50 us 双 SPI + 1-tick (20 ms) 异步推理管线实测辨识值（经 MuJoCo 闭环复现验证）
        closed_loop_delay_s = 0.020
        time_constant_s = 0.006
        response_gain = 1.00
        coulomb_friction_nm = 0.06
        # 软件限速与峰值保护保持与真机 motion_profile.real_rs01.json 完全一致
        target_rate_limit_rad_s = {"hip": 4.0, "thigh": 6.0, "calf": 8.5}
        target_acceleration_limit_rad_s2 = {"hip": 120.0, "thigh": 180.0, "calf": 240.0}

    class domain_rand(GracefulCfg.domain_rand):
        # 覆盖真机实测 15-30 ms 闭环延迟、3-11 ms 时间常数、有效阻尼 0.65-1.15 与 ~12.1 kg 整机质量
        rs01_delay_step_offset_range = [-1, 2]       # 4 + [-1..2] = 3..6 steps => 15-30 ms
        rs01_time_constant_scale_range = [0.5, 1.8]  # 3.0-10.8 ms
        rs01_response_gain_scale_range = [0.96, 1.04]
        rs01_friction_scale_range = [0.5, 2.0]       # 0.03-0.12 Nm
        stiffness_scale_range = [0.85, 1.15]
        damping_scale_range = [0.65, 1.15]           # 覆盖真机拟合 kd_eff≈0.72 及标称 1.0
        added_mass_range = [-1.6, 1.0]               # 覆盖真机 ~12.1 kg 至加负载 ~14.25 kg
        base_com_offset_m = [0.025, 0.020, 0.015]    # 覆盖真机电池/线束质心偏差
        hold_probability = [0.0, 0.015]              # 双 SPI 丢包极低，保留轻度容错

    class imu(GracefulCfg.imu):
        latency_range_s = [0.0, 0.012]

    class joint_sensor(GracefulCfg.joint_sensor):
        # 覆盖真机实测 ~2.0-2.5 deg 机械零位偏置，防止单腿落脚提前破坏对角同步
        zero_offset_rad = 0.045

    class gait(GracefulCfg.gait):
        # 折中收短空中减速区（30 -> 22 mm）并适度放宽触地垂速阈值（0.15 -> 0.20 m/s），既干脆又防重踩
        soft_landing_height_m = .022
        soft_landing_vel_m_s = .20

    class rewards(GracefulCfg.rewards):
        class scales(GracefulCfg.rewards.scales):
            # 压平真机 7.5 deg 俯仰翘翘板与机身角速度抖动
            orientation = -6.0
            ang_vel_xy = -.22
            # 快速执行器下把直行髋外展锁得更紧，杜绝外八甩腿
            hip_deviation = -3.5
            # 落脚干脆不悬空、同时保留足够缓冲防止重踩
            soft_landing = -2.4
            feet_contact_forces = -.018
            # 略增动作平滑度以匹配快响应电机
            action_rate = -.016


class GracefulRealIdPPO(GracefulPPO):
    class runner(GracefulPPO.runner):
        experiment_name = 'urdf4_graceful_real_id'
        save_interval = 100
        max_iterations = 3500


class GracefulRealIdWarm2400PPO(GracefulRealIdPPO):
    """以原始 model_2400 纯 MLP 权重热启动，在新真机辨识动力学下自由适配（不加旧动作锚定，避免复现过冲）。"""

    class policy(GracefulRealIdPPO.policy):
        init_noise_std = .22

    class algorithm(GracefulRealIdPPO.algorithm):
        learning_rate = 3.0e-4
        schedule = 'adaptive'
        desired_kl = .01
        entropy_coef = .001
        num_learning_epochs = 5
        num_mini_batches = 4
        clip_param = .2

    class runner(GracefulRealIdPPO.runner):
        experiment_name = 'urdf4_graceful_real_id_warm2400'
        source_checkpoint = 'logs/urdf4_graceful_20261213_run2/model_2400.pt'
        critic_warmup_iters = 25
        critic_warmup_lr = 3.0e-4
        min_std = .04
        max_std = .35
        save_interval = 100
        max_iterations = 2500


class GracefulFastRealIdCfg(GracefulRealIdCfg):
    """2.0 m/s 高速优雅小跑 + RS01 真实反电动势力矩-转速包络 + 强去外八（Real-ID 真机对齐）。

    相比 GracefulRealIdCfg（Warm 800）：
    1. 解锁软件目标限速器（4/6/8.5 -> 7/12/18 rad/s，加速度 240/380/560 rad/s^2），软力矩限幅 15.5 Nm；
    2. 补齐 RS01 真实反电动势线性衰减包络（17 Nm 堵转 / 33 rad/s 空载，含 0.92-1.05 电池压降随机化），
       杜绝仿真高速作弊，确保真机不软腿塌腰；
    3. 速度包络扩至 [-0.8, 2.0] m/s（横移 +-0.45、转向 +-1.4），步频随速自适应 2.2 -> 3.2 Hz，
       1.1 m/s 以下纯贴地小跑、1.1-2.0 m/s 允许短腾空飞跃小跑（Flying Trot）；
    4. 压低低速抬腿目标（0.2 m/s 约 37 mm -> 1.8-2.0 m/s 约 95 mm），并把摆动相髋外展惩罚加大 2.5x + 角速度阻尼，
       彻底根治低速大高抬腿与外八划弧。
    """

    class env(GracefulRealIdCfg.env):
        episode_length_s = 20.

    class commands(GracefulRealIdCfg.commands):
        stand_probability = .12
        resampling_time = 4.
        single_axis_probability = .65
        frontier_probability = .15
        axis_replay_probability = .35
        diagonal_fraction = .25
        forward_speeds = [.20, .35, .55, .80, 1.10, 1.40, 1.70, 2.00]
        lateral_speeds = [.15, .25, .40]

        class ranges(GracefulRealIdCfg.commands.ranges):
            lin_vel_x = [-.8, 2.0]
            lin_vel_y = [-.45, .45]
            ang_vel_yaw = [-1.4, 1.4]

    class command_curriculum(GracefulRealIdCfg.command_curriculum):
        enabled = True
        initial_level = .45
        level_step = .08
        min_linear_tracking = .72
        min_yaw_tracking = .64
        min_timeout_fraction = .85
        ema_rate = .12

    class rs01_actuator(GracefulRealIdCfg.rs01_actuator):
        peak_torque_limit_nm = 15.5
        stall_torque_nm = 17.0
        no_load_speed_rad_s = 33.0
        target_rate_limit_rad_s = {"hip": 7.0, "thigh": 12.0, "calf": 18.0}
        target_acceleration_limit_rad_s2 = {"hip": 240.0, "thigh": 380.0, "calf": 560.0}

    class domain_rand(GracefulRealIdCfg.domain_rand):
        # 覆盖电池满电至低电约 8% 压降导致的 RS01 空载转速波动（30.4-34.6 rad/s）
        rs01_no_load_speed_scale_range = [0.92, 1.05]

    class gait(GracefulRealIdCfg.gait):
        # 慢走轻盈自然（0.2 m/s 约 37 mm），高速舒展折膝（1.8-2.0 m/s 约 95 mm）
        walking_peak_m = .030
        forward_peak_gain = .036
        clearance_speed_max = 1.8
        max_peak_m = .095
        # 速度自适应摆动时长：低速 0.21 s (~2.2 Hz) -> 高速 0.145 s (~3.1-3.2 Hz)
        air_time_slow_s = .21
        air_time_fast_s = .145
        air_time_speed_max = 2.0
        air_time_sigma_s = .045
        max_air_time_s = .30
        # 1.1 m/s 以下严禁腾空，1.1-1.5 m/s 平滑放开短腾空（Flying Trot）
        flight_allow_speed_start = 1.1
        flight_allow_speed_full = 1.5
        # 低速柔落（0.20 m/s），高速按速度放宽触地垂速上限（至 0.45 m/s）
        soft_landing_height_m = .022
        soft_landing_vel_m_s = .20
        soft_landing_vel_fast_m_s = .45
        # 紧凑低速步幅 + 舒展高速步幅（2.0 m/s 时 +-21.1 cm，不触膝关节伸直死点）
        foot_x_base_reach_m = .035
        foot_x_vel_reach_s = .088
        foot_x_yaw_reach_m_per_rad = .025

    class rewards(GracefulRealIdCfg.rewards):
        tracking_sigma = .12
        yaw_tracking_sigma = .12
        cycle_lin_vel_sigma_m_s = .06
        cycle_yaw_rate_sigma_rad_s = .06
        base_height_target = .275
        max_contact_force = 85.0
        max_contact_force_fast = 115.0

        class scales(GracefulRealIdCfg.rewards.scales):
            tracking_lin_vel = 2.5
            tracking_ang_vel = 1.1
            # 纯角度去外八（配合摆动相 1.6x 加权，首轮扣分与成功 scratch 一致约 -0.001）
            hip_deviation = -3.5
            orientation = -6.0
            ang_vel_xy = -.22
            base_height = -45.0
            soft_landing = -2.2
            feet_contact_forces = -.015
            electrical_load = -.035
            action_rate = -.012
            raw_torque_over_peak = -.60


class GracefulFastRealIdPPO(GracefulRealIdPPO):
    class policy(GracefulRealIdPPO.policy):
        init_noise_std = .65

    class algorithm(GracefulRealIdPPO.algorithm):
        learning_rate = 1.0e-3
        schedule = 'adaptive'
        desired_kl = .01
        entropy_coef = .0035

    class runner(GracefulRealIdPPO.runner):
        experiment_name = 'urdf4_graceful_fast_real_id'
        save_interval = 100
        max_iterations = 4500


class GracefulFastRealIdWarm800PPO(GracefulFastRealIdPPO):
    """以已验证优雅步态 Warm 800 为起点，在新限速器+反电动势+去外八环境下平滑扩速至 2.0 m/s。"""

    class policy(GracefulFastRealIdPPO.policy):
        init_noise_std = .28

    class algorithm(GracefulFastRealIdPPO.algorithm):
        learning_rate = 3.5e-4
        schedule = 'adaptive'
        desired_kl = .01
        entropy_coef = .0015
        num_learning_epochs = 5
        num_mini_batches = 4
        clip_param = .2

    class runner(GracefulFastRealIdPPO.runner):
        experiment_name = 'urdf4_graceful_fast_real_id_warm800'
        source_checkpoint = 'logs/urdf4_graceful_real_id_20261217_warm2400/model_800.pt'
        warm_initial_level = .50
        critic_warmup_iters = 25
        critic_warmup_lr = 3.0e-4
        min_std = .04
        max_std = .40
        save_interval = 100
        max_iterations = 3500
