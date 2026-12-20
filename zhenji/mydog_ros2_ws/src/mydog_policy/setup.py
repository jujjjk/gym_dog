from glob import glob

from setuptools import find_packages, setup

package_name = "mydog_policy"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        (
            "share/" + package_name,
            ["package.xml"],
        ),
        (
            "share/" + package_name + "/launch",
            glob("launch/*.launch.py"),
        ),
        (
            "share/" + package_name + "/models",
            glob("resource/fanfan_symmetric_transition_5530.*")
            + glob("resource/fanfan_tilt_recovery_5530_5650.*")
            + glob("resource/fanfan_clearance_robust_5730.*")
            + glob("resource/fanfan_hardware_balance_5530_best.*")
            + glob("resource/fanfan_realdata_best.*")
            + glob("resource/model_930_rs01_heading52.*")
            + glob("resource/model_1850_rs01_path54.*")
            + glob("resource/model_1950_rs01_estimator_parity.*")
            + glob("resource/stand_only_6850.*")
            + glob("resource/B18000.*")
            + glob("resource/B23500.*")
            + glob("resource/B32750.*")
            + glob("resource/B36100.*"),
        ),
        (
            "share/" + package_name + "/models/urdf4_lzc2",
            ["resource/urdf4_lzc2/student.onnx", "resource/urdf4_lzc2/student.pt", "resource/urdf4_lzc2/model_contract.json",
             "resource/urdf4_lzc2/motion_profile.example.json"],
        ),
        (
            "share/" + package_name + "/models/urdf4_graceful_2400",
            [
                "resource/urdf4_graceful_2400/student.onnx",
                "resource/urdf4_graceful_2400/model_contract.json",
                "resource/urdf4_graceful_2400/direction_corrector.json",
                "resource/urdf4_graceful_2400/motion_profile.real_rs01.json",
                "resource/urdf4_graceful_2400/motion_profile.real_rs01_full.json",
            ],
        ),
        (
            "share/" + package_name + "/models/urdf4_graceful_warm800",
            [
                "resource/urdf4_graceful_warm800/student.onnx",
                "resource/urdf4_graceful_warm800/model_contract.json",
                "resource/urdf4_graceful_warm800/direction_corrector.json",
                "resource/urdf4_graceful_warm800/motion_profile.real_rs01.json",
                "resource/urdf4_graceful_warm800/motion_profile.real_rs01_full.json",
            ],
        ),
        (
            "share/" + package_name + "/models/urdf4_graceful_fast_scratch4500",
            [
                "resource/urdf4_graceful_fast_scratch4500/student.onnx",
                "resource/urdf4_graceful_fast_scratch4500/model_contract.json",
                "resource/urdf4_graceful_fast_scratch4500/direction_corrector.json",
                "resource/urdf4_graceful_fast_scratch4500/motion_profile.real_rs01.json",
                "resource/urdf4_graceful_fast_scratch4500/motion_profile.real_rs01_full.json",
            ],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="jetson",
    maintainer_email="jetson@todo.todo",
    description="Fanfan quadruped robot policy deployment package",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "mydog_urdf4_lzc2 = mydog_policy.urdf4_lzc2_node:main",
            "mydog_urdf4_lzc2_motion = mydog_policy.urdf4_lzc2_motion_node:main",
            "mydog_urdf4_lzc2_jog = mydog_policy.urdf4_lzc2_jog:main",
            "mydog_urdf4_lzc2_teleop = mydog_policy.urdf4_lzc2_teleop:main",
            "mydog_urdf4_lzc2_return_zero = mydog_policy.urdf4_lzc2_return_zero:main",
            "mydog_rs01_model36100_node = mydog_policy.rs01_model36100_node:main",
            "mydog_model36100_command = mydog_policy.rs01_model36100_command:main",
            "mydog_validate_model36100 = mydog_policy.validate_rs01_model36100:main",
            "mydog_rs01_model32750_node = mydog_policy.rs01_model32750_node:main",
            "mydog_model32750_command = mydog_policy.rs01_model32750_command:main",
            "mydog_validate_model32750 = mydog_policy.validate_rs01_model32750:main",
            "mydog_rs01_model23500_node = mydog_policy.rs01_model23500_node:main",
            "mydog_model23500_command = mydog_policy.rs01_model23500_command:main",
            "mydog_validate_model23500 = mydog_policy.validate_rs01_model23500:main",
            "mydog_capture23500_node = mydog_policy.capture23500_node:main",
            "mydog_capture61_node = mydog_policy.capture61_node:main",
            "mydog_capture61_slice = mydog_policy.capture61:main",
            "mydog_model18000_sequence = mydog_policy.rs01_model18000_sequence:main",
            "mydog_rs01_model6850_node = mydog_policy.rs01_model6850_node:main",
            "mydog_rs01_model18000_node = mydog_policy.rs01_model18000_node:main",
            "mydog_model18000_command = mydog_policy.rs01_model18000_command:main",
            "mydog_validate_model18000 = mydog_policy.validate_rs01_model18000:main",
            "mydog_model6850_command = mydog_policy.rs01_model6850_command:main",
            "mydog_model6850_omni_sequence = mydog_policy.rs01_model6850_omni_sequence:main",
            "mydog_rs01_model6850_shadow = mydog_policy.rs01_model6850_shadow_node:main",
            "mydog_policy_node = mydog_policy.mydog_policy_node:main",
            "mydog_check_5100_start_pose = mydog_policy.check_5100_start_pose:main",
            "mydog_check_force_coord_start_pose = mydog_policy.check_force_coord_start_pose:main",
            "mydog_validate_force_coord_model = mydog_policy.validate_force_coord_model:main",
            "mydog_state_estimator_node = mydog_policy.state_estimator_fixed_node:main",
            "mydog_openloop_gait_node = mydog_policy.openloop_gait_node:main",
            "fanfan_ik_gait_node = mydog_policy.fanfan_ik_gait_node:main",
            "fanfan_step_in_place_node = mydog_policy.fanfan_step_in_place_node:main",
            "fanfan_cpg_vmc_v4_node = mydog_policy.fanfan_cpg_vmc_v4_node:main",
            "fanfan_cpg_vmc_v4_migration_node = mydog_policy.fanfan_cpg_vmc_v4_migration_node:main",
            "mydog_soft_body_gait_node = mydog_policy.openloop_gait_node_soft_body_urdf:main",
            "mydog_joint_semantic_test_node = mydog_policy.joint_semantic_test_node:main",
            "mydog_validate_omni_fast = mydog_policy.validate_omni_fast:main",
            "mydog_validate_omni_yaw_clean = mydog_policy.validate_omni_fast:main",
            "mydog_omni_fast_command = mydog_policy.omni_fast_command:main",
            "mydog_omni_yaw_clean_command = mydog_policy.omni_fast_command:main",
            "mydog_policy_parity_node = mydog_policy.sim2real_parity_fixed_node:main",
            "mydog_force_coord_node = mydog_policy.sim2real_force_coord_node:main",
            "mydog_symmetric_transition_node = mydog_policy.sim2real_symmetric_transition_node:main",
            (
                "mydog_tilt_recovery_node = "
                "mydog_policy.sim2real_tilt_recovery_node:main"
            ),
            (
                "mydog_validate_tilt_recovery_model = "
                "mydog_policy.validate_tilt_recovery_model:main"
            ),
            "mydog_validate_symmetric_transition_model = mydog_policy.validate_symmetric_transition_model:main",
            "mydog_symmetric_transition_command = mydog_policy.symmetric_transition_command:main",
            # Clearance-robust checkpoint 5730 deployment.
            "mydog_clearance_robust_node = mydog_policy.sim2real_clearance_robust_node:main",
            (
                "mydog_validate_clearance_robust_model = "
                "mydog_policy.validate_clearance_robust_model:main"
            ),
            "mydog_clearance_robust_command = mydog_policy.clearance_robust_command:main",
            # Selected final hardware-balance deployment.
            (
                "mydog_hardware_balance_node = "
                "mydog_policy.sim2real_hardware_balance_node:main"
            ),
            (
                "mydog_validate_hardware_balance_model = "
                "mydog_policy.validate_hardware_balance_model:main"
            ),
            (
                "mydog_hardware_balance_command = "
                "mydog_policy.hardware_balance_command:main"
            ),
            (
                "mydog_realdata_node = "
                "mydog_policy.sim2real_realdata_node:main"
            ),
            (
                "mydog_rs01_model930_node = "
                "mydog_policy.rs01_model930_node:main"
            ),
            (
                "mydog_validate_rs01_model930 = "
                "mydog_policy.validate_rs01_model930:main"
            ),
            (
                "mydog_rs01_model1850_node = "
                "mydog_policy.rs01_model1850_node:main"
            ),
            (
                "mydog_validate_rs01_model1850 = "
                "mydog_policy.validate_rs01_model1850:main"
            ),
            (
                "mydog_rs01_model1950_node = "
                "mydog_policy.rs01_model1950_node:main"
            ),
            (
                "mydog_validate_rs01_model1950 = "
                "mydog_policy.validate_rs01_model1950:main"
            ),
        ],
    },
)
