# Copyright (c) 2026-2027 zh
"""导出纯本体策略，检查实际图接口与 CPU 输出，并写出对应部署合同。"""

import copy
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .urdf4_blind import ROOT

FRAME = ['gyro*.25:3', 'gravity:3', 'command*[2,2,.25]:3', 'q-default:12', 'dq*.05:12',
         'previous_clipped_action:12']


def export_student(actor, cfg, output, observations, iteration):
    output.mkdir()
    actor = copy.deepcopy(actor).cpu().eval()
    model = output / 'student.onnx'
    samples = observations.detach().cpu()
    torch.onnx.export(actor, samples[:1], str(model), opset_version=17,
                      input_names=['public_obs'], output_names=['action'], do_constant_folding=True)
    graph = onnx.load(str(model))
    used = {name for node in graph.graph.node for name in node.input}
    for item in list(graph.graph.initializer):
        if item.name not in used:
            graph.graph.initializer.remove(item)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(model))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        expected = actor(samples).numpy()
    actual = np.concatenate([session.run(['action'], {'public_obs': row[None]})[0] for row in samples.numpy()])
    np.testing.assert_allclose(actual, expected, atol=2.e-5, rtol=1.e-5)
    urdf = ROOT / 'unitree_rl_gym/resources/robots/urdf4/urdf/urdf4_rs01.urdf'
    identity = hashlib.sha256(model.read_bytes()).hexdigest()
    contract = dict(schema='urdf4_blind_v1', model_id=f'urdf4_blind_{iteration}_{identity[:12]}', dt=.02,
                    frame_size=45, history_length=20, public_size=900, public_frame=FRAME,
                    action_clip=cfg['normalization']['clip_actions'], joint_order=cfg['rs01_actuator']['runtime_dof_order'],
                    default_joint_angles=cfg['init_state']['default_joint_angles'], foot_order=['FL','FR','RL','RR'],
                    control=cfg['control'], actuator=cfg['rs01_actuator'], normalization=cfg['normalization'],
                    training_settings=cfg, mixed_terrain=cfg['mixed_terrain'], rough_ground=cfg['rough'],
                    urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),
                    onnx=dict(file='student.onnx', sha256=identity,
                              opset=17, provider='CPUExecutionProvider',
                              input=dict(name='public_obs', shape=[1,900], dtype='float32'),
                              output=dict(name='action', shape=[1,12], dtype='float32')))
    (output / 'model_contract.json').write_text(json.dumps(contract, indent=2) + '\n')
    print('ONNX max absolute error:', float(np.abs(expected - actual).max()), flush=True)
