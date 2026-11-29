"""Verify encoding parity without opening spidev or sending a command."""
import importlib
import random
import sys
from types import SimpleNamespace
from closed_loop.protocol import IDS,ENTRY,motion_payload


def test_v2_payload_is_identical_to_legacy_can_encoding(monkeypatch):
    def no_io(*a,**kw):raise AssertionError('test must never open hardware')
    monkeypatch.setitem(sys.modules,'spidev',SimpleNamespace(SpiDev=no_io))
    legacy=importlib.import_module('lingzu_motor')
    rng=random.Random(420)
    for _ in range(100):
        for board,ids in IDS.items():
            commands=[];reference=bytearray()
            for motor in ids:
                values=(rng.uniform(-17,17),rng.uniform(-12.57,12.57),
                        rng.uniform(-44,44),rng.uniform(0,500),rng.uniform(0,5))
                controller=legacy.LingZuMotorController.__new__(legacy.LingZuMotorController)
                controller.motor_id=motor
                ext_id,data=controller.build_motion_control_command(*values)
                _,port=legacy.motor_to_target_and_port(motor)
                reference.extend(ENTRY.pack(port,ext_id,data))
                commands.append((motor,*values))
            assert motion_payload(board,commands)==bytes(reference)
