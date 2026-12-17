import struct

import pytest

from mydog_policy.urdf4_lzc2_teleop import (
    BTN_A,
    BTN_B,
    BTN_BACK,
    BTN_LB,
    BTN_RB,
    BTN_START,
    BTN_X,
    BTN_Y,
    GamepadMapper,
    GamepadState,
    TeleopConfig,
    apply_deadzone,
    parse_xinput_report,
)


def _make_xinput_packet(buttons=0, lt=0, rt=0, lx=0, ly=0, rx=0, ry=0):
    return struct.pack('<BBBBBBhhhh6x', 0x00, 0x14, buttons & 0xFF, (buttons >> 8) & 0xFF, lt, rt, lx, ly, rx, ry)


def test_parse_xinput_report_valid_and_invalid():
    pkt = _make_xinput_packet(buttons=BTN_LB | BTN_START, lt=255, rt=128, lx=-32768, ly=32767, rx=16384, ry=-16384)
    state = parse_xinput_report(pkt, timestamp=1.5)
    assert state is not None
    assert state.pressed(BTN_LB)
    assert state.pressed(BTN_START)
    assert not state.pressed(BTN_B)
    assert state.lt == pytest.approx(1.0)
    assert state.rt == pytest.approx(128 / 255.0)
    assert state.lx == pytest.approx(-1.0)
    assert state.ly == pytest.approx(1.0)
    assert state.rx == pytest.approx(0.5, abs=1e-3)
    assert state.ry == pytest.approx(-0.5, abs=1e-3)
    assert state.timestamp == 1.5

    # LED/status packet (not input report)
    assert parse_xinput_report(bytes([0x01, 0x03, 0x06])) is None


def test_deadzone_smooth_rescaling():
    assert apply_deadzone(0.0, 0.12) == 0.0
    assert apply_deadzone(0.11, 0.12) == 0.0
    assert apply_deadzone(-0.12, 0.12) == 0.0
    assert apply_deadzone(1.0, 0.12) == pytest.approx(1.0)
    assert apply_deadzone(-1.0, 0.12) == pytest.approx(-1.0)
    assert 0.4 < apply_deadzone(0.56, 0.12) < 0.6


def test_deadman_and_asymmetric_velocity_mapping():
    cfg = TeleopConfig(
        command_min=(-0.30, -0.20, -0.60),
        command_max=(0.50, 0.20, 0.60),
        deadzone=0.10,
        slow_scale=0.50,
        full_scale=1.00,
        max_accel=(0.0, 0.0, 0.0),  # instant for mapping check
    )
    mapper = GamepadMapper(cfg)

    # Without LB/RB held -> zero velocity
    out = mapper.update(GamepadState(lx=-1.0, ly=1.0, rx=-1.0, buttons=0), dt=0.05)
    assert (out.vx, out.vy, out.wz) == (0.0, 0.0, 0.0)
    assert out.mode == 'HOLD'

    # Hold LB (slow 50%): forward (+ly), left (-lx -> +vy), CCW left (-rx -> +wz)
    out = mapper.update(GamepadState(lx=-1.0, ly=1.0, rx=-1.0, buttons=BTN_LB), dt=0.05)
    assert out.mode == 'SLOW(LB)'
    assert out.vx == pytest.approx(0.25)
    assert out.vy == pytest.approx(0.10)
    assert out.wz == pytest.approx(0.30)

    # Hold RB (full 100%): backward (-ly -> -0.30), right (+lx -> -0.20), CW right (+rx -> -0.60)
    out = mapper.update(GamepadState(lx=1.0, ly=-1.0, rx=1.0, buttons=BTN_RB), dt=0.05)
    assert out.mode == 'FULL(RB)'
    assert out.vx == pytest.approx(-0.30)
    assert out.vy == pytest.approx(-0.20)
    assert out.wz == pytest.approx(-0.60)


def test_button_edges_and_disconnect_failsafe():
    # Default nintendo_layout=False: physical A -> XInput BTN_A, physical B -> XInput BTN_B
    cfg = TeleopConfig(max_accel=(0.0, 0.0, 0.0), nintendo_layout=False)
    mapper = GamepadMapper(cfg)

    # Bare A does not trigger stand-up when require_deadman=True
    assert mapper.update(GamepadState(buttons=BTN_A), dt=0.05).stand_up is False
    mapper.update(GamepadState(buttons=0), dt=0.05)

    # LB + A rising edge triggers stand_up once
    out_stand1 = mapper.update(GamepadState(buttons=BTN_LB | BTN_A), dt=0.05)
    out_stand2 = mapper.update(GamepadState(buttons=BTN_LB | BTN_A), dt=0.05)
    assert out_stand1.stand_up is True
    assert out_stand2.stand_up is False

    # START rising edge triggers start_policy once
    out1 = mapper.update(GamepadState(buttons=BTN_START), dt=0.05)
    out2 = mapper.update(GamepadState(buttons=BTN_START), dt=0.05)
    assert out1.start_policy is True
    assert out2.start_policy is False

    # Move forward, then B triggers ESTOP and zeros velocity immediately
    mapper.update(GamepadState(ly=1.0, buttons=BTN_RB), dt=0.05)
    out_stop = mapper.update(GamepadState(ly=1.0, buttons=BTN_RB | BTN_B), dt=0.05)
    assert out_stop.stop_motion is True
    assert (out_stop.vx, out_stop.vy, out_stop.wz) == (0.0, 0.0, 0.0)

    # BACK also triggers ESTOP
    out_back = mapper.update(GamepadState(buttons=BTN_BACK), dt=0.05)
    assert out_back.stop_motion is True

    # Disconnect ramps back to zero
    mapper.update(GamepadState(ly=1.0, buttons=BTN_RB), dt=0.05)
    out_disc = mapper.update(None, dt=0.05)
    assert out_disc.mode == 'DISCONNECTED'
    assert (out_disc.vx, out_disc.vy, out_disc.wz) == (0.0, 0.0, 0.0)


def test_lb_x_triggers_return_to_zero_safely():
    cfg = TeleopConfig(max_accel=(0.0, 0.0, 0.0), nintendo_layout=False)
    mapper = GamepadMapper(cfg)

    # Bare X does NOT trigger return_to_zero when require_deadman=True
    assert mapper.update(GamepadState(buttons=BTN_X), dt=0.05).return_to_zero is False
    mapper.update(GamepadState(buttons=0), dt=0.05)

    # Walking forward with LB held, pressing X triggers return_to_zero ONCE and zeros velocity
    mapper.update(GamepadState(ly=1.0, buttons=BTN_LB), dt=0.05)
    out1 = mapper.update(GamepadState(ly=1.0, buttons=BTN_LB | BTN_X), dt=0.05)
    out2 = mapper.update(GamepadState(ly=1.0, buttons=BTN_LB | BTN_X), dt=0.05)
    assert out1.return_to_zero is True
    assert out1.mode == 'RETURN_ZERO'
    assert (out1.vx, out1.vy, out1.wz) == (0.0, 0.0, 0.0)
    assert out2.return_to_zero is False

    # ESTOP (B) strictly overrides return_to_zero
    mapper.update(GamepadState(buttons=BTN_LB), dt=0.05)
    out_estop = mapper.update(GamepadState(buttons=BTN_LB | BTN_X | BTN_B), dt=0.05)
    assert out_estop.stop_motion is True
    assert out_estop.return_to_zero is False

    # Switch layout swaps X <-> Y
    sw_mapper = GamepadMapper(TeleopConfig(max_accel=(0.0, 0.0, 0.0), nintendo_layout=True))
    sw_mapper.update(GamepadState(buttons=BTN_LB), dt=0.05)
    assert sw_mapper.update(GamepadState(buttons=BTN_LB | BTN_Y), dt=0.05).return_to_zero is True
