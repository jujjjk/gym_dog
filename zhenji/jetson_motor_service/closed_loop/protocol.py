"""LZC2 v2 wire format, compatible with the portable C core's 96-byte frames."""
from dataclasses import dataclass
from enum import IntEnum
import math
import struct
import zlib

SIZE = 96
HEADER = struct.Struct('<4sBBBBQIIIIHBBI')
ENTRY = struct.Struct('<BI8s')
SHADOW = 1
PERIOD_US = 20_000
IDS = {0xA1: (0x11, 0x12, 0x13, 0x21, 0x22, 0x23),
       0xB1: (0x31, 0x32, 0x33, 0x41, 0x42, 0x43)}


class Op(IntEnum):
    HELLO = 1
    OPEN = 2
    PREPARE = 3
    COMMIT = 4
    CANCEL = 5
    STATUS = 6
    DISARM = 7


class State(IntEnum):
    DISARMED = 0
    READY = 1
    PREPARING = 2
    PREPARED = 3
    COMMITTED = 4
    ACTIVE = 5
    HOLD = 6
    FAULT = 7


def crc(data):
    return zlib.crc32(data) & 0xffffffff


@dataclass(frozen=True)
class Frame:
    op: int
    board: int
    session: int = 0
    seq: int = 0
    cycle: int = 0
    apply_us: int = 0
    deadline_us: int = 0
    digest: int = 0
    part: int = 0
    parts: int = 0
    payload: bytes = b''
    flags: int = SHADOW

    def pack(self):
        if self.board not in IDS or len(self.payload) > 52:
            raise ValueError('board or payload length')
        head = HEADER.pack(b'LZC2', 2, self.op, self.board, self.flags,
                           self.session, self.seq, self.cycle, self.apply_us,
                           self.deadline_us, len(self.payload), self.part,
                           self.parts, self.digest)
        body = head + self.payload + bytes(52-len(self.payload))
        return body + struct.pack('<I', crc(body))

    @classmethod
    def unpack(cls, data):
        if len(data) != SIZE or crc(data[:92]) != struct.unpack_from('<I', data, 92)[0]:
            raise ValueError('length or CRC')
        magic, version, op, board, flags, session, seq, cycle, apply, deadline, length, part, parts, digest = HEADER.unpack_from(data)
        if magic != b'LZC2' or version != 2 or board not in IDS or length > 52 or any(data[40+length:92]):
            raise ValueError('version, board, padding or payload')
        return cls(op, board, session, seq, cycle, apply, deadline, digest,
                   part, parts, bytes(data[40:40+length]), flags)


def prepare(board, session, seq, cycle, apply_us, deadline_us, payload):
    if len(payload) != 78:
        raise ValueError('exactly six CAN entries required')
    digest = crc(payload)
    return tuple(Frame(Op.PREPARE, board, session, seq, cycle, apply_us,
                       deadline_us, digest, i, 2, payload[i*39:(i+1)*39])
                 for i in range(2))


def motion_payload(board, commands):
    """Same RS01 quantization as v1; reject invalid numbers instead of clamping them.

    Input: (id, torque, position, speed, kp, kd), after existing policy guards.
    No joint order conversion or torque/position guard is replaced here.
    """
    commands = list(commands)
    if len(commands) != 6 or {c[0] for c in commands} != set(IDS[board]):
        raise ValueError('all six board motors exactly once')
    def quant(value, lo, hi):
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError('nonfinite or out-of-range command')
        return int((value-lo)*65535/(hi-lo))
    result = bytearray()
    for motor, torque, position, speed, kp, kd in commands:
        t = quant(torque, -17., 17.)
        data = struct.pack('>HHHH', quant(position, -12.57, 12.57),
                           quant(speed, -44., 44.), quant(kp, 0., 500.), quant(kd, 0., 5.))
        port = 1 if motor >> 4 in (1, 3) else 2
        result.extend(ENTRY.pack(port, (1 << 24) | (t << 8) | motor, data))
    return bytes(result)


def status(frame):
    if frame.op != (0x80 | Op.STATUS) or len(frame.payload) != 52 or frame.flags != SHADOW:
        raise ValueError('not a v2 shadow status')
    # Explicit offsets mirror the firmware, avoiding compiler struct padding.
    result = dict(boot=struct.unpack_from('<Q', frame.payload)[0],
                  state=State(frame.payload[8]), fault=frame.payload[9],
                  capabilities=struct.unpack_from('<H', frame.payload, 10)[0])
    for offset, name in enumerate(('received', 'prepared', 'committed', 'dispatched',
                                   'next_cycle', 'next_tick', 'rejected', 'missed')):
        result[name] = struct.unpack_from('<I', frame.payload, 12+offset*4)[0]
    result.update(enqueue_mask=struct.unpack_from('<H', frame.payload, 44)[0],
                  tx_mask=struct.unpack_from('<H', frame.payload, 46)[0],
                  feedback_age_us=struct.unpack_from('<I', frame.payload, 48)[0],
                  session=frame.session, request_seq=frame.seq, digest=frame.digest,
                  rx_us=frame.apply_us, response_us=frame.deadline_us)
    return result
