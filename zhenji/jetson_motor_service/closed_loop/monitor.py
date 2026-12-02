"""Read-only HTTP dashboard for LIVE firmware; exclusive SPI owner.

Only HELLO/STATUS/DIAG/MOTOR and unarmed REPORTS are sent. Never clears faults,
opens a control session, arms motors, or submits targets. Stop this service
before running bench.py; the common SPI lock prevents concurrent ownership.
"""
import argparse
import copy
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time

from .hardware import SpiProcess
from .live import LiveCoordinator
from .live_protocol import DIAG, MOTOR, REPORTS, decode_diag, decode_motor
from .protocol import IDS, Op


def motor_view(raw, reply_us):
    """Age is MCU-local arrival age, not synchronized observation age."""
    m = dict(raw)
    m['received'] = bool(m['count'])
    m['feedback_age_ms'] = None
    m['timestamp_anomaly'] = False
    if m['received']:
        age = ((reply_us - m['stamp_us'] + 2**31) % 2**32) - 2**31
        m['timestamp_anomaly'] = age < 0
        m['feedback_age_ms'] = age / 1000 if age >= 0 else None
    m['finite'] = all(math.isfinite(m[k]) for k in ('q', 'dq', 'torque', 'temperature'))
    for k in ('q', 'dq', 'torque', 'temperature'):
        if not m['finite'] or not m['received']:
            m[k] = None
    m['online'] = bool(m['received'] and m['valid'] and not m['fault']
                       and not m['timestamp_anomaly'] and m['finite']
                       and m['feedback_age_ms'] <= 60)
    return m


class Monitor:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.data = dict(protocol='LZC2 LIVE', read_only=True, boards={}, motors={},
                         error='正在连接双板', updated_monotonic=None, cycles=0)

    def snapshot(self):
        with self.lock:
            result = copy.deepcopy(self.data)
        stamp = result.pop('updated_monotonic')
        age = None if stamp is None else (time.monotonic() - stamp) * 1000
        result['cache_age_ms'] = age
        result['stale'] = bool(result['error'] or age is None or age > 500)
        for m in result['motors'].values():
            m['online'] = m['online'] and not result['stale']
        return result

    def collect(self):
        # No automatic fault recovery/retry loop that could hide a transport fault.
        try:
            with SpiProcess() as transport:
                c = LiveCoordinator(transport)
                for b in IDS:
                    c._rpc(Op.HELLO, b, session=0, allow_fault=True)
                    d = decode_diag(c._rpc(DIAG, b, allow_fault=True))
                    if not c.statuses[b]['session'] and not d['armed_mask']:
                        c._rpc(REPORTS, b, session=0, allow_fault=True)
                deadline = time.monotonic()
                cycle = 0
                while not self.stop.is_set():
                    motors = {}; boards = {}
                    sampled = time.monotonic()
                    for b, ids in IDS.items():
                        c._rpc(Op.STATUS, b, allow_fault=True)
                        for slot, motor in enumerate(ids):
                            f = c._rpc(MOTOR, b, part=slot, allow_fault=True)
                            raw = decode_motor(f)
                            if raw['id'] != motor:
                                raise RuntimeError('motor ID mismatch')
                            motors[f'0x{motor:02X}'] = motor_view(raw, f.deadline_us)
                        diag = decode_diag(c._rpc(DIAG, b, allow_fault=True))
                        boards['A' if b == 0xa1 else 'B'] = dict(
                            state=int(c.statuses[b]['state']), fault=c.statuses[b]['fault'],
                            boot=str(c.statuses[b]['boot']), **diag)
                    cycle += 1
                    with self.lock:
                        self.data.update(boards=boards, motors=motors, error=None,
                                         updated_monotonic=sampled, cycles=cycle)
                    c.metrics.clear()
                    deadline += .1
                    if deadline < time.monotonic():
                        deadline = time.monotonic() + .1
                    self.stop.wait(max(0, deadline - time.monotonic()))
        except Exception as exc:
            with self.lock:
                self.data['error'] = str(exc)


def handler_for(monitor):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/api/state':
                body = json.dumps(monitor.snapshot(), ensure_ascii=False, allow_nan=False).encode()
                kind = 'application/json; charset=utf-8'
            elif path in ('/', '/live', '/static/state_monitor.html'):
                body = Path(__file__).with_name('monitor.html').read_bytes()
                kind = 'text/html; charset=utf-8'
            else:
                self.send_error(404); return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def log_message(self, *_):
            pass
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    args = p.parse_args()
    monitor = Monitor()
    server = ThreadingHTTPServer((args.host, args.port), handler_for(monitor))
    worker = threading.Thread(target=monitor.collect, daemon=True)
    worker.start()
    try:
        server.serve_forever()
    finally:
        monitor.stop.set(); worker.join(7); server.server_close()


if __name__ == '__main__':
    main()
