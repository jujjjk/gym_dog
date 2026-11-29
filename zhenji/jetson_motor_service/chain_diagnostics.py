"""Opt-in bounded tracing. A completed SPI transfer is NOT a motor ACK."""
import atexit
import contextlib
import csv
import os
import queue
import threading
import time
import uuid


FIELDS = ('session', 'sequence', 'board', 'stage', 'start_ns', 'end_ns',
          'status', 'age_us', 'detail')


class Trace:
    def __init__(self, path=None, capacity=4096):
        self.enabled = bool(path)
        self.session = uuid.uuid4().hex
        self.dropped = 0
        self.error = None
        self._local = threading.local()
        self._queue = queue.Queue(maxsize=capacity)
        self._stop = threading.Event()
        self._thread = None
        if path:
            self._thread = threading.Thread(target=self._write, args=(path,),
                                            name='chain-trace', daemon=True)
            self._thread.start()

    @contextlib.contextmanager
    def request(self, sequence):
        previous = getattr(self._local, 'sequence', 0)
        self._local.sequence = sequence
        try:
            yield
        finally:
            self._local.sequence = previous

    def record(self, stage, start_ns, *, board='', status='ok', age_us='', detail=''):
        if not self.enabled:
            return
        row = (self.session, getattr(self._local, 'sequence', 0), board, stage,
               start_ns, time.monotonic_ns(), status, age_us, detail)
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def _write(self, path):
        try:
            # Exclusive creation avoids overwriting an earlier experiment.
            with open(path, 'x', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                while not self._stop.is_set() or not self._queue.empty():
                    try:
                        writer.writerow(self._queue.get(timeout=.1))
                    except queue.Empty:
                        stream.flush()
                writer.writerow((self.session, 0, '', 'trace_summary', 0, 0,
                                 'complete', '', 'dropped=%d' % self.dropped))
        except Exception as exc:
            self.error = str(exc)
            self.enabled = False

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.)


trace = Trace(os.environ.get('LINGZU_CHAIN_TRACE'))
atexit.register(trace.close)
