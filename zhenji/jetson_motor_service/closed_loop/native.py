"""Run the real portable firmware state machine in a host DLL. No device I/O."""
import ctypes as C
import os
from pathlib import Path
import subprocess
from .protocol import Frame, Op, status


def build_library(firmware, output, compiler='gcc'):
    firmware, output = Path(firmware).resolve(), Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    args = [str(compiler), '-std=c99', '-O2', '-Wall', '-Wextra', '-Werror',
            '-pedantic', '-shared', '-I'+str(firmware/'Core/Inc'),
            str(firmware/'Core/Src/closed_loop.c'), '-o', str(output)]
    if os.name != 'nt':
        args.insert(1, '-fPIC')
    env = dict(os.environ)
    if Path(compiler).is_absolute():
        env['PATH'] = str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    subprocess.run(args, check=True, capture_output=True, text=True, timeout=30, env=env)
    return output


class NativeBoard:
    is_shadow = True

    def __init__(self, library, board, boot):
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.board, self.boot = board, boot
        self.lib.cl_context_size.restype = C.c_size_t
        self.context = C.create_string_buffer(self.lib.cl_context_size())
        self.lib.cl_init.argtypes = [C.c_void_p, C.c_uint8, C.c_uint64]
        self.lib.cl_receive.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint32]
        self.lib.cl_response.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32]
        self.lib.cl_health.argtypes = [C.c_void_p, C.c_uint16, C.c_void_p, C.c_uint8, C.c_uint8]
        self.callback_type = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_uint8, C.c_uint32, C.c_void_p)
        self.lib.cl_tick.argtypes = [C.c_void_p, C.c_uint32, self.callback_type, C.c_void_p]
        self.lib.cl_init(self.context, board, boot)
        self.queued = []
        self.fail_entry = None
        self._tick_entries = 0
        self._callback = self.callback_type(self._enqueue)
        self.reply = self.snapshot(0).pack()
        self.last_error = 0

    def _enqueue(self, _, port, ext_id, payload):
        entry = self._tick_entries
        self._tick_entries += 1
        if entry == self.fail_entry:
            return 1
        self.queued.append((port, ext_id, C.string_at(payload, 8)))
        return 0

    def health(self, now_us, *, mask=63, ages=(0,)*6, bus_off=0, locked=True):
        stamps = (C.c_uint32*6)(*((now_us-age)&0xffffffff for age in ages))
        self.lib.cl_health(self.context, mask, stamps, bus_off, locked)

    def receive(self, data, now_us):
        self.last_error = self.lib.cl_receive(self.context, data, len(data), now_us)
        return self.last_error

    def snapshot(self, now_us):
        out = C.create_string_buffer(96)
        self.lib.cl_response(self.context, out, now_us)
        return Frame.unpack(out.raw)

    def exchange(self, frame, now_us):
        # Model the real full-duplex pipeline: returned bytes PRECEDE this command.
        previous = self.reply
        self.receive(frame.pack() if isinstance(frame, Frame) else frame, now_us)
        self.reply = self.snapshot(now_us).pack()
        return previous

    def rpc(self, frame, now_us):
        self.exchange(frame, now_us)
        reply = Frame.unpack(self.exchange(Frame(Op.STATUS, self.board, frame.session,
                                                frame.seq), now_us))
        if reply.board != frame.board or reply.seq != frame.seq:
            raise RuntimeError('unassociated pipelined response')
        return status(reply)

    def tick(self, now_us):
        self._tick_entries = 0
        self.lib.cl_tick(self.context, now_us, self._callback, None)
        self.reply = self.snapshot(now_us).pack()
        return status(self.snapshot(now_us))
