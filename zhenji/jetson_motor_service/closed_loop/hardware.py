"""Exclusive SPI process with bounded caller waits. No retries of mutations.

The ioctl is owned by a disposable child: a blocked kernel cannot stall the
control thread. MCU and motor watchdogs remain necessary if the child hangs.
"""
from concurrent.futures import ThreadPoolExecutor
import gc
import multiprocessing as mp
import os
import signal
import struct
import time
import zlib
from .protocol import Frame,IDS
from .live_protocol import frame,ESTOP,FAULT_HOLD,LIVE

LOCK='/tmp/lingzu_spi_owner.lock'

def claim_devices():
    import fcntl
    # Refuse a pre-existing legacy service even if it predates the shared lock.
    import subprocess
    for user in (True,False):
        args=['systemctl']+(['--user'] if user else [])+['is-active','--quiet','lingzu-motor.service']
        if subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=2).returncode==0:
            raise RuntimeError('Stop lingzu-motor.service before starting the bench SPI owner')
    lock=open(LOCK,'a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock

def realtime(cpu,priority):
    """Best-effort SCHED_FIFO + CPU pinning (needs RLIMIT_RTPRIO). Returns applied policy text."""
    applied=[]
    try:os.sched_setaffinity(0,{cpu});applied.append(f'cpu{cpu}')
    except Exception:pass
    try:os.sched_setscheduler(0,os.SCHED_FIFO,os.sched_param(priority));applied.append(f'FIFO{priority}')
    except Exception:applied.append('SCHED_OTHER')
    return '+'.join(applied)

def _exchange_batch(frames, devices, gap_s):
    previous = None
    answers = []
    for board, data in frames:
        start = time.monotonic_ns()
        answer = bytes(devices[board].xfer2(list(data)))
        end = time.monotonic_ns()
        if previous is not None:
            answers.append((answer, *previous, end))
        previous = (start, end)
        time.sleep(gap_s)
    board, data = frames[-1]
    request = Frame.unpack(data)
    poll = frame(6, board, session=request.session, seq=request.seq).pack()
    answer = bytes(devices[board].xfer2(list(poll)))
    answers.append((answer, *previous, time.monotonic_ns()))
    time.sleep(gap_s)
    return answers


def _exchange(command, devices, gap_s, pool=None):
    if isinstance(command, dict):
        if 'parallel' in command:
            batches = command['parallel']
            if pool is not None and len(batches) > 1:
                futures = {b: pool.submit(_exchange_batch, frames, devices, gap_s)
                           for b, frames in batches.items()}
                return {b: fut.result() for b, fut in futures.items()}
            return {b: _exchange_batch(frames, devices, gap_s) for b, frames in batches.items()}
        return _exchange_batch(command['frames'], devices, gap_s)

    board, data, poll, sync_offset = command
    device = devices[board]
    if sync_offset is not None:
        # 按进程内实际写入时刻换算板时钟，保持原 SYNC 偏置及 CRC。
        data = bytearray(data)
        struct.pack_into('<I', data, 24, round(time.monotonic_ns() / 1000 + sync_offset) & 0xffffffff)
        struct.pack_into('<I', data, 92, zlib.crc32(memoryview(data)[:92]) & 0xffffffff)
        payload = list(data)
        start = time.monotonic_ns()
        first = bytes(device.xfer2(payload))
    else:
        start = time.monotonic_ns()
        first = bytes(device.xfer2(list(data)))
    end = time.monotonic_ns()
    if poll is not None:
        time.sleep(gap_s)
        answer = bytes(device.xfer2(list(poll)))
        finish = time.monotonic_ns()
    else:
        answer, finish = first, end
    time.sleep(gap_s)
    return answer, start, end, finish


def _emergency_writes(devices, operation, token, gap_s, reply):
    if type(operation) is not int or operation not in (ESTOP, FAULT_HOLD):
        raise PermissionError('Emergency SPI permits only ESTOP or FAULT_HOLD')
    for board in IDS:
        payload = frame(operation, board, seq=0xf0000000 | (token & 0x0fffffff)).pack()
        try:
            # 只发送一帧，丢弃全双工读到的旧回复。另一路 ioctl 错误不跳过本板。
            devices[board].xfer2(list(payload))
        except OSError as error:
            result = dict(attempted=True, write_returned=False, error=ascii(error)[:256])
        else:
            result = dict(attempted=True, write_returned=True, error=None)
        try:
            reply.send((token, board, result))
        except (OSError, EOFError):
            # 调用方已离开时仍尝试向下一板发送保护。
            pass
        time.sleep(gap_s)


def _worker(connection,emergency_reply,speed,gap_us):
    devices={};lock=None;pool=None
    # 父进程捕获 Ctrl+C 并发 STOP，避免前台进程组同时中断独占 SPI 工作进程。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    gc.disable() # No cyclic objects in flat SPI loop; avoids 0.5-1 ms GC pauses during SYNC timestamping.
    # SYNC bias in live.py is calibrated for the default-scheduled worker; FIFO here shifts it (fault 13).
    if os.environ.get('LZC2_SPI_RT')=='1':realtime(3,80)
    try:
        import spidev
        lock=claim_devices()
        for board,bus in ((0xa1,0),(0xb1,1)):
            d=spidev.SpiDev();d.open(bus,0);d.mode=0;d.bits_per_word=8;d.max_speed_hz=speed;devices[board]=d
        pool=ThreadPoolExecutor(max_workers=2)
        time.sleep(.08) # allow slave partial-frame recovery before handshake
        connection.send(('ready',None))
        gap_s=gap_us/1e6
        restricted=False
        while True:
            command=connection.recv()
            if command is None:break
            if isinstance(command,dict) and 'emergency' in command:
                restricted=True
                token,operation=command['emergency']
                _emergency_writes(devices,operation,token,gap_s,emergency_reply)
                continue
            if restricted:
                connection.send(('error','SPI worker restricted to emergency requests'))
                continue
            try:
                result=_exchange(command,devices,gap_s,pool)
            except OSError as exc:
                # 普通 ioctl 失败后保留当前独占工作进程，只允许向两板发保护。
                restricted=True
                connection.send(('error',repr(exc)))
            else:
                connection.send(('ok',result))
    except Exception as exc:
        try:connection.send(('error',repr(exc)))
        except Exception:pass
    finally:
        if pool is not None:pool.shutdown(wait=False)
        for d in devices.values():d.close()
        if lock:lock.close()
        connection.close()
        emergency_reply.close()

class SpiProcess:
    def __init__(self,*,speed_hz=10_000_000,gap_us=80,timeout=.050):
        if not 100_000<=speed_hz<=10_000_000 or not 50<=gap_us<=1000:raise ValueError('SPI configuration')
        ctx=mp.get_context('spawn');self.parent,child=ctx.Pipe();self.timeout=timeout
        self.emergency_rx,emergency_tx=ctx.Pipe(duplex=False)
        self.process=ctx.Process(target=_worker,args=(child,emergency_tx,speed_hz,gap_us),daemon=True)
        self.failed=False;self.emergency_token=0
        self.process.start();child.close();emergency_tx.close()
        if not self.parent.poll(6):self.close();raise TimeoutError('SPI worker startup')
        status,value=self.parent.recv()
        if status!='ready':self.close();raise RuntimeError(value)

    def transfer(self,board,data,poll=None,*,sync_offset=None):
        if self.failed:raise RuntimeError('SPI transport fault latched; explicit restart required')
        try:
            self.parent.send((board,data,poll,sync_offset))
            if not self.parent.poll(self.timeout):raise TimeoutError('SPI ioctl/worker deadline')
            status,value=self.parent.recv()
            if status!='ok':raise OSError(value)
            return value
        except (Exception,KeyboardInterrupt):
            self.failed=True
            raise

    def rpc(self,f,*,sync_offset=None):
        poll=frame(6,f.board,session=f.session,seq=f.seq).pack()
        raw,start,rx_end,finish=self.transfer(f.board,f.pack(),poll,sync_offset=sync_offset)
        return self._decode(f,raw,start,rx_end,finish)

    def _decode(self,f,raw,start,rx_end,finish):
        answer=Frame.unpack(raw)
        if answer.flags!=LIVE or answer.board!=f.board or answer.seq!=f.seq:
            self.failed=True;raise RuntimeError('SPI pipeline correlation failed')
        return answer,dict(host_tx_us=start/1000,host_rx_us=finish/1000,
                           host_rx_end_us=rx_end/1000,
                           spi_rtt_ms=(finish-start)/1e6,first_transfer_ms=(rx_end-start)/1e6)

    def rpc_many(self,frames):
        frames=tuple(frames)
        if not frames or len(frames)>6 or len({f.board for f in frames})!=1:raise ValueError('one-board batch of 1..6 frames required')
        if self.failed:raise RuntimeError('SPI fault latched')
        try:
            self.parent.send({'frames':[(f.board,f.pack()) for f in frames]})
            if not self.parent.poll(self.timeout):raise TimeoutError('SPI batch deadline')
            status,values=self.parent.recv()
            if status!='ok':raise OSError(values)
            if len(values)!=len(frames):raise RuntimeError('incomplete SPI batch')
            return [self._decode(f,*value) for f,value in zip(frames,values)]
        except (Exception,KeyboardInterrupt):
            self.failed=True;raise

    def rpc_parallel(self,batches):
        norm={b:tuple(fs) for b,fs in batches.items() if fs}
        if not norm:raise ValueError('at least one board batch required')
        for b,fs in norm.items():
            if not 1<=len(fs)<=6 or any(f.board!=b for f in fs):
                raise ValueError('one-board batch of 1..6 frames required')
        if self.failed:raise RuntimeError('SPI fault latched')
        try:
            self.parent.send({'parallel':{b:[(f.board,f.pack()) for f in fs] for b,fs in norm.items()}})
            if not self.parent.poll(self.timeout):raise TimeoutError('SPI parallel batch deadline')
            status,values=self.parent.recv()
            if status!='ok':raise OSError(values)
            out={}
            for b,fs in norm.items():
                bvals=values[b]
                if len(bvals)!=len(fs):raise RuntimeError('incomplete SPI batch')
                out[b]=[self._decode(f,*value) for f,value in zip(fs,bvals)]
            return out
        except (Exception,KeyboardInterrupt):
            self.failed=True;raise

    def emergency_request(self, operation: int) -> dict:
        """在当前工作进程中各写一帧保护请求，返回主机写入尝试的结果。"""
        if type(operation) is not int or operation not in (ESTOP, FAULT_HOLD):
            raise PermissionError('Emergency SPI permits only ESTOP or FAULT_HOLD')
        self.failed = True
        self.emergency_token += 1
        token = self.emergency_token
        deadline = time.monotonic() + self.timeout
        results = {}
        try:
            self.parent.send({'emergency': (token, operation)})
            remaining = deadline - time.monotonic()
            # 单独返回管道隔离受 Ctrl+C 打断的正常接收，令牌区分延迟的保护回复。
            while remaining > 0 and self.emergency_rx.poll(remaining):
                received_token, board, result = self.emergency_rx.recv()
                if received_token == token:
                    results[board] = result
                    if len(results) == len(IDS):
                        return results
                remaining = deadline - time.monotonic()
        except (OSError, EOFError) as error:
            result_error = f'Emergency SPI submission unconfirmed: {error}'
        else:
            result_error = 'Emergency SPI submission unconfirmed: no worker result before deadline'
        for board in IDS.keys() - results.keys():
            results[board] = dict(attempted=None, write_returned=None, error=result_error)
        return results

    def close(self):
        try:self.parent.send(None)
        except (OSError,EOFError):pass
        self.process.join(.1)
        if self.process.is_alive():self.process.terminate();self.process.join(.2)
        self.parent.close()
        self.emergency_rx.close()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
