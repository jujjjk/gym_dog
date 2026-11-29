"""Exclusive SPI process with bounded caller waits. No retries of mutations.

The ioctl is owned by a disposable child: a blocked kernel cannot stall the
control thread. MCU and motor watchdogs remain necessary if the child hangs.
"""
import multiprocessing as mp
import os
import time
from .protocol import Frame
from .live_protocol import frame,LIVE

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

def _worker(connection,speed,gap_us):
    devices={};lock=None
    try:
        import spidev
        lock=claim_devices()
        for board,bus in ((0xa1,0),(0xb1,1)):
            d=spidev.SpiDev();d.open(bus,0);d.mode=0;d.bits_per_word=8;d.max_speed_hz=speed;devices[board]=d
        time.sleep(.08) # allow slave partial-frame recovery before handshake
        connection.send(('ready',None))
        while True:
            command=connection.recv()
            if command is None:break
            if isinstance(command,dict):
                frames=command['frames'];previous=None;answers=[]
                for board,data in frames:
                    start=time.monotonic_ns();answer=bytes(devices[board].xfer2(list(data)));end=time.monotonic_ns()
                    if previous is not None:answers.append((answer,*previous,end))
                    previous=(start,end)
                    time.sleep(gap_us/1e6)
                board,data=frames[-1];f=Frame.unpack(data)
                answer=bytes(devices[board].xfer2(list(frame(6,board,session=f.session,seq=f.seq).pack())))
                answers.append((answer,*previous,time.monotonic_ns()))
                time.sleep(gap_us/1e6);connection.send(('ok',answers));continue
            board,data,poll,sync_offset=command;d=devices[board]
            if sync_offset is not None:
                from dataclasses import replace
                data=replace(Frame.unpack(data),apply_us=round(time.monotonic_ns()/1000+sync_offset)&0xffffffff).pack()
            start=time.monotonic_ns();first=bytes(d.xfer2(list(data)));end=time.monotonic_ns()
            if poll is not None:
                time.sleep(gap_us/1e6)
                answer=bytes(d.xfer2(list(poll)));finish=time.monotonic_ns()
            else:answer=first;finish=end
            time.sleep(gap_us/1e6) # slave owns both buffers until it re-arms
            connection.send(('ok',(answer,start,end,finish)))
    except Exception as exc:
        try:connection.send(('error',repr(exc)))
        except Exception:pass
    finally:
        for d in devices.values():d.close()
        if lock:lock.close()
        connection.close()

class SpiProcess:
    def __init__(self,*,speed_hz=10_000_000,gap_us=80,timeout=.015):
        if not 100_000<=speed_hz<=10_000_000 or not 50<=gap_us<=1000:raise ValueError('SPI configuration')
        ctx=mp.get_context('spawn');self.parent,child=ctx.Pipe();self.timeout=timeout
        self.process=ctx.Process(target=_worker,args=(child,speed_hz,gap_us),daemon=True)
        self.failed=False;self.process.start();child.close()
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
        except Exception:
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
        except Exception:
            self.failed=True;raise

    def close(self):
        try:self.parent.send(None)
        except (OSError,EOFError):pass
        self.process.join(.1)
        if self.process.is_alive():self.process.terminate();self.process.join(.2)
        self.parent.close()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
