"""Real-device coordinator, one pending action, fresh feedback before every action."""
import math
import struct
import time
from .protocol import Op,State,IDS,motion_payload
from .live_protocol import (frame,live_prepare,decode_status,decode_motor,decode_diag,
                            SYNC,ARM,CONFIG,MOTOR,DIAG,PARAM,ESTOP,REPORTS,REPHASE,LIVE_CAPS)
from .timing import ClockMapper,Unwrap32
from .observation import Observations

def now_us():return time.monotonic_ns()/1000

# Matches updated firmware watchdog_us = 4*20 ms + 25 ms = 105 ms (closed_loop.c):
# host may skip up to 3 consecutive ticks (boards hold the last target in CL_HOLD)
# and recover cleanly on the next tick (+80 ms < 105 ms).
MAX_SKIPPED_CYCLES=3

def unwrap_near(tick,reference):
    return reference+((tick-int(reference)+2**31)%2**32-2**31)

class LiveCoordinator:
    def __init__(self,transport,*,clock=now_us):
        self.transport=transport;self.now=clock;self.session=time.time_ns()
        self.mappers={b:ClockMapper(drift_ppm=500.,max_error_us=1800.,ttl_us=1_000_000) for b in IDS}
        self.unwrap={b:Unwrap32() for b in IDS};self.boot={};self.clocks={}
        self.statuses={};self.diags={};self.latest={};self.rpc_seq=1000000;self.action_seq=0
        self.pending=None;self.fault=None;self.uncertain=False;self.masks={b:0 for b in IDS}
        self.histories=Observations([str(i) for ids in IDS.values() for i in ids],
                                    max_age_ns=200_000_000,max_gap_ns=150_000_000,
                                    max_uncertainty_ns=2_500_000)
        self.histories.reset(self.session);self.last_counts={};self.last_stamps_ns={};self.metrics=[]
        self.board_epochs={};self.confirmed_seq=0
        self.last_cycle=0  # last cycle whose PREPARE both boards accepted

    def _rpc(self,op,board,*,allow_fault=False,sync_offset=None,**kw):
        if 'seq' not in kw:self.rpc_seq=(self.rpc_seq+1)&0xffffffff;kw['seq']=self.rpc_seq
        kw.setdefault('session',self.session if board in self.statuses and self.statuses[board]['session'] else 0)
        f=frame(op,board,**kw)
        answer,timing=self.transport.rpc(f,sync_offset=sync_offset)
        return self._accept(f,answer,timing,allow_fault)

    def _accept(self,f,answer,timing,allow_fault=False):
        board,op=f.board,f.op
        if answer.session not in (0,f.session):raise RuntimeError('foreign session; explicit stop/recovery needed')
        if answer.op==0x86:
            s=decode_status(answer)
            if s['capabilities']&LIVE_CAPS!=LIVE_CAPS:raise RuntimeError('matching guarded bench firmware required')
            if board in self.boot and s['boot']!=self.boot[board]:raise RuntimeError('MCU reboot; action outcome unknown')
            if not s['boot']:raise RuntimeError('MCU RNG/boot nonce unavailable')
            self.boot[board]=s['boot'];self.statuses[board]=s
            if not allow_fault and (s['fault'] or s['state']==State.FAULT):raise RuntimeError(f'MCU {board:x} fault {s["fault"]}')
        elif answer.op != (op|0x80):raise RuntimeError('wrong pipeline reply type')
        if board in self.boot:
            rx=self.unwrap[board].update(answer.apply_us,self.boot[board])
            tx=unwrap_near(answer.deadline_us,rx)
            rx_end=timing.get('host_rx_end_us')
            if rx_end is not None and timing['host_tx_us']<=rx_end<=timing['host_rx_us']:
                if tx<rx or tx-rx>timing['host_rx_us']-timing['host_tx_us']+1.:
                    self.mappers[board].samples.clear()
                    raise ValueError('invalid clock exchange')
                self.mappers[board].observe(timing['host_tx_us'],rx,rx,rx_end,self.boot[board])
            else:
                self.mappers[board].observe(timing['host_tx_us'],rx,tx,timing['host_rx_us'],self.boot[board])
        self.metrics.append(dict(board=board,op=op,**timing))
        if len(self.metrics)>128:self.metrics=self.metrics[-128:]
        return answer

    def _many(self,frames,allow_fault=False):
        exchange=getattr(self.transport,'rpc_many',None)
        replies=exchange(frames) if exchange else [self.transport.rpc(f) for f in frames]
        return [self._accept(f,a,t,allow_fault) for f,(a,t) in zip(frames,replies)]

    def _many_parallel(self,batches,allow_fault=False):
        exchange=getattr(self.transport,'rpc_parallel',None)
        if exchange is not None and len(batches)>1:
            raw=exchange(batches)
            return {b:[self._accept(f,a,t,allow_fault) for f,(a,t) in zip(fs,raw[b])]
                    for b,fs in batches.items()}
        return {b:self._many(fs,allow_fault) for b,fs in batches.items()}

    def _query(self,op,b,**kw):
        self.rpc_seq=(self.rpc_seq+1)&0xffffffff
        return frame(op,b,seq=self.rpc_seq,session=self.statuses[b]['session'],**kw)

    def connect(self,*,reports=True):
        # No auto recovery of a previous live session: require explicit operator stop.
        for _ in range(6):
            for b in IDS:
                self._rpc(Op.HELLO,b,session=0)
                if self.statuses[b]['state']!=State.DISARMED:raise RuntimeError('MCU is not DISARMED; run explicit recover')
        if len({bool(s['capabilities'] & 0x100) for s in self.statuses.values()}) != 1:
            raise RuntimeError('A/B fault protection firmware mismatch; flash both boards')
        self.sync(repeats=4)
        if reports:
            for b in IDS:self._rpc(REPORTS,b,session=0)

    def refresh_clocks(self):
        for b in IDS:
            clock=self.mappers[b].estimate(self.now());self.clocks[b]=clock
            if math.ceil(clock.uncertainty(self.now()))>1800:
                raise RuntimeError('clock bound >1800 us; no motion allowed')

    def sync(self,repeats=1,*,skip_status=False):
        for _ in range(repeats):
            for b in IDS:
                if not skip_status:
                    self._rpc(Op.STATUS,b)
                clock=self.mappers[b].estimate(self.now());self.clocks[b]=clock
                error=math.ceil(clock.uncertainty(self.now()))
                if error>1800:raise RuntimeError('clock bound >1800 us; no motion allowed')
                bias=min(355.0,clock.error_us+212.0) if clock.error_us>20 else 0.0
                self._rpc(SYNC,b,payload=struct.pack('<QI',self.boot[b],min(error,1000)),sync_offset=clock.offset_us+bias)
                self.clocks[b]=self.mappers[b].estimate(self.now())

    def to_host(self,b,tick):
        c=self.clocks[b];reference=self.unwrap[b].value
        return unwrap_near(tick,reference)-c.offset_us

    def _ingest_board_motors(self,b,replies):
        ids=IDS[b]
        for motor,f in zip(ids,replies):
            s=decode_motor(f)
            if s['id']!=motor:raise RuntimeError('feedback motor mapping mismatch')
            c=self.clocks[b];now=self.now();error=c.uncertainty(now)
            stamp=self.to_host(b,s['stamp_us'])
            if 0<stamp-now<=max(error,2000.0):stamp=now
            s['host_stamp_us']=stamp
            age_ms=(now-stamp)/1000.0
            s['feedback_age_ms']=age_ms
            if not s['valid'] or s['fault'] or not 0<=now-stamp<=150000:
                self.latest[motor]=s
                raise RuntimeError(
                    f'motor 0x{motor:02X}: invalid/stale feedback '
                    f'(valid={s["valid"]}, fault=0x{s["fault"]:04X}, mode={s["mode"]}, '
                    f'age_ms={age_ms:+.1f}, cnt={s["count"]}, q={s["q"]:+.4f}, '
                    f'dq={s["dq"]:+.3f}, tau={s["torque"]:+.3f}, temp={s["temperature"]:.1f}C)'
                )
            if not all(math.isfinite(s[k]) for k in ('q','dq','torque')):raise RuntimeError('nonfinite feedback')
            if s['count']!=self.last_counts.get(motor):
                stamp_ns=round(stamp*1000)
                prev_ns=self.last_stamps_ns.get(motor)
                if prev_ns is not None and stamp_ns<=prev_ns:
                    stamp_ns=prev_ns+1
                self.histories.append(str(motor),stamp_ns,(s['q'],s['dq']),session=self.session,
                                      uncertainty_ns=round(error*1000))
                self.last_counts[motor]=s['count'];self.last_stamps_ns[motor]=stamp_ns
            self.latest[motor]=s

    def _sample_board(self,b):
        replies=self._many([self._query(MOTOR,b,part=slot) for slot in range(6)])
        self._ingest_board_motors(b,replies)

    def sample(self):
        batches={b:[self._query(MOTOR,b,part=slot) for slot in range(6)] for b in IDS}
        by_board=self._many_parallel(batches)
        for b in IDS:
            self._ingest_board_motors(b,by_board[b])
        return self.latest

    def observation(self,imu=None):
        # Bracketed receive-time interpolation, never future extrapolation.
        stamps=[s['host_stamp_us'] for s in self.latest.values()]
        if len(stamps)!=12:raise RuntimeError('all 12 feedback channels required')
        reference=min(stamps)
        imu_data=None
        if imu is not None:
            imu_data=imu.at(reference,self.now())
            reference=min(reference,imu_data['reference_us'])
            imu_data=imu.at(reference,self.now())
        ref_ns=round(reference*1000)
        if self.last_stamps_ns:ref_ns=min(ref_ns,min(self.last_stamps_ns.values()))
        aligned=self.histories.at(ref_ns,round(self.now()*1000))
        aligned['imu']=imu_data
        return aligned

    def open(self):
        # Refresh fresh clock samples right after pre-ARM warmup (which can take several seconds).
        for b in IDS: self.mappers[b].samples.clear()
        for _ in range(4):
            for b in IDS: self._rpc(Op.HELLO,b,session=0)
        self.sync();first=self.now()+80000
        for b in IDS:
            self._rpc(Op.OPEN,b,session=self.session,cycle=1,apply_us=self.clocks[b].board_time(first),
                      payload=struct.pack('<Q',self.boot[b]))

    def configure(self,masks,*,torque_limit_nm=17.0):
        self.masks=dict(masks);last_sync=0.0
        tq_raw=struct.unpack('<I',struct.pack('<f',float(torque_limit_nm)))[0]
        for b in IDS:
            for i in range(6):
                if not masks[b]&(1<<i):continue
                for stage in range(5):
                    if self.now()-last_sync>40000:
                        self.sync(skip_status=True);last_sync=self.now()
                    val=tq_raw if stage==2 else 0
                    self._rpc(CONFIG,b,payload=struct.pack('<BBHI',i,stage,0,val))
                    if stage==0:time.sleep(.012)
                    if stage in (1,2,3):
                        index={1:0x7005,2:0x700b,3:0x7028}[stage]
                        expected={1:0,2:tq_raw,3:0 if self.statuses[b]['capabilities'] & 0x100 else 2000}[stage]
                        self._rpc(PARAM,b,payload=struct.pack('<BBHI',i,0,index,0))
                        expiry=self.now()+50000
                        while True:
                            time.sleep(.002)
                            s=decode_motor(self._rpc(MOTOR,b,part=i))
                            value=s['param_raw']&255 if stage==1 else s['param_raw']
                            if s['param_index']==index and value==expected:break
                            if self.now()>expiry:raise RuntimeError('mode/torque/watchdog readback missing')
        self.sync(skip_status=True)

    def arm(self,*,authorized=False):
        if not authorized:raise PermissionError('explicit unloaded motion authorization required')
        self.sync(skip_status=True);self.sample()
        try:
            # Arm both boards back-to-back (~3.2 ms total) with first tick 55 ms ahead
            # (inside MCU's 80 ms post-ARM mode==2 check and leaves ~51 ms for pre-cycle-1 sampling).
            first=self.now()+55000
            for b in IDS:
                self.board_epochs[b]=self.clocks[b].board_time(first)
                self._rpc(REPHASE,b,apply_us=self.board_epochs[b])
                self._rpc(ARM,b,payload=struct.pack('<HBB',self.masks[b],0xa5,0x5a))
        except BaseException:
            self.protect('partial ARM or interrupted authorization');raise
        self.epoch=first-20000;self.last_cycle=0
        return first

    def submit(self,targets,*,cycle,apply_us,deadline_us,drop_commit_board=None,kp=3.,kd=.15):
        if self.fault or self.pending is not None:raise RuntimeError('fault or unresolved action')
        if self.now()>=deadline_us:raise TimeoutError('missed prepare budget')
        self.action_seq=(self.action_seq+1)&0xffffffff;seq=self.action_seq;self.pending=seq
        prepared={}
        try:
            # Cycles skipped by the host left the boards in HOLD; each missing tick
            # advanced the MCU next_tick by exactly one period.
            gap=cycle-self.last_cycle
            if cycle==1:
                if self.last_cycle:raise RuntimeError('cycle 1 after an earlier cycle')
            elif not 1<=gap<=MAX_SKIPPED_CYCLES+1:
                raise RuntimeError(f'cycle gap {gap} exceeds {MAX_SKIPPED_CYCLES} skipped ticks')
            plan={}
            for b,ids in IDS.items():
                c=self.clocks[b]
                if c.uncertainty(apply_us)>2500:raise RuntimeError('target clock error >2500 us')
                # First tick was agreed during ARM. Later ticks must be explicitly
                # acknowledged by MCU REPHASE before PREPARE. MCU limits corrections
                # to 50 us and rejects moving any prepared/committed action.
                if cycle==1:
                    board_apply=self.board_epochs[b];need_rephase=False
                else:
                    target_apply=c.board_time(apply_us)
                    expected=(self.board_epochs[b]+20000*gap)&0xffffffff
                    delta=((target_apply-expected+2**31)%2**32)-2**31
                    # Only emit REPHASE when drift >30 us AND plenty of margin (>9 ms) remains
                    # above the MCU's 6 ms REPHASE guard (checked right before each board's RPC).
                    # MCU accepts REPHASE only in ACTIVE (not HOLD), so never right after a skip.
                    if gap==1 and abs(delta)>30 and (apply_us-self.now())>9000:
                        delta=max(-45,min(45,delta))
                        board_apply=(expected+delta)&0xffffffff
                        need_rephase=True
                    else:
                        board_apply=expected
                        need_rephase=False
                phase_error=abs(self.to_host(b,board_apply)-apply_us)
                if phase_error+c.uncertainty(apply_us)>10000:raise RuntimeError('armed phase drift exceeds budget; stop and re-arm')
                if need_rephase:
                    if (apply_us-self.now())>9000:
                        self._rpc(REPHASE,b,cycle=cycle,apply_us=board_apply)
                    else:
                        board_apply=expected
                board_deadline=(board_apply-round(apply_us-deadline_us))&0xffffffff
                payload=motion_payload(b,[(i,0.,targets[i],0.,kp,kd) for i in ids])
                frames=live_prepare(b,self.session,seq,cycle,board_apply,board_deadline,payload)
                plan[b]=(board_apply,frames)
            if self.now()>=deadline_us:raise TimeoutError('prepare late')
            prep_replies=self._many_parallel({b:frames for b,(_,frames) in plan.items()})
            for b,(board_apply,frames) in plan.items():
                for f,answer in zip(frames,prep_replies[b]):
                    s=decode_status(answer)
                    if s['fault'] or s['boot']!=self.boot[b] or s['session']!=self.session:raise RuntimeError('prepare rejected')
                if s['state']!=State.PREPARED or s['prepared']!=seq or s['digest']!=f.digest:raise RuntimeError('PREPARE mismatch')
                prepared[b]=f
                self.board_epochs[b]=board_apply
            self.last_cycle=cycle
            self.uncertain=True
            commit_batches={}
            for b,f in prepared.items():
                if b==drop_commit_board:continue # explicit fault-injection mode only
                commit_batches[b]=[frame(Op.COMMIT,b,session=self.session,seq=seq,cycle=cycle,
                                         apply_us=f.apply_us,deadline_us=f.deadline_us,digest=f.digest)]
            if commit_batches:
                if self.now()>=deadline_us:raise TimeoutError('commit late')
                commit_replies=self._many_parallel(commit_batches)
                for b,replies in commit_replies.items():
                    s=decode_status(replies[0])
                    if s['committed']!=seq or s['state']!=State.COMMITTED:raise RuntimeError('COMMIT mismatch')
            return seq
        except Exception as exc:
            self.protect(str(exc));raise

    def confirm(self):
        if self.pending is None:raise RuntimeError('no pending action')
        try:
            pending_boards=set(IDS)
            expiry=self.now()+5000
            while pending_boards:
                batches={b:[self._query(Op.STATUS,b)] for b in pending_boards}
                replies=self._many_parallel(batches)
                for b,ans in replies.items():
                    s=decode_status(ans[0])
                    ok=(s['dispatched']==self.pending and s['enqueue_mask']==self.masks[b]
                        and s['tx_mask']==self.masks[b] and s['state']==State.ACTIVE)
                    if ok:
                        pending_boards.remove(b)
                    elif s['fault'] or s['state'] not in (State.COMMITTED,State.ACTIVE) or self.now()>=expiry:
                        raise RuntimeError('dual dispatch/TX evidence incomplete')
                if pending_boards:
                    time.sleep(.0002)
            self.confirmed_seq=self.pending;self.pending=None;self.uncertain=False
        except Exception as exc:self.protect(str(exc));raise

    def protect(self,reason):
        self.fault=reason
        for b in IDS:
            # New firmware separates fault HOLD from operator torque release.
            try:self._rpc(18 if self.statuses[b]['capabilities'] & 0x100 else ESTOP,b,allow_fault=True)
            except Exception:pass # Absence of reply is not evidence of stopping.

    def stop_and_verify(self,timeout_us=250000):
        """Best-effort stop followed by fresh stopped feedback; never a fake ACK."""
        self.fault='operator stop'
        request_errors = {}
        for b in IDS:
            try:
                self._rpc(ESTOP, b, allow_fault=True)
            except Exception as error:
                request_errors[b] = str(error)
        verified = set()
        query_errors = {}
        expiry=self.now()+timeout_us
        while self.now()<expiry:
            query_errors.clear()
            for b in IDS:
                if b in verified:
                    continue
                try:
                    diag = decode_diag(self._rpc(DIAG, b, allow_fault=True))
                    self.diags[b] = diag
                    if not diag['armed_mask']:
                        # 重新读取状态，排除重启导致 armed_mask 清零的情况。
                        self._rpc(Op.STATUS, b, allow_fault=True)
                        verified.add(b)
                except Exception as error:
                    query_errors[b] = str(error)
            if verified == set(IDS):
                return {'stopped_feedback_confirmed': True, 'diagnostics': self.diags,
                        'stop_request_errors': request_errors}
            # 两板均无可读状态时交回调用方执行链路应急，不延后到轮询超时。
            if query_errors.keys() == IDS.keys():
                break
            time.sleep(.005)
        missing = ', '.join(f'{board:#x}' for board in IDS if board not in verified)
        raise RuntimeError(f'Stop feedback unconfirmed for {missing}; request errors: {request_errors}; '
                           f'query errors: {query_errors}; use external power cut')

    def inject_expired(self,targets,cycle,apply_us):
        """Transmit a valid-CRC expired PREPARE to the MCU, never just a host rejection."""
        b=next(iter(IDS));c=self.clocks[b]
        self.action_seq=(self.action_seq+1)&0xffffffff
        board_apply=(self.board_epochs[b]+(cycle-1)*20000)&0xffffffff
        payload=motion_payload(b,[(i,0.,targets[i],0.,3.,.15) for i in IDS[b]])
        f=live_prepare(b,self.session,self.action_seq,cycle,board_apply,
                       (c.board_time(self.now())-1000)&0xffffffff,payload)[0]
        answer,_=self.transport.rpc(f);s=decode_status(answer);self.statuses[b]=s
        if s['state']!=State.FAULT or s['fault']!=4:raise RuntimeError('MCU did not reject expired action')
        return {'board':b,'fault':s['fault'],'action_seq':self.action_seq,'expired_rejected':True}

    def recover(self):
        sessions = {}
        for b in IDS:
            f,_=self.transport.rpc(frame(Op.HELLO,b));s=decode_status(f)
            self.boot[b]=s['boot'];self.statuses[b]=s;sessions[b]=s['session']
            self._rpc(ESTOP,b,session=s['session'],allow_fault=True)
        for _ in range(10):
            time.sleep(.08)
            all_disarmed = True
            for b in IDS:
                f,_=self.transport.rpc(frame(Op.DISARM,b,session=sessions[b]))
                s=decode_status(f);self.statuses[b]=s
                if s['state']!=State.DISARMED:
                    all_disarmed = False
            if all_disarmed:
                return
        for b in IDS:
            s=decode_status(self._rpc(Op.HELLO,b,session=0,allow_fault=True))
            if s['state']!=State.DISARMED:raise RuntimeError('stop not confirmed; use external emergency stop')
