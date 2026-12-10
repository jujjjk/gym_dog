"""Real-mode core/protocol tests with no SPI or motor access."""
import ctypes as C
import json,struct
from dataclasses import replace
import pytest
from closed_loop.native import NativeBoard
from closed_loop.protocol import Op,State,IDS,motion_payload
from closed_loop.live_protocol import frame,live_prepare,decode_status,decode_motor,decode_diag
from closed_loop.bench import parser,authorization,next_targets,MOTORS
from closed_loop.live import unwrap_near

def board(library,mask=1,arm=True):
    b=NativeBoard(library,0xa1,123)
    b.lib.cl_live_mode.argtypes=[C.c_void_p];b.lib.cl_live_mode(b.context)
    b.lib.cl_live_arm.argtypes=[C.c_void_p,C.c_uint16,C.POINTER(C.c_float)]
    b.health(0)
    assert b.receive(frame(Op.OPEN,b.board,session=1,cycle=1,apply_us=20000,payload=struct.pack('<Q',123)).pack(),0)==0
    if arm:assert b.lib.cl_live_arm(b.context,mask,(C.c_float*6)(*([0]*6)))==0
    return b

def stage(b,q=.02,kp=3.,v=0.,tq=0.,kd=.15):
    p=motion_payload(b.board,[(i,tq,q,v,kp,kd) for i in IDS[b.board]])
    fs=live_prepare(b.board,1,1,1,20000,19000,p)
    errors=[b.receive(f.pack(),1000) for f in fs]
    return fs,errors

def tick(b,t):
    b._tick_entries=0;b.lib.cl_tick(b.context,t,b._callback,None)
    return decode_status(b.snapshot(t))

def test_live_requires_arm_and_no_immediate_dispatch(library):
    b=board(library,arm=False);_,errors=stage(b)
    assert any(errors) and not b.queued
    b=board(library);fs,errors=stage(b);assert not any(errors) and not b.queued
    f=replace(fs[0],op=Op.COMMIT,part=0,parts=0,payload=b'')
    assert b.receive(f.pack(),1000)==0 and not b.queued
    assert tick(b,19999)['dispatched']==0
    s=tick(b,20000)
    assert s['dispatched']==1 and s['enqueue_mask']==1 and s['tx_mask']==0 and len(b.queued)==1

@pytest.mark.parametrize('kw',[{'q':2.5},{'kp':40.0},{'v':8.0},{'tq':5.0},{'kd':2.0}])
def test_live_firmware_accepts_full_policy_range(library,kw):
    b=board(library);fs,errors=stage(b,**kw)
    assert not any(errors)
    assert b.receive(replace(fs[0],op=Op.COMMIT,part=0,parts=0,payload=b'').pack(),1000)==0
    s=tick(b,20000)
    assert s['dispatched']==1 and s['state']==State.ACTIVE and len(b.queued)==1

def test_mask_zero_never_queues_and_live_flags_do_not_downgrade(library):
    b=board(library,mask=0);fs,e=stage(b);assert not any(e)
    b.receive(replace(fs[0],op=Op.COMMIT,part=0,parts=0,payload=b'').pack(),1000)
    s=tick(b,20000);assert s['dispatched']==1 and s['enqueue_mask']==0 and not b.queued
    assert b.receive(replace(fs[0],flags=1).pack(),21000)!=0

def test_live_motor_and_diagnostic_layouts():
    p=struct.pack('<BBBBIIffffIIIIIHH',17,1,0,2,5,1000,.2,.3,.4,25.,900,950,4,500,2000,0x7028,1)
    s=decode_motor(frame(0x8b,0xa1,payload=p))
    assert s['id']==17 and s['param_index']==0x7028 and s['action_seq']==4 and s['q']==pytest.approx(.2)
    d=decode_diag(frame(0x8c,0xa1,payload=struct.pack('<8IHH4I',*range(14))))
    assert d['watchdogs']==5 and d['armed_mask']==8 and d['missed']==13
    with pytest.raises(ValueError):decode_motor(replace(frame(0x8b,0xa1,payload=p),flags=1))

def test_default_and_explicit_authorization(tmp_path):
    a=parser().parse_args([]);assert a.mode=='state' and not authorization(a)
    a=parser().parse_args(['--mode','step'])
    with pytest.raises(PermissionError):authorization(a)
    a.enable_motion=True
    with pytest.raises(PermissionError):authorization(a)
    path=tmp_path/'qualification.json';a.qualification=str(path)
    q=dict(unloaded=True,external_estop_verified=True,type4_stop_verified=True,motor_timeout_verified=True,
           spi_recovery_verified=True,operator='fixture',date='test')
    path.write_text(json.dumps(q));assert authorization(a)
    a.motors=[0x11,0x31]
    with pytest.raises(PermissionError):authorization(a)
    q.update(mechanically_independent_motors=True,common_power_cut_verified=True)
    path.write_text(json.dumps(q));assert authorization(a)

def test_closed_loop_next_frame_depends_on_actual_q():
    centers={i:0. for i in MOTORS};previous=dict(centers)
    a={'values':{str(i):(0.,0.) for i in MOTORS}}
    b={'values':{str(i):(.01,0.) for i in MOTORS}}
    x=next_targets('closed-loop',a,centers,[17],0.,previous)
    y=next_targets('closed-loop',b,centers,[17],0.,previous)
    assert x[17]!=y[17] and abs(y[17]-previous[17])<=.003
    assert all(y[i]==0 for i in MOTORS if i!=17)

def test_timestamp_wrap_mapping_is_not_wall_clock():
    assert unwrap_near(10,2**32-10)==2**32+10
    assert unwrap_near(2**32-20,2**32+10)==2**32-20

def test_real_live_adapter_hal_double(firmware,tmp_path):
    import os,shutil,subprocess
    from pathlib import Path
    cc=shutil.which('gcc') or 'C:/msys64/mingw64/bin/gcc.exe'
    exe=tmp_path/('adapter.exe' if os.name=='nt' else 'adapter')
    env=dict(os.environ);env['PATH']=str(Path(cc).parent)+os.pathsep+env.get('PATH','')
    subprocess.run([cc,'-std=c99','-O2','-Wall','-Wextra','-Werror','-Wno-unused-function','-Wno-unused-variable',
                    '-I'+str(firmware/'Core/Inc'),'-I'+str(firmware/'tests'),
                    str(firmware/'tests/live_adapter_test.c'),str(firmware/'Core/Src/closed_loop.c'),'-o',str(exe)],
                   check=True,capture_output=True,text=True,env=env,timeout=30)
    result=subprocess.run([str(exe)],check=True,capture_output=True,text=True,env=env,timeout=10)
    assert 'passed (HAL double)' in result.stdout

def test_initial_qualification_is_single_motor_and_bounded(tmp_path):
    path=tmp_path/'qualification.json';path.write_text(json.dumps(dict(unloaded=True,external_estop_verified=True,operator='test',date='test')))
    a=parser().parse_args(['--mode','qualify','--enable-motion','--qualification',str(path),'--amplitude','0.005','--duration','2'])
    assert authorization(a)
    a.motors=[0x11,0x12]
    with pytest.raises(PermissionError):authorization(a)
    a.motors=[0x11];a.amplitude=.006
    with pytest.raises(PermissionError):authorization(a)

class TransactionTransport:
    """Host orchestration double, not a performance simulator or firmware substitute."""
    def __init__(self):
        self.time=100000.;self.calls=[]
        self.boards={b:dict(state=State.READY,prepared=0,committed=0,dispatched=0,tick=120000,cycle=1,digest=0,fault=0) for b in IDS}
    def rpc(self,f,**kw):
        from closed_loop.live_protocol import REPHASE,ESTOP,DIAG,LIVE_CAPS
        self.calls.append(f);s=self.boards[f.board];t=self.time;self.time+=10
        if f.op==REPHASE:s['tick']=f.apply_us
        if f.op==Op.PREPARE:
            if f.deadline_us<=t:s['fault']=4;s['state']=State.FAULT
            else:
                assert f.apply_us==s['tick']
                s['state']=State.PREPARING if f.part==0 else State.PREPARED;s['prepared']=f.seq;s['digest']=f.digest
        if f.op==Op.COMMIT:s['committed']=f.seq;s['state']=State.COMMITTED
        if s['state']==State.COMMITTED and t>=s['tick']:
            s['dispatched']=s['committed'];s['state']=State.ACTIVE;s['tick']+=20000;s['cycle']+=1
        if f.op==ESTOP:s['state']=State.FAULT;s['fault']=11
        p=struct.pack('<QBBH8IHHI',123,s['state'],s['fault'],LIVE_CAPS,
                      s['prepared'],s['prepared'],s['committed'],s['dispatched'],s['cycle'],s['tick'],0,0,
                      int(bool(s['dispatched'])),int(bool(s['dispatched'])),0)
        op=0x86
        if f.op==DIAG:p=bytes(52);op=0x8c
        answer=frame(op,f.board,session=f.session,seq=f.seq,digest=s['digest'],apply_us=int(t),deadline_us=int(t),payload=p)
        return answer,dict(host_tx_us=t,host_rx_us=t+10,spi_rtt_ms=.01,first_transfer_ms=.005)

def coordinator_fixture():
    from closed_loop.live import LiveCoordinator
    from closed_loop.timing import ClockEstimate
    t=TransactionTransport();c=LiveCoordinator(t,clock=lambda:t.time);c.session=1
    for b in IDS:
        c.boot[b]=123;c.statuses[b]={'session':1};c.board_epochs[b]=120000;c.masks[b]=1
        c.clocks[b]=ClockEstimate(0,10,100000,300000,200,123)
    return c,t

def test_offset_change_requires_acknowledged_next_tick():
    from closed_loop.live_protocol import REPHASE
    from closed_loop.timing import ClockEstimate
    c,t=coordinator_fixture();targets={i:0. for i in MOTORS}
    c.submit(targets,cycle=1,apply_us=120000,deadline_us=119000)
    assert c.uncertain and c.pending==1
    t.time=120020;c.confirm();assert c.confirmed_seq==1 and not c.uncertain
    t.time=128000
    for b in IDS:c.clocks[b]=ClockEstimate(17,10,128000,300000,200,123)
    c.submit(targets,cycle=2,apply_us=140000,deadline_us=139000)
    for b in IDS:
        phase=[f for f in t.calls if f.board==b and f.op==REPHASE]
        targets_sent=[f for f in t.calls if f.board==b and f.op==Op.PREPARE and f.cycle==2]
        assert phase[-1].apply_us==140017 and all(f.apply_us==140017 for f in targets_sent)

def test_uncertain_dual_commit_stops_without_advancing():
    from closed_loop.live_protocol import ESTOP
    c,t=coordinator_fixture();c.submit({i:0. for i in MOTORS},cycle=1,apply_us=120000,deadline_us=119000,drop_commit_board=0xb1)
    t.time=120020
    with pytest.raises(RuntimeError,match='evidence'):c.confirm()
    assert c.pending==1 and c.uncertain and c.confirmed_seq==0
    assert {f.board for f in t.calls if f.op==ESTOP}==set(IDS)

def test_expired_fault_injection_reaches_mcu_transport():
    c,t=coordinator_fixture()
    result=c.inject_expired({i:0. for i in MOTORS},1,120000)
    sent=[f for f in t.calls if f.op==Op.PREPARE]
    assert result['expired_rejected'] and len(sent)==1 and sent[0].deadline_us<t.time

def test_summary_uses_mcu_counter_wrap_not_clock_fit_jitter(tmp_path):
    from closed_loop.bench_io import CsvLog,summarize
    path=tmp_path/'cycles.csv';log=CsvLog(path)
    for i,t in enumerate((2**32-10000,10000)):
        log.record(dict(board=161,cycle=i,actual_dispatch_time=100000+i*20100,status='confirmed_can_tx',
            mcu_diag=json.dumps(dict(dispatch_us=t,scheduled_us=t)),can_enqueue_time='{}',can_tx_time='{}',
            observation_motor_states='{}',host_time_us=150000,deadline_miss_count=0))
    assert not log.close()['error']
    result=summarize(path)
    assert result['mcu_period_abs_error_us']['161']['max']==0


def test_submit_recovers_after_one_skipped_cycle_without_rephase():
    from closed_loop.live_protocol import REPHASE
    from closed_loop.timing import ClockEstimate
    c,t=coordinator_fixture();targets={i:0. for i in MOTORS}
    c.submit(targets,cycle=1,apply_us=120000,deadline_us=119000)
    t.time=120020;c.confirm()
    # Simulate 1 missed tick (cycle 2) in HOLD; boards advance next_tick by 20 ms.
    for b in IDS:
        t.boards[b]['tick']+=20000;t.boards[b]['cycle']+=1;t.boards[b]['state']=State.HOLD
        c.clocks[b]=ClockEstimate(17,10,148000,300000,200,123)
    t.time=148000
    c.submit(targets,cycle=3,apply_us=160000,deadline_us=159000)
    assert not [f for f in t.calls if f.op==REPHASE]
    for b in IDS:
        prepares=[f for f in t.calls if f.board==b and f.op==Op.PREPARE and f.cycle==3]
        assert len(prepares)==2 and all(f.apply_us==160000 for f in prepares)
    t.time=160020;c.confirm();assert c.confirmed_seq==2 and c.last_cycle==3
    # Back in ACTIVE on cycle 4 (gap == 1): REPHASE is allowed again.
    t.time=168000
    c.submit(targets,cycle=4,apply_us=180000,deadline_us=179000)
    for b in IDS:
        phases=[f for f in t.calls if f.board==b and f.op==REPHASE]
        assert phases and phases[-1].apply_us==180017


def test_submit_rejects_fourth_skipped_cycle_gap():
    c,t=coordinator_fixture();targets={i:0. for i in MOTORS}
    c.submit(targets,cycle=1,apply_us=120000,deadline_us=119000)
    t.time=120020;c.confirm()
    t.time=208000
    with pytest.raises(RuntimeError,match='exceeds 3 skipped ticks'):
        c.submit(targets,cycle=6,apply_us=220000,deadline_us=219000)
    assert c.fault is not None


def test_live_firmware_holds_three_missed_ticks_recovers_and_faults_at_watchdog(library):
    from closed_loop.native import NativeBoard
    from closed_loop.live_protocol import live_prepare, decode_status, frame
    b=NativeBoard(library,0xa1,123)
    b.lib.cl_live_mode.argtypes=[C.c_void_p];b.lib.cl_live_arm.argtypes=[C.c_void_p,C.c_uint16,C.POINTER(C.c_float)]
    b.lib.cl_live_mode(b.context);b.health(0)
    assert b.receive(frame(Op.OPEN,0xa1,session=1,cycle=1,apply_us=20000,payload=struct.pack('<Q',b.boot)).pack(),0)==0
    centers=(C.c_float*6)(*([0.]*6))
    assert b.lib.cl_live_arm(b.context,63,centers)==0
    p=motion_payload(0xa1,[(i,0.,0.,0.,20.,.5) for i in IDS[0xa1]])
    for f in live_prepare(0xa1,1,1,1,20000,19000,p):assert b.receive(f.pack(),1000)==0
    assert b.receive(frame(Op.COMMIT,0xa1,session=1,seq=1,cycle=1,apply_us=20000,deadline_us=19000,digest=f.digest).pack(),1000)==0
    b.health(20000);b.lib.cl_tick(b.context,20000,b._callback,None)
    assert decode_status(b.snapshot(20000))['state']==State.ACTIVE
    # Miss 3 consecutive ticks (cycles 2, 3, 4 at 40, 60, 80 ms): stays in HOLD.
    for tick in (40000,60000,80000):
        b.health(tick);b.lib.cl_tick(b.context,tick,b._callback,None)
        s=decode_status(b.snapshot(tick))
        assert s['state']==State.HOLD and s['fault']==0
    # Recover on cycle 5 (100 ms = 80 ms after cycle 1 dispatch < 105 ms watchdog).
    for f in live_prepare(0xa1,1,2,5,100000,99000,p):assert b.receive(f.pack(),90000)==0
    assert b.receive(frame(Op.COMMIT,0xa1,session=1,seq=2,cycle=5,apply_us=100000,deadline_us=99000,digest=f.digest).pack(),90000)==0
    b.health(100000);b.lib.cl_tick(b.context,100000,b._callback,None)
    s=decode_status(b.snapshot(100000))
    assert s['state']==State.ACTIVE and s['dispatched']==2 and s['missed']==3
    # Now miss past 105 ms watchdog (at 205 ms after 100 ms dispatch): watchdog latches FAULT (9).
    for tick in (120000,140000,160000,180000,200000):
        b.health(tick);b.lib.cl_tick(b.context,tick,b._callback,None)
        assert decode_status(b.snapshot(tick))['state']==State.HOLD
    b.health(205000);b.lib.cl_tick(b.context,205000,b._callback,None)
    s=decode_status(b.snapshot(205000))
    assert s['state']==State.FAULT and s['fault']==9
