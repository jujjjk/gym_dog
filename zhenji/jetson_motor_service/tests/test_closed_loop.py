import ctypes as C
from dataclasses import replace
import json
from pathlib import Path
import struct
import pytest
from closed_loop.protocol import Frame,Op,State,IDS,crc,prepare,motion_payload,status
from closed_loop.native import NativeBoard
from closed_loop.coordinator import ShadowCoordinator,CoordinationError,PolicyLedger
from closed_loop.timing import ClockEstimate,ClockMapper,DeadlineClock,Unwrap32


def payload(board=0xa1):
    return motion_payload(board,[(i,0.,0.,0.,20.,.5) for i in IDS[board]])


def opened(library, board=0xa1, first=20000, now=0, session=1):
    b=NativeBoard(library,board,123+board)
    b.health(now)
    f=Frame(Op.OPEN,board,session,cycle=1,apply_us=first,
            payload=struct.pack('<Q',b.boot))
    assert b.receive(f.pack(),now)==0
    return b


def staged(b, seq=1, cycle=1, apply=20000, deadline=19000, now=1000, commit=True):
    frames=prepare(b.board,1,seq,cycle,apply,deadline,payload(b.board))
    for f in frames:
        assert b.receive(f.pack(),now)==0
    if commit:
        f=replace(frames[0],op=Op.COMMIT,part=0,parts=0,payload=b'')
        assert b.receive(f.pack(),now)==0
    return frames


def test_crc_golden_and_c_roundtrip(library):
    lib=C.CDLL(str(library));lib.cl_crc32.argtypes=[C.c_void_p,C.c_size_t]
    lib.cl_crc32.restype=C.c_uint32
    assert crc(b'123456789')==lib.cl_crc32(b'123456789',9)==0xcbf43926
    for board in IDS:
        frame=prepare(board,0x102030405060708,7,12,20000,19000,payload(board))[0]
        packed=frame.pack()
        assert packed[:8]==b'LZC2\x02\x03'+bytes([board,1])
        assert len(packed)==96 and Frame.unpack(packed)==frame
        decoded=C.create_string_buffer(128);encoded=C.create_string_buffer(96)
        lib.cl_decode.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t]
        lib.cl_encode.argtypes=[C.c_void_p,C.c_void_p]
        assert lib.cl_decode(decoded,packed,96)==0
        lib.cl_encode(encoded,decoded)
        assert encoded.raw==packed


def test_frozen_wire_golden_vectors(library):
    fixture=json.loads(Path(__file__).with_name('golden_v2.json').read_text(encoding='utf-8'))
    lib=C.CDLL(str(library))
    lib.cl_decode.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t]
    lib.cl_encode.argtypes=[C.c_void_p,C.c_void_p]
    for item in fixture['vectors']:
        wire=bytes.fromhex(item['wire_hex']);frame=Frame.unpack(wire)
        expected=prepare(item['board'],0x0102030405060708,7,12,20000,19000,
                         payload(item['board']))[frame.part]
        assert expected.pack()==wire and payload(item['board']).hex()==item['payload_hex']
        decoded=C.create_string_buffer(128);encoded=C.create_string_buffer(96)
        assert lib.cl_decode(decoded,wire,96)==0
        lib.cl_encode(encoded,decoded)
        assert encoded.raw==wire


def test_dispatch_is_not_can_tx_or_motor_ack(library):
    b=opened(library);staged(b)
    assert b.tick(19999)['dispatched']==0 and not b.queued
    s=b.tick(20000)
    assert s['state']==State.ACTIVE and s['dispatched']==1
    assert s['enqueue_mask']==63 and s['tx_mask']==0 and len(b.queued)==6
    b.tick(20000)
    assert len(b.queued)==6


@pytest.mark.parametrize('change', ['crc','short','version','padding','wrong_board','live'])
def test_corruption_or_live_mode_never_dispatches(library,change):
    b=opened(library);f=prepare(0xa1,1,1,1,20000,19000,payload())[0]
    data=bytearray(f.pack())
    if change=='crc':data[50]^=1
    elif change=='short':data=data[:-1]
    elif change=='version':data[4]=9;data[92:]=struct.pack('<I',crc(data[:92]))
    elif change=='padding':data[91]=1;data[92:]=struct.pack('<I',crc(data[:92]))
    elif change=='wrong_board':data=replace(f,board=0xb1).pack()
    elif change=='live':data=replace(f,flags=0).pack()
    assert b.receive(bytes(data),1000)!=0
    assert b.tick(20000)['state']==State.FAULT and not b.queued


@pytest.mark.parametrize('fault',['duplicate','reorder','digest','motor','late','wrong_session','wrong_cycle'])
def test_rejected_prepare(library,fault):
    b=opened(library);f=list(prepare(0xa1,1,1,1,20000,19000,payload()))
    if fault=='duplicate':
        assert b.receive(f[0].pack(),1000)==0
        assert b.receive(f[0].pack(),1000)!=0
    elif fault=='reorder':assert b.receive(f[1].pack(),1000)!=0
    elif fault=='digest':
        assert b.receive(replace(f[0],digest=1).pack(),1000)==0
        assert b.receive(replace(f[1],digest=1).pack(),1000)!=0
    elif fault=='motor':
        broken=bytearray(payload());broken[1]=0x31
        frames=prepare(0xa1,1,1,1,20000,19000,bytes(broken))
        assert b.receive(frames[0].pack(),1000)==0
        assert b.receive(frames[1].pack(),1000)!=0
    elif fault=='late':assert b.receive(f[0].pack(),19000)!=0
    elif fault=='wrong_session':assert b.receive(replace(f[0],session=2).pack(),1000)!=0
    elif fault=='wrong_cycle':assert b.receive(replace(f[0],cycle=2).pack(),1000)!=0
    assert not b.queued


@pytest.mark.parametrize('case',['stale','offline','bus_off','clock_lost'])
def test_independent_health_guard(library,case):
    b=opened(library);staged(b)
    kwargs={'ages':(70000,)*6} if case=='stale' else {'mask':31} if case=='offline' else {'bus_off':1} if case=='bus_off' else {'locked':False}
    b.health(20000,**kwargs)
    assert b.tick(20000)['state']==State.FAULT and not b.queued


def test_partial_queue_failure_is_not_success(library):
    b=opened(library);staged(b);b.fail_entry=3
    s=b.tick(20000)
    assert s['state']==State.FAULT and s['dispatched']==0 and s['enqueue_mask']==7
    assert len(b.queued)==3


def test_late_tick_never_catches_up(library):
    b=opened(library);staged(b);b.health(60000)
    s=b.tick(60001)
    assert s['state']==State.FAULT and s['missed']==3 and not b.queued


def test_nops_do_not_feed_watchdog(library):
    b=opened(library);staged(b);b.tick(20000)
    for now in (30000,40000,50000):
        b.health(now);b.rpc(Frame(Op.STATUS,0xa1,1),now);b.tick(now)
    b.health(60000)
    s=b.tick(60000)
    assert s['state']==State.HOLD and s['missed']==2 and len(b.queued)==6
    for now in (64000,64999):
        b.health(now);b.rpc(Frame(Op.STATUS,0xa1,1),now)
        assert b.tick(now)['state']==State.HOLD and len(b.queued)==6
    b.health(65000)
    assert b.tick(65000)['fault']==9 and len(b.queued)==6


def test_expired_uncommitted_and_no_automatic_recovery(library):
    b=opened(library);staged(b,commit=False)
    assert b.tick(19000)['state']==State.FAULT
    b.health(20000)
    assert b.tick(20000)['state']==State.FAULT
    assert b.receive(Frame(Op.DISARM,0xa1,1).pack(),20000)==0
    replay=Frame(Op.OPEN,0xa1,1,cycle=1,apply_us=40000,payload=struct.pack('<Q',b.boot))
    assert b.receive(replay.pack(),20000)!=0
    assert b.receive(replace(replay,session=2).pack(),20000)==0


def test_reboot_rejects_old_open(library):
    b=NativeBoard(library,0xa1,999)
    replay=Frame(Op.OPEN,0xa1,1,cycle=1,apply_us=20000,payload=struct.pack('<Q',284))
    assert b.receive(replay.pack(),0)!=0


def test_uint32_time_wrap(library):
    now=0xfffff000;apply=(now+20000)&0xffffffff;deadline=(apply-1000)&0xffffffff
    b=opened(library,first=apply,now=now)
    staged(b,apply=apply,deadline=deadline,now=now+100)
    assert b.tick(apply)['dispatched']==1


def test_spi_returns_previous_reply(library):
    b=opened(library)
    f=prepare(0xa1,1,1,1,20000,19000,payload())[0]
    old=status(Frame.unpack(b.exchange(f,1000)))
    assert old['state']==State.DISARMED
    reply=status(Frame.unpack(b.exchange(Frame(Op.STATUS,0xa1,1,1),1000)))
    assert reply['state']==State.PREPARING and reply['received']==1


def coordinator(library):
    links={b:NativeBoard(library,b,123+b) for b in IDS}
    clocks={b:ClockEstimate(0,1,0,100000,200,123+b) for b in IDS}
    for b in links.values():b.health(0)
    c=ShadowCoordinator(links,clocks,session=1);c.open(0,20000)
    return c,links


def test_both_prepared_then_dispatch_and_exact_policy_history(library):
    c,links=coordinator(library)
    seq=c.submit({b:payload(b) for b in IDS},cycle=1,apply_us=20000,deadline_us=19000,now_us=1000)
    ledger=PolicyLedger();original=[.1]*12
    ledger.stage(1,seq,raw_action=original,filtered_action=[.2]*12,target=[.3]*12,
                 filter_state={'x':1},phase=.25,observation_previous_action=[.15]*12)
    original[0]=99;ledger.mark_sent()
    assert ledger.last_confirmed_dispatch is None
    for b in links.values():b.tick(20000)
    evidence=c.confirm_dispatch(20000);committed=[]
    ledger.confirm(evidence,commit=committed.append)
    assert committed[0]['raw_action'][0]==.1 and committed[0]['filtered_action']==[.2]*12
    assert committed[0]['phase']==.25 and ledger.candidate is None
    assert committed[0]['observation_previous_action']==[.15]*12
    with pytest.raises(RuntimeError):ledger.confirm(evidence,commit=committed.append)


@pytest.mark.parametrize('op,board,when',[(Op.PREPARE,0xa1,'before'),(Op.PREPARE,0xb1,'before'),
    (Op.COMMIT,0xa1,'before'),(Op.COMMIT,0xb1,'before'),(Op.COMMIT,0xb1,'after')])
def test_single_board_loss_or_ack_loss_latches(library,op,board,when):
    c,links=coordinator(library);original=links[board].rpc
    def failing(frame,now):
        if frame.op==op:
            if when=='after':original(frame,now)
            raise TimeoutError('injected bounded transport timeout')
        return original(frame,now)
    links[board].rpc=failing
    with pytest.raises(CoordinationError):c.submit({b:payload(b) for b in IDS},cycle=1,apply_us=20000,deadline_us=19000,now_us=1000)
    assert c.fault
    if op==Op.COMMIT:assert c.uncertain
    for b in links.values():b.tick(20000);assert not b.queued
    with pytest.raises(CoordinationError):c.submit({b:payload(b) for b in IDS},cycle=1,apply_us=20000,deadline_us=19000,now_us=1000)


def test_partial_commit_and_failed_abort_cannot_claim_atomicity(library):
    c,links=coordinator(library);original_a=links[0xa1].rpc;original_b=links[0xb1].rpc
    def a(frame,now):
        if frame.op==Op.DISARM:raise TimeoutError('lost cancellation')
        return original_a(frame,now)
    def b(frame,now):
        if frame.op==Op.COMMIT:raise TimeoutError('lost commit')
        return original_b(frame,now)
    links[0xa1].rpc=a;links[0xb1].rpc=b
    with pytest.raises(CoordinationError):c.submit({b:payload(b) for b in IDS},cycle=1,apply_us=20000,deadline_us=19000,now_us=1000)
    assert links[0xa1].tick(20000)['dispatched']==1
    assert links[0xb1].tick(20000)['dispatched']==0
    assert c.uncertain and c.fault # This is why physical output is interlocked.


def test_physical_output_cannot_be_enabled(library):
    c,_=coordinator(library)
    with pytest.raises(PermissionError):ShadowCoordinator(c.links,c.clocks,session=2,enable_output=True)


def test_missing_board_clock_cannot_create_partial_coordinator(library):
    c,_=coordinator(library)
    with pytest.raises(ValueError):
        ShadowCoordinator(c.links,{0xa1:c.clocks[0xa1]},session=2)


def test_stale_pipeline_response_is_rejected(library):
    c,links=coordinator(library);original=links[0xb1].rpc
    def stale(frame,now):
        reply=original(frame,now)
        if frame.op==Op.PREPARE:reply['request_seq']=(frame.seq-1)&0xffffffff
        return reply
    links[0xb1].rpc=stale
    with pytest.raises(CoordinationError,match='sequence mismatch'):
        c.submit({b:payload(b) for b in IDS},cycle=1,apply_us=20000,
                 deadline_us=19000,now_us=1000)
    for board in links.values():
        board.tick(20000)
        assert not board.queued


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf'),100.])
def test_bad_numeric_targets(value):
    commands=[(i,0.,value,0.,20.,.5) for i in IDS[0xa1]]
    with pytest.raises(ValueError):motion_payload(0xa1,commands)


def test_clock_interval_drift_expiry_and_boot():
    m=ClockMapper()
    for i in range(4):m.observe(i*10000, i*10000+1005,i*10000+1006,i*10000+20,1)
    estimate=m.estimate(31000)
    assert abs(estimate.board_time(40000)-41000)<=20
    with pytest.raises(RuntimeError):estimate.board_time(200000)
    m.observe(40000,42005,42006,40020,1)
    with pytest.raises(RuntimeError):m.estimate(41000)
    m.observe(50000,10,11,50020,2)
    with pytest.raises(RuntimeError):m.estimate(51000)


def test_absolute_skip_and_unwrap():
    clock=DeadlineClock(0)
    assert clock.advance(65_000_000)==80_000_000 and clock.missed==2
    unwrap=Unwrap32()
    assert unwrap.update(0xfffffff0,1)==0xfffffff0
    assert unwrap.update(10,1)==2**32+10
    with pytest.raises(RuntimeError):unwrap.update(9,1)
    assert unwrap.update(1,2)==1
