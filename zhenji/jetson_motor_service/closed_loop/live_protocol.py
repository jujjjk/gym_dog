"""LZC2 v2 real bench extension. SHADOW flags remain incompatible."""
from dataclasses import replace
import struct
from .protocol import Frame,Op,State,prepare

LIVE=2
SYNC,ARM,CONFIG,MOTOR,DIAG,PARAM,ESTOP,REPORTS,REPHASE,DEBUG_CAN=range(8,18)
LIVE_CAPS=0x7e
LIVE_CAP_DEBUG_CAN=0x80
LIVE_CAP_FAULT_HOLD=0x100
FAULT_HOLD, WEB_HEARTBEAT, HOLD_DIAG = 18, 19, 20

def frame(op,board,**kw):return Frame(op,board,flags=LIVE,**kw)

def debug_can_payload(entries):
    entries=tuple(entries)
    if not 1<=len(entries)<=3:raise ValueError('1..3 CAN entries per DEBUG_CAN frame')
    out=bytearray((0xdb,0x5a,len(entries)))
    for port,ext_id,data in entries:
        if port not in (1,2) or len(data)!=8:raise ValueError('invalid CAN entry')
        out.extend(struct.pack('<BI',port,ext_id&0x1fffffff));out.extend(data)
    return bytes(out)

def live_prepare(*args):return tuple(replace(f,flags=LIVE) for f in prepare(*args))

def decode_status(f):
    if f.flags!=LIVE or f.op!=0x86 or len(f.payload)!=52:raise ValueError('expected LIVE status')
    p=f.payload
    result=dict(boot=struct.unpack_from('<Q',p)[0],state=State(p[8]),fault=p[9],
                capabilities=struct.unpack_from('<H',p,10)[0],session=f.session,request_seq=f.seq,
                digest=f.digest,rx_us=f.apply_us,response_us=f.deadline_us)
    names=('received','prepared','committed','dispatched','next_cycle','next_tick','rejected','missed')
    result.update(zip(names,struct.unpack_from('<8I',p,12)))
    result.update(zip(('enqueue_mask','tx_mask','feedback_age_us'),struct.unpack_from('<HHI',p,44)))
    return result

def decode_motor(f):
    if f.flags!=LIVE or f.op!=0x8b or len(f.payload)!=52:raise ValueError('expected motor telemetry')
    names=('id','valid','fault','mode','count','stamp_us','q','dq','torque','temperature',
           'enqueue_us','tx_us','action_seq','param_stamp','param_raw','param_index','configured')
    return dict(zip(names,struct.unpack('<BBBBIIffffIIIIIHH',f.payload)))

def decode_diag(f):
    if f.flags!=LIVE or f.op!=0x8c or len(f.payload)!=52:raise ValueError('expected diagnostics')
    names=('prepare_us','commit_us','scheduled_us','dispatch_us','timer_irq_us','watchdogs','feedback_drops',
           'spi_errors','armed_mask','stop_enqueue_mask','clock_error_us','clock_samples','clock_locked','missed')
    return dict(zip(names,struct.unpack('<8IHH4I',f.payload)))
