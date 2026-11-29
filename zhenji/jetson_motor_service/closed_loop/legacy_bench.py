"""Explicit A baseline using existing legacy codec and same unloaded test bounds.

Legacy has no MCU action-sequence/TX evidence; missing metrics remain null.
Never use this with live firmware and never silently fall back to legacy.
"""
import argparse,json,struct,threading,time
from pathlib import Path
from .hardware import SpiProcess
from .bench import parser,authorization,next_targets,wait_until,MOTORS
from .bench_io import CsvLog,summarize
from .live import now_us
from .protocol import IDS

class LegacyTransport:
    def __init__(self,process):self.process=process;self.lock=threading.Lock();self.rtt=[]
    def _xfer_to_one(self,bus,dev,data):
        if dev!=0 or bus not in (0,1):raise ValueError('SPI route')
        result,start,end,_=self.process.transfer(0xa1 if bus==0 else 0xb1,data)
        self.rtt.append((end-start)/1e6)
        if not result or result[0] not in (0x5a,0x5b):raise RuntimeError('legacy reply absent; no protocol fallback')
        return result
    def exchange_frame(self,target,data):
        with self.lock:return self._xfer_to_one(*target,data)

def main(argv=None):
    p=parser();p.description=__doc__;args=p.parse_args(argv)
    if args.mode not in ('state','step','sine','multi','closed-loop','cpu','delay'):raise ValueError('fault injection belongs to fixed-period firmware')
    if not args.without_imu:raise ValueError('use --without-imu for matched motor-only legacy/fixed A/B; legacy timestamps cannot support full common-time observations')
    if not set(args.motors)<=set(MOTORS) or not 0<args.amplitude<=.05 or not 0<args.duration<=600:raise ValueError('bounds')
    if args.mode in ('step','sine') and len(args.motors)!=1:raise ValueError('single motor')
    authorized=authorization(args)
    if args.mode in ('cpu','delay'):raise ValueError('use external identical CPU/IO load for legacy and fixed A/B')
    from lingzu_motor import LingZuMotorController,send_motion_control_batch,build_spi_can_frame,motor_to_target_and_port
    output=Path(args.output)/('legacy_'+time.strftime('%Y%m%d_%H%M%S'));output.mkdir(parents=True,exist_ok=False)
    log=CsvLog(output/'cycles.csv');failure=None
    (output/'run.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    try:
        with SpiProcess(speed_hz=args.speed_hz,gap_us=args.gap_us) as process:
            transport=LegacyTransport(process);motors={i:LingZuMotorController(i,transport=transport,debug_tx=False) for i in MOTORS}
            def sample():
                for b,ids in IDS.items():motors[ids[0]].refresh_board_snapshot()
                states={i:motors[i].state for i in MOTORS}
                if any(not s.online or s.error_code or s.age_ms>60 for s in states.values()):raise RuntimeError('legacy stale/fault feedback')
                return states
            states=sample();centers={i:s.angle for i,s in states.items()};previous=dict(centers)
            try:
                if authorized:
                    for i in args.motors:
                        m=motors[i];m.stop();time.sleep(.012);m.set_motion_mode()
                        m.write_and_verify_param_f32(0x700b,.5,atol=.005)
                        target,port=motor_to_target_and_port(i)
                        transport.exchange_frame(target,build_spi_can_frame(port,(0x12<<24)|(0xfd<<8)|i,struct.pack('<HHI',0x7028,0,2000)))
                        raw=m.read_param_f32(0x7028)
                        if struct.unpack('<I',struct.pack('<f',raw))[0]!=2000:raise RuntimeError('device timeout not verified')
                        send_motion_control_batch([(m,0.,centers[i],0.,0.,0.)]);m.enable()
                first=now_us();last=None
                for cycle in range(1,int(args.duration*50)+1):
                    wait_until(first+(cycle-1)*20000);start=now_us();states=sample()
                    if last is not None and start-last>40000:raise TimeoutError('legacy cycle missed')
                    if any(abs(states[i].angle-centers[i])>.15 or abs(states[i].speed)>.5 for i in args.motors):raise RuntimeError('legacy excursion/speed guard')
                    obs={'values':{str(i):(s.angle,s.speed) for i,s in states.items()}}
                    targets=next_targets(args.mode,obs,centers,args.motors,(cycle-1)*.02,previous,args.amplitude)
                    if authorized:send_motion_control_batch([(motors[i],0.,targets[i],0.,3.,.15) for i in args.motors])
                    for b,ids in IDS.items():
                        log.record(dict(mode='legacy_'+args.mode,cycle=cycle,board=b,host_time_us=start,
                            policy_cycle_dt_ms=(start-last)/1000 if last else None,
                            observation_age_ms=max(states[i].age_ms for i in ids),spi_rtt_ms=max(transport.rtt or [0]),
                            motor_states=json.dumps({i:vars(states[i]) for i in ids}),status='legacy_transfer_only'))
                    transport.rtt.clear();last=start;previous=targets
            finally:
                if authorized:
                    for i in args.motors:
                        try:motors[i].stop()
                        except Exception:pass
    except BaseException as exc:failure=repr(exc);raise
    finally:
        health=log.close();report=summarize(output/'cycles.csv');report['failure']=failure;report['log_health']=health
        report['warning']='Legacy MCU timing/sequence/CAN TX unavailable. No equality claim with fixed-mode evidence.'
        (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':main()
