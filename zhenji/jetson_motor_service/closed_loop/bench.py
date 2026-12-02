"""Operator-run unloaded motor tests. Default state mode never enables motion."""
import argparse,gc,json,math,os,signal,sys,threading,time
from pathlib import Path
from .protocol import IDS,Op
from .live_protocol import DIAG,decode_diag
from .hardware import SpiProcess
from .live import LiveCoordinator,now_us
from .bench_io import CsvLog,ImuReader,summarize

MOTORS=tuple(i for ids in IDS.values() for i in ids)

def wait_until(t):
    while True:
        remaining=t-now_us()
        if remaining<=0:return
        time.sleep(remaining/1e6) # absolute target recomputed; no relative accumulation

def next_targets(mode,observed,centers,selected,t,previous,amplitude=.02):
    """One frame from CURRENT measured q; no precomputed trajectory buffer."""
    target={i:centers[i] for i in MOTORS}
    for i in selected:
        desired=centers[i]+(amplitude if mode=='step' and t>=.5 else
                           amplitude*math.sin(2*math.pi*.2*t) if mode!='step' else 0.)
        if mode in ('closed-loop','delay','cpu','disconnect','expired','board-loss','watchdog'):
            q=observed['values'][str(i)][0]
            desired=q+max(-.003,min(.003,.2*(desired-q)))
        target[i]=max(previous[i]-.003,min(previous[i]+.003,desired))
        target[i]=max(centers[i]-.10,min(centers[i]+.10,target[i]))
    return target

def authorization(args):
    if args.mode in ('link','state','recover','commission'):return False
    if not args.enable_motion:raise PermissionError('motion requires --enable-motion')
    if not args.qualification:raise PermissionError('motion requires a signed-off qualification JSON')
    q=json.loads(Path(args.qualification).read_text(encoding='utf-8-sig'))
    if args.mode=='qualify':
        if len(args.motors)!=1 or args.amplitude>.005 or args.duration>10:
            raise PermissionError('initial qualification: exactly one motor, <=0.005 rad, <=10 seconds')
        if not (q.get('unloaded') is True and q.get('external_estop_verified') is True and q.get('operator') and q.get('date')):
            raise PermissionError('initial qualification needs unloaded motor and verified independent power cut')
        return True
    required=('unloaded','external_estop_verified','type4_stop_verified','motor_timeout_verified','spi_recovery_verified')
    if any(q.get(k) is not True for k in required) or not q.get('operator') or not q.get('date'):
        raise PermissionError('incomplete现场 qualification; first perform state/stop/watchdog acceptance')
    boards={b for b,ids in IDS.items() if any(i in ids for i in args.motors)}
    if len(boards)>1 and not (q.get('mechanically_independent_motors') is True and q.get('common_power_cut_verified') is True):
        raise PermissionError('dual-board motion requires independent unloaded motors and verified common power cut')
    return True

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('link','state','recover','commission','qualify','step','sine','multi','closed-loop','delay','cpu','disconnect','expired','board-loss','watchdog'),default='state')
    p.add_argument('--motors',type=lambda x:int(x,0),nargs='+',default=[0x11])
    p.add_argument('--enable-motion',action='store_true');p.add_argument('--qualification')
    p.add_argument('--duration',type=float,default=10);p.add_argument('--amplitude',type=float,default=.02)
    p.add_argument('--speed-hz',type=int,default=10_000_000);p.add_argument('--gap-us',type=int,default=80)
    p.add_argument('--output',default='./bench_logs');p.add_argument('--imu-port',default='/dev/myimu')
    p.add_argument('--without-imu',action='store_true',help='motor-only bench; IMU fields remain unavailable')
    p.add_argument('--inject-delay-ms',type=float,default=15);p.add_argument('--inject-cycle',type=int,default=100)
    p.add_argument('--cpu-workers',type=int,default=2)
    p.add_argument('--analyze',help='analyze an existing cycles.csv without opening hardware')
    return p

def _burn(stop):
    x=1
    while not stop.is_set():
        for _ in range(10000):x=(x*1664525+1013904223)&0xffffffff

def main(argv=None):
    args=parser().parse_args(argv)
    if args.analyze:print(json.dumps(summarize(args.analyze),indent=2));return
    if not set(args.motors)<=set(MOTORS) or len(set(args.motors))!=len(args.motors):raise ValueError('motor IDs')
    if args.mode in ('step','sine') and len(args.motors)!=1:raise ValueError('single motor mode')
    if not 0<args.amplitude<=.05 or not 0<args.duration<=600 or not 0<=args.inject_delay_ms<=200 or not 0<=args.cpu_workers<=8:
        raise ValueError('bench bounds')
    allowed=authorization(args)
    output=Path(args.output)/time.strftime('%Y%m%d_%H%M%S');output.mkdir(parents=True,exist_ok=False)
    (output/'run.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    log=CsvLog(output/'cycles.csv',use_process=(os.name=='posix'));imu=None;c=None;failure=None;last_start=None;workers=[];stop_result=None;phase_ms={}
    import multiprocessing as mp
    stop=mp.get_context('spawn').Event()
    try:
        # Spawn before arming: process startup must never consume a motor deadline.
        if args.mode=='cpu':
            for _ in range(args.cpu_workers):
                w=mp.get_context('spawn').Process(target=_burn,args=(stop,),daemon=True);w.start();workers.append(w)
        if not args.without_imu and args.mode not in ('recover','link'):imu=ImuReader(args.imu_port)
        with SpiProcess(speed_hz=args.speed_hz,gap_us=args.gap_us) as transport:
            c=LiveCoordinator(transport)
            if args.mode=='recover':c.recover();return
            c.connect(reports=args.mode!='link')
            if args.mode=='link':
                first=now_us()
                for cycle in range(1,int(args.duration*50)+1):
                    wait_until(first+(cycle-1)*20000);c.sync()
                    for b in IDS:
                        d=decode_diag(c._rpc(DIAG,b));s=c.statuses[b]
                        log.record(dict(mode='link',cycle=cycle,board=b,host_time_us=now_us(),
                            spi_rtt_ms=max(x['spi_rtt_ms'] for x in c.metrics if x['board']==b),
                            clock_uncertainty_us=c.clocks[b].uncertainty(now_us()),mcu_receive_time=s['rx_us'],
                            mcu_diag=json.dumps(d),status='no_can_commands'))
                    c.metrics.clear()
                return
            time.sleep(.02) # allow the first real 10 ms report after REPORTS
            for _ in range(6):c.refresh_clocks();c.sample();c.sync(skip_status=True);time.sleep(.004)
            if allowed or args.mode=='commission':
                c.open();c.configure({b:sum(1<<j for j,i in enumerate(ids) if i in args.motors) for b,ids in IDS.items()})
                for _ in range(4):c.refresh_clocks();c.sample();c.sync(skip_status=True);time.sleep(.004)
                if args.mode=='commission':
                    (output/'commission.json').write_text(json.dumps(c.latest,indent=2),encoding='utf-8')
                    for b in IDS:c._rpc(Op.DISARM,b)
                    return
                # All setup is finished before ARM. Finally below owns every armed exit.
            else:first=now_us()+20000
            centers={i:c.latest[i]['q'] for i in MOTORS};previous=dict(centers)
            sys.setswitchinterval(0.0005)
            if os.environ.get('LZC2_RT','1')=='1':
                from .hardware import realtime
                print('control thread scheduling:',realtime(2,70),flush=True)
            gc.collect();gc.disable() # Avoid multi-ms CPython gen-2 GC pauses during 50 Hz real-time loop.
            try:
                if allowed:
                    first=c.arm(authorized=True)
                    while first-now_us()>28000:
                        c.refresh_clocks();c.sample();time.sleep(.002)
                    c.sync(skip_status=True) # warm post-sample sync (~20 ms before cycle 1)
                for cycle in range(1,int(args.duration*50)+1):
                    apply=first+(cycle-1)*20000
                    t0=now_us()
                    wait_until(apply-(11500 if allowed and cycle>1 else 18000 if allowed else 12000));start=now_us()
                    if last_start is not None and start-last_start>40000:raise TimeoutError('control cycle missed; no catch-up')
                    dt=(start-last_start)/1000 if last_start else None;last_start=start
                    if not allowed:
                        c.sync();c.sample()
                    elif cycle==1:
                        c.refresh_clocks();c.sample()
                    else:
                        c.refresh_clocks()
                    t_pre_obs=now_us()
                    obs=c.observation(imu)
                    t_post_obs=now_us()
                    phase_ms=dict(wait_ms=(start-t0)/1000,obs_ms=(t_post_obs-t_pre_obs)/1000,rem_before_submit_ms=(apply-t_post_obs)/1000)
                    observed_states={i:dict(s) for i,s in c.latest.items()}
                    if allowed and cycle>4:
                        for i in args.motors:
                            if c.latest[i]['mode']!=2:raise RuntimeError(f'motor {i:x} not in running state')
                    targets=next_targets(args.mode,obs,centers,args.motors,(cycle-1)*.02,previous,args.amplitude)
                    injected=cycle==args.inject_cycle
                    if injected and args.mode=='delay':time.sleep(args.inject_delay_ms/1000)
                    if injected and args.mode in ('disconnect','watchdog'):
                        # Intentionally cease traffic; only MCU and device watchdogs act.
                        time.sleep(.15)
                        for b in IDS:c._rpc(Op.STATUS,b,allow_fault=True)
                        evidence={}
                        for b in IDS:
                            d=decode_diag(c._rpc(DIAG,b,allow_fault=True));evidence[b]=dict(status=c.statuses[b],diag=d)
                            if c.statuses[b]['state']!=7 or not d['watchdogs'] or d['armed_mask']:
                                raise RuntimeError('watchdog fault/stopped feedback not confirmed')
                        (output/'injection.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
                        break
                    if allowed:
                        deadline=apply-1000
                        if injected and args.mode=='expired':
                            evidence=c.inject_expired(targets,cycle,apply)
                            (output/'injection.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8');break
                        c.submit(targets,cycle=cycle,apply_us=apply,deadline_us=deadline,
                                 drop_commit_board=0xb1 if injected and args.mode=='board-loss' else None)
                        # Run warm SPI SYNC during the ~5.8 ms idle window between COMMIT and dispatch (0 ms impact on next cycle).
                        if cycle%4==2 and not injected:c.sync(skip_status=True)
                        wait_until(apply+(2400 if cycle==1 else 700));c.confirm();previous=targets
                        c.sample() # collect this action's actual CAN TX evidence & fresh feedback for next cycle
                        for i in args.motors:
                            if c.latest[i]['action_seq']!=c.confirmed_seq:raise RuntimeError('motor CAN TX sequence mismatch')
                    else:
                        for b in IDS:c.diags[b]=decode_diag(c._rpc(DIAG,b))
                    dispatch={b:c.to_host(b,c.diags[b]['dispatch_us']) for b in IDS} if allowed else {}
                    skew=abs(dispatch[0xa1]-dispatch[0xb1]) if allowed else None
                    for b,ids in IDS.items():
                        s=c.statuses[b];d=c.diags[b];states={i:c.latest[i] for i in ids}
                        row=dict(mode=args.mode,cycle=cycle,board=b,host_time_us=now_us(),policy_cycle_dt_ms=dt,
                            observation_age_ms=obs['age_ns']/1e6,imu_timestamp=obs['imu']['reference_us'] if obs['imu'] else None,
                            motor_feedback_timestamp=json.dumps({i:observed_states[i]['host_stamp_us'] for i in ids}),
                            spi_rtt_ms=max([x['spi_rtt_ms'] for x in c.metrics if x['board']==b] or [0]),
                            mcu_receive_time=s['rx_us'],action_seq=c.action_seq,
                            prepare_time=c.to_host(b,d['prepare_us']) if allowed else None,
                            commit_time=c.to_host(b,d['commit_us']) if allowed else None,
                            scheduled_apply_time=c.to_host(b,d['scheduled_us']) if allowed else None,actual_dispatch_time=dispatch.get(b),
                            can_enqueue_time={i:c.to_host(b,v['enqueue_us']) for i,v in states.items() if allowed and i in args.motors},
                            can_tx_time={i:c.to_host(b,v['tx_us']) for i,v in states.items() if allowed and i in args.motors},
                            last_confirmed_dispatch_seq=s['dispatched'] if allowed else None,dual_mcu_skew_us=skew,
                            deadline_miss_count=d['missed'],feedback_drop_count=d['feedback_drops'],watchdog_trigger_count=d['watchdogs'],
                            motor_states=states,observation_motor_states={i:observed_states[i] for i in ids},
                            mcu_diag=dict(d),clock_uncertainty_us=c.clocks[b].uncertainty(now_us()),
                            status='confirmed_can_tx' if allowed else 'state_only')
                        log.record(row)
                    c.metrics.clear()
            finally:
                gc.enable()
                if allowed:
                    if all(s['capabilities'] & 0x100 for s in c.statuses.values()):
                        c.protect('test exited: hold until explicit operator disable')
                        stop_result={'hold_requested':True,'stopped_feedback_confirmed':False,
                                     'note':'HOLD request is not proof of mechanical support'}
                        (output/'hold.json').write_text(json.dumps(stop_result,indent=2),encoding='utf-8')
                    else:
                        try:stop_result=c.stop_and_verify()
                        except Exception as exc:stop_result={'stopped_feedback_confirmed':False,'error':repr(exc)}
                        (output/'stop.json').write_text(json.dumps(stop_result,indent=2),encoding='utf-8')
                        if not stop_result['stopped_feedback_confirmed']:
                            raise RuntimeError('STOP UNCONFIRMED: use independent emergency power cut')
    except BaseException as exc:
        failure=repr(exc)
        (output/'failure.json').write_text(json.dumps(dict(error=failure,cycle=locals().get('cycle'),
           phase_ms=phase_ms,uncertain=c.uncertain if c else None,statuses=c.statuses if c else {},diagnostics=c.diags if c else {}),indent=2),encoding='utf-8')
        raise
    finally:
        stop.set()
        for w in workers:w.join(.2)
        for w in workers:
            if w.is_alive():w.terminate()
        if imu:imu.close()
        health=log.close();(output/'log_health.json').write_text(json.dumps(health),encoding='utf-8')
        if (output/'cycles.csv').exists():
            report=summarize(output/'cycles.csv');report['failure']=failure;report['log_health']=health;report['stop']=stop_result
            (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('Logs:',output)

if __name__=='__main__':main()
