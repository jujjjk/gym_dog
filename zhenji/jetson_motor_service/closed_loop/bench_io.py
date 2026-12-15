"""Real receiver IMU alignment, bounded logging and measured summary."""
import csv,json,multiprocessing as mp,os,queue,threading,time
from pathlib import Path
from .observation import Observations
from .analyze import distribution

FIELDS=('mode','cycle','board','host_time_us','policy_cycle_dt_ms','observation_age_ms','imu_timestamp',
        'motor_feedback_timestamp','spi_rtt_ms','mcu_receive_time','action_seq','prepare_time','commit_time',
        'scheduled_apply_time','actual_dispatch_time','can_enqueue_time','can_tx_time','last_confirmed_dispatch_seq',
        'dual_mcu_skew_us','deadline_miss_count','feedback_drop_count','watchdog_trigger_count',
        'motor_states','observation_motor_states','mcu_diag','clock_uncertainty_us','status')

_JSON_COLS=('can_enqueue_time','can_tx_time','motor_states','observation_motor_states','mcu_diag')

def _format_row(row):
    for k in _JSON_COLS:
        v=row.get(k)
        if isinstance(v,dict):row[k]=json.dumps(v)
    return row

def _csv_process_main(path_str,q,status_conn):
    if hasattr(os,'sched_setscheduler'):
        try:os.sched_setscheduler(0,os.SCHED_OTHER,os.sched_param(0))
        except OSError:pass
    if hasattr(os,'sched_setaffinity'):
        try:os.sched_setaffinity(0,{1})
        except OSError:pass
    err=None
    try:
        with Path(path_str).open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
            while True:
                row=q.get()
                if row is None:break
                w.writerow(_format_row(row))
    except Exception as exc:
        err=str(exc)
    try:status_conn.send(err)
    except Exception:pass
    status_conn.close()

class CsvLog:
    def __init__(self,path,*,use_process=False):
        self.path=Path(path);self.dropped=0;self.error=None;self.use_process=use_process
        if use_process:
            ctx=mp.get_context('spawn')
            self.queue=ctx.Queue(4096)
            self._parent_status,child_status=ctx.Pipe(duplex=False)
            self.proc=ctx.Process(target=_csv_process_main,args=(str(self.path),self.queue,child_status),daemon=True)
            self.proc.start();child_status.close()
        else:
            self.queue=queue.Queue(2048);self.stopped=threading.Event()
            self.thread=threading.Thread(target=self._write,daemon=True);self.thread.start()
    def _write(self):
        try:
            with self.path.open('x',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
                while not self.stopped.is_set() or not self.queue.empty():
                    try:w.writerow(_format_row(self.queue.get(timeout=.1)))
                    except queue.Empty:f.flush()
        except Exception as exc:self.error=str(exc)
    def record(self,row):
        try:self.queue.put_nowait(row)
        except queue.Full:self.dropped+=1
    def close(self):
        if self.use_process:
            try:self.queue.put(None,timeout=2)
            except Exception:pass
            self.proc.join(10)
            if self._parent_status.poll(1):self.error=self._parent_status.recv()
            self._parent_status.close()
            alive=self.proc.is_alive()
            if alive:self.proc.terminate()
            return dict(dropped=self.dropped,error=self.error,writer_alive=alive)
        self.stopped.set();self.thread.join(2)
        return dict(dropped=self.dropped,error=self.error,writer_alive=self.thread.is_alive())

class ImuReader:
    def __init__(self,port='/dev/myimu'):
        # Pure serial interface: imports no ROS or ONNX runtime.
        from mydog_policy.rs01_timestamped_imu import QuaternionFrameStampedImu
        self.device=QuaternionFrameStampedImu(port=port);self.device.start()
        if not self.device.wait_until_ready():self.device.stop();raise RuntimeError('IMU not ready')
        self.history=Observations(['gyro','quat'],max_gap_ns=150_000_000,max_age_ns=200_000_000,max_uncertainty_ns=2_500_000);self.seen={}
    def at(self,reference_us,now_us):
        frames=self.device.get_frame_history()
        for key,items in frames.items():
            for stamp,values in items:
                ns=round(stamp*1e9)
                if ns>self.seen.get(key,-1):
                    self.history.append(key,ns,values,session=1);self.seen[key]=ns
        now_ns=max(round(now_us*1000),time.monotonic_ns())
        ref_ns=min(round(reference_us*1000),min(self.seen.values())) if len(self.seen)==2 else round(reference_us*1000)
        result=self.history.at(ref_ns,now_ns,quaternion_channels=['quat'])
        return dict(reference_us=ref_ns/1000,values=result['values'],source_spans=result['source_spans'])
    def close(self):self.device.stop()

def summarize(path):
    with open(path,newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    columns=('policy_cycle_dt_ms','observation_age_ms','spi_rtt_ms','dual_mcu_skew_us','clock_uncertainty_us')
    result={'evidence':'hardware_host_and_mcu_telemetry','rows':len(rows),'metrics':{}}
    for key in columns:result['metrics'][key]=distribution([float(r[key]) for r in rows if r.get(key)])
    result['mcu_period_us']={};result['mcu_period_abs_error_us']={}
    for board in ('161','177'):
        selected=[r for r in rows if r['board']==board and r.get('mcu_diag') and r['status']=='confirmed_can_tx']
        times=[json.loads(r['mcu_diag'])['dispatch_us'] for r in selected]
        dt=[(b-a)&0xffffffff for a,b in zip(times,times[1:])]
        result['mcu_period_us'][board]=distribution(dt)
        result['mcu_period_abs_error_us'][board]=distribution([abs(x-20000) for x in dt])
    confirmed=[r for r in rows if r['status']=='confirmed_can_tx']
    result['effective_dispatch_hz']={}
    for b in ('161','177'):
        times=[float(r['actual_dispatch_time']) for r in confirmed if r['board']==b]
        result['effective_dispatch_hz'][b]=(len(times)-1)*1e6/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else None
    ages=[];latencies=[];lateness=[]
    for r in confirmed:
        d=json.loads(r['mcu_diag']);lateness.append((d['dispatch_us']-d['scheduled_us'])&0xffffffff)
        enq=json.loads(r['can_enqueue_time']);tx=json.loads(r['can_tx_time'])
        latencies.extend(tx[k]-v for k,v in enq.items() if k in tx)
        states=json.loads(r['observation_motor_states'])
        ages.extend((float(r['host_time_us'])-v['host_stamp_us'])/1000 for v in states.values())
    result['metrics']['dispatch_lateness_us']=distribution(lateness)
    result['metrics']['can_queue_to_tx_us']=distribution(latencies)
    result['metrics']['motor_feedback_age_at_log_ms']=distribution(ages)
    result['can_bus_utilization']=None # No bus-wide RX/TX bit counter; do not invent a percentage.
    result['deadline_miss_count']=sum(max([int(r['deadline_miss_count']) for r in rows if r['board']==b and r.get('deadline_miss_count')] or [0]) for b in ('161','177'))
    cycles=len(set(r['cycle'] for r in rows))
    result['board_deadline_miss_ratio']=result['deadline_miss_count']/(2*cycles) if cycles else None
    result['motor_execution_ack']=None
    result['warning']='CAN TX is not a motor target-application ACK. Inspect clock error, log loss and fault records.'
    return result
