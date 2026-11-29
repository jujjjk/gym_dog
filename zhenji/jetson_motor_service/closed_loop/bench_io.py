"""Real receiver IMU alignment, bounded logging and measured summary."""
import csv,json,queue,threading,time
from pathlib import Path
from .observation import Observations
from .analyze import distribution

FIELDS=('mode','cycle','board','host_time_us','policy_cycle_dt_ms','observation_age_ms','imu_timestamp',
        'motor_feedback_timestamp','spi_rtt_ms','mcu_receive_time','action_seq','prepare_time','commit_time',
        'scheduled_apply_time','actual_dispatch_time','can_enqueue_time','can_tx_time','last_confirmed_dispatch_seq',
        'dual_mcu_skew_us','deadline_miss_count','feedback_drop_count','watchdog_trigger_count',
        'motor_states','clock_uncertainty_us','status')

class CsvLog:
    def __init__(self,path):
        self.path=Path(path);self.queue=queue.Queue(2048);self.dropped=0;self.error=None
        self.stopped=threading.Event();self.thread=threading.Thread(target=self._write,daemon=True);self.thread.start()
    def _write(self):
        try:
            with self.path.open('x',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
                while not self.stopped.is_set() or not self.queue.empty():
                    try:w.writerow(self.queue.get(timeout=.1))
                    except queue.Empty:f.flush()
        except Exception as exc:self.error=str(exc)
    def record(self,row):
        try:self.queue.put_nowait(row)
        except queue.Full:self.dropped+=1
    def close(self):
        self.stopped.set();self.thread.join(2)
        return dict(dropped=self.dropped,error=self.error,writer_alive=self.thread.is_alive())

class ImuReader:
    def __init__(self,port='/dev/myimu'):
        # Pure serial interface: imports no ROS or ONNX runtime.
        from mydog_policy.rs01_timestamped_imu import QuaternionFrameStampedImu
        self.device=QuaternionFrameStampedImu(port=port);self.device.start()
        if not self.device.wait_until_ready():self.device.stop();raise RuntimeError('IMU not ready')
        self.history=Observations(['gyro','quat']);self.seen={}
    def at(self,reference_us,now_us):
        frames=self.device.get_frame_history()
        for key,items in frames.items():
            for stamp,values in items:
                ns=round(stamp*1e9)
                if ns>self.seen.get(key,-1):
                    self.history.append(key,ns,values,session=1);self.seen[key]=ns
        ref=min(reference_us,min(self.seen.values())/1000) if len(self.seen)==2 else reference_us
        result=self.history.at(round(ref*1000),round(now_us*1000),quaternion_channels=['quat'])
        return dict(reference_us=ref,values=result['values'],source_spans=result['source_spans'])
    def close(self):self.device.stop()

def summarize(path):
    with open(path,newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    columns=('policy_cycle_dt_ms','observation_age_ms','spi_rtt_ms','dual_mcu_skew_us','clock_uncertainty_us')
    result={'evidence':'hardware_host_and_mcu_telemetry','rows':len(rows),'metrics':{}}
    for key in columns:result['metrics'][key]=distribution([float(r[key]) for r in rows if r.get(key)])
    result['mcu_period_us']={};result['mcu_period_abs_error_us']={}
    for board in ('161','177'):
        times=[float(r['actual_dispatch_time']) for r in rows if r['board']==board and r.get('actual_dispatch_time') and r['status']=='confirmed_can_tx']
        dt=[b-a for a,b in zip(times,times[1:])]
        result['mcu_period_us'][board]=distribution(dt)
        result['mcu_period_abs_error_us'][board]=distribution([abs(x-20000) for x in dt])
    result['deadline_miss_count']=sum(max([int(r['deadline_miss_count']) for r in rows if r['board']==b and r.get('deadline_miss_count')] or [0]) for b in ('161','177'))
    cycles=len(set(r['cycle'] for r in rows))
    result['board_deadline_miss_ratio']=result['deadline_miss_count']/(2*cycles) if cycles else None
    result['motor_execution_ack']=None
    result['warning']='CAN TX is not a motor target-application ACK. Inspect clock error, log loss and fault records.'
    return result
