import csv
import math
import pytest
from closed_loop.observation import Observations
from closed_loop.coordinator import PolicyLedger
from closed_loop.analyze import distribution,analyze
from chain_diagnostics import Trace


def test_coherent_receive_time_and_quaternion_sign():
    o=Observations(['q_a','q_b','gyro','quat'])
    for name in o.buffers:
        a=(1.,0.,0.,0.) if name=='quat' else (0.,1.,2.)
        b=(-1.,0.,0.,0.) if name=='quat' else (2.,3.,4.)
        o.append(name,0,a,session=1)
        o.append(name,20_000_000,b,session=1)
    result=o.at(10_000_000,20_000_000,quaternion_channels=['quat'])
    assert result['values']['q_a']==(1.,2.,3.)
    assert result['values']['quat']==(1.,0.,0.,0.)
    assert not result['acquisition_sync_verified']
    with pytest.raises(ValueError):o.at(30_000_000,30_000_000)
    with pytest.raises(ValueError):o.at(10_000_000,100_000_000)


@pytest.mark.parametrize('case',['missing','nan','stale','reset','uncertain','repeat'])
def test_reject_bad_observation(case):
    o=Observations(['q_a','q_b'])
    o.append('q_a',0,(1.,),session=1)
    if case=='nan':
        with pytest.raises(ValueError):o.append('q_a',1,(float('nan'),),session=1)
    elif case=='uncertain':
        with pytest.raises(ValueError):o.append('q_a',1,(1.,),session=1,uncertainty_ns=999999)
    elif case=='repeat':
        with pytest.raises(ValueError):o.append('q_a',0,(1.,),session=1)
    elif case=='reset':
        with pytest.raises(ValueError):o.append('q_b',1,(1.,),session=2)
        o.reset(2)
        o.append('q_b',1,(1.,),session=2)
        assert not o.buffers['q_a']
    elif case=='stale':
        o.append('q_a',100_000_000,(1.,),session=1)
    with pytest.raises(ValueError):o.at(5,20)


def test_bounded_trace_disabled_and_output(tmp_path):
    disabled=Trace()
    disabled.record('test',0)
    assert disabled._queue.empty() and disabled._thread is None
    path=tmp_path/'trace.csv';trace=Trace(path)
    with trace.request(5):trace.record('spi',1,board='a',status='host_transfer_complete')
    trace.close()
    rows=list(csv.DictReader(path.open()))
    assert rows[0]['sequence']=='5' and rows[-1]['stage']=='trace_summary'
    report=analyze(path)
    assert report['rows']==1 and report['can_tx_timing'] is None


def test_trace_queue_overflow_is_counted_without_blocking():
    trace=Trace(capacity=1);trace.enabled=True
    trace.record('a',0);trace.record('b',0)
    assert trace.dropped==1


def test_trace_writer_failure_does_not_fail_control(tmp_path):
    path=tmp_path/'exists';path.write_text('preserve')
    trace=Trace(path);trace.close()
    assert trace.error and not trace.enabled and path.read_text()=='preserve'


def test_policy_cancel_before_send_and_uncertain_after_send():
    ledger=PolicyLedger();restored=[]
    def stage(seq):ledger.stage(1,seq,raw_action=[1],filtered_action=[2],target=[3],
                                filter_state=[4],phase=.5,observation_previous_action=[.5])
    stage(1);ledger.cancel_uncommitted(restore=restored.append)
    assert restored[0]['filter_state']==[4]
    stage(2);ledger.mark_sent()
    with pytest.raises(RuntimeError):ledger.cancel_uncommitted(restore=restored.append)
    ledger.protect_uncertain('partial commit')
    with pytest.raises(RuntimeError):stage(3)


def test_percentiles_are_not_averages():
    d=distribution(range(1001))
    assert d['p50']==500 and d['p99']==990 and d['p999']==999 and d['max']==1000
