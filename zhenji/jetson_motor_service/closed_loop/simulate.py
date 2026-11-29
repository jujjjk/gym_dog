"""A/B fake-clock replay using the compiled C core. Never opens SPI or CAN."""
import argparse
import csv
import json
import random
from pathlib import Path
from .native import NativeBoard,build_library
from .protocol import Frame,Op,State,IDS,motion_payload
from .timing import ClockEstimate
from .coordinator import ShadowCoordinator
from .analyze import distribution


def run(library, output, cycles=30000, seed=42):
    """600 simulated seconds at 50 Hz by default; NOT 10 min of hardware evidence."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    links={b:NativeBoard(library,b,123+b) for b in IDS}
    clocks={b:ClockEstimate(0,1,0,100000,200,123+b) for b in IDS}
    for link in links.values():link.health(0)
    coordinator=ShadowCoordinator(links,clocks,session=1)
    coordinator.open(0,20000)
    payloads={b:motion_payload(b,[(i,0.,0.,0.,20.,.5) for i in ids]) for b,ids in IDS.items()}
    random_source=random.Random(seed)
    a_periods,b_periods,skews,ages=[],[],[],[]
    last_a=last_b=None;misses=0
    with (output/'mock_ab.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['session','seq','cycle','t_obs_us','t_infer_start_us','t_infer_end_us',
                         't_prepare_us','t_commit_us','t_scheduled_us','a_dispatch_a_us',
                         'a_dispatch_b_us','b_shadow_dispatch_a_us','b_shadow_dispatch_b_us',
                         'observation_age_us','deadline_miss','clock_domain','evidence'])
        for cycle in range(1,cycles+1):
            scheduled=cycle*20000
            # Seeded synthetic budgets: useful for regression, not hardware measurements.
            infer_start=scheduled-6000;infer_end=infer_start+random_source.randint(500,2000)
            prepare_time=infer_end+200;commit_time=prepare_time+300
            a_a=infer_end+200;a_b=a_a+random_source.randint(50,200)
            for b in IDS:
                # Exact simulation mapping is renewed explicitly; real clocks need observations.
                coordinator.clocks[b]=ClockEstimate(0,1,infer_start,scheduled+100000,200,123+b)
                links[b].health(infer_start)
            seq=coordinator.submit(payloads,cycle=cycle,apply_us=scheduled,
                                   deadline_us=scheduled-1000,now_us=commit_time)
            for link in links.values():link.health(scheduled);link.tick(scheduled)
            evidence=coordinator.confirm_dispatch(scheduled)
            missed=any(s['dispatched']!=seq for s in evidence.values());misses+=missed
            if last_a is not None:a_periods.append(a_a-last_a);b_periods.append(scheduled-last_b)
            last_a,last_b=a_a,scheduled;skews.append(0);ages.append(scheduled-infer_start)
            writer.writerow([1,seq,cycle,infer_start,infer_start,infer_end,prepare_time,commit_time,
                             scheduled,a_a,a_b,scheduled,scheduled,scheduled-infer_start,
                             int(missed),'fake_common_us','simulation_only'])
    summary=dict(evidence='simulation_only',cycles=cycles,simulated_seconds=cycles*.02,seed=seed,
                 a_immediate_period_us=distribution(a_periods),b_fixed_period_us=distribution(b_periods),
                 b_shadow_skew_us=distribution(skews),observation_age_us=distribution(ages),
                 deadline_miss_rate=misses/cycles if cycles else None,
                 effective_shadow_update_hz=50*(1-misses/cycles) if cycles else None,
                 physical_can_load=None,physical_feedback_age=None,physical_can_tx_skew=None,
                 model_parity_verified=False,
                 warning='Synthetic timing budget; not a real-time Linux or physical synchronization guarantee.')
    (output/'mock_ab_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--firmware',required=True);p.add_argument('--output',required=True)
    p.add_argument('--cc',default='gcc');p.add_argument('--cycles',type=int,default=30000)
    a=p.parse_args()
    if a.cycles<=0:p.error('cycles must be positive')
    import os
    library=build_library(a.firmware,Path(a.output)/('core.dll' if os.name=='nt' else 'core.so'),a.cc)
    print(json.dumps(run(library,a.output,a.cycles),indent=2))


if __name__=='__main__':main()
