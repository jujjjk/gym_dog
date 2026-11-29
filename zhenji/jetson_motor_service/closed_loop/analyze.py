"""Summarize traces without mixing clocks or fabricating unavailable metrics."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def distribution(values):
    values=sorted(float(v) for v in values if math.isfinite(float(v)))
    if not values:return None
    def percentile(p):
        pos=(len(values)-1)*p;lo=int(pos);hi=min(lo+1,len(values)-1)
        return values[lo]+(values[hi]-values[lo])*(pos-lo)
    return dict(n=len(values),p50=percentile(.5),p95=percentile(.95),
                p99=percentile(.99),p999=percentile(.999),max=values[-1])


def analyze(path):
    durations=defaultdict(list);ages=[];drops=[];errors=0;rows=0
    with open(path,newline='',encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['stage']=='trace_summary':
                drops.append(row['detail']);continue
            rows+=1
            start,end=int(row['start_ns']),int(row['end_ns'])
            if end<start:raise ValueError('timestamp regression')
            durations[row['stage']+':'+row['board']].append((end-start)/1000.)
            if row['age_us']:ages.append(float(row['age_us']))
            errors+=row['status'] not in ('ok','host_transfer_complete')
    return dict(rows=rows,durations_us={k:distribution(v) for k,v in durations.items()},
                observation_age_us=distribution(ages),error_rows=errors,trace_loss=drops,
                can_tx_timing=None,motor_execution_ack=None,cross_board_dispatch_skew=None,
                warning='Host trace only; absent MCU mapping/TX evidence is unavailable, not zero.')


def main():
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--output',required=True)
    a=p.parse_args();Path(a.output).write_text(json.dumps(analyze(a.csv),indent=2),encoding='utf-8')


if __name__=='__main__':main()
