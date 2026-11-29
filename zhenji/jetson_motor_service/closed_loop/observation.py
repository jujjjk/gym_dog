"""Bounded common receive-time resampling; never claim true acquisition sync."""
from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Sample:
    time_ns: int
    values: tuple
    uncertainty_ns: int


class Observations:
    def __init__(self, channels, *, capacity=64, max_age_ns=60_000_000,
                 max_gap_ns=30_000_000, max_uncertainty_ns=250_000):
        if capacity < 2 or min(max_age_ns,max_gap_ns,max_uncertainty_ns) <= 0:
            raise ValueError('observation limits')
        self.buffers={k:deque(maxlen=capacity) for k in channels}
        if not self.buffers:
            raise ValueError('at least one required channel')
        self.max_age,self.max_gap,self.max_uncertainty=max_age_ns,max_gap_ns,max_uncertainty_ns
        self.session=None

    def reset(self, session):
        for buffer in self.buffers.values():buffer.clear()
        self.session=session

    def append(self, channel, stamp_ns, values, *, session, uncertainty_ns=0, valid=True):
        if self.session is None:
            self.reset(session)
        elif self.session!=session:
            raise ValueError('wrong observation session; explicit reset required')
        if not isinstance(stamp_ns,int) or stamp_ns<0:
            raise ValueError('invalid monotonic timestamp')
        values=tuple(float(x) for x in values)
        buffer=self.buffers[channel]
        if (not valid or not values or not all(math.isfinite(v) for v in values)
                or not 0 <= uncertainty_ns <= self.max_uncertainty):
            buffer.clear()
            raise ValueError('invalid feedback or time mapping')
        if buffer and (stamp_ns<=buffer[-1].time_ns or len(values)!=len(buffer[-1].values)):
            buffer.clear()
            raise ValueError('nonadvancing feedback or changed shape')
        buffer.append(Sample(stamp_ns,values,uncertainty_ns))

    def at(self, target_ns, now_ns, *, quaternion_channels=()):
        if not 0<=now_ns-target_ns<=self.max_age:
            raise ValueError('observation age')
        values,spans={},{}
        for name,buffer in self.buffers.items():
            left=right=None
            for sample in buffer:
                if sample.time_ns<=target_ns:left=sample
                if sample.time_ns>=target_ns:
                    right=sample;break
            if (left is None or right is None or right.time_ns>now_ns or
                now_ns-left.time_ns>self.max_age or right.time_ns-left.time_ns>self.max_gap):
                raise ValueError('missing, stale or unbracketed '+name)
            alpha=0 if left.time_ns==right.time_ns else (target_ns-left.time_ns)/(right.time_ns-left.time_ns)
            a,b=left.values,right.values
            if name in quaternion_channels:
                a,b=self._unit(a),self._unit(b)
                dot=sum(x*y for x,y in zip(a,b))
                if dot<0:b=tuple(-x for x in b);dot=-dot
                if dot<.9995:
                    angle=math.acos(min(1.,dot));s=math.sin(angle)
                    value=tuple((math.sin((1-alpha)*angle)*x+math.sin(alpha*angle)*y)/s for x,y in zip(a,b))
                else:value=tuple(x+alpha*(y-x) for x,y in zip(a,b))
                values[name]=self._unit(value)
            else:
                values[name]=tuple(x+alpha*(y-x) for x,y in zip(a,b))
            spans[name]=(left.time_ns,right.time_ns,max(left.uncertainty_ns,right.uncertainty_ns))
        return dict(session=self.session,reference_ns=target_ns,age_ns=now_ns-target_ns,
                    values=values,source_spans=spans,acquisition_sync_verified=False,
                    timestamp_meaning='mapped_receiver_arrival')

    @staticmethod
    def _unit(q):
        norm=math.sqrt(sum(x*x for x in q))
        if len(q)!=4 or norm<1e-9:
            raise ValueError('invalid quaternion')
        return tuple(x/norm for x in q)
