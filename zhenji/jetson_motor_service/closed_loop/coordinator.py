"""Two-board shadow coordination. Software COMMIT is explicitly not atomic."""
from copy import deepcopy
import struct
from .protocol import Frame, Op, State, SHADOW, prepare


class CoordinationError(RuntimeError):
    pass


class ShadowCoordinator:
    def __init__(self, links, clocks, *, session, enable_output=False):
        if enable_output or set(links) != {0xa1,0xb1} or not all(getattr(x,'is_shadow',False) for x in links.values()):
            raise PermissionError('v2 physical output unavailable; only host shadow engines are supported')
        if set(clocks) != set(links):
            raise ValueError('both board clock mappings are required')
        if not 0 < session < 2**64:
            raise ValueError('session')
        self.links, self.clocks, self.session = links, clocks, session
        self.fault = None
        self.uncertain = False
        self.last_status = {}
        self.sequence = 0
        self.pending = None

    def _rpc(self, frame, now):
        clock = self.clocks[frame.board]
        if clock.uncertainty(now) > 250:
            raise CoordinationError('clock uncertainty exceeds budget')
        reply = self.links[frame.board].rpc(frame, clock.board_time(now))
        if reply['request_seq'] != frame.seq:
            raise CoordinationError('pipelined response sequence mismatch')
        if reply['boot'] != clock.boot or reply['fault'] or reply['state'] == State.FAULT:
            raise CoordinationError('board reset or fault')
        if frame.op != Op.HELLO and reply['session'] != self.session:
            raise CoordinationError('session mismatch')
        self.last_status[frame.board] = reply
        return reply

    def open(self, now_us, first_tick_us):
        if self.fault:
            raise CoordinationError('fault latched; create new session and resynchronize')
        try:
            for board in self.links:
                clock = self.clocks[board]
                if clock.uncertainty(first_tick_us) > 250:
                    raise CoordinationError('target clock error exceeds budget')
                hello = self._rpc(Frame(Op.HELLO,board),now_us)
                if hello['capabilities'] & 3 != 3 or hello['state'] != State.DISARMED:
                    raise CoordinationError('explicit disarmed shadow capability required')
                reply = self._rpc(Frame(Op.OPEN,board,self.session,cycle=1,
                                  apply_us=clock.board_time(first_tick_us),
                                  payload=struct.pack('<Q',hello['boot'])),now_us)
                if reply['state'] != State.READY:
                    raise CoordinationError('open rejected')
        except Exception as exc:
            self.abort(str(exc),now_us)
            raise CoordinationError(str(exc)) from exc

    def submit(self, payloads, *, cycle, apply_us, deadline_us, now_us):
        if self.fault or self.pending is not None:
            raise CoordinationError('fault or unresolved prior action')
        if not now_us < deadline_us < apply_us:
            raise CoordinationError('expired cycle')
        self.sequence=(self.sequence+1)&0xffffffff
        seq=self.sequence
        self.pending=(seq,cycle)
        prepared={}
        try:
            for board,clock in self.clocks.items():
                if clock.uncertainty(apply_us) > 250:
                    raise CoordinationError('target clock error exceeds budget')
                frames=prepare(board,self.session,seq,cycle,clock.board_time(apply_us),
                               clock.board_time(deadline_us),payloads[board])
                for frame in frames:
                    reply=self._rpc(frame,now_us)
                if reply['state'] != State.PREPARED or reply['prepared'] != seq or reply['digest'] != frames[0].digest:
                    raise CoordinationError('PREPARE was not confirmed')
                prepared[board]=frames[0]
            # Both PREPARE confirmations precede either COMMIT; COMMIT can still split.
            self.uncertain=True
            for board,frame in prepared.items():
                reply=self._rpc(Frame(Op.COMMIT,board,self.session,seq,cycle,frame.apply_us,
                                      frame.deadline_us,frame.digest),now_us)
                if reply['state'] != State.COMMITTED or reply['committed'] != seq:
                    raise CoordinationError('COMMIT not confirmed')
            return seq
        except Exception as exc:
            self.abort(str(exc),now_us)
            raise CoordinationError(str(exc)) from exc

    def confirm_dispatch(self, now_us):
        if self.fault or self.pending is None:
            raise CoordinationError('no pending transaction')
        seq,_=self.pending
        try:
            evidence={board:self._rpc(Frame(Op.STATUS,board,self.session,seq),now_us)
                      for board in self.links}
            if any(s['dispatched'] != seq or s['enqueue_mask'] != 63 or s['state'] != State.ACTIVE
                   for s in evidence.values()):
                raise CoordinationError('both shadow dispatches not confirmed')
            self.pending=None
            self.uncertain=False
            return evidence
        except Exception as exc:
            self.abort(str(exc),now_us)
            raise CoordinationError(str(exc)) from exc

    def abort(self, reason, now_us):
        self.fault=reason
        # Best effort cancellation is NOT proof that neither board dispatched.
        for board,link in self.links.items():
            try:
                link.rpc(Frame(Op.DISARM,board,self.session,self.sequence),
                         self.clocks[board].board_time(now_us))
            except Exception:
                pass


class PolicyLedger:
    """A single unresolved candidate; does not change ONNX previous_action semantics.

    Integration must provide model-specific checkpoint/restore/commit callbacks.
    An uncertain dispatch is latched for protection, never blindly rolled back.
    """
    def __init__(self):
        self.candidate=None
        self.last_sent=None
        self.last_confirmed_dispatch=None
        self.fault=None

    def stage(self, session, sequence, *, raw_action, filtered_action, target,
              filter_state, phase, observation_previous_action):
        if self.candidate is not None or self.fault:
            raise RuntimeError('unresolved policy transaction')
        self.candidate=deepcopy(dict(session=session,sequence=sequence,
                                    raw_action=raw_action,filtered_action=filtered_action,
                                    target=target,filter_state=filter_state,phase=phase,
                                    observation_previous_action=observation_previous_action))

    def mark_sent(self):
        if self.candidate is None:
            raise RuntimeError('no candidate')
        self.last_sent=deepcopy(self.candidate)

    def confirm(self, evidence, *, commit):
        if self.candidate is None or self.fault or set(evidence)!={0xa1,0xb1}:
            raise RuntimeError('missing candidate or both board evidence')
        c=self.candidate
        if (self.last_sent is None or
            (self.last_sent['session'],self.last_sent['sequence'])!=(c['session'],c['sequence'])):
            raise RuntimeError('candidate was not marked sent')
        if any(s['session']!=c['session'] or s['dispatched']!=c['sequence'] or
               s['enqueue_mask']!=63 or s['fault'] or s['state']!=State.ACTIVE for s in evidence.values()):
            raise RuntimeError('dispatch evidence mismatch')
        # Callback receives exact model-owned data, not a reconstructed q_target action.
        try:
            commit(deepcopy(c))
        except Exception:
            self.fault='commit callback failed after dispatch; do not retry'
            raise
        self.last_confirmed_dispatch=c
        self.candidate=None

    def cancel_uncommitted(self, *, restore):
        if self.fault or (self.candidate is not None and self.last_sent is not None and
                          (self.last_sent['session'], self.last_sent['sequence']) ==
                          (self.candidate['session'], self.candidate['sequence'])):
            raise RuntimeError('sent action is uncertain; protection required')
        if self.candidate is not None:
            restore(deepcopy(self.candidate))
            self.candidate=None

    def protect_uncertain(self, reason):
        self.fault=reason
