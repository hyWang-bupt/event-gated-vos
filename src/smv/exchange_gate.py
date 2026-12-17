"""Value-based transfer decisions after local allocation."""
from collections import deque
from statistics import pstdev

# Window length (None means continuous), standard deviation multiplier,
# and whether the scoring rule uses risk-weighted novelty.
POLICIES = {
    "three-frame-double-deviation": (3, 2., True),
    "three-frame-single-deviation": (3, 1., True),
    "trigger-frame-double-deviation": (1, 2., True),
    "trigger-frame-single-deviation": (1, 1., True),
    "trigger-frame-half-deviation": (1, .5, True),
    "continuous-double-deviation": (None, 2., True),
    "continuous-single-deviation": (None, 1., True),
    "continuous-fixed-margin": (None, None, True),
    "trigger-frame-coverage-double-deviation": (1, 2., False),
    "no-cross-object-eviction": (0, None, False),
}


def threshold(history, k=1.0):
    return k*pstdev(history) if len(history)>=4 else 0.02


class ExchangeGate:
    def __init__(self, mode, targets):
        self.window, self.multiplier, self.use_value = POLICIES[mode]
        self.gains = {i:deque(maxlen=16) for i in targets}
        self.state = {}

    def observe(self, key, frame, reliable, confidence):
        prev = self.state.get(key)
        q = max(0., min(1., float(confidence)))
        drop = max(0., prev['q']-q) if prev else 0.
        instability = .5*(not reliable)+.25*(1-q)+.25*drop
        risk = .7*prev['risk']+.3*instability if prev else instability
        # Skip the initialization transition; require prior stable tracking.
        onset = bool(prev and prev['stable']>=2 and not reliable)
        stable = (prev['stable']+1 if prev else 1) if reliable else 0
        last = frame if onset else (prev['last_onset'] if prev else -10)
        recovery = bool(prev and stable == 2 and prev['in_gap'])
        self.state[key] = dict(q=q, reliable=reliable, risk=risk, stable=stable,
                               onset=onset, last_onset=last, recovery=recovery,
                               in_gap=onset or bool(prev and prev['in_gap'] and not recovery),
                               last_event=frame if onset or recovery else (prev['last_event'] if prev else -10))

    def choose(self, video, frame, key, entry, protected, base, reads):
        """Compare feasible replacements before applying the cross-target margin."""
        alloc = video.allocator
        history = self.gains[key]
        margin = (threshold(history, self.multiplier)
                  if self.multiplier is not None else alloc.margin)
        open_now = self.window is None or frame - self.state[key]['last_event'] < self.window

        def value(owner, time, novelty):
            anchor = time == max(video.reliable_resident[owner], default=None)
            return float(self.state[owner]['risk'] * novelty * (1 + int(anchor))), anchor

        gain, ra = value(key, entry.frame, alloc.gain(video.banks[key], entry, protected.get(key, ())))
        if not self.use_value:
            gain = float(base[3])
        history.append(gain)
        info = dict(margin=margin, event_open=open_now, candidate_gain=gain, receiver_anchor=ra,
                    base_donor=base[1], base_write=base[0], accepted=False)
        # reads is only set after warmup when a transfer changes the next read.
        if reads is None:
            return base, reads, info
        local, _ = video.select_action(frame, key, entry, protected, True)
        if not open_now:
            return local, None, info
        if self.use_value:
            _, _, options = alloc.options(video.banks, key, frame)
            costs = []
            for owner, idx, t in options:
                if owner != key and not video.can_transfer(frame, owner, t):
                    continue
                loss, anchor = value(owner, t, alloc.loss(video.banks[owner], idx, protected.get(owner, ())))
                costs.append((loss, t, owner, idx, anchor))
            if not costs:
                return local, None, info
            loss, old, donor, offset, da = min(costs)
            if donor == key:
                return local, None, info
        else:
            # Preserve temporal calibration, read checks and ordering but expose sub-margin wins.
            proposal, _ = video.select_action(frame, key, entry, protected, False, zero_margin=True)
            write, donor, offset, _, loss = proposal
            if not write or donor in (None,key):
                return local, None, info
            old = video.banks[donor].bank[offset].frame
            da = old == max(video.reliable_resident[donor], default=None)
        info.update(proposed_donor=donor, proposed_eviction=old, donor_anchor=da,
                    surplus=float(gain-loss), accepted=bool(gain > loss+margin))
        if info['accepted']:
            return (True, donor, offset, gain, loss), reads, info
        return local, None, info
