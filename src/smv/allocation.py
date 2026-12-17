"""Online allocation over equal-size memory records, with no access to labels."""
def novelty(descriptor, alternatives):
    similarity = max(float(descriptor @ alternative) for alternative in alternatives)
    return (1.0 - max(-1.0, min(1.0, similarity))) / 2.0


class Allocator:
    def __init__(self, method, target_ids, slots_per_target, capacity, warmup, margin):
        self.method, self.capacity = method, capacity
        self.budget = len(target_ids) * slots_per_target
        self.warmup, self.margin = warmup, margin
        self.quotas = dict.fromkeys(target_ids, slots_per_target)

    @staticmethod
    def gain(state, prediction, protected=()):
        return novelty(prediction.descriptor, [state.initial.descriptor, *protected,
                                               *(e.descriptor for e in state.bank)])

    @staticmethod
    def loss(state, index, protected=()):
        return novelty(state.bank[index].descriptor, [state.initial.descriptor, *protected, *(
            entry.descriptor for i, entry in enumerate(state.bank) if i != index)])

    def options(self, states, owner, frame, *, target_only=False):
        """Return free admission, fixed quotas, and structurally eligible evictions."""
        state = states[owner]
        fixed = frame <= self.warmup or self.method == "equal"
        limit = self.quotas[owner] if fixed else self.capacity
        # Reserve space for every target's first eligible automatic entry.
        used = sum(max(1, len(s.bank)) for s in states.values())
        if len(state.bank) < limit and (fixed or not state.bank or used < self.budget):
            return True, fixed, []

        candidates = [(object_id, index, entry.frame) for object_id, s in states.items()
                      if object_id == owner or (not target_only and not fixed
                                                and len(state.bank) < limit and len(s.bank) > 1)
                      for index, entry in enumerate(s.bank) if entry.frame < frame]
        return False, fixed, candidates

    def decide(self, states, owner, prediction, frame, *, target_only=False, protected=None,
               can_transfer=None, can_evict=None, eviction_cost=None, discard_cost=0.0):
        """Return (write, donor, index, gain, loss). Read only; caller commits."""
        protected = {} if protected is None else protected
        gain = self.gain(states[owner], prediction, protected.get(owner, ())) + discard_cost
        free, fixed, candidates = self.options(states, owner, frame, target_only=target_only)
        if free:
            return True, None, None, gain, None
        if can_evict is not None:
            candidates = [item for item in candidates if can_evict(item[0], item[2])]
        if not candidates:
            return False, None, None, gain, None
        scored = sorted((self.loss(states[obj], index, protected.get(obj, ())) +
                         (eviction_cost(obj, timestamp) if eviction_cost else 0.0), timestamp, obj, index)
                        for obj, index, timestamp in candidates)
        for loss, timestamp, donor, index in scored:
            if can_transfer is not None and donor != owner and not can_transfer(donor, timestamp):
                continue
            if gain > loss + self.margin:
                return True, donor, index, gain, loss
            return False, None, None, gain, loss
        return False, None, None, gain, None
