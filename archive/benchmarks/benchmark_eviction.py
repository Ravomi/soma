"""Benchmark eviction policies for fixed-capacity slot memory (Issue #17).

Compares four policies under identical slot capacity with explicit metadata
byte accounting:
  - ``fifo``: evict oldest inserted slot
  - ``lru``: evict least recently accessed/queried slot
  - ``lfu``: evict least frequently queried slot (tie-break: oldest insert)
  - ``freq_recency``: decayed frequency + recency score
    ``score_i(t) = score_i * exp(-alpha * (t - last_i))``

Scenarios:
  - ``zipf_stable``: skewed Zipf-like query distribution (hot keys stay hot)
  - ``shift``: mid-stream popularity shift (old hot keys become cold, new keys become hot)
  - ``uniform``: uniform query control across all keys

Every returned hit is checked against a ground-truth dict so stale values
after an overwrite are explicitly caught (``stale_count`` must be ``0``).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass

SLOT_PAYLOAD_BYTES = 4  # uint16 key_id + uint16 value_id

POLICY_META_BYTES = {
    'fifo': 4,          # uint32 insert_step
    'lru': 4,           # uint32 last_access_step
    'lfu': 6,           # uint16 hit_count + uint32 insert_step
    'freq_recency': 6,  # fp16 decayed_score + uint32 last_access_step
}


@dataclass
class Slot:
    key: int
    value: int
    insert_step: int
    last_access_step: int
    hit_count: int = 0
    score: float = 1.0


class SlotMemory:
    """Fixed-capacity key-value slot table with pluggable eviction policy."""

    def __init__(self, capacity: int, policy: str, *, decay_alpha: float = 0.02):
        if capacity < 1:
            raise ValueError('capacity must be positive')
        if policy not in POLICY_META_BYTES:
            raise ValueError(f'Unknown policy: {policy}')
        self.capacity = capacity
        self.policy = policy
        self.decay_alpha = decay_alpha
        self.slots: dict[int, Slot] = {}

    @property
    def total_bytes(self) -> int:
        return self.capacity * (SLOT_PAYLOAD_BYTES + POLICY_META_BYTES[self.policy])

    @property
    def meta_bytes(self) -> int:
        return self.capacity * POLICY_META_BYTES[self.policy]

    def _decayed_score(self, slot: Slot, step: int) -> float:
        dt = max(0, step - slot.last_access_step)
        return slot.score * math.exp(-self.decay_alpha * dt)

    def _choose_victim(self, step: int) -> int:
        if self.policy == 'fifo':
            return min(self.slots, key=lambda k: self.slots[k].insert_step)
        if self.policy == 'lru':
            return min(self.slots, key=lambda k: self.slots[k].last_access_step)
        if self.policy == 'lfu':
            return min(
                self.slots,
                key=lambda k: (self.slots[k].hit_count, self.slots[k].insert_step),
            )
        if self.policy == 'freq_recency':
            return min(
                self.slots,
                key=lambda k: (self._decayed_score(self.slots[k], step), self.slots[k].insert_step),
            )
        raise AssertionError(self.policy)

    def write(self, key: int, value: int, step: int) -> None:
        if key in self.slots:
            slot = self.slots[key]
            slot.value = value
            if self.policy == 'lru':
                slot.last_access_step = step
            elif self.policy == 'freq_recency':
                slot.score = self._decayed_score(slot, step) + 1.0
                slot.last_access_step = step
            return

        if len(self.slots) >= self.capacity:
            victim = self._choose_victim(step)
            del self.slots[victim]

        self.slots[key] = Slot(
            key=key,
            value=value,
            insert_step=step,
            last_access_step=step,
            hit_count=0,
            score=1.0,
        )

    def query(self, key: int, step: int) -> int | None:
        slot = self.slots.get(key)
        if slot is None:
            return None
        slot.hit_count += 1
        if self.policy == 'freq_recency':
            slot.score = self._decayed_score(slot, step) + 1.0
        slot.last_access_step = step
        return slot.value


def _zipf_weights(num_keys: int, exponent: float = 1.4, reverse: bool = False) -> list[float]:
    ranks = range(num_keys)
    w = [1.0 / ((r + 1) ** exponent) for r in ranks]
    if reverse:
        w.reverse()
    return w


def generate_trace(
    *,
    scenario: str,
    num_keys: int = 12,
    num_steps: int = 1000,
    write_prob: float = 0.25,
    overwrite_prob: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[str, int, int | None, bool]], set[int]]:
    """Generate a deterministic event trace of ``(op, key, val, is_hot)``.

    Starts by inserting every key once so ground truth is populated, then
    interleaves queries, cold/hot writes, and explicit overwrites.
    """
    rng = random.Random(seed)
    events: list[tuple[str, int, int | None, bool]] = []
    version = 1

    # Hot keys are top-3 by query weight in the active phase.
    zipf_fwd = _zipf_weights(num_keys, exponent=1.4, reverse=False)
    zipf_rev = _zipf_weights(num_keys, exponent=1.4, reverse=True)
    uniform_w = [1.0] * num_keys

    hot_phase1 = {0, 1, 2}
    hot_phase2 = {num_keys - 3, num_keys - 2, num_keys - 1}

    # Initial warmup writes (all keys)
    init_order = list(range(num_keys))
    rng.shuffle(init_order)
    for k in init_order:
        events.append(('write', k, version, k in hot_phase1))
        version += 1

    midpoint = num_steps // 2
    for t in range(num_steps):
        if scenario == 'zipf_stable':
            weights = zipf_fwd
            hot_set = hot_phase1
        elif scenario == 'shift':
            weights = zipf_fwd if t < midpoint else zipf_rev
            hot_set = hot_phase1 if t < midpoint else hot_phase2
        elif scenario == 'uniform':
            weights = uniform_w
            hot_set = hot_phase1
        else:
            raise ValueError(f'Unknown scenario: {scenario}')

        r = rng.random()
        if r < overwrite_prob:
            # Overwrite a hot key frequently to test stale-value safety
            k = rng.choices(range(num_keys), weights=weights, k=1)[0]
            events.append(('write', k, version, k in hot_set))
            version += 1
        elif r < write_prob:
            # Write a random key (often cold, creating cache pressure)
            k = rng.randrange(num_keys)
            events.append(('write', k, version, k in hot_set))
            version += 1
        else:
            k = rng.choices(range(num_keys), weights=weights, k=1)[0]
            events.append(('query', k, None, k in hot_set))

    return events, hot_phase1


def run_single(
    *,
    scenario: str,
    policy: str,
    seed: int,
    capacity: int = 4,
    num_keys: int = 12,
    num_steps: int = 1000,
) -> dict:
    events, _ = generate_trace(
        scenario=scenario,
        num_keys=num_keys,
        num_steps=num_steps,
        seed=seed,
    )
    mem = SlotMemory(capacity=capacity, policy=policy)
    truth: dict[int, int] = {}

    hits = misses = stale = 0
    hot_hits = hot_total = 0
    cold_hits = cold_total = 0
    overwrite_queries = overwrite_consistent = 0
    ever_overwritten: set[int] = set()

    for step, (op, key, val, is_hot) in enumerate(events):
        if op == 'write':
            assert val is not None
            if key in truth:
                ever_overwritten.add(key)
            truth[key] = val
            mem.write(key, val, step)
        else:
            got = mem.query(key, step)
            expected = truth[key]
            is_hit = got is not None
            if is_hit:
                if got != expected:
                    stale += 1
                else:
                    hits += 1
            else:
                misses += 1

            if is_hot:
                hot_total += 1
                if is_hit and got == expected:
                    hot_hits += 1
            else:
                cold_total += 1
                if is_hit and got == expected:
                    cold_hits += 1

            if key in ever_overwritten and is_hit:
                overwrite_queries += 1
                if got == expected:
                    overwrite_consistent += 1

    total_q = hits + misses + stale
    return {
        'scenario': scenario,
        'policy': policy,
        'seed': seed,
        'capacity': capacity,
        'num_keys': num_keys,
        'payload_bytes': capacity * SLOT_PAYLOAD_BYTES,
        'meta_bytes': mem.meta_bytes,
        'total_bytes': mem.total_bytes,
        'queries': total_q,
        'hit_rate': round(100.0 * hits / max(1, total_q), 2),
        'hot_hit_rate': round(100.0 * hot_hits / max(1, hot_total), 2),
        'cold_hit_rate': round(100.0 * cold_hits / max(1, cold_total), 2),
        'stale_count': stale,
        'overwrite_consistency': round(
            100.0 * overwrite_consistent / max(1, overwrite_queries), 2
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Benchmark fixed-capacity slot eviction policies.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--capacity', type=int, default=4)
    parser.add_argument('--num-keys', type=int, default=12)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--out', type=str, default=None, help='Optional JSONL output path')
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    scenarios = ('zipf_stable', 'shift', 'uniform')
    policies = ('fifo', 'lru', 'lfu', 'freq_recency')

    rows = []
    for scenario in scenarios:
        for policy in policies:
            for seed in args.seeds:
                row = run_single(
                    scenario=scenario,
                    policy=policy,
                    seed=seed,
                    capacity=args.capacity,
                    num_keys=args.num_keys,
                    num_steps=args.steps,
                )
                rows.append(row)
                print(json.dumps(row))

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')

    print('--- summary (mean across seeds) ---')
    for scenario in scenarios:
        print(f'[{scenario}]')
        for policy in policies:
            sub = [r for r in rows if r['scenario'] == scenario and r['policy'] == policy]
            print(
                f"  {policy:12s}: hit={statistics.mean(r['hit_rate'] for r in sub):5.2f}% "
                f"(hot={statistics.mean(r['hot_hit_rate'] for r in sub):5.2f}%, "
                f"cold={statistics.mean(r['cold_hit_rate'] for r in sub):5.2f}%) | "
                f"stale={sum(r['stale_count'] for r in sub)} | "
                f"ow_consist={statistics.mean(r['overwrite_consistency'] for r in sub):6.2f}% | "
                f"bytes={sub[0]['total_bytes']}B (meta={sub[0]['meta_bytes']}B)"
            )


if __name__ == '__main__':
    main()
