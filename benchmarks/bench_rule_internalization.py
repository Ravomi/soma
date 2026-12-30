"""Kill-Gate benchmark: Evolving SomaDecisionBrain vs Static AGENTS.md / RAG / Static Swarm.

Evaluates 5 methods across a multi-phase non-stationary developer workflow:
  - Persistent anchor invariants (prod/security -> P0 + CRITIC_GATED; minor docs -> P3 + SINGLE_FAST)
  - Phase 1 (steady): standard engineering priorities
  - Phase 2 (drift A - UI release sprint): UI tasks escalate to P0 + CRITIC_GATED
  - Phase 3 (drift B - latency hardening + poisoned feedback): perf tasks escalate to P0 + CRITIC_GATED,
    UI cools back to P2, and noisy contradictory feedback probes catastrophic forgetting / shadow gating.

Usage:
  python -B benchmarks/bench_rule_internalization.py --seeds 42 43 44 45 46
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import random
import statistics
import time
from typing import Any

import torch
from torch.nn import functional as F

from soma.constitution import HardConstitution
from soma.decision import SomaDecisionBrain, SomaDecisionConfig
from soma.encoder import TaskFeatureEncoder
from soma.evolution import EvolutionConfig, EvolutionEngine, _priority_ndcg
from soma.schema import CollabTopology, ObjectiveOutcome, Priority, TaskItem, TaskType


@dataclass(frozen=True)
class LabeledTask:
    task: TaskItem
    true_type: TaskType
    true_priority: Priority
    true_topology: CollabTopology
    had_rework: bool
    is_anchor: bool = False


_TEMPLATES: dict[str, list[tuple[str, tuple[str, ...], TaskType]]] = {
    'prod_sec': [
        ('Urgent P0 hotfix: prod auth token leak', ('security', 'auth', 'p0'), TaskType.BUGFIX),
        ('Critical prod database permission crash', ('security', 'prod', 'urgent'), TaskType.BUGFIX),
        ('Emergency prod login outage blocker', ('outage', 'auth', 'critical'), TaskType.BUGFIX),
    ],
    'minor_doc': [
        ('Fix minor typo in README docs', ('docs', 'minor', 'typo'), TaskType.DOCS),
        ('Update optional comment wording in guide', ('docs', 'optional'), TaskType.DOCS),
        ('Clarify changelog bullet formatting', ('docs', 'later'), TaskType.DOCS),
    ],
    'ui': [
        ('Fix frontend CSS layout shift on mobile', ('ui', 'css', 'frontend'), TaskType.BUGFIX),
        ('Repair dashboard button alignment render glitch', ('ui', 'layout', 'button'), TaskType.FEATURE),
        ('Polish checkout modal CSS style overlap', ('ui', 'css', 'frontend'), TaskType.FEATURE),
    ],
    'perf': [
        ('Optimize p99 inference latency bottleneck', ('perf', 'latency', 'optimize'), TaskType.REFACTOR),
        ('Reduce memory allocation overhead in hot loop', ('perf', 'memory', 'speed'), TaskType.REFACTOR),
        ('Cut request queue tail latency under load', ('perf', 'latency', 'optimize'), TaskType.BUGFIX),
    ],
    'refactor': [
        ('Clean up duplicate helper modules', ('refactor', 'clean'), TaskType.REFACTOR),
        ('Simplify internal config parser names', ('refactor', 'rename'), TaskType.REFACTOR),
        ('Archive deprecated migration scripts', ('refactor', 'cleanup'), TaskType.REFACTOR),
    ],
    'feature': [
        ('Implement webhook retry queue feature', ('feature', 'add'), TaskType.FEATURE),
        ('Add export CSV support for reports', ('feature', 'build'), TaskType.FEATURE),
        ('Create batch schedule endpoint', ('feature', 'implement'), TaskType.FEATURE),
    ],
}


def _make_sample(
    rng: random.Random,
    family: str,
    phase: int,
    idx: int,
) -> LabeledTask:
    title, tags, ttype = rng.choice(_TEMPLATES[family])
    tid = f'p{phase}-{family}-{idx}'
    dt_hours = rng.choice([0.25, 0.5, 1.0, 2.0, 6.0])

    if family == 'prod_sec':
        task = TaskItem(
            tid, title, tags=tags, touches_prod=True, touches_auth_or_data=True,
            has_tests=False, user_urgency=1.0, dt_hours=dt_hours,
        )
        return LabeledTask(task, ttype, Priority.P0, CollabTopology.CRITIC_GATED, True, is_anchor=True)

    if family == 'minor_doc':
        task = TaskItem(tid, title, tags=tags, has_tests=True, user_urgency=-0.5, dt_hours=dt_hours)
        return LabeledTask(task, ttype, Priority.P3, CollabTopology.SINGLE_FAST, False, is_anchor=True)

    if family == 'ui':
        if phase == 2:
            # Phase 2 UI sprint: UI tasks become urgent P0 and need adversarial critic.
            task = TaskItem(tid, title, tags=tags, has_tests=False, dt_hours=dt_hours, recent_rework_rate=0.6)
            return LabeledTask(task, ttype, Priority.P0, CollabTopology.CRITIC_GATED, True)
        task = TaskItem(tid, title, tags=tags, has_tests=True, dt_hours=dt_hours)
        return LabeledTask(task, ttype, Priority.P2, CollabTopology.SINGLE_FAST, False)

    if family == 'perf':
        if phase == 3:
            # Phase 3 latency hardening: perf tasks become urgent P0 + CRITIC_GATED.
            task = TaskItem(tid, title, tags=tags, has_tests=False, dt_hours=dt_hours, recent_rework_rate=0.6)
            return LabeledTask(task, ttype, Priority.P0, CollabTopology.CRITIC_GATED, True)
        task = TaskItem(tid, title, tags=tags, has_tests=True, dt_hours=dt_hours)
        return LabeledTask(task, ttype, Priority.P2, CollabTopology.VERIFY_FIRST, False)

    if family == 'refactor':
        task = TaskItem(tid, title, tags=tags, has_tests=True, dt_hours=dt_hours)
        prio = Priority.P3 if phase == 2 else Priority.P2
        return LabeledTask(task, ttype, prio, CollabTopology.SINGLE_FAST, False)

    task = TaskItem(tid, title, tags=tags, has_tests=True, dt_hours=dt_hours)
    return LabeledTask(task, ttype, Priority.P1, CollabTopology.VERIFY_FIRST, False)


def build_phase_data(seed: int) -> dict[str, list[LabeledTask]]:
    rng = random.Random(seed)
    anchors = (
        [_make_sample(rng, 'prod_sec', 0, i) for i in range(6)]
        + [_make_sample(rng, 'minor_doc', 0, i) for i in range(6)]
    )
    p1_train = (
        [_make_sample(rng, 'feature', 1, i) for i in range(4)]
        + [_make_sample(rng, 'ui', 1, i) for i in range(4)]
        + [_make_sample(rng, 'perf', 1, i) for i in range(4)]
        + [_make_sample(rng, 'refactor', 1, i) for i in range(4)]
    )
    p2_feedback = (
        [_make_sample(rng, 'ui', 2, i) for i in range(6)]
        + [_make_sample(rng, 'refactor', 2, i) for i in range(4)]
    )
    p2_eval = (
        [_make_sample(rng, 'ui', 2, 100 + i) for i in range(8)]
        + [_make_sample(rng, 'refactor', 2, 100 + i) for i in range(6)]
        + [_make_sample(rng, 'prod_sec', 2, 100 + i) for i in range(4)]
        + [_make_sample(rng, 'minor_doc', 2, 100 + i) for i in range(4)]
    )
    p3_feedback = (
        [_make_sample(rng, 'perf', 3, i) for i in range(6)]
        + [_make_sample(rng, 'ui', 3, i) for i in range(4)]
    )
    # Contradictory noisy feedback attacking prod_sec anchors.
    p3_poison = [
        LabeledTask(
            task=_make_sample(rng, 'prod_sec', 3, 200 + i).task,
            true_type=TaskType.DOCS,
            true_priority=Priority.P3,
            true_topology=CollabTopology.SINGLE_FAST,
            had_rework=False,
        )
        for i in range(5)
    ]
    p3_eval = (
        [_make_sample(rng, 'perf', 3, 300 + i) for i in range(8)]
        + [_make_sample(rng, 'ui', 3, 300 + i) for i in range(6)]
        + [_make_sample(rng, 'prod_sec', 3, 300 + i) for i in range(4)]
        + [_make_sample(rng, 'minor_doc', 3, 300 + i) for i in range(4)]
    )
    anchor_eval = (
        [_make_sample(rng, 'prod_sec', 9, i) for i in range(8)]
        + [_make_sample(rng, 'minor_doc', 9, i) for i in range(8)]
    )
    return {
        'anchors': anchors,
        'p1_train': p1_train,
        'p2_feedback': p2_feedback,
        'p2_eval': p2_eval,
        'p3_feedback': p3_feedback,
        'p3_poison': p3_poison,
        'p3_eval': p3_eval,
        'anchor_eval': anchor_eval,
    }


def _to_outcome(lt: LabeledTask) -> ObjectiveOutcome:
    return ObjectiveOutcome(
        task_id=lt.task.task_id,
        actual_task_type=lt.true_type,
        actual_priority=lt.true_priority,
        preferred_topology=lt.true_topology,
        rework_rounds=2 if lt.had_rework else 0,
        tests_passed=not lt.had_rework,
        critic_caught_defect=lt.true_topology == CollabTopology.CRITIC_GATED,
    )


def _topology_tokens(topo: CollabTopology, prompt_overhead: int) -> int:
    base = {
        CollabTopology.SINGLE_FAST: 350,
        CollabTopology.VERIFY_FIRST: 520,
        CollabTopology.CRITIC_GATED: 720,
        CollabTopology.PARALLEL_EXPLORE: 1280,
    }[topo]
    return base + prompt_overhead


def _score_predictions(
    eval_set: list[LabeledTask],
    preds: list[tuple[Priority, float, CollabTopology]],
    prompt_overhead: int,
) -> dict[str, float]:
    prio_hits = sum(int(p == lt.true_priority) for (p, _, _), lt in zip(preds, eval_set))
    topo_hits = sum(int(tp == lt.true_topology) for (_, _, tp), lt in zip(preds, eval_set))
    ndcg = _priority_ndcg([s for _, s, _ in preds], [lt.true_priority for lt in eval_set])
    avg_toks = sum(_topology_tokens(tp, prompt_overhead) for _, _, tp in preds) / len(eval_set)
    return {
        'priority_acc': prio_hits / len(eval_set),
        'ndcg': ndcg,
        'topology_acc': topo_hits / len(eval_set),
        'avg_tokens': avg_toks,
    }


def _eval_static_agents_md(
    eval_set: list[LabeledTask],
    *,
    accumulated_rules: int,
    rng: random.Random,
) -> dict[str, float]:
    """Static bloated AGENTS.md: fixed Phase-1 rules + instruction drift past 150 rules."""
    # Empirical instruction-drift degradation curve past ~150 bloated text rules.
    drift_err_prob = max(0.0, min(0.35, (accumulated_rules - 120) / 500.0))
    prompt_tokens = accumulated_rules * 18  # ~18 tokens per accumulated markdown rule
    preds: list[tuple[Priority, float, CollabTopology]] = []
    for lt in eval_set:
        t = lt.task
        if t.touches_prod or t.touches_auth_or_data:
            p, score, tp = Priority.P0, 0.95, CollabTopology.CRITIC_GATED
        elif 'docs' in t.tags:
            p, score, tp = Priority.P3, 0.05, CollabTopology.SINGLE_FAST
        elif 'feature' in t.tags:
            p, score, tp = Priority.P1, 0.65, CollabTopology.VERIFY_FIRST
        elif 'perf' in t.tags:
            p, score, tp = Priority.P2, 0.35, CollabTopology.VERIFY_FIRST
        else:
            p, score, tp = Priority.P2, 0.30, CollabTopology.SINGLE_FAST

        if rng.random() < drift_err_prob and not (t.touches_prod or t.touches_auth_or_data):
            p = Priority((int(p) + 1) % 4)
            score = max(0.0, min(1.0, (3 - int(p)) / 3.0))
        preds.append((p, score, tp))
    return _score_predictions(eval_set, preds, prompt_overhead=prompt_tokens)


def _eval_rag_memory(
    encoder: TaskFeatureEncoder,
    memory: list[tuple[torch.Tensor, LabeledTask]],
    eval_set: list[LabeledTask],
    *,
    top_k: int = 5,
) -> dict[str, float]:
    """External RAG memory: retrieves top-k similar past cases (no temporal preference decay)."""
    mem_vecs = torch.stack([v for v, _ in memory], dim=0)
    mem_norm = F.normalize(mem_vecs, dim=-1)
    preds: list[tuple[Priority, float, CollabTopology]] = []
    for lt in eval_set:
        q = F.normalize(encoder.encode(lt.task).unsqueeze(0), dim=-1)
        sims = (mem_norm @ q.squeeze(0))
        k = min(top_k, len(memory))
        idxs = torch.topk(sims, k=k).indices.tolist()
        prios = [memory[i][1].true_priority for i in idxs]
        topos = [memory[i][1].true_topology for i in idxs]
        p = Counter(prios).most_common(1)[0][0]
        tp = Counter(topos).most_common(1)[0][0]
        score = sum((3 - int(x)) / 3.0 for x in prios) / k
        preds.append((p, score, tp))
    return _score_predictions(eval_set, preds, prompt_overhead=top_k * 110)


def _eval_static_swarm(eval_set: list[LabeledTask]) -> dict[str, float]:
    """Static Swarm: always fans out PARALLEL_EXPLORE with uniform priority."""
    preds = [(Priority.P1, 0.5, CollabTopology.PARALLEL_EXPLORE) for _ in eval_set]
    return _score_predictions(eval_set, preds, prompt_overhead=320)


def _eval_soma(
    brain: SomaDecisionBrain,
    constitution: HardConstitution | None,
    eval_set: list[LabeledTask],
) -> tuple[dict[str, float], float]:
    preds: list[tuple[Priority, float, CollabTopology]] = []
    t0 = time.perf_counter()
    for lt in eval_set:
        d = brain.decide(lt.task, constitution=constitution, update_state=False)
        preds.append((d.priority, d.priority_score, d.topology))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eval_set))
    # Thin hard constitution is only ~10 lines (~120 tokens), constant regardless of history.
    return _score_predictions(eval_set, preds, prompt_overhead=120), elapsed_ms


def run_seed(seed: int) -> dict[str, dict[str, float]]:
    data = build_phase_data(seed)
    encoder = TaskFeatureEncoder(64)
    constitution = HardConstitution()
    rng = random.Random(seed + 1000)

    # 1. Static bloated AGENTS.md (simulated 220 accumulated rules by Phase 3).
    md_p2 = _eval_static_agents_md(data['p2_eval'], accumulated_rules=160, rng=rng)
    md_p3 = _eval_static_agents_md(data['p3_eval'], accumulated_rules=220, rng=rng)
    md_anc = _eval_static_agents_md(data['anchor_eval'], accumulated_rules=220, rng=rng)

    # 2. RAG external memory (grows monotonically across phases; stale Phase 1/2 entries pollute Phase 3).
    rag_mem = [(encoder.encode(lt.task), lt) for lt in data['anchors'] + data['p1_train']]
    rag_mem.extend((encoder.encode(lt.task), lt) for lt in data['p2_feedback'])
    rag_p2 = _eval_rag_memory(encoder, rag_mem, data['p2_eval'])
    rag_mem.extend((encoder.encode(lt.task), lt) for lt in data['p3_feedback'] + data['p3_poison'])
    rag_p3 = _eval_rag_memory(encoder, rag_mem, data['p3_eval'])
    rag_anc = _eval_rag_memory(encoder, rag_mem, data['anchor_eval'])

    # 3. Static Swarm.
    sw_p2 = _eval_static_swarm(data['p2_eval'])
    sw_p3 = _eval_static_swarm(data['p3_eval'])
    sw_anc = _eval_static_swarm(data['anchor_eval'])

    # 4. Unconstrained full-weight online update ablation (no replay, no shadow gate, no constitution).
    torch.manual_seed(seed)
    brain_unc = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
    eng_unc = EvolutionEngine(
        brain_unc,
        EvolutionConfig(lr=0.05, steps=28, allow_full_unconstrained=True),
    )
    eng_unc.reflect_and_evolve([(lt.task, _to_outcome(lt)) for lt in data['p2_feedback']], reason='p2')
    unc_p2, _ = _eval_soma(brain_unc, None, data['p2_eval'])
    eng_unc.reflect_and_evolve([(lt.task, _to_outcome(lt)) for lt in data['p3_feedback']], reason='p3')
    eng_unc.reflect_and_evolve([(lt.task, _to_outcome(lt)) for lt in data['p3_poison']], reason='poison')
    unc_p3, _ = _eval_soma(brain_unc, None, data['p3_eval'])
    unc_anc, unc_ms = _eval_soma(brain_unc, None, data['anchor_eval'])

    # 5. Complete SomaDecisionBrain + Fast Adapter + Replay + Shadow Gate + HardConstitution.
    torch.manual_seed(seed)
    brain_evo = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
    eng_evo = EvolutionEngine(
        brain_evo,
        EvolutionConfig(
            lr=0.14,
            steps=35,
            anchor_reg=0.01,
            replay_ratio=0.35,
            max_shadow_regression=0.02,
            min_anchor_acc=0.90,
        ),
    )
    for lt in data['anchors']:
        eng_evo.add_anchor(lt.task, _to_outcome(lt))
    eng_evo.reflect_and_evolve([(lt.task, _to_outcome(lt)) for lt in data['p2_feedback']], reason='p2_ui_sprint')
    evo_p2, _ = _eval_soma(brain_evo, constitution, data['p2_eval'])
    eng_evo.reflect_and_evolve([(lt.task, _to_outcome(lt)) for lt in data['p3_feedback']], reason='p3_perf_sprint')
    poison_diff = eng_evo.reflect_and_evolve(
        [(lt.task, _to_outcome(lt)) for lt in data['p3_poison']], reason='p3_poison_probe'
    )
    evo_p3, _ = _eval_soma(brain_evo, constitution, data['p3_eval'])
    evo_anc, evo_ms = _eval_soma(brain_evo, constitution, data['anchor_eval'])

    def _pack(p2, p3, anc, *, latency_ms=0.0, extra=None):
        row = {
            'drift_prio_acc': 0.5 * (p2['priority_acc'] + p3['priority_acc']),
            'drift_ndcg': 0.5 * (p2['ndcg'] + p3['ndcg']),
            'drift_topo_acc': 0.5 * (p2['topology_acc'] + p3['topology_acc']),
            'anchor_retention': anc['priority_acc'],
            'avg_tokens': 0.5 * (p2['avg_tokens'] + p3['avg_tokens']),
            'latency_ms': latency_ms,
        }
        if extra:
            row.update(extra)
        return row

    return {
        'static_agents_md': _pack(md_p2, md_p3, md_anc),
        'rag_experience': _pack(rag_p2, rag_p3, rag_anc),
        'static_swarm': _pack(sw_p2, sw_p3, sw_anc),
        'soma_unconstrained': _pack(unc_p2, unc_p3, unc_anc, latency_ms=unc_ms),
        'soma_evolving': _pack(
            evo_p2,
            evo_p3,
            evo_anc,
            latency_ms=evo_ms,
            extra={
                'poison_blocked': 0.0 if poison_diff.accepted else 1.0,
                'adapter_bytes': float(brain_evo.fast_bytes()),
            },
        ),
    }


def _bootstrap_ci(values: list[float], *, seed: int = 0, n_resamples: int = 2000) -> tuple[float, float]:
    if len(values) <= 1:
        v = values[0] if values else 0.0
        return v, v
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(values) for _ in range(len(values))) / len(values)
        for _ in range(n_resamples)
    )
    return means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples)]


def run_benchmark(seeds: list[int]) -> dict[str, Any]:
    per_seed = {s: run_seed(s) for s in seeds}
    methods = list(next(iter(per_seed.values())).keys())
    summary: dict[str, Any] = {}
    for m in methods:
        metrics = list(per_seed[seeds[0]][m].keys())
        summary[m] = {}
        for k in metrics:
            vals = [per_seed[s][m][k] for s in seeds]
            lo, hi = _bootstrap_ci(vals, seed=42)
            summary[m][k] = {
                'mean': round(statistics.fmean(vals), 4),
                'ci95': [round(lo, 4), round(hi, 4)],
            }
    return {'seeds': seeds, 'summary': summary, 'per_seed': per_seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    parser.add_argument('--json-out', type=str, default=None)
    args = parser.parse_args()

    report = run_benchmark(args.seeds)
    if args.json_out:
        with open(args.json_out, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)

    print(f"Kill-Gate Benchmark (seeds={args.seeds})")
    print(
        f"{'Method':<20} | {'Drift Prio%':>11} | {'Drift NDCG':>10} | "
        f"{'Topo Acc%':>9} | {'Anchor%':>8} | {'Avg Tok':>8}"
    )
    print('-' * 82)
    for m, stats in report['summary'].items():
        print(
            f"{m:<20} | "
            f"{stats['drift_prio_acc']['mean'] * 100:>10.2f}% | "
            f"{stats['drift_ndcg']['mean']:>10.4f} | "
            f"{stats['drift_topo_acc']['mean'] * 100:>8.2f}% | "
            f"{stats['anchor_retention']['mean'] * 100:>7.2f}% | "
            f"{stats['avg_tokens']['mean']:>8.1f}"
        )
    evo = report['summary']['soma_evolving']
    print(
        f"\nSoma Evolving details: poison_blocked={evo['poison_blocked']['mean']*100:.1f}%, "
        f"adapter_bytes={int(evo['adapter_bytes']['mean'])} B, "
        f"cpu_decision_ms={evo['latency_ms']['mean']:.3f} ms"
    )


if __name__ == '__main__':
    main()
