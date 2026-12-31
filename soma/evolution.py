"""Objective reflection, replay protection, shadow verification gate, and Git-like rollback.

Turns post-task objective failures (user interrupts, priority overrides, test
failures, rework rounds) into safe, auditable, reversible fast-adapter updates.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from soma.decision import (
    SomaDecisionBrain,
    compute_adapter_l2_delta,
    summarize_preference_shifts,
)
from soma.constitution import HardConstitution
from soma.schema import (
    CollabTopology,
    DecisionOutput,
    EvolutionDiff,
    ObjectiveOutcome,
    Priority,
    REVIEW_LENSES,
    REVIEW_LENS_TO_IDX,
    ReviewLens,
    TASK_TYPE_TO_IDX,
    TOPOLOGY_TO_IDX,
    TaskItem,
    TaskType,
    task_item_from_dict,
    task_item_to_dict,
)

PERSISTENCE_FORMAT_VERSION = 2


@dataclass(frozen=True)
class ReflectionSample:
    """Grounded training sample derived strictly from objective outcomes."""

    task: TaskItem
    target_type: TaskType | None
    target_priority: Priority | None
    target_topology: CollabTopology | None
    rework_label: float  # 1.0 if rework/interrupt/test-failure occurred else 0.0
    lens_targets: dict[ReviewLens, float] = field(default_factory=dict)
    sample_weight: float = 1.0
    is_anchor: bool = False


def reflection_sample_to_dict(sample: ReflectionSample) -> dict[str, Any]:
    """Serialize a ``ReflectionSample`` into a pure JSON-compatible dictionary."""
    return {
        'task': task_item_to_dict(sample.task),
        'target_type': sample.target_type.value if sample.target_type is not None else None,
        'target_priority': (
            sample.target_priority.name if sample.target_priority is not None else None
        ),
        'target_topology': (
            sample.target_topology.value if sample.target_topology is not None else None
        ),
        'rework_label': float(sample.rework_label),
        'lens_targets': {
            lens.value: float(val) for lens, val in sample.lens_targets.items()
        },
        'sample_weight': float(sample.sample_weight),
        'is_anchor': bool(sample.is_anchor),
    }


def reflection_sample_from_dict(data: dict[str, Any]) -> ReflectionSample:
    """Deserialize a ``ReflectionSample`` from a JSON-compatible dictionary."""
    raw_prio = data.get('target_priority')
    if raw_prio is None:
        target_priority = None
    elif isinstance(raw_prio, str):
        target_priority = Priority[raw_prio]
    else:
        target_priority = Priority(int(raw_prio))

    raw_type = data.get('target_type')
    raw_topo = data.get('target_topology')
    raw_lenses = data.get('lens_targets', {})
    return ReflectionSample(
        task=task_item_from_dict(data['task']),
        target_type=TaskType(raw_type) if raw_type is not None else None,
        target_priority=target_priority,
        target_topology=CollabTopology(raw_topo) if raw_topo is not None else None,
        rework_label=float(data['rework_label']),
        lens_targets={ReviewLens(k): float(v) for k, v in raw_lenses.items()},
        sample_weight=float(data.get('sample_weight', 1.0)),
        is_anchor=bool(data.get('is_anchor', False)),
    )


def resolve_checkpoint_paths(path: str | Path) -> tuple[Path, Path]:
    """Resolve logical checkpoint path into ``(<stem>.weights.pt, <stem>.meta.json)``."""
    p = Path(path)
    name = p.name
    if name.endswith('.weights.pt'):
        stem = p.with_name(name[:-len('.weights.pt')])
    elif name.endswith('.meta.json'):
        stem = p.with_name(name[:-len('.meta.json')])
    elif p.suffix in {'.pt', '.pth', '.json'}:
        stem = p.with_suffix('')
    else:
        stem = p
    weights_path = stem.with_name(f'{stem.name}.weights.pt')
    meta_path = stem.with_name(f'{stem.name}.meta.json')
    return weights_path, meta_path


def checkpoint_exists(path: str | Path) -> bool:
    """Return True when both Format v2 persistence files exist on disk."""
    weights_path, meta_path = resolve_checkpoint_paths(path)
    return weights_path.exists() and meta_path.exists()


def _adapter_state_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        if not isinstance(v, torch.Tensor):
            raise TypeError(f'Expected torch.Tensor for adapter key {k!r}, got {type(v).__name__}')
        h.update(k.encode('utf-8'))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def attribute_outcome(
    task: TaskItem,
    outcome: ObjectiveOutcome,
    *,
    predicted_topology: CollabTopology | None = None,
    is_anchor: bool = False,
) -> ReflectionSample:
    """Convert raw objective signals into a grounded supervision target."""
    target_topology = outcome.preferred_topology
    if target_topology is None:
        if outcome.critic_caught_defect or outcome.rework_rounds >= 2 or outcome.user_rejected:
            target_topology = CollabTopology.CRITIC_GATED
        elif not outcome.tests_passed or outcome.rework_rounds == 1 or outcome.user_interrupted:
            target_topology = CollabTopology.VERIFY_FIRST
        elif predicted_topology is not None and not outcome.had_rework:
            target_topology = predicted_topology

    weight = 1.0
    if outcome.actual_priority == Priority.P0 or outcome.rework_rounds >= 2 or outcome.user_rejected:
        weight = 1.8
    elif outcome.had_rework:
        weight = 1.4

    lens_targets: dict[ReviewLens, float] = {}
    for lens in outcome.rejected_lenses:
        lens_targets[lens] = 0.0
    for lens in outcome.accepted_lenses:
        lens_targets[lens] = 1.0
    for lens in outcome.missed_lenses:
        lens_targets[lens] = 1.0

    return ReflectionSample(
        task=task,
        target_type=outcome.actual_task_type,
        target_priority=outcome.actual_priority,
        target_topology=target_topology,
        rework_label=1.0 if outcome.had_rework else 0.0,
        lens_targets=lens_targets,
        sample_weight=weight,
        is_anchor=is_anchor,
    )


@dataclass
class VersionRecord:
    version: str
    parent_version: str
    reason: str
    adapter_state: OrderedDict[str, torch.Tensor]
    shadow_metrics: dict[str, float]
    preference_shifts: dict[str, float]
    weight_delta_l2: float
    checkpoint_sha256: str


@dataclass
class EvolutionConfig:
    lr: float = 0.08
    steps: int = 24
    anchor_reg: float = 0.02        # L2 regularization toward parent fast weights
    replay_capacity: int = 128
    replay_ratio: float = 0.5       # Weight applied to replay buffer samples
    max_shadow_regression: float = 0.015
    min_anchor_acc: float = 0.0     # Optional hard floor on anchor P0/priority accuracy
    allow_full_unconstrained: bool = False  # Ablation switch (disables fast-only & shadow gate)


def _priority_ndcg(
    pred_scores: list[float],
    true_priorities: list[Priority],
) -> float:
    """Compute NDCG for P0(3) > P1(2) > P2(1) > P3(0) ranking."""
    n = len(true_priorities)
    if n == 0:
        return 1.0
    rels = [3 - int(p) for p in true_priorities]
    if max(rels) == 0:
        return 1.0

    def _dcg(order: list[int]) -> float:
        return sum((2 ** rels[i] - 1) / math.log2(rank + 2) for rank, i in enumerate(order))

    pred_order = sorted(range(n), key=lambda i: pred_scores[i], reverse=True)
    ideal_order = sorted(range(n), key=lambda i: rels[i], reverse=True)
    idcg = _dcg(ideal_order)
    return 1.0 if idcg <= 0 else _dcg(pred_order) / idcg


@torch.no_grad()
def evaluate_shadow_set(
    brain: SomaDecisionBrain,
    samples: list[ReflectionSample],
) -> dict[str, float]:
    """Evaluate decision quality on an isolated shadow verification set (no state mutation)."""
    if not samples:
        return {
            'priority_acc': 1.0,
            'ndcg': 1.0,
            'topology_acc': 1.0,
            'type_acc': 1.0,
            'rework_brier': 0.0,
            'composite': 1.0,
        }

    saved_state = brain.clone_interest_state()
    brain.eval()
    device = next(brain.parameters()).device

    prio_hits = prio_total = 0
    topo_hits = topo_total = 0
    type_hits = type_total = 0
    lens_hits = lens_total = 0
    brier_sum = 0.0
    pred_scores: list[float] = []
    true_prios: list[Priority] = []

    try:
        for s in samples:
            feat = brain.encoder.encode(s.task).to(device).view(1, 1, -1)
            out, _ = brain.forward_features(feat, state=None, dt=s.task.dt_hours)
            prio_probs = F.softmax(out['priority_logits'][0, 0], dim=-1)
            weights = torch.tensor([1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0], device=device)
            score = float((prio_probs * weights).sum().item())

            if s.target_priority is not None:
                pred_p = int(prio_probs.argmax().item())
                prio_hits += int(pred_p == int(s.target_priority))
                prio_total += 1
                pred_scores.append(score)
                true_prios.append(s.target_priority)

            if s.target_topology is not None:
                pred_t = int(out['topology_logits'][0, 0].argmax().item())
                topo_hits += int(pred_t == TOPOLOGY_TO_IDX[s.target_topology])
                topo_total += 1

            if s.target_type is not None:
                pred_k = int(out['task_type_logits'][0, 0].argmax().item())
                type_hits += int(pred_k == TASK_TYPE_TO_IDX[s.target_type])
                type_total += 1

            pred_rework = float(torch.sigmoid(out['rework_logit'][0, 0]).item())
            brier_sum += (pred_rework - s.rework_label) ** 2

            if s.lens_targets:
                lens_probs = torch.sigmoid(out['lens_logits'][0, 0])
                for lens, target_val in s.lens_targets.items():
                    pred_on = float(lens_probs[REVIEW_LENS_TO_IDX[lens]].item()) >= 0.5
                    lens_hits += int(pred_on == (target_val >= 0.5))
                    lens_total += 1
    finally:
        brain.set_interest_state(saved_state)

    prio_acc = prio_hits / prio_total if prio_total else 1.0
    ndcg = _priority_ndcg(pred_scores, true_prios) if true_prios else 1.0
    topo_acc = topo_hits / topo_total if topo_total else 1.0
    type_acc = type_hits / type_total if type_total else 1.0
    lens_acc = lens_hits / lens_total if lens_total else 1.0
    brier = brier_sum / len(samples)
    composite = (
        0.30 * prio_acc
        + 0.25 * ndcg
        + 0.15 * topo_acc
        + 0.10 * type_acc
        + 0.10 * lens_acc
        + 0.10 * (1.0 - brier)
    )
    return {
        'priority_acc': round(prio_acc, 4),
        'ndcg': round(ndcg, 4),
        'topology_acc': round(topo_acc, 4),
        'type_acc': round(type_acc, 4),
        'lens_acc': round(lens_acc, 4),
        'rework_brier': round(brier, 4),
        'composite': round(composite, 4),
    }


def _sample_loss(
    brain: SomaDecisionBrain,
    samples: list[ReflectionSample],
    device: torch.device,
) -> torch.Tensor:
    feats = brain.encoder.encode_batch([s.task for s in samples]).to(device).unsqueeze(1)
    dts = torch.tensor([[s.task.dt_hours] for s in samples], dtype=torch.float32, device=device)
    outputs, _ = brain.forward_features(feats, state=None, dt=dts)

    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    denom = 0.0
    for i, s in enumerate(samples):
        w = float(s.sample_weight)
        item_loss = torch.zeros((), dtype=torch.float32, device=device)
        if s.target_priority is not None:
            tgt = torch.tensor([int(s.target_priority)], dtype=torch.long, device=device)
            item_loss = item_loss + 1.5 * F.cross_entropy(outputs['priority_logits'][i, 0:1], tgt)
        if s.target_topology is not None:
            tgt = torch.tensor([TOPOLOGY_TO_IDX[s.target_topology]], dtype=torch.long, device=device)
            item_loss = item_loss + 1.2 * F.cross_entropy(outputs['topology_logits'][i, 0:1], tgt)
        if s.target_type is not None:
            tgt = torch.tensor([TASK_TYPE_TO_IDX[s.target_type]], dtype=torch.long, device=device)
            item_loss = item_loss + 0.8 * F.cross_entropy(outputs['task_type_logits'][i, 0:1], tgt)
        rework_t = torch.tensor(s.rework_label, dtype=torch.float32, device=device)
        item_loss = item_loss + 0.8 * F.binary_cross_entropy_with_logits(
            outputs['rework_logit'][i, 0], rework_t
        )
        if s.lens_targets:
            lens_loss = torch.zeros((), dtype=torch.float32, device=device)
            for lens, target_val in s.lens_targets.items():
                l_idx = REVIEW_LENS_TO_IDX[lens]
                tgt = torch.tensor(target_val, dtype=torch.float32, device=device)
                lens_loss = lens_loss + F.binary_cross_entropy_with_logits(
                    outputs['lens_logits'][i, 0, l_idx], tgt
                )
            item_loss = item_loss + 1.0 * (lens_loss / len(s.lens_targets))
        total_loss = total_loss + w * item_loss
        denom += w
    return total_loss / max(denom, 1e-6)


class EvolutionEngine:
    """Manages reflection updates, replay memory, shadow gating, and versioned rollback."""

    def __init__(
        self,
        brain: SomaDecisionBrain,
        config: EvolutionConfig | None = None,
    ):
        self.brain = brain
        self.config = config or EvolutionConfig()
        self.replay_buffer: list[ReflectionSample] = []
        self.shadow_anchors: list[ReflectionSample] = []
        self.versions: list[VersionRecord] = [
            VersionRecord(
                version='v0',
                parent_version='',
                reason='initial_prior',
                adapter_state=brain.fast_adapter.clone_state(),
                shadow_metrics={},
                preference_shifts={},
                weight_delta_l2=0.0,
                checkpoint_sha256=brain.fast_adapter.state_sha256(),
            )
        ]
        self._version_counter = 0
        self.brain.active_version = 'v0'

    @property
    def sessions(self) -> dict[str, list[tuple[torch.Tensor, torch.Tensor]]]:
        return self.brain.sessions

    @sessions.setter
    def sessions(self, value: dict[str, list[tuple[torch.Tensor, torch.Tensor]]]) -> None:
        self.brain.sessions = value

    @property
    def sessions_meta(self) -> dict[str, dict[str, Any]]:
        return self.brain.sessions_meta

    @sessions_meta.setter
    def sessions_meta(self, value: dict[str, dict[str, Any]]) -> None:
        self.brain.sessions_meta = value

    def decide_in_session(
        self,
        task: TaskItem,
        session_id: str = 'default',
        now_ts: float | None = None,
        update_state: bool = True,
        *,
        constitution: HardConstitution | None = None,
        dt_hours: float | None = None,
    ) -> DecisionOutput:
        return self.brain.decide_in_session(
            task,
            session_id=session_id,
            now_ts=now_ts,
            update_state=update_state,
            constitution=constitution,
            dt_hours=dt_hours,
        )

    def reset_session_state(self, session_id: str | None = None) -> None:
        self.brain.reset_session_state(session_id)

    def add_anchor(self, task: TaskItem, outcome: ObjectiveOutcome) -> None:
        sample = attribute_outcome(task, outcome, is_anchor=True)
        self.shadow_anchors.append(sample)
        self._append_replay(sample)

    def _append_replay(self, sample: ReflectionSample) -> None:
        self.replay_buffer.append(sample)
        if len(self.replay_buffer) > self.config.replay_capacity:
            # Prefer evicting non-anchor oldest samples first.
            for idx, existing in enumerate(self.replay_buffer):
                if not existing.is_anchor:
                    self.replay_buffer.pop(idx)
                    break
            else:
                self.replay_buffer.pop(0)

    def reflect_and_evolve(
        self,
        pairs: list[tuple[TaskItem, ObjectiveOutcome]],
        *,
        reason: str = 'post_task_reflection',
        extra_shadow: list[ReflectionSample] | None = None,
    ) -> EvolutionDiff:
        if not pairs:
            raise ValueError('reflect_and_evolve requires at least one (task, outcome) pair')

        new_samples = [attribute_outcome(t, o) for t, o in pairs]
        shadow_eval_set = list(self.shadow_anchors) + list(extra_shadow or ())
        if not shadow_eval_set:
            shadow_eval_set = list(new_samples)

        parent_version = self.brain.active_version
        before_adapter = self.brain.fast_adapter.clone_state()
        before_full = (
            OrderedDict((k, v.detach().cpu().clone()) for k, v in self.brain.state_dict().items())
            if self.config.allow_full_unconstrained
            else None
        )
        shadow_before = evaluate_shadow_set(self.brain, shadow_eval_set)

        device = next(self.brain.parameters()).device
        saved_interest = self.brain.clone_interest_state()

        # Select trainable scope: fast adapter only (default) vs unconstrained full (ablation).
        if self.config.allow_full_unconstrained:
            self.brain.set_backbone_trainable(True)
            params = list(self.brain.parameters())
            replay_samples: list[ReflectionSample] = []
        else:
            self.brain.set_backbone_trainable(False)
            params = self.brain.fast_parameters()
            replay_samples = list(self.replay_buffer)

        parent_tensors = {
            k: v.to(device) for k, v in before_adapter.items()
        }
        optimizer = torch.optim.Adam(params, lr=self.config.lr)

        self.brain.train()
        try:
            for _ in range(self.config.steps):
                optimizer.zero_grad()
                loss = _sample_loss(self.brain, new_samples, device)
                if replay_samples and self.config.replay_ratio > 0.0:
                    replay_loss = _sample_loss(self.brain, replay_samples, device)
                    loss = loss + self.config.replay_ratio * replay_loss
                if not self.config.allow_full_unconstrained and self.config.anchor_reg > 0.0:
                    reg = torch.zeros((), dtype=torch.float32, device=device)
                    for name, param in self.brain.fast_adapter.named_parameters():
                        reg = reg + (param - parent_tensors[name]).pow(2).sum()
                    loss = loss + self.config.anchor_reg * reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                optimizer.step()
        finally:
            self.brain.eval()
            self.brain.set_interest_state(saved_interest)

        shadow_after = evaluate_shadow_set(self.brain, shadow_eval_set)
        after_adapter = self.brain.fast_adapter.clone_state()
        delta_l2 = compute_adapter_l2_delta(before_adapter, after_adapter)
        shifts = summarize_preference_shifts(before_adapter, after_adapter)

        if self.config.allow_full_unconstrained:
            accepted = True
            gate_reason = f'{reason} (unconstrained_ablation)'
        else:
            regressed = (
                shadow_after['composite']
                < shadow_before['composite'] - self.config.max_shadow_regression
            )
            anchor_floor_failed = (
                bool(self.shadow_anchors)
                and self.config.min_anchor_acc > 0.0
                and evaluate_shadow_set(self.brain, self.shadow_anchors)['priority_acc']
                < self.config.min_anchor_acc
            )
            accepted = not regressed and not anchor_floor_failed
            if accepted:
                gate_reason = f'{reason} (shadow_gate_passed)'
            else:
                gate_reason = (
                    f'{reason} (shadow_gate_rejected: '
                    f"{shadow_before['composite']:.4f}->{shadow_after['composite']:.4f})"
                )

        if not accepted:
            self.brain.fast_adapter.load_state_dict(before_adapter)
            if before_full is not None:
                self.brain.load_state_dict(before_full)
            return EvolutionDiff(
                version=parent_version,
                parent_version=parent_version,
                accepted=False,
                reason=gate_reason,
                num_new_samples=len(new_samples),
                num_replay_samples=len(replay_samples),
                shadow_before=shadow_before,
                shadow_after=shadow_after,
                weight_delta_l2=round(delta_l2, 5),
                adapter_bytes=self.brain.fast_bytes(),
                preference_shifts=shifts,
                checkpoint_sha256=self.brain.fast_adapter.state_sha256(),
            )

        self._version_counter += 1
        new_version = f'v{self._version_counter}'
        self.brain.active_version = new_version
        sha = self.brain.fast_adapter.state_sha256()
        self.versions.append(
            VersionRecord(
                version=new_version,
                parent_version=parent_version,
                reason=gate_reason,
                adapter_state=after_adapter,
                shadow_metrics=shadow_after,
                preference_shifts=shifts,
                weight_delta_l2=round(delta_l2, 5),
                checkpoint_sha256=sha,
            )
        )
        for sample in new_samples:
            self._append_replay(sample)

        return EvolutionDiff(
            version=new_version,
            parent_version=parent_version,
            accepted=True,
            reason=gate_reason,
            num_new_samples=len(new_samples),
            num_replay_samples=len(replay_samples),
            shadow_before=shadow_before,
            shadow_after=shadow_after,
            weight_delta_l2=round(delta_l2, 5),
            adapter_bytes=self.brain.fast_bytes(),
            preference_shifts=shifts,
            checkpoint_sha256=sha,
        )

    def rollback(self, target_version: str) -> VersionRecord:
        for rec in reversed(self.versions):
            if rec.version == target_version:
                self.brain.fast_adapter.load_state_dict(rec.adapter_state)
                self.brain.active_version = rec.version
                return rec
        raise KeyError(f'Unknown Soma adapter version: {target_version}')

    def diff_versions(self, version_a: str, version_b: str) -> dict[str, Any]:
        by_ver = {r.version: r for r in self.versions}
        if version_a not in by_ver or version_b not in by_ver:
            raise KeyError(f'Unknown version in diff({version_a}, {version_b})')
        a, b = by_ver[version_a], by_ver[version_b]
        return {
            'from': version_a,
            'to': version_b,
            'weight_delta_l2': round(
                compute_adapter_l2_delta(a.adapter_state, b.adapter_state), 5
            ),
            'preference_shifts': summarize_preference_shifts(a.adapter_state, b.adapter_state),
            'metrics_from': a.shadow_metrics,
            'metrics_to': b.shadow_metrics,
        }

    def save(self, path: str | Path) -> tuple[Path, Path]:
        """Persist pure tensors and UTF-8 JSON metadata into Format v2 dual files."""
        weights_path, meta_path = resolve_checkpoint_paths(path)
        weights_path.parent.mkdir(parents=True, exist_ok=True)

        weights_payload: dict[str, Any] = {
            'brain_state': {
                k: v.detach().cpu().clone()
                for k, v in self.brain.state_dict().items()
            },
            'versions': {
                r.version: {
                    k: v.detach().cpu().clone()
                    for k, v in r.adapter_state.items()
                }
                for r in self.versions
            },
            'sessions': {
                sid: [
                    (v.detach().cpu().clone(), s.detach().cpu().clone())
                    for v, s in state_pairs
                ]
                for sid, state_pairs in self.sessions.items()
            },
        }

        meta_payload: dict[str, Any] = {
            'format_version': PERSISTENCE_FORMAT_VERSION,
            'config': dict(self.brain.config.__dict__),
            'evolution_config': dict(self.config.__dict__),
            'active_version': self.brain.active_version,
            'version_counter': int(self._version_counter),
            'versions': [
                {
                    'version': r.version,
                    'parent_version': r.parent_version,
                    'reason': r.reason,
                    'shadow_metrics': dict(r.shadow_metrics),
                    'preference_shifts': dict(r.preference_shifts),
                    'weight_delta_l2': float(r.weight_delta_l2),
                    'checkpoint_sha256': r.checkpoint_sha256,
                }
                for r in self.versions
            ],
            'replay_buffer': [reflection_sample_to_dict(s) for s in self.replay_buffer],
            'shadow_anchors': [reflection_sample_to_dict(s) for s in self.shadow_anchors],
            'sessions_meta': {
                sid: dict(info) for sid, info in self.sessions_meta.items()
            },
        }

        weights_tmp = weights_path.with_name(f'{weights_path.name}.tmp')
        meta_tmp = meta_path.with_name(f'{meta_path.name}.tmp')
        torch.save(weights_payload, weights_tmp)
        meta_tmp.write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        os.replace(weights_tmp, weights_path)
        os.replace(meta_tmp, meta_path)
        return weights_path, meta_path

    @classmethod
    def load(cls, path: str | Path) -> 'EvolutionEngine':
        """Load Format v2 dual-file checkpoint enforcing ``weights_only=True``."""
        from soma.decision import SomaDecisionConfig

        raw_path = Path(path)
        weights_path, meta_path = resolve_checkpoint_paths(raw_path)
        if not weights_path.exists() and raw_path.exists() and raw_path != meta_path:
            torch.load(raw_path, map_location='cpu', weights_only=True)
            raise ValueError(
                f'Unsupported single-file checkpoint {raw_path}; '
                f'Format v2 requires {weights_path.name} and {meta_path.name}'
            )
        if not weights_path.exists():
            raise FileNotFoundError(f'Missing Soma tensor weights file: {weights_path}')
        if not meta_path.exists():
            raise FileNotFoundError(f'Missing Soma JSON metadata file: {meta_path}')

        weights_payload = torch.load(weights_path, map_location='cpu', weights_only=True)
        if not isinstance(weights_payload, dict):
            raise ValueError('Corrupted weights payload: expected top-level dict')

        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if not isinstance(meta, dict) or meta.get('format_version') != PERSISTENCE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint format_version={meta.get('format_version') if isinstance(meta, dict) else None!r}; "
                f'expected {PERSISTENCE_FORMAT_VERSION}'
            )

        brain_state = weights_payload.get('brain_state')
        versions_tensors = weights_payload.get('versions')
        if not isinstance(brain_state, dict) or not isinstance(versions_tensors, dict):
            raise ValueError('Corrupted weights payload: missing brain_state or versions map')

        evo_cfg = EvolutionConfig(**meta['evolution_config']) if 'evolution_config' in meta else None
        brain = SomaDecisionBrain(SomaDecisionConfig(**meta['config']))
        brain.load_state_dict(brain_state)

        engine = cls(brain, config=evo_cfg)
        engine.brain.active_version = str(meta['active_version'])
        engine._version_counter = int(meta['version_counter'])

        restored_versions: list[VersionRecord] = []
        for v_meta in meta['versions']:
            ver_id = str(v_meta['version'])
            if ver_id not in versions_tensors or not isinstance(versions_tensors[ver_id], dict):
                raise ValueError(f'Missing adapter_state tensors for version {ver_id!r}')
            adapter_od = OrderedDict(
                (str(k), t.detach().cpu().clone())
                for k, t in versions_tensors[ver_id].items()
            )
            expected_sha = str(v_meta.get('checkpoint_sha256', ''))
            actual_sha = _adapter_state_sha256(adapter_od)
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f'Adapter SHA-256 mismatch for version {ver_id!r}: '
                    f'expected {expected_sha}, got {actual_sha}'
                )
            restored_versions.append(
                VersionRecord(
                    version=ver_id,
                    parent_version=str(v_meta['parent_version']),
                    reason=str(v_meta['reason']),
                    adapter_state=adapter_od,
                    shadow_metrics={str(k): float(val) for k, val in v_meta.get('shadow_metrics', {}).items()},
                    preference_shifts={str(k): float(val) for k, val in v_meta.get('preference_shifts', {}).items()},
                    weight_delta_l2=float(v_meta['weight_delta_l2']),
                    checkpoint_sha256=actual_sha,
                )
            )
        engine.versions = restored_versions
        engine.replay_buffer = [reflection_sample_from_dict(item) for item in meta.get('replay_buffer', [])]
        engine.shadow_anchors = [reflection_sample_from_dict(item) for item in meta.get('shadow_anchors', [])]

        raw_sessions = weights_payload.get('sessions', {})
        if not isinstance(raw_sessions, dict):
            raise ValueError('Corrupted weights payload: sessions must be a dict')
        engine.sessions = {
            str(sid): [(v.detach().cpu().clone(), s.detach().cpu().clone()) for v, s in pairs]
            for sid, pairs in raw_sessions.items()
        }
        raw_sessions_meta = meta.get('sessions_meta', {})
        engine.sessions_meta = {
            str(sid): dict(info) for sid, info in raw_sessions_meta.items()
        }
        if 'default' in engine.sessions:
            engine.brain.set_interest_state(engine.brain.get_session_state('default'))
        return engine
