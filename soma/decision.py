"""SomaDecisionBrain: Slow-backbone + Fast-adapter evolvable decision core.

Replaces bloated static soft-preference sections of ``AGENTS.md`` with a compact
recurrent spiking decision core that:
  1. Classifies incoming tasks into ``TaskType`` (6 classes).
  2. Predicts ``Priority`` (P0-P3) and continuous urgency score for automatic sorting.
  3. Selects multi-agent ``CollabTopology`` (including risk-gated adversarial critic).
  4. Estimates ``rework_risk`` from task features + decaying user interest state.
  5. Separates Slow Backbone weights from a few-KB ``FastPreferenceAdapter`` so
     online reflection updates adapt rapidly without catastrophic forgetting.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import hashlib
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from soma.constitution import HardConstitution
from soma.core import SomaCore, SomaCoreConfig
from soma.encoder import EXPLICIT_FEATURE_NAMES, TaskFeatureEncoder
from soma.schema import (
    CollabTopology,
    DecisionOutput,
    PRIORITIES,
    Priority,
    REVIEW_LENSES,
    ReviewLens,
    TASK_TYPES,
    TOPOLOGIES,
    TaskItem,
)


@dataclass
class SomaDecisionConfig:
    feature_dim: int = 64
    explicit_dim: int = len(EXPLICIT_FEATURE_NAMES)
    width: int = 64
    num_hidden_layers: int = 2
    adapter_rank: int = 8
    dynamic_decay: bool = False
    hard_sigmoid: bool = False
    voltage_clamp: float | None = 4.0
    dt_ref_hours: float = 1.0
    use_semantic_prior: bool = True
    lens_threshold: float = 0.5
    max_active_lenses: int = 2

    def __post_init__(self) -> None:
        if self.feature_dim < self.explicit_dim:
            raise ValueError('feature_dim must be >= explicit_dim')
        if self.width < 8 or self.adapter_rank < 1:
            raise ValueError('width must be >= 8 and adapter_rank >= 1')


class FastPreferenceAdapter(nn.Module):
    """Compact fast-plasticity layer (~2-5 KB) capturing user preference drift & reflection."""

    def __init__(self, width: int, explicit_dim: int, rank: int):
        super().__init__()
        self.width = width
        self.explicit_dim = explicit_dim
        self.rank = rank

        # Low-rank modulation over SomaCore's recurrent hidden state.
        self.state_down = nn.Linear(width, rank, bias=False)
        self.state_up = nn.Linear(rank, width, bias=False)
        nn.init.normal_(self.state_down.weight, std=0.05)
        nn.init.zeros_(self.state_up.weight)

        # Direct interpretable preference pathways from explicit project/user cues.
        self.fast_type = nn.Linear(explicit_dim, len(TASK_TYPES), bias=True)
        self.fast_priority = nn.Linear(explicit_dim, len(PRIORITIES), bias=True)
        self.fast_topology = nn.Linear(explicit_dim, len(TOPOLOGIES), bias=True)
        self.fast_rework = nn.Linear(explicit_dim, 1, bias=True)
        self.fast_lenses = nn.Linear(explicit_dim, len(REVIEW_LENSES), bias=True)
        for head in (
            self.fast_type,
            self.fast_priority,
            self.fast_topology,
            self.fast_rework,
            self.fast_lenses,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def modulate_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.state_up(F.silu(self.state_down(h)))

    def head_deltas(self, explicit_x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            self.fast_type(explicit_x),
            self.fast_priority(explicit_x),
            self.fast_topology(explicit_x),
            self.fast_rework(explicit_x).squeeze(-1),
            self.fast_lenses(explicit_x),
        )

    def param_bytes(self, element_bytes: int = 4) -> int:
        return sum(p.numel() for p in self.parameters()) * element_bytes

    def clone_state(self) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict((k, v.detach().cpu().clone()) for k, v in self.state_dict().items())

    def state_sha256(self) -> str:
        h = hashlib.sha256()
        for k, v in sorted(self.state_dict().items()):
            h.update(k.encode('utf-8'))
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]


def compute_adapter_l2_delta(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> float:
    total = 0.0
    for k in before:
        diff = (after[k].float() - before[k].float())
        total += float((diff * diff).sum().item())
    return total ** 0.5


def summarize_preference_shifts(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
    *,
    top_k: int = 6,
) -> dict[str, float]:
    """Extract human-auditable top preference weight shifts from fast adapter diffs."""
    shifts: dict[str, float] = {}

    # Priority urgency shift: P0 weight increase minus P3 weight increase per explicit cue.
    dp = (after['fast_priority.weight'] - before['fast_priority.weight']).float()
    dt = (after['fast_topology.weight'] - before['fast_topology.weight']).float()
    dr = (after['fast_rework.weight'] - before['fast_rework.weight']).float().squeeze(0)
    dl = (
        (after['fast_lenses.weight'] - before['fast_lenses.weight']).float()
        if 'fast_lenses.weight' in after and 'fast_lenses.weight' in before
        else None
    )

    for idx, name in enumerate(EXPLICIT_FEATURE_NAMES):
        if name == 'bias_one':
            continue
        p0_shift = float(dp[0, idx].item() - dp[3, idx].item())
        if abs(p0_shift) > 1e-4:
            shifts[f'urgency:{name}'] = round(p0_shift, 4)
        critic_shift = float(dt[2, idx].item() - dt[0, idx].item())
        if abs(critic_shift) > 1e-4:
            shifts[f'critic_gate:{name}'] = round(critic_shift, 4)
        rework_shift = float(dr[idx].item())
        if abs(rework_shift) > 1e-4:
            shifts[f'rework_risk:{name}'] = round(rework_shift, 4)
        if dl is not None:
            for l_idx, lens in enumerate(REVIEW_LENSES):
                l_shift = float(dl[l_idx, idx].item())
                if abs(l_shift) > 1e-4:
                    shifts[f'lens:{lens.value}:{name}'] = round(l_shift, 4)

    ordered = sorted(shifts.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    return dict(ordered)


class SomaDecisionBrain(nn.Module):
    """Recurrent spiking decision core with slow/fast weight separation."""

    def __init__(
        self,
        config: SomaDecisionConfig | None = None,
        *,
        encoder: TaskFeatureEncoder | None = None,
    ):
        super().__init__()
        self.config = config or SomaDecisionConfig()
        self.encoder = encoder or TaskFeatureEncoder(self.config.feature_dim)
        if self.encoder.feature_dim != self.config.feature_dim:
            raise ValueError('Encoder feature_dim must match SomaDecisionConfig.feature_dim')

        # Slow Backbone: general temporal representation & persistent user interest state.
        self.in_proj = nn.Linear(self.config.feature_dim, self.config.width, bias=False)
        self.core = SomaCore(
            SomaCoreConfig(
                width=self.config.width,
                num_hidden_layers=self.config.num_hidden_layers,
                dynamic_decay=self.config.dynamic_decay,
                voltage_clamp=self.config.voltage_clamp,
                hard_sigmoid=self.config.hard_sigmoid,
                dt_ref=self.config.dt_ref_hours,
            )
        )
        self.type_head = nn.Linear(self.config.width, len(TASK_TYPES))
        self.priority_head = nn.Linear(self.config.width, len(PRIORITIES))
        self.topology_head = nn.Linear(self.config.width, len(TOPOLOGIES))
        self.rework_head = nn.Linear(self.config.width, 1)
        self.lens_head = nn.Linear(self.config.width, len(REVIEW_LENSES))

        # Lightweight semantic linear prior (kept in slow backbone; fast adapter overrides).
        self.prior_type = nn.Linear(self.config.explicit_dim, len(TASK_TYPES), bias=True)
        self.prior_priority = nn.Linear(self.config.explicit_dim, len(PRIORITIES), bias=True)
        self.prior_topology = nn.Linear(self.config.explicit_dim, len(TOPOLOGIES), bias=True)
        self.prior_rework = nn.Linear(self.config.explicit_dim, 1, bias=True)
        self.prior_lenses = nn.Linear(self.config.explicit_dim, len(REVIEW_LENSES), bias=True)

        # Fast Adapter: few-KB evolvable parameters updated by online reflection.
        self.fast_adapter = FastPreferenceAdapter(
            width=self.config.width,
            explicit_dim=self.config.explicit_dim,
            rank=self.config.adapter_rank,
        )

        self._interest_state: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.sessions: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.sessions_meta: dict[str, dict[str, Any]] = {}
        self.active_version: str = 'v0'

        self._init_priors(enable=self.config.use_semantic_prior)

    def _init_priors(self, *, enable: bool) -> None:
        for head in (
            self.prior_type,
            self.prior_priority,
            self.prior_topology,
            self.prior_rework,
            self.prior_lenses,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if not enable:
            return
        with torch.no_grad():
            # Keep untrained slow linear heads small so cold-start behavior follows
            # the clean semantic prior rather than random seed noise.
            for head in (
                self.type_head,
                self.priority_head,
                self.topology_head,
                self.rework_head,
                self.lens_head,
            ):
                head.weight.mul_(0.05)
                head.bias.zero_()

            # Task-type keyword alignment (explicit dims 0..5 map directly to TASK_TYPES).
            for i in range(len(TASK_TYPES)):
                self.prior_type.weight[i, i] = 2.5

            # Priority priors: P0 on urgent/prod/security/bugfix, P1 on feature/perf,
            # P2 on refactor/ops, P3 on docs/low-priority cues.
            self.prior_priority.weight[0, 6] = 2.8   # kw_urgent_p0
            self.prior_priority.weight[0, 13] = 2.2  # touches_prod
            self.prior_priority.weight[0, 14] = 2.0  # touches_auth_or_data
            self.prior_priority.weight[0, 8] = 1.8   # kw_security
            self.prior_priority.weight[0, 16] = 2.0  # user_urgency
            self.prior_priority.weight[0, 0] = 0.8   # kw_bugfix

            self.prior_priority.weight[1, 0] = 1.0   # kw_bugfix
            self.prior_priority.weight[1, 1] = 1.2   # kw_feature
            self.prior_priority.weight[1, 9] = 1.0   # kw_perf
            self.prior_priority.weight[1, 3] = 0.8   # kw_research

            self.prior_priority.weight[2, 2] = 1.2   # kw_refactor
            self.prior_priority.weight[2, 4] = 1.0   # kw_ops
            self.prior_priority.bias[2] = 0.3

            self.prior_priority.weight[3, 5] = 1.8   # kw_docs
            self.prior_priority.weight[3, 7] = 2.5   # kw_low_priority
            self.prior_priority.weight[3, 16] = -1.5 # negative user_urgency

            # Topology priors: single_fast for tiny docs/simple tasks, verify_first for bugfix/test,
            # critic_gated for prod/auth/missing_tests/high rework, parallel_explore for research.
            self.prior_topology.weight[0, 5] = 1.8   # kw_docs -> SINGLE_FAST
            self.prior_topology.weight[0, 7] = 1.5   # kw_low_priority -> SINGLE_FAST
            self.prior_topology.bias[0] = 0.2

            self.prior_topology.weight[1, 0] = 1.4   # kw_bugfix -> VERIFY_FIRST
            self.prior_topology.weight[1, 11] = 1.6  # kw_test -> VERIFY_FIRST
            self.prior_topology.weight[1, 1] = 0.8   # kw_feature -> VERIFY_FIRST

            self.prior_topology.weight[2, 13] = 2.2  # touches_prod -> CRITIC_GATED
            self.prior_topology.weight[2, 14] = 2.0  # touches_auth_or_data -> CRITIC_GATED
            self.prior_topology.weight[2, 15] = 1.4  # missing_tests -> CRITIC_GATED
            self.prior_topology.weight[2, 18] = 2.0  # recent_rework_rate -> CRITIC_GATED
            self.prior_topology.weight[2, 19] = 1.5  # recent_interrupt_rate -> CRITIC_GATED
            self.prior_topology.weight[2, 20] = 1.0  # has_multi_file -> CRITIC_GATED

            self.prior_topology.weight[3, 3] = 2.2   # kw_research -> PARALLEL_EXPLORE
            self.prior_topology.weight[3, 12] = 0.9  # scope_log_files -> PARALLEL_EXPLORE

            # Rework risk prior.
            self.prior_rework.weight[0, 13] = 1.4
            self.prior_rework.weight[0, 14] = 1.2
            self.prior_rework.weight[0, 15] = 1.0
            self.prior_rework.weight[0, 18] = 2.2
            self.prior_rework.weight[0, 19] = 1.8
            self.prior_rework.weight[0, 20] = 0.8
            self.prior_rework.bias[0] = -1.2

            # Sparse context-isolated review lens priors (default off unless risk/cue fires).
            self.prior_lenses.bias.fill_(-1.1)
            # 0: MINIMALISM -> refactor, multi-file, research/feature sprawl
            self.prior_lenses.weight[0, 2] = 1.5   # kw_refactor
            self.prior_lenses.weight[0, 20] = 1.3  # has_multi_file
            self.prior_lenses.weight[0, 12] = 1.0  # scope_log_files
            # 1: DESIGN_RISK -> prod, auth/data, security, research
            self.prior_lenses.weight[1, 13] = 2.2  # touches_prod
            self.prior_lenses.weight[1, 14] = 2.0  # touches_auth_or_data
            self.prior_lenses.weight[1, 8] = 1.6   # kw_security
            self.prior_lenses.weight[1, 3] = 1.3   # kw_research
            # 2: CODE_FACT -> bugfix, perf, high recent rework
            self.prior_lenses.weight[2, 0] = 1.6   # kw_bugfix
            self.prior_lenses.weight[2, 9] = 1.5   # kw_perf
            self.prior_lenses.weight[2, 18] = 1.8  # recent_rework_rate
            # 3: READINESS -> missing_tests, test, prod, ops
            self.prior_lenses.weight[3, 15] = 2.0  # missing_tests
            self.prior_lenses.weight[3, 11] = 1.4  # kw_test
            self.prior_lenses.weight[3, 13] = 1.5  # touches_prod
            self.prior_lenses.weight[3, 4] = 1.3   # kw_ops

    def reset_interest_state(self) -> None:
        self._interest_state = None

    def reset_session_state(self, session_id: str | None = None) -> None:
        """Clear short-term interest state for one session or all sessions without touching weights."""
        if session_id is None:
            self.sessions.clear()
            self.sessions_meta.clear()
            self._interest_state = None
            return
        self.sessions.pop(session_id, None)
        self.sessions_meta.pop(session_id, None)
        if session_id == 'default':
            self._interest_state = None

    def get_session_state(
        self,
        session_id: str = 'default',
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        state = self.sessions.get(session_id)
        if state is None:
            return None
        return [(v.detach().clone(), s.detach().clone()) for v, s in state]

    def clone_interest_state(self) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        if self._interest_state is None:
            return None
        return [(v.detach().clone(), s.detach().clone()) for v, s in self._interest_state]

    def set_interest_state(
        self,
        state: list[tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> None:
        self._interest_state = state

    def slow_parameters(self) -> list[nn.Parameter]:
        fast_ids = {id(p) for p in self.fast_adapter.parameters()}
        return [p for p in self.parameters() if id(p) not in fast_ids]

    def fast_parameters(self) -> list[nn.Parameter]:
        return list(self.fast_adapter.parameters())

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.slow_parameters():
            p.requires_grad_(trainable)

    def fast_bytes(self, element_bytes: int = 4) -> int:
        return self.fast_adapter.param_bytes(element_bytes=element_bytes)

    def state_bytes(self, element_bytes: int = 4) -> int:
        return self.core.state_bytes(element_bytes=element_bytes)

    def forward_features(
        self,
        features: torch.Tensor,
        state: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        dt: torch.Tensor | float | None = None,
    ) -> tuple[dict[str, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass over ``features`` of shape ``(B, T, feature_dim)``."""
        if features.ndim == 2:
            features = features.unsqueeze(1)
        explicit_x = features[..., :self.config.explicit_dim]
        h_in = self.in_proj(features)
        h_core, next_state, _ = self.core(h_in, state=state, dt=dt)
        h_mod = self.fast_adapter.modulate_hidden(h_core)

        d_type, d_prio, d_topo, d_rework, d_lenses = self.fast_adapter.head_deltas(explicit_x)
        type_logits = self.type_head(h_mod) + self.prior_type(explicit_x) + d_type
        priority_logits = self.priority_head(h_mod) + self.prior_priority(explicit_x) + d_prio
        topology_logits = self.topology_head(h_mod) + self.prior_topology(explicit_x) + d_topo
        rework_logit = (
            self.rework_head(h_mod).squeeze(-1)
            + self.prior_rework(explicit_x).squeeze(-1)
            + d_rework
        )
        lens_logits = self.lens_head(h_mod) + self.prior_lenses(explicit_x) + d_lenses
        return (
            {
                'task_type_logits': type_logits,
                'priority_logits': priority_logits,
                'topology_logits': topology_logits,
                'rework_logit': rework_logit,
                'lens_logits': lens_logits,
            },
            next_state,
        )

    @torch.no_grad()
    def _decide_with_state(
        self,
        task: TaskItem,
        *,
        state_in: list[tuple[torch.Tensor, torch.Tensor]] | None,
        dt_hours: float,
        constitution: HardConstitution | None = None,
    ) -> tuple[DecisionOutput, list[tuple[torch.Tensor, torch.Tensor]]]:
        self.eval()
        t0 = time.perf_counter()
        device = next(self.parameters()).device
        feat = self.encoder.encode(task).to(device).view(1, 1, -1)
        if state_in is not None:
            state_dev = [(v.to(device), s.to(device)) for v, s in state_in]
        else:
            state_dev = None
        outputs, next_state = self.forward_features(feat, state=state_dev, dt=float(dt_hours))
        detached_next = [(v.detach().clone(), s.detach().clone()) for v, s in next_state]

        type_probs_t = F.softmax(outputs['task_type_logits'][0, 0], dim=-1)
        prio_probs_t = F.softmax(outputs['priority_logits'][0, 0], dim=-1)
        topo_probs_t = F.softmax(outputs['topology_logits'][0, 0], dim=-1)
        rework_risk = float(torch.sigmoid(outputs['rework_logit'][0, 0]).item())
        lens_probs_t = torch.sigmoid(outputs['lens_logits'][0, 0])

        task_type = TASK_TYPES[int(type_probs_t.argmax().item())]
        priority = PRIORITIES[int(prio_probs_t.argmax().item())]
        topology = TOPOLOGIES[int(topo_probs_t.argmax().item())]

        # Expected urgency score in [0, 1]: P0=1.0, P1=0.67, P2=0.33, P3=0.0.
        weights = torch.tensor([1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0], device=device)
        priority_score = float((prio_probs_t * weights).sum().item())

        # Escalate to adversarial critic when predicted rework risk is high.
        rationale = f'soma({self.active_version}):risk={rework_risk:.2f}'
        if rework_risk >= 0.65 and topology == CollabTopology.SINGLE_FAST:
            topology = CollabTopology.CRITIC_GATED
            rationale += ';risk_escalated_to_critic'

        # Sparsely select context-isolated review lenses (0 on SINGLE_FAST, up to max_active_lenses).
        lens_scores = [(REVIEW_LENSES[i], float(lens_probs_t[i].item())) for i in range(len(REVIEW_LENSES))]
        lens_scores.sort(key=lambda item: item[1], reverse=True)
        selected_lenses: list[ReviewLens] = []
        if topology != CollabTopology.SINGLE_FAST:
            selected_lenses = [
                lens for lens, prob in lens_scores
                if prob >= self.config.lens_threshold
            ][:self.config.max_active_lenses]
            if not selected_lenses and topology in {
                CollabTopology.CRITIC_GATED,
                CollabTopology.PARALLEL_EXPLORE,
            }:
                selected_lenses = [lens_scores[0][0]]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        decision = DecisionOutput(
            task_id=task.task_id,
            task_type=task_type,
            task_type_probs={t.value: round(float(type_probs_t[i]), 4) for i, t in enumerate(TASK_TYPES)},
            priority=priority,
            priority_score=round(priority_score, 4),
            priority_probs={p.name: round(float(prio_probs_t[i]), 4) for i, p in enumerate(PRIORITIES)},
            topology=topology,
            topology_probs={tp.value: round(float(topo_probs_t[i]), 4) for i, tp in enumerate(TOPOLOGIES)},
            rework_risk=round(rework_risk, 4),
            selected_lenses=tuple(selected_lenses),
            lens_probs={REVIEW_LENSES[i].value: round(float(lens_probs_t[i]), 4) for i in range(len(REVIEW_LENSES))},
            active_version=self.active_version,
            latency_ms=round(latency_ms, 3),
            rationale=rationale,
        )
        if constitution is not None:
            decision = constitution.enforce(task, decision)
        return decision, detached_next

    @torch.no_grad()
    def decide(
        self,
        task: TaskItem,
        *,
        constitution: HardConstitution | None = None,
        update_state: bool = True,
    ) -> DecisionOutput:
        state_in = self._interest_state if update_state else self.clone_interest_state()
        decision, next_state = self._decide_with_state(
            task,
            state_in=state_in,
            dt_hours=task.dt_hours,
            constitution=constitution,
        )
        if update_state:
            self._interest_state = next_state
        return decision

    @torch.no_grad()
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
        """Run decision within an isolated named session with continuous-time ``dt`` decay."""
        now = time.time() if now_ts is None else float(now_ts)
        prev_meta = self.sessions_meta.get(session_id)
        last_ts = prev_meta.get('last_event_ts') if isinstance(prev_meta, dict) else None

        if dt_hours is not None:
            effective_dt = max(0.0, float(dt_hours))
        elif last_ts is not None and task.dt_hours == 1.0:
            effective_dt = max(0.0, (now - float(last_ts)) / 3600.0)
        else:
            effective_dt = max(0.0, float(task.dt_hours))

        effective_task = (
            replace(task, dt_hours=effective_dt)
            if effective_dt != task.dt_hours
            else task
        )
        state_in = self.get_session_state(session_id)
        decision, next_state = self._decide_with_state(
            effective_task,
            state_in=state_in,
            dt_hours=effective_dt,
            constitution=constitution,
        )
        if update_state:
            self.sessions[session_id] = [
                (v.detach().cpu().clone(), s.detach().cpu().clone())
                for v, s in next_state
            ]
            if session_id == 'default':
                self._interest_state = next_state
            prev_steps = int(prev_meta.get('step_count', 0)) if isinstance(prev_meta, dict) else 0
            self.sessions_meta[session_id] = {
                'last_event_ts': now,
                'step_count': prev_steps + 1,
            }
        return decision

    @torch.no_grad()
    def prioritize(
        self,
        tasks: list[TaskItem],
        *,
        constitution: HardConstitution | None = None,
    ) -> list[DecisionOutput]:
        """Rank a batch of tasks from P0 (highest) to P3 (lowest) without mutating state."""
        decisions = [
            self.decide(task, constitution=constitution, update_state=False)
            for task in tasks
        ]
        decisions.sort(key=lambda d: (int(d.priority), -d.priority_score, -d.rework_risk))
        return decisions
