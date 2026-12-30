"""Typed domain contracts for Soma's evolvable multi-agent decision engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any


class TaskType(str, Enum):
    BUGFIX = 'bugfix'
    FEATURE = 'feature'
    REFACTOR = 'refactor'
    RESEARCH = 'research'
    OPS = 'ops'
    DOCS = 'docs'


TASK_TYPES: tuple[TaskType, ...] = tuple(TaskType)
TASK_TYPE_TO_IDX: dict[TaskType, int] = {t: i for i, t in enumerate(TASK_TYPES)}


class Priority(IntEnum):
    P0 = 0  # Blocker / security / outage / user-escalated urgent
    P1 = 1  # Core deliverable / active milestone
    P2 = 2  # Normal improvement / secondary cleanup
    P3 = 3  # Nice-to-have / low-urgency backlog


PRIORITIES: tuple[Priority, ...] = tuple(Priority)


class CollabTopology(str, Enum):
    SINGLE_FAST = 'single_fast'            # 1 worker, minimal overhead
    VERIFY_FIRST = 'verify_first'          # 1 worker + mandatory test/check gate
    CRITIC_GATED = 'critic_gated'          # worker + adversarial short-selling critic
    PARALLEL_EXPLORE = 'parallel_explore'  # multiple workers + critic synthesis


TOPOLOGIES: tuple[CollabTopology, ...] = tuple(CollabTopology)
TOPOLOGY_TO_IDX: dict[CollabTopology, int] = {t: i for i, t in enumerate(TOPOLOGIES)}


class ReviewLens(str, Enum):
    """Orthogonal, context-isolated review perspectives invoked sparsely by Soma."""

    MINIMALISM = 'minimalism'    # Guard against over-engineering & unnecessary scope creep
    DESIGN_RISK = 'design_risk'  # Audit edge cases, failure modes, and architectural seams
    CODE_FACT = 'code_fact'      # Verify code/spec consistency & real build/test coverage
    READINESS = 'readiness'      # Check verification steps, rollback safety, and acceptance criteria


REVIEW_LENSES: tuple[ReviewLens, ...] = tuple(ReviewLens)
REVIEW_LENS_TO_IDX: dict[ReviewLens, int] = {lens: i for i, lens in enumerate(REVIEW_LENSES)}


@dataclass(frozen=True)
class TaskItem:
    """Normalized representation of an incoming project task or user request."""

    task_id: str
    title: str
    description: str = ''
    files: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    estimated_files: int = 1
    touches_prod: bool = False
    touches_auth_or_data: bool = False
    has_tests: bool = True
    user_urgency: float = 0.0   # Optional explicit urgency cue in [-1.0, 1.0]
    dt_hours: float = 1.0       # Elapsed time since the previous task in the stream
    recent_rework_rate: float = 0.0
    recent_interrupt_rate: float = 0.0
    command_preview: str = ''   # Optional shell/action preview for constitution check
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConstitutionViolation:
    rule_id: str
    severity: str  # 'block' | 'escalate'
    message: str


@dataclass(frozen=True)
class DecisionOutput:
    """Structured routing, classification, and prioritization decision from Soma."""

    task_id: str
    task_type: TaskType
    task_type_probs: dict[str, float]
    priority: Priority
    priority_score: float       # Continuous urgency score in [0, 1] (higher = more urgent)
    priority_probs: dict[str, float]
    topology: CollabTopology
    topology_probs: dict[str, float]
    rework_risk: float          # Predicted probability of rework/rejection in [0, 1]
    selected_lenses: tuple[ReviewLens, ...] = ()
    lens_probs: dict[str, float] = field(default_factory=dict)
    blocked: bool = False
    constitution_flags: tuple[ConstitutionViolation, ...] = ()
    active_version: str = 'v0'
    latency_ms: float = 0.0
    rationale: str = ''


@dataclass(frozen=True)
class ObjectiveOutcome:
    """Objective post-task signals used to drive reflection and fast-weight evolution.

    Deliberately excludes ungrounded self-praise text; every field reflects an
    observable engineering or user-interaction fact.
    """

    task_id: str
    actual_task_type: TaskType | None = None
    actual_priority: Priority | None = None
    preferred_topology: CollabTopology | None = None
    user_interrupted: bool = False
    user_rejected: bool = False
    rework_rounds: int = 0
    tests_passed: bool = True
    critic_caught_defect: bool = False
    accepted_lenses: tuple[ReviewLens, ...] = ()   # Lenses whose findings were adopted / caught defects
    rejected_lenses: tuple[ReviewLens, ...] = ()   # Lenses dismissed as noisy / irrelevant by the user
    missed_lenses: tuple[ReviewLens, ...] = ()     # Uninvoked lenses that would have caught post-hoc rework
    tokens_used: int = 0
    notes: str = ''

    @property
    def had_rework(self) -> bool:
        return (
            self.rework_rounds > 0
            or self.user_interrupted
            or self.user_rejected
            or not self.tests_passed
        )


@dataclass(frozen=True)
class EvolutionDiff:
    """Auditable, Git-like summary of one fast-weight evolution attempt."""

    version: str
    parent_version: str
    accepted: bool
    reason: str
    num_new_samples: int
    num_replay_samples: int
    shadow_before: dict[str, float]
    shadow_after: dict[str, float]
    weight_delta_l2: float
    adapter_bytes: int
    preference_shifts: dict[str, float]
    checkpoint_sha256: str = ''
