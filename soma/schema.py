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


def task_item_to_dict(task: TaskItem) -> dict[str, Any]:
    """Serialize a ``TaskItem`` into a pure JSON-compatible dictionary."""
    return {
        'task_id': task.task_id,
        'title': task.title,
        'description': task.description,
        'files': list(task.files),
        'tags': list(task.tags),
        'estimated_files': int(task.estimated_files),
        'touches_prod': bool(task.touches_prod),
        'touches_auth_or_data': bool(task.touches_auth_or_data),
        'has_tests': bool(task.has_tests),
        'user_urgency': float(task.user_urgency),
        'dt_hours': float(task.dt_hours),
        'recent_rework_rate': float(task.recent_rework_rate),
        'recent_interrupt_rate': float(task.recent_interrupt_rate),
        'command_preview': task.command_preview,
        'metadata': dict(task.metadata),
    }


def task_item_from_dict(data: dict[str, Any]) -> TaskItem:
    """Deserialize a ``TaskItem`` from a JSON-compatible dictionary."""
    files = tuple(str(x) for x in data.get('files', ()))
    tags = tuple(str(x) for x in data.get('tags', ()))
    return TaskItem(
        task_id=str(data['task_id']),
        title=str(data['title']),
        description=str(data.get('description', '')),
        files=files,
        tags=tags,
        estimated_files=int(data.get('estimated_files', max(1, len(files)))),
        touches_prod=bool(data.get('touches_prod', False)),
        touches_auth_or_data=bool(data.get('touches_auth_or_data', False)),
        has_tests=bool(data.get('has_tests', True)),
        user_urgency=float(data.get('user_urgency', 0.0)),
        dt_hours=float(data.get('dt_hours', 1.0)),
        recent_rework_rate=float(data.get('recent_rework_rate', 0.0)),
        recent_interrupt_rate=float(data.get('recent_interrupt_rate', 0.0)),
        command_preview=str(data.get('command_preview', '')),
        metadata=dict(data.get('metadata', {})),
    )
