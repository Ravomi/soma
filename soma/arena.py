"""SomaArena: Evolvable multi-agent orchestrator beyond static Swarms.

Architecture:
  - SomaDecisionBrain (Decision Agent): classifies, ranks P0-P3, and routes
    collaboration topology based on evolving user interest + rework memory.
  - HardConstitution: deterministic safety envelope blocking red-line actions.
  - Specialist Workers: pluggable domain handlers per ``TaskType``.
  - Adversarial Critic (Short-Selling Reviewer): woken only when Soma's risk or
    topology demands it, catching defects before user delivery.
  - EvolutionEngine (Reflector): harvests objective outcomes and commits
    shadow-verified, rollbackable fast-adapter updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from soma.constitution import HardConstitution
from soma.decision import SomaDecisionBrain
from soma.evolution import EvolutionEngine
from soma.schema import (
    CollabTopology,
    DecisionOutput,
    EvolutionDiff,
    ObjectiveOutcome,
    TaskItem,
    TaskType,
)


@dataclass(frozen=True)
class WorkerDraft:
    worker_name: str
    summary: str
    has_defect: bool = False
    tokens_used: int = 0
    tests_passed: bool = True


@dataclass(frozen=True)
class CriticVerdict:
    shorted: bool         # True when adversarial critic catches a defect / preference clash
    reason: str
    tokens_used: int = 0


@dataclass(frozen=True)
class ArenaRunResult:
    task: TaskItem
    decision: DecisionOutput
    drafts: tuple[WorkerDraft, ...]
    critic: CriticVerdict | None
    outcome: ObjectiveOutcome | None = None
    evolution: EvolutionDiff | None = None


WorkerFn = Callable[[TaskItem, DecisionOutput], WorkerDraft]
CriticFn = Callable[[TaskItem, DecisionOutput, list[WorkerDraft]], CriticVerdict]


def _default_worker(task: TaskItem, decision: DecisionOutput) -> WorkerDraft:
    base_tokens = 350 if decision.topology == CollabTopology.SINGLE_FAST else 550
    return WorkerDraft(
        worker_name=f'worker:{decision.task_type.value}',
        summary=f'Executed {task.task_id} ({decision.priority.name}, {decision.topology.value})',
        has_defect=False,
        tokens_used=base_tokens,
        tests_passed=True,
    )


def _default_critic(
    task: TaskItem,
    decision: DecisionOutput,
    drafts: list[WorkerDraft],
) -> CriticVerdict:
    defective = [d for d in drafts if d.has_defect or not d.tests_passed]
    if defective:
        return CriticVerdict(
            shorted=True,
            reason=f'shorted {len(defective)} defective draft(s) before user handoff',
            tokens_used=220,
        )
    return CriticVerdict(
        shorted=False,
        reason='verified clean against objective checks',
        tokens_used=160,
    )


class SomaArena:
    """Co-evolutionary multi-agent coordinator driven by SomaDecisionBrain."""

    def __init__(
        self,
        brain: SomaDecisionBrain,
        *,
        evolution: EvolutionEngine | None = None,
        constitution: HardConstitution | None = None,
        workers: dict[TaskType, WorkerFn] | None = None,
        critic: CriticFn | None = None,
    ):
        self.brain = brain
        self.evolution = evolution or EvolutionEngine(brain)
        self.constitution = constitution or HardConstitution()
        self.workers = workers or {}
        self.critic = critic or _default_critic

    def dispatch(self, task: TaskItem) -> ArenaRunResult:
        decision = self.brain.decide(task, constitution=self.constitution, update_state=True)
        if decision.blocked:
            return ArenaRunResult(
                task=task,
                decision=decision,
                drafts=(),
                critic=CriticVerdict(
                    shorted=True,
                    reason='blocked_by_hard_constitution',
                    tokens_used=0,
                ),
            )

        worker_fn = self.workers.get(decision.task_type, _default_worker)
        drafts: list[WorkerDraft] = []

        if decision.topology == CollabTopology.PARALLEL_EXPLORE:
            # Spawn two complementary drafts (primary specialist + conservative verifier).
            drafts.append(worker_fn(task, decision))
            alt = _default_worker(task, decision)
            drafts.append(
                WorkerDraft(
                    worker_name=f'explorer:{decision.task_type.value}',
                    summary=alt.summary,
                    has_defect=False,
                    tokens_used=alt.tokens_used,
                    tests_passed=alt.tests_passed,
                )
            )
        else:
            drafts.append(worker_fn(task, decision))

        critic_verdict: CriticVerdict | None = None
        if decision.topology in {
            CollabTopology.VERIFY_FIRST,
            CollabTopology.CRITIC_GATED,
            CollabTopology.PARALLEL_EXPLORE,
        }:
            critic_verdict = self.critic(task, decision, drafts)

        return ArenaRunResult(
            task=task,
            decision=decision,
            drafts=tuple(drafts),
            critic=critic_verdict,
        )

    def complete_and_evolve(
        self,
        run: ArenaRunResult,
        outcome: ObjectiveOutcome,
        *,
        auto_evolve: bool = True,
    ) -> ArenaRunResult:
        evo_diff: EvolutionDiff | None = None
        if auto_evolve:
            evo_diff = self.evolution.reflect_and_evolve(
                [(run.task, outcome)],
                reason=f'task:{run.task.task_id}',
            )
        return ArenaRunResult(
            task=run.task,
            decision=run.decision,
            drafts=run.drafts,
            critic=run.critic,
            outcome=outcome,
            evolution=evo_diff,
        )

    def prioritize_backlog(self, tasks: list[TaskItem]) -> list[tuple[TaskItem, DecisionOutput]]:
        by_id = {t.task_id: t for t in tasks}
        ranked = self.brain.prioritize(tasks, constitution=self.constitution)
        return [(by_id[d.task_id], d) for d in ranked]
