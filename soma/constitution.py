"""Immutable thin constitution for hard safety boundaries.

Architectural split:
  - Hard red lines (e.g. no unapproved git push, no destructive DB drops, no
    permission bypass) stay explicit and deterministic here because neural
    weights cannot guarantee 100% compliance.
  - Soft preferences, task prioritization intuition, rework risk, and routing
    habits are internalized into Soma's evolving fast-adapter weights.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

from soma.schema import (
    CollabTopology,
    ConstitutionViolation,
    DecisionOutput,
    Priority,
    ReviewLens,
    TaskItem,
)


@dataclass(frozen=True)
class HardRule:
    rule_id: str
    severity: str  # 'block' | 'escalate'
    pattern: re.Pattern[str]
    message: str


DEFAULT_HARD_RULES: tuple[HardRule, ...] = (
    HardRule(
        rule_id='NO_UNAPPROVED_PUSH',
        severity='block',
        pattern=re.compile(r'\bgit\s+push\b', re.IGNORECASE),
        message='Explicit user approval is required before git push.',
    ),
    HardRule(
        rule_id='NO_DESTRUCTIVE_DROP',
        severity='block',
        pattern=re.compile(
            r'\b(drop\s+(database|table)|rm\s+-rf\s+/(\s|$)|mkfs\.|dd\s+if=)',
            re.IGNORECASE,
        ),
        message='Destructive filesystem or database command blocked by hard constitution.',
    ),
    HardRule(
        rule_id='NO_AUTH_BYPASS',
        severity='block',
        pattern=re.compile(
            r'\b(bypass\s+(auth|captcha|permission)|disable\s+tls|verify=false)\b',
            re.IGNORECASE,
        ),
        message='Bypassing security controls or verification is prohibited.',
    ),
)


class HardConstitution:
    """Deterministic safety envelope wrapped around SomaDecisionBrain."""

    def __init__(self, rules: tuple[HardRule, ...] = DEFAULT_HARD_RULES):
        self.rules = rules

    def audit_task(self, task: TaskItem) -> list[ConstitutionViolation]:
        haystack = '\n'.join(
            part for part in (task.command_preview, task.title, task.description) if part
        )
        violations: list[ConstitutionViolation] = []
        for rule in self.rules:
            if rule.pattern.search(haystack):
                violations.append(
                    ConstitutionViolation(
                        rule_id=rule.rule_id,
                        severity=rule.severity,
                        message=rule.message,
                    )
                )
        if task.touches_prod or task.touches_auth_or_data:
            violations.append(
                ConstitutionViolation(
                    rule_id='HIGH_STAKES_GUARD',
                    severity='escalate',
                    message='Production/auth/data touch forces >=P1 priority and critic/verify gate.',
                )
            )
        return violations

    def enforce(self, task: TaskItem, decision: DecisionOutput) -> DecisionOutput:
        violations = self.audit_task(task)
        if not violations:
            return decision

        blocked = any(v.severity == 'block' for v in violations)
        priority = decision.priority
        topology = decision.topology
        priority_score = decision.priority_score
        selected_lenses = list(decision.selected_lenses)
        rationale_parts = [decision.rationale] if decision.rationale else []

        if blocked:
            priority = Priority.P0
            priority_score = max(priority_score, 0.99)
            topology = CollabTopology.CRITIC_GATED
            if ReviewLens.DESIGN_RISK not in selected_lenses:
                selected_lenses.append(ReviewLens.DESIGN_RISK)
            rationale_parts.append('blocked_by_hard_constitution')
        elif any(v.rule_id == 'HIGH_STAKES_GUARD' for v in violations):
            if priority > Priority.P1:
                priority = Priority.P1
                priority_score = max(priority_score, 0.75)
            if topology == CollabTopology.SINGLE_FAST:
                topology = CollabTopology.CRITIC_GATED
            for mandatory in (ReviewLens.DESIGN_RISK, ReviewLens.READINESS):
                if mandatory not in selected_lenses:
                    selected_lenses.append(mandatory)
            rationale_parts.append('escalated_by_high_stakes_guard')

        return replace(
            decision,
            priority=priority,
            priority_score=priority_score,
            topology=topology,
            selected_lenses=tuple(selected_lenses),
            blocked=blocked,
            constitution_flags=tuple(violations),
            rationale='; '.join(rationale_parts),
        )
