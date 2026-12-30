"""Soma: Evolvable neural decision brain & multi-agent co-evolution framework."""
from soma.arena import (
    ArenaRunResult,
    CriticVerdict,
    IsolatedReviewPacket,
    LensFinding,
    SomaArena,
    WorkerDraft,
)
from soma.constitution import DEFAULT_HARD_RULES, HardConstitution, HardRule
from soma.core import CoreSpikingBlock, MultiAgentSoma, SomaCore, SomaCoreConfig, Spike
from soma.decision import FastPreferenceAdapter, SomaDecisionBrain, SomaDecisionConfig
from soma.encoder import EXPLICIT_FEATURE_NAMES, TaskFeatureEncoder
from soma.evolution import EvolutionConfig, EvolutionEngine, ReflectionSample, VersionRecord
from soma.schema import (
    CollabTopology,
    ConstitutionViolation,
    DecisionOutput,
    EvolutionDiff,
    ObjectiveOutcome,
    Priority,
    ReviewLens,
    TaskItem,
    TaskType,
)

__all__ = [
    'ArenaRunResult',
    'CollabTopology',
    'ConstitutionViolation',
    'CoreSpikingBlock',
    'CriticVerdict',
    'DEFAULT_HARD_RULES',
    'DecisionOutput',
    'EXPLICIT_FEATURE_NAMES',
    'EvolutionConfig',
    'EvolutionDiff',
    'EvolutionEngine',
    'FastPreferenceAdapter',
    'HardConstitution',
    'HardRule',
    'IsolatedReviewPacket',
    'LensFinding',
    'MultiAgentSoma',
    'ObjectiveOutcome',
    'Priority',
    'ReflectionSample',
    'ReviewLens',
    'SomaArena',
    'SomaCore',
    'SomaCoreConfig',
    'SomaDecisionBrain',
    'SomaDecisionConfig',
    'Spike',
    'TaskFeatureEncoder',
    'TaskItem',
    'TaskType',
    'VersionRecord',
    'WorkerDraft',
]
