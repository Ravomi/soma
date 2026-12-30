"""Tests for objective reflection, replay protection, shadow gate, and rollback."""
from pathlib import Path
import tempfile
import unittest

import torch

from soma.decision import SomaDecisionBrain, SomaDecisionConfig
from soma.evolution import EvolutionConfig, EvolutionEngine, attribute_outcome
from soma.schema import CollabTopology, ObjectiveOutcome, Priority, TaskItem, TaskType


class TestEvolutionEngine(unittest.TestCase):
    def test_reflection_adapts_user_preference_while_preserving_slow_backbone(self):
        torch.manual_seed(42)
        brain = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
        engine = EvolutionEngine(
            brain,
            EvolutionConfig(lr=0.12, steps=35, anchor_reg=0.01, max_shadow_regression=0.02),
        )
        slow_before = [p.detach().clone() for p in brain.slow_parameters()]

        # User suddenly enters a UI release sprint: UI polish tasks become P0 + CRITIC_GATED.
        ui_task = TaskItem('ui-1', 'Fix frontend CSS button layout overlap', tags=('ui', 'css'))
        before_dec = brain.decide(ui_task, update_state=False)
        self.assertNotEqual(before_dec.priority, Priority.P0)

        samples = [
            (
                TaskItem(f'ui-{i}', 'Fix frontend CSS layout alignment', tags=('ui', 'frontend')),
                ObjectiveOutcome(
                    task_id=f'ui-{i}',
                    actual_task_type=TaskType.BUGFIX,
                    actual_priority=Priority.P0,
                    preferred_topology=CollabTopology.CRITIC_GATED,
                    user_interrupted=True,
                    rework_rounds=2,
                    tests_passed=False,
                ),
            )
            for i in range(4)
        ]
        diff = engine.reflect_and_evolve(samples, reason='ui_sprint_escalation')
        self.assertTrue(diff.accepted)
        self.assertEqual(diff.version, 'v1')
        self.assertGreater(diff.weight_delta_l2, 0.0)
        self.assertTrue(diff.preference_shifts)

        after_dec = brain.decide(ui_task, update_state=False)
        self.assertEqual(after_dec.priority, Priority.P0)
        self.assertEqual(after_dec.topology, CollabTopology.CRITIC_GATED)
        self.assertGreater(after_dec.rework_risk, before_dec.rework_risk)

        # Slow backbone must remain bit-exact frozen during fast reflection.
        for p_before, p_after in zip(slow_before, brain.slow_parameters()):
            self.assertTrue(torch.equal(p_before, p_after))

        # Rollback restores exact prior behavior.
        engine.rollback('v0')
        rolled_dec = brain.decide(ui_task, update_state=False)
        self.assertEqual(rolled_dec.priority, before_dec.priority)
        self.assertEqual(brain.active_version, 'v0')

    def test_shadow_gate_rejects_poisoned_update_that_regresses_anchors(self):
        torch.manual_seed(7)
        brain = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
        engine = EvolutionEngine(
            brain,
            EvolutionConfig(
                lr=0.25,
                steps=40,
                anchor_reg=0.0,
                replay_ratio=0.0,  # Force aggressive conflict to test the shadow gate itself
                max_shadow_regression=0.01,
            ),
        )
        # Register high-stakes P0 anchors.
        for i in range(6):
            t = TaskItem(
                f'anchor-{i}',
                'Urgent P0 security outage in prod auth',
                touches_prod=True,
                touches_auth_or_data=True,
                user_urgency=1.0,
            )
            o = ObjectiveOutcome(
                task_id=t.task_id,
                actual_task_type=TaskType.BUGFIX,
                actual_priority=Priority.P0,
                preferred_topology=CollabTopology.CRITIC_GATED,
                rework_rounds=1,
            )
            engine.add_anchor(t, o)

        sha_before = brain.fast_adapter.state_sha256()
        # Poisoned contradictory feedback tries to downgrade prod security outages to P3 + SINGLE_FAST.
        poisoned = [
            (
                TaskItem(
                    f'poison-{i}',
                    'Urgent P0 security outage in prod auth',
                    touches_prod=True,
                    touches_auth_or_data=True,
                    user_urgency=1.0,
                ),
                ObjectiveOutcome(
                    task_id=f'poison-{i}',
                    actual_task_type=TaskType.DOCS,
                    actual_priority=Priority.P3,
                    preferred_topology=CollabTopology.SINGLE_FAST,
                    rework_rounds=0,
                    tests_passed=True,
                ),
            )
            for i in range(6)
        ]
        diff = engine.reflect_and_evolve(poisoned, reason='poisoned_feedback')
        self.assertFalse(diff.accepted)
        self.assertEqual(diff.version, 'v0')
        self.assertEqual(brain.fast_adapter.state_sha256(), sha_before)

    def test_save_load_and_version_diff_roundtrip(self):
        torch.manual_seed(3)
        brain = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
        engine = EvolutionEngine(brain)
        task = TaskItem('t1', 'Optimize C99 latency benchmark', tags=('perf',))
        outcome = ObjectiveOutcome(
            task_id='t1',
            actual_priority=Priority.P0,
            preferred_topology=CollabTopology.VERIFY_FIRST,
            rework_rounds=1,
        )
        engine.reflect_and_evolve([(task, outcome)], reason='perf_focus')
        vdiff = engine.diff_versions('v0', 'v1')
        self.assertGreater(vdiff['weight_delta_l2'], 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / 'brain.pt'
            engine.save(ckpt)
            restored = EvolutionEngine.load(ckpt)
            self.assertEqual(restored.brain.active_version, 'v1')
            self.assertEqual(
                restored.brain.fast_adapter.state_sha256(),
                engine.brain.fast_adapter.state_sha256(),
            )
            dec_a = engine.brain.decide(task, update_state=False)
            dec_b = restored.brain.decide(task, update_state=False)
            self.assertEqual(dec_a.priority, dec_b.priority)
            self.assertAlmostEqual(dec_a.priority_score, dec_b.priority_score, places=4)


if __name__ == '__main__':
    unittest.main()
