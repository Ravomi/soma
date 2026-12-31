"""Tests for objective reflection, replay protection, shadow gate, and rollback."""
import json
import pickle
from pathlib import Path
import tempfile
import unittest

import torch

from soma.decision import SomaDecisionBrain, SomaDecisionConfig
from soma.evolution import (
    PERSISTENCE_FORMAT_VERSION,
    EvolutionConfig,
    EvolutionEngine,
    attribute_outcome,
    resolve_checkpoint_paths,
)
from soma.schema import CollabTopology, ObjectiveOutcome, Priority, ReviewLens, TaskItem, TaskType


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

    def test_format_v2_dual_file_audit_and_rejects_untrusted_pickle(self):
        torch.manual_seed(11)
        brain = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
        engine = EvolutionEngine(brain)

        anchor_task = TaskItem(
            'anchor-sec',
            'Prod auth token validation bypass',
            files=('soma/auth.py', 'tests/test_auth.py'),
            tags=('security', 'prod'),
            touches_prod=True,
            touches_auth_or_data=True,
            metadata={'source': 'audit'},
        )
        anchor_outcome = ObjectiveOutcome(
            task_id='anchor-sec',
            actual_task_type=TaskType.BUGFIX,
            actual_priority=Priority.P0,
            preferred_topology=CollabTopology.CRITIC_GATED,
            rework_rounds=1,
            accepted_lenses=(ReviewLens.DESIGN_RISK, ReviewLens.CODE_FACT),
            rejected_lenses=(ReviewLens.MINIMALISM,),
        )
        engine.add_anchor(anchor_task, anchor_outcome)

        task = TaskItem('t-lens', 'Refactor config parser', files=('soma/cfg.py',), tags=('refactor',))
        outcome = ObjectiveOutcome(
            task_id='t-lens',
            actual_task_type=TaskType.REFACTOR,
            actual_priority=Priority.P1,
            preferred_topology=CollabTopology.VERIFY_FIRST,
            missed_lenses=(ReviewLens.READINESS,),
        )
        engine.reflect_and_evolve([(task, outcome)], reason='lens_calibration')
        engine.sessions['proj-a'] = [
            (torch.ones(1, 32), torch.zeros(1, 32)),
            (torch.full((1, 32), 0.5), torch.ones(1, 32)),
        ]
        engine.sessions_meta['proj-a'] = {'last_event_ts': 1700000000.0, 'step_count': 3}

        with tempfile.TemporaryDirectory() as tmpdir:
            logical_path = Path(tmpdir) / 'brain.pt'
            w_path, m_path = engine.save(logical_path)
            self.assertFalse(logical_path.exists())
            self.assertTrue(w_path.exists())
            self.assertTrue(m_path.exists())
            self.assertEqual((w_path, m_path), resolve_checkpoint_paths(logical_path))

            # 1. Verify UTF-8 readable JSON metadata with format_version == 2
            meta = json.loads(m_path.read_text(encoding='utf-8'))
            self.assertEqual(meta['format_version'], PERSISTENCE_FORMAT_VERSION)
            self.assertEqual(meta['active_version'], engine.brain.active_version)

            # 2. Verify bit-exact & field-exact roundtrip via logical path, stem, or .weights.pt
            for load_arg in (logical_path, Path(tmpdir) / 'brain', w_path):
                restored = EvolutionEngine.load(load_arg)
                for k, v in engine.brain.state_dict().items():
                    self.assertTrue(torch.equal(v, restored.brain.state_dict()[k]))
                self.assertEqual(
                    restored.brain.fast_adapter.state_sha256(),
                    engine.brain.fast_adapter.state_sha256(),
                )
                self.assertEqual(len(restored.versions), len(engine.versions))
                for orig_v, rest_v in zip(engine.versions, restored.versions):
                    self.assertEqual(orig_v.version, rest_v.version)
                    self.assertEqual(orig_v.parent_version, rest_v.parent_version)
                    self.assertEqual(orig_v.reason, rest_v.reason)
                    self.assertEqual(orig_v.shadow_metrics, rest_v.shadow_metrics)
                    self.assertEqual(orig_v.preference_shifts, rest_v.preference_shifts)
                    self.assertEqual(orig_v.weight_delta_l2, rest_v.weight_delta_l2)
                    self.assertEqual(orig_v.checkpoint_sha256, rest_v.checkpoint_sha256)
                self.assertEqual(restored.replay_buffer, engine.replay_buffer)
                self.assertEqual(restored.shadow_anchors, engine.shadow_anchors)
                self.assertEqual(
                    restored.shadow_anchors[0].lens_targets,
                    {
                        ReviewLens.DESIGN_RISK: 1.0,
                        ReviewLens.CODE_FACT: 1.0,
                        ReviewLens.MINIMALISM: 0.0,
                    },
                )
                self.assertEqual(restored.sessions_meta, engine.sessions_meta)
                self.assertTrue(torch.equal(restored.sessions['proj-a'][0][0], engine.sessions['proj-a'][0][0]))

            # 3. Verify non-tensor pickle payload in weights.pt is safely rejected by weights_only=True
            torch.save({'evil_dataclass': engine.shadow_anchors[0]}, w_path)
            with self.assertRaises((pickle.UnpicklingError, RuntimeError, ValueError)):
                EvolutionEngine.load(logical_path)

            # 4. Verify standalone legacy/arbitrary pickle file is rejected
            legacy_pt = Path(tmpdir) / 'legacy.pt'
            torch.save({'config': {}, 'replay_buffer': engine.replay_buffer}, legacy_pt)
            with self.assertRaises((pickle.UnpicklingError, RuntimeError, ValueError)):
                EvolutionEngine.load(legacy_pt)

            # 5. Verify corrupted binary bytes are rejected
            w_path.write_bytes(b'corrupted-non-zip-payload')
            with self.assertRaises(Exception):
                EvolutionEngine.load(logical_path)


if __name__ == '__main__':
    unittest.main()
