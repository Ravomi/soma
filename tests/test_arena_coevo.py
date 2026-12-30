"""Tests for SomaArena multi-agent collaboration & adversarial critic gating."""
import unittest

import torch

from soma.arena import CriticVerdict, SomaArena, WorkerDraft
from soma.decision import SomaDecisionBrain, SomaDecisionConfig
from soma.schema import CollabTopology, ObjectiveOutcome, Priority, TaskItem, TaskType


class TestSomaArena(unittest.TestCase):
    def test_arena_blocks_redline_without_calling_workers(self):
        torch.manual_seed(0)
        called = []

        def fake_worker(task, decision):
            called.append(task.task_id)
            return WorkerDraft(worker_name='w', summary='done')

        arena = SomaArena(
            SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2)),
            workers={t: fake_worker for t in TaskType},
        )
        dangerous = TaskItem('bad', 'Drop production table', command_preview='DROP DATABASE prod;')
        res = arena.dispatch(dangerous)
        self.assertTrue(res.decision.blocked)
        self.assertEqual(called, [])
        self.assertEqual(res.drafts, ())

    def test_arena_wakes_adversarial_critic_only_when_needed_and_evolves(self):
        torch.manual_seed(5)
        brain = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
        critic_calls = []

        def buggy_worker(task, decision):
            return WorkerDraft(
                worker_name='specialist',
                summary='draft',
                has_defect=task.touches_prod,
                tests_passed=not task.touches_prod,
                tokens_used=400,
            )

        def tracking_critic(task, decision, drafts):
            critic_calls.append(task.task_id)
            caught = any(d.has_defect for d in drafts)
            return CriticVerdict(shorted=caught, reason='checked', tokens_used=180)

        arena = SomaArena(
            brain,
            workers={t: buggy_worker for t in TaskType},
            critic=tracking_critic,
        )

        # Low-risk docs typo takes SINGLE_FAST: skips critic to save tokens.
        doc_task = TaskItem('doc-1', 'Minor typo in README docs', tags=('docs', 'minor'))
        doc_run = arena.dispatch(doc_task)
        self.assertEqual(doc_run.decision.topology, CollabTopology.SINGLE_FAST)
        self.assertIsNone(doc_run.critic)
        self.assertNotIn('doc-1', critic_calls)

        # High-stakes prod task wakes adversarial critic and shorts the defective draft.
        prod_task = TaskItem('prod-1', 'Fix prod auth crash', touches_prod=True, touches_auth_or_data=True)
        prod_run = arena.dispatch(prod_task)
        self.assertIn(prod_run.decision.topology, {CollabTopology.CRITIC_GATED, CollabTopology.VERIFY_FIRST})
        self.assertIsNotNone(prod_run.critic)
        self.assertTrue(prod_run.critic.shorted)

        done = arena.complete_and_evolve(
            prod_run,
            ObjectiveOutcome(
                task_id='prod-1',
                actual_priority=Priority.P0,
                critic_caught_defect=True,
                rework_rounds=1,
            ),
        )
        self.assertIsNotNone(done.evolution)
        self.assertTrue(done.evolution.accepted)
        self.assertEqual(brain.active_version, 'v1')


if __name__ == '__main__':
    unittest.main()
