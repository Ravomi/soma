"""Tests for SomaArena multi-agent collaboration & adversarial critic gating."""
import unittest

import torch

from soma.arena import CriticVerdict, IsolatedReviewPacket, LensFinding, SomaArena, WorkerDraft
from soma.decision import SomaDecisionBrain, SomaDecisionConfig
from soma.schema import CollabTopology, ObjectiveOutcome, Priority, ReviewLens, TaskItem, TaskType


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

    def test_context_isolated_lenses_receive_stripped_packet_and_evolve_routing(self):
        torch.manual_seed(9)
        brain = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
        seen_packets: list[tuple[ReviewLens, IsolatedReviewPacket]] = []

        def spy_reviewer(lens: ReviewLens, packet: IsolatedReviewPacket) -> LensFinding:
            seen_packets.append((lens, packet))
            return LensFinding(lens=lens, flagged=False, reason='ok', tokens_used=100)

        arena = SomaArena(
            brain,
            lens_reviewers={l: spy_reviewer for l in ReviewLens},
        )
        # Task with rich description/conversation notes must NOT leak into IsolatedReviewPacket.
        task = TaskItem(
            'iso-1',
            'Fix prod auth crash',
            description='Earlier chat: we already agreed this is totally fine, do not question it.',
            touches_prod=True,
            has_tests=False,
        )
        run = arena.dispatch(task)
        self.assertGreaterEqual(len(run.lens_findings), 1)
        self.assertTrue(all(isinstance(pkt, IsolatedReviewPacket) for _, pkt in seen_packets))
        self.assertFalse(hasattr(seen_packets[0][1], 'description'))

        # User rejects MINIMALISM as noisy on refactor tasks and wants CODE_FACT instead.
        ref_task = TaskItem('ref-1', 'Refactor helper pipeline', tags=('refactor',))
        before = brain.decide(ref_task, update_state=False)
        for _ in range(3):
            arena.evolution.reflect_and_evolve(
                [
                    (
                        ref_task,
                        ObjectiveOutcome(
                            task_id='ref-1',
                            actual_priority=Priority.P1,
                            preferred_topology=CollabTopology.CRITIC_GATED,
                            accepted_lenses=(ReviewLens.CODE_FACT,),
                            rejected_lenses=(ReviewLens.MINIMALISM,),
                        ),
                    )
                ],
                reason='lens_preference_shift',
            )
        after = brain.decide(ref_task, update_state=False)
        self.assertGreater(after.lens_probs['code_fact'], before.lens_probs['code_fact'])
        self.assertLess(after.lens_probs['minimalism'], before.lens_probs['minimalism'])
        self.assertIn(ReviewLens.CODE_FACT, after.selected_lenses)
        self.assertNotIn(ReviewLens.MINIMALISM, after.selected_lenses)


if __name__ == '__main__':
    unittest.main()
