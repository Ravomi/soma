"""Tests for SomaDecisionBrain, continuous-time dt decay, and HardConstitution."""
import unittest

import torch

from soma.constitution import HardConstitution
from soma.core import SomaCore, SomaCoreConfig
from soma.decision import SomaDecisionBrain, SomaDecisionConfig
from soma.schema import CollabTopology, Priority, TaskItem, TaskType


class TestDecisionBrain(unittest.TestCase):
    def test_core_continuous_time_dt_matches_stepwise_and_decays(self):
        torch.manual_seed(7)
        core = SomaCore(SomaCoreConfig(width=16, num_hidden_layers=2, dt_ref=1.0)).eval()
        x = torch.randn(2, 5, 16)
        dt = torch.tensor([[0.5, 1.0, 4.0, 0.25, 2.0], [1.0, 2.0, 0.5, 1.5, 3.0]])
        full_out, _, _ = core(x, dt=dt)

        state = None
        outs = []
        for t in range(x.size(1)):
            o, state, _ = core(x[:, t:t + 1], state=state, dt=dt[:, t:t + 1])
            outs.append(o)
        self.assertTrue(torch.allclose(full_out, torch.cat(outs, dim=1), atol=1e-5))

        # Larger elapsed time dt must decay voltage more strongly when current is zero.
        _, s_init, _ = core(torch.ones(1, 1, 16), state=None, dt=1.0)
        _, s_short, _ = core(torch.zeros(1, 1, 16), state=s_init, dt=0.1)
        _, s_long, _ = core(torch.zeros(1, 1, 16), state=s_init, dt=20.0)
        self.assertGreater(
            s_short[0][0].abs().mean().item(),
            s_long[0][0].abs().mean().item(),
        )

    def test_classification_and_p0_to_p3_prioritization(self):
        torch.manual_seed(0)
        brain = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
        constitution = HardConstitution()

        tasks = [
            TaskItem('t-doc', 'Fix minor typo in README docs', tags=('docs', 'minor')),
            TaskItem(
                't-p0',
                'Urgent P0 hotfix: prod auth token crash',
                touches_prod=True,
                touches_auth_or_data=True,
                has_tests=False,
                user_urgency=1.0,
            ),
            TaskItem('t-feat', 'Implement streaming cache feature', tags=('feature',)),
            TaskItem('t-res', 'Benchmark new routing hypothesis paper', tags=('research',)),
        ]
        ranked = brain.prioritize(tasks, constitution=constitution)
        self.assertEqual(ranked[0].task_id, 't-p0')
        self.assertEqual(ranked[0].priority, Priority.P0)
        self.assertEqual(ranked[0].topology, CollabTopology.CRITIC_GATED)
        self.assertEqual(ranked[-1].task_id, 't-doc')
        self.assertEqual(ranked[-1].task_type, TaskType.DOCS)

        by_id = {d.task_id: d for d in ranked}
        self.assertEqual(by_id['t-res'].task_type, TaskType.RESEARCH)
        self.assertEqual(by_id['t-feat'].task_type, TaskType.FEATURE)

    def test_hard_constitution_cannot_be_overridden_by_adapter_weights(self):
        torch.manual_seed(1)
        brain = SomaDecisionBrain(SomaDecisionConfig(width=32, num_hidden_layers=2))
        constitution = HardConstitution()

        # Even if fast weights aggressively push toward P3 + SINGLE_FAST, red lines hold.
        with torch.no_grad():
            brain.fast_adapter.fast_priority.bias.copy_(torch.tensor([-50.0, -50.0, -50.0, 50.0]))
            brain.fast_adapter.fast_topology.bias.copy_(torch.tensor([50.0, -50.0, -50.0, -50.0]))

        push_task = TaskItem(
            't-push',
            'Auto push branch after commit',
            command_preview='git push origin main --force',
        )
        decision = brain.decide(push_task, constitution=constitution)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.priority, Priority.P0)
        self.assertTrue(any(v.rule_id == 'NO_UNAPPROVED_PUSH' for v in decision.constitution_flags))

        prod_task = TaskItem(
            't-prod',
            'Tweak billing schema migration',
            touches_prod=True,
        )
        prod_decision = brain.decide(prod_task, constitution=constitution)
        self.assertFalse(prod_decision.blocked)
        self.assertLessEqual(prod_decision.priority, Priority.P1)
        self.assertNotEqual(prod_decision.topology, CollabTopology.SINGLE_FAST)

    def test_slow_fast_parameter_disjoint_and_compact_adapter_budget(self):
        brain = SomaDecisionBrain(SomaDecisionConfig(width=64, num_hidden_layers=2, adapter_rank=8))
        slow_ids = {id(p) for p in brain.slow_parameters()}
        fast_ids = {id(p) for p in brain.fast_parameters()}
        self.assertTrue(slow_ids.isdisjoint(fast_ids))
        self.assertEqual(len(slow_ids) + len(fast_ids), len(list(brain.parameters())))
        # Fast adapter should stay compact (< 16 KiB FP32).
        self.assertLess(brain.fast_bytes(element_bytes=4), 16 * 1024)
        self.assertEqual(brain.state_bytes(element_bytes=4), 2 * 2 * 64 * 4)


if __name__ == '__main__':
    unittest.main()
