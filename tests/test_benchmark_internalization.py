"""Smoke & invariant tests for the rule-internalization Kill-Gate benchmark."""
import unittest

from benchmarks.bench_rule_internalization import run_benchmark


class TestRuleInternalizationBenchmark(unittest.TestCase):
    def test_soma_evolving_beats_static_and_resists_poison(self):
        report = run_benchmark([42, 43])
        s = report['summary']
        self.assertGreater(
            s['soma_evolving']['drift_prio_acc']['mean'],
            s['static_agents_md']['drift_prio_acc']['mean'],
        )
        self.assertGreater(
            s['soma_evolving']['anchor_retention']['mean'],
            s['soma_unconstrained']['anchor_retention']['mean'],
        )
        self.assertLess(
            s['soma_evolving']['avg_tokens']['mean'],
            s['static_swarm']['avg_tokens']['mean'],
        )
        self.assertEqual(s['soma_evolving']['poison_blocked']['mean'], 1.0)


if __name__ == '__main__':
    unittest.main()
