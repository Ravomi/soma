import unittest
from types import SimpleNamespace

import torch

from benchmark_single_key import diagnose_mode, make_episodes, make_fixed_distance_batch


class TestSingleKeyDiagnostic(unittest.TestCase):
    def test_training_overwrite_covers_eval_at_every_distance(self):
        for d in (1, 2, 4, 8, 16, 32, 64):
            with self.subTest(distance=d):
                rows, distances = make_episodes(128, d, 42, min_dist=d, overwrite=True)
                self.assertEqual(distances, [d] * len(rows))
                seen = set()
                for row in rows:
                    gap = len(row) - d - 2
                    self.assertIn(gap, (1, 2))
                    first, last = row[0], row[gap]
                    self.assertEqual(row, [first] + [2] * (gap - 1) + [last]
                                     + [2] * (d - 1) + [3, 4 + last])
                    seen.add((gap, first, last))
                self.assertEqual(seen, {(g, a, b) for g in (1, 2)
                                        for a in (0, 1) for b in (0, 1)})

    def test_fixed_distance_shapes(self):
        rows, bits = make_fixed_distance_batch(8, 16, seed=123, overwrite_opposite=False)
        self.assertEqual(rows.shape, (16, 10))
        self.assertTrue(torch.equal(rows[:, 0], bits))
        self.assertTrue(torch.equal(rows[:, -1], bits + 4))

        rows_ov, bits_ov = make_fixed_distance_batch(8, 16, seed=123, overwrite_opposite=True)
        self.assertEqual(rows_ov.shape, (16, 12))
        self.assertTrue(torch.equal(rows_ov[:, 0], 1 - bits_ov))
        self.assertTrue(torch.equal(rows_ov[:, 2], bits_ov))

    def test_diagnose_mode_cpu_smoke(self):
        args = SimpleNamespace(
            width=16,
            layers=1,
            steps=3,
            batch=8,
            eval_count=24,
            distances=[1, 4],
            lr=3e-3,
            overwrite=False,
            hard_sigmoid=True,
            voltage_clamp=4.0,
        )
        res = diagnose_mode(args, 'static', seed=42, device=torch.device('cpu'))
        self.assertEqual(res['mode'], 'static')
        self.assertEqual(len(res['results']), 2)
        for item in res['results']:
            self.assertIn('backbone_acc', item)
            self.assertIn('l0_voltage_probe_acc', item)
            self.assertIn('l0_spike_probe_acc', item)
            self.assertIn('readout_gap', item)


if __name__ == '__main__':
    unittest.main()
