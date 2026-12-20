import unittest
from types import SimpleNamespace

import torch

from benchmark_single_key import diagnose_mode, make_fixed_distance_batch


class TestSingleKeyDiagnostic(unittest.TestCase):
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
