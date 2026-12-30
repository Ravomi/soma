import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from benchmark_dt_decay import (
    DtDecayClassifier,
    DtDecayConfig,
    generate_irregular_recall_batch,
    measure_silent_jump_invariance,
)


class TestDtDecay(unittest.TestCase):
    def test_silent_jump_invariance(self):
        dt_diff = measure_silent_jump_invariance(
            width=16, use_dt_decay=True, jump_total=8.0, num_substeps=8, seed=42
        )
        step_diff = measure_silent_jump_invariance(
            width=16, use_dt_decay=False, jump_total=8.0, num_substeps=8, seed=42
        )
        self.assertLess(dt_diff, 1e-6)
        self.assertGreater(step_diff, 1e-1)

    def test_dt_decay_unit_step_matches_step_decay(self):
        torch.manual_seed(0)
        cfg_step = DtDecayConfig(width=12, num_hidden_layers=1, use_dt_decay=False)
        cfg_dt = DtDecayConfig(width=12, num_hidden_layers=1, use_dt_decay=True)
        m_step = DtDecayClassifier(cfg_step).eval()
        m_dt = DtDecayClassifier(cfg_dt).eval()
        m_dt.load_state_dict(m_step.state_dict())

        x = torch.randn(2, 6, 4)
        dt_ones = torch.ones(2, 6)
        with torch.no_grad():
            y_step, _ = m_step(x, dt_ones)
            y_dt, _ = m_dt(x, dt_ones)
        self.assertTrue(torch.allclose(y_step, y_dt, atol=1e-6))
        self.assertEqual(m_step.state_bytes(4), m_dt.state_bytes(4))

    def test_irregular_recall_batch_sums_and_labels(self):
        gen = torch.Generator().manual_seed(123)
        x, dt, q_pos, targets, is_expired = generate_irregular_recall_batch(
            32, max_substeps=8, cutoff=5.0, generator=gen
        )
        for b in range(32):
            total_t = dt[b].sum().item()
            self.assertEqual(x[b, 0, :2].sum().item(), 1.0)
            self.assertEqual(x[b, q_pos[b], 3].item(), 1.0)
            if is_expired[b]:
                self.assertGreater(total_t, 5.0)
                self.assertEqual(targets[b].item(), 2)
            else:
                self.assertLessEqual(total_t, 5.0)
                bit = int(x[b, 0, :2].argmax().item())
                self.assertEqual(targets[b].item(), bit)

    def test_cli_smoke(self):
        res = subprocess.run(
            [
                sys.executable,
                '-B',
                str(Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_dt_decay.py'),
                '--seeds',
                '42',
                '--smoke',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        rows = [json.loads(line) for line in lines]
        self.assertEqual({r['mode'] for r in rows}, {'step_decay', 'dt_decay'})
        for r in rows:
            for key in (
                'params',
                'state_bytes_fp32',
                'invariance_linf',
                'accuracy',
                'fresh_acc',
                'expired_acc',
                'subdivision_flip_rate',
            ):
                self.assertIn(key, r)


if __name__ == '__main__':
    unittest.main()
