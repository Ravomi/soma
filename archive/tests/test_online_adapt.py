import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

import torch

from benchmark_interest import SomaStaticInterestModel
from benchmark_online_adapt import (
    ALL_MODES,
    eval_online_nlms,
    find_state_matched_soma_width,
    generate_sessions_with_dt,
)


class TestOnlineAdapt(unittest.TestCase):
    def test_zero_autograd_and_frozen_weights(self):
        model = SomaStaticInterestModel(width=16, layers=2)
        model.eval().requires_grad_(False)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        x, y, p, dt = generate_sessions_with_dt(8, 32, seed=101)
        res = eval_online_nlms(model, x, y, p, dt, use_dt_decay=True, online_lr=0.5)
        self.assertGreater(res['feedback_updates'], 0)
        self.assertEqual(
            res['total_sram_fp16'],
            res['state_bytes_fp16'] + res['plastic_bytes_fp16'],
        )
        self.assertEqual(res['plastic_bytes_fp16'], 2 * 16 * 2)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v), k)

    def test_causal_no_label_leak_at_same_step(self):
        # Verify flipping the label at query step t does NOT affect prediction at step t,
        # only future steps (if online_lr > 0).
        model = SomaStaticInterestModel(width=16, layers=1)
        model.eval().requires_grad_(False)
        x, y, p, dt = generate_sessions_with_dt(4, 32, seed=7)
        q_steps = (y[0] != -100).nonzero(as_tuple=True)[0]
        self.assertGreater(len(q_steps), 1)
        t_first = int(q_steps[0].item())

        y_flip = y.clone()
        y_flip[0, t_first] = 1 - y_flip[0, t_first]

        # At t_first, prediction is identical even though label flipped:
        # verify by zeroing all labels after t_first so overall_acc only measures t_first.
        y_only = torch.full_like(y, -100)
        y_only[0, t_first] = y[0, t_first]
        y_only_flip = torch.full_like(y, -100)
        y_only_flip[0, t_first] = y_flip[0, t_first]

        r1 = eval_online_nlms(model, x, y_only, p, dt, use_dt_decay=True, online_lr=1.0)
        r2 = eval_online_nlms(model, x, y_only_flip, p, dt, use_dt_decay=True, online_lr=1.0)
        # If the model used y[0, t_first] to predict t_first, both would match their own label.
        # Strictly causal prediction matches exactly one of the two complementary binary labels.
        self.assertAlmostEqual(r1['overall_acc'] + r2['overall_acc'], 100.0, places=5)

    def test_session_isolation(self):
        model = SomaStaticInterestModel(width=16, layers=1)
        model.eval().requires_grad_(False)
        x, y, p, dt = generate_sessions_with_dt(4, 32, seed=13)
        r_full = eval_online_nlms(model, x, y, p, dt, use_dt_decay=True, online_lr=0.5)

        x2, y2, dt2 = x.clone(), y.clone(), dt.clone()
        x2[1:] = x2[1:] * 5.0
        y2[1:] = torch.where(y2[1:] != -100, 1 - y2[1:], y2[1:])
        p_single = torch.zeros_like(p)
        p_single[0] = p[0]
        r_row0_a = eval_online_nlms(model, x, y, p_single, dt, use_dt_decay=True, online_lr=0.5)
        r_row0_b = eval_online_nlms(model, x2, y2, p_single, dt2, use_dt_decay=True, online_lr=0.5)
        self.assertEqual(r_row0_a['stable_acc'], r_row0_b['stable_acc'])
        self.assertEqual(r_row0_a['drift_acc'], r_row0_b['drift_acc'])
        self.assertEqual(r_row0_a['revisit_acc'], r_row0_b['revisit_acc'])
        self.assertGreater(r_full['total_sram_fp16'], 0)

    def test_state_matched_width_covers_plastic_head(self):
        w = find_state_matched_soma_width(base_width=32, layers=2, num_classes=2)
        self.assertGreaterEqual(2 * 2 * w * 2, 2 * 2 * 32 * 2 + 2 * 32 * 2)

    def test_cli_smoke(self):
        script = Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_online_adapt.py'
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'online.jsonl'
            cmd = [
                sys.executable, '-B', str(script),
                '--modes', *ALL_MODES, '--seeds', '42',
                '--width', '16', '--layers', '1', '--smoke', '--out', str(out),
            ]
            subprocess.run(cmd, check=True)
            rows = [json.loads(l) for l in out.read_text().strip().splitlines()]
            self.assertEqual(len(rows), len(ALL_MODES))
            self.assertEqual({r['mode'] for r in rows}, set(ALL_MODES))


if __name__ == '__main__':
    unittest.main()
