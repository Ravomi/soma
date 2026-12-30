import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from benchmark_surprise_vs_useful import (
    IDX_M0,
    IDX_M1,
    MODES,
    T_CH0,
    T_MARKER_EARLY,
    T_MARKER_LATE,
    SurpriseUsefulModel,
    generate_balanced_test,
    generate_batch,
)


class TestSurpriseVsUseful(unittest.TestCase):
    def test_balanced_matrix_and_marker_swap_invariance(self):
        x, y, markers, s0, s1 = generate_balanced_test(pairs_per_cell=4, seed=9)
        self.assertEqual(x.size(0), 32)
        useful_s = torch.where(markers == 0, s0, s1)
        useless_s = torch.where(markers == 0, s1, s0)

        for u_s in (0, 1):
            for ul_s in (0, 1):
                count = int(((useful_s == u_s) & (useless_s == ul_s)).sum())
                self.assertEqual(count, 8)

        # Each adjacent pair shares identical event symbols/surprise and only swaps marker.
        for i in range(0, 32, 2):
            self.assertEqual(markers[i].item(), 0)
            self.assertEqual(markers[i + 1].item(), 1)
            self.assertTrue(torch.equal(x[i, 1:], x[i + 1, 1:]))
            self.assertEqual(x[i, T_MARKER_EARLY, IDX_M0].item(), 1.0)
            self.assertEqual(x[i + 1, T_MARKER_EARLY, IDX_M1].item(), 1.0)

    def test_late_marker_leak_check_is_zero(self):
        torch.manual_seed(0)
        model = SurpriseUsefulModel(width=16, layers=2).eval()
        x0, _, _, _, _ = generate_batch(8, seed=123, marker_late=True)
        x0[:, T_MARKER_LATE, IDX_M0] = 1.0
        x0[:, T_MARKER_LATE, IDX_M1] = 0.0
        x1 = x0.clone()
        x1[:, T_MARKER_LATE, IDX_M0] = 0.0
        x1[:, T_MARKER_LATE, IDX_M1] = 1.0

        with torch.inference_mode():
            ev0 = model(x0)[2][:, :T_MARKER_LATE, :]
            ev1 = model(x1)[2][:, :T_MARKER_LATE, :]
        self.assertEqual((ev0 - ev1).abs().max().item(), 0.0)

    def test_spike_masking_alters_logits_when_active(self):
        torch.manual_seed(1)
        model = SurpriseUsefulModel(width=16, layers=2).eval()
        x, _, _, _, _ = generate_batch(8, seed=45, surprise_prob=0.5)
        with torch.inference_mode():
            base_logits, _, ev0 = model(x)
            mask_t = torch.full((x.size(0),), T_CH0, dtype=torch.long)
            masked_logits, _, _ = model(x, mask_times=mask_t)
        self.assertGreater(ev0[:, T_CH0, :].sum().item(), 0.0)
        self.assertGreater((base_logits - masked_logits).abs().max().item(), 0.0)

    def test_cli_smoke_outputs_valid_jsonl(self):
        script = Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_surprise_vs_useful.py'
        cmd = [
            sys.executable,
            '-B',
            str(script),
            '--seeds',
            '42',
            '--width',
            '16',
            '--layers',
            '1',
            '--smoke',
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(len(lines), len(MODES))

        for line in lines:
            rec = json.loads(line)
            for key in (
                'mode',
                'seed',
                'overall_acc',
                'cell_acc',
                'spikes_useful',
                'spikes_useless',
                'spikes_common',
                'spikes_surprise',
                'delta_loss_mask_useful',
                'delta_loss_mask_useless',
                'leak_pre_reveal_max_diff',
            ):
                self.assertIn(key, rec)
            self.assertEqual(
                set(rec['cell_acc'].keys()),
                {'common_useful', 'surprise_useful', 'common_useless', 'surprise_useless'},
            )
            self.assertEqual(rec['leak_pre_reveal_max_diff'], 0.0)


if __name__ == '__main__':
    unittest.main()
