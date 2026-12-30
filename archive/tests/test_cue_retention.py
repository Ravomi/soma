import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from benchmark_cue_retention import (
    CueRetentionConfig,
    CueRetentionModel,
    TOK_CUE_HOLD,
    TOK_CUE_NEUTRAL,
    TOK_CUE_RESET,
    generate_paired_streams,
    run_leak_check,
)


class TestCueRetention(unittest.TestCase):
    def test_paired_streams_share_identical_noise(self):
        gen = torch.Generator().manual_seed(7)
        pair = generate_paired_streams(16, distractor_len=10, generator=gen)
        # Same bit and distractor tokens across HOLD / RESET / NEUTRAL
        self.assertTrue(torch.equal(pair['hold_tokens'][:, 0], pair['reset_tokens'][:, 0]))
        self.assertTrue(torch.equal(pair['hold_tokens'][:, 0], pair['neutral_tokens'][:, 0]))
        self.assertTrue(torch.equal(pair['hold_tokens'][:, 2:], pair['reset_tokens'][:, 2:]))
        self.assertTrue(torch.equal(pair['hold_tokens'][:, 2:], pair['neutral_tokens'][:, 2:]))
        # Only position 1 differs
        self.assertTrue(torch.all(pair['hold_tokens'][:, 1] == TOK_CUE_HOLD))
        self.assertTrue(torch.all(pair['reset_tokens'][:, 1] == TOK_CUE_RESET))
        self.assertTrue(torch.all(pair['neutral_tokens'][:, 1] == TOK_CUE_NEUTRAL))

    def test_post_distractor_cue_leak_check_exact_zero(self):
        for dynamic in (False, True):
            torch.manual_seed(11)
            model = CueRetentionModel(
                CueRetentionConfig(width=16, num_hidden_layers=1, dynamic_decay=dynamic)
            ).eval()
            if dynamic:
                with torch.no_grad():
                    model.layers[0].decay_proj.weight.copy_(torch.randn(16, 16) * 0.5)
            diff = run_leak_check(model, distractor_len=12, seed=99)
            self.assertEqual(diff, 0.0)

    def test_cue_gated_decay_starts_identical_to_static(self):
        torch.manual_seed(3)
        m_static = CueRetentionModel(CueRetentionConfig(width=12, dynamic_decay=False)).eval()
        m_dyn = CueRetentionModel(CueRetentionConfig(width=12, dynamic_decay=True)).eval()
        # Copy shared weights; decay_proj is zero-initialized
        sd = m_static.state_dict()
        m_dyn.load_state_dict(sd, strict=False)
        gen = torch.Generator().manual_seed(5)
        pair = generate_paired_streams(4, distractor_len=6, generator=gen)
        with torch.no_grad():
            l_s = m_static(pair['hold_tokens'])
            l_d = m_dyn(pair['hold_tokens'])
        self.assertTrue(torch.allclose(l_s, l_d, atol=1e-6))

    def test_cli_smoke(self):
        res = subprocess.run(
            [
                sys.executable,
                '-B',
                str(Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_cue_retention.py'),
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
        self.assertEqual({r['mode'] for r in rows}, {'static_decay', 'cue_gated_decay'})
        for r in rows:
            self.assertEqual(r['leak_check_max_diff'], 0.0)
            for key in (
                'hold_acc',
                'reset_acc',
                'overall_acc',
                'probe_acc_hold_end',
                'probe_acc_reset_end',
                'probe_acc_neutral_end',
                'probe_gap_hold_minus_reset',
                'mean_decay_hold',
                'mean_decay_reset',
            ):
                self.assertIn(key, r)


if __name__ == '__main__':
    unittest.main()
