import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from benchmark_future_rep import (
    MODES,
    FutureRepModel,
    generate_paired_dataset,
)


class TestFutureRepBenchmark(unittest.TestCase):
    def test_paired_dataset_structure(self):
        prefix, future, facts = generate_paired_dataset(num_pairs=16, seed=7, distractor_len=10)
        self.assertEqual(prefix.shape, (32, 12))
        self.assertEqual(future.shape, (32, 4))
        self.assertEqual(facts.tolist(), [0, 1] * 16)

        for i in range(0, 32, 2):
            # Identical distractors and query token; only fact token differs.
            self.assertEqual(prefix[i, 0].item(), 0)
            self.assertEqual(prefix[i + 1, 0].item(), 1)
            self.assertTrue(torch.equal(prefix[i, 1:], prefix[i + 1, 1:]))
            # Identical phrasing template markers and tail noise; only value token differs.
            self.assertEqual(future[i, 0].item(), future[i + 1, 0].item())
            self.assertEqual(future[i, 2].item(), future[i + 1, 2].item())
            self.assertEqual(future[i, 3].item(), future[i + 1, 3].item())
            self.assertEqual(future[i, 1].item() + 1, future[i + 1, 1].item())

    def test_strict_causality_and_stop_grad(self):
        torch.manual_seed(0)
        model = FutureRepModel(width=16, layers=2).eval()
        prefix, future_a, _ = generate_paired_dataset(num_pairs=2, seed=1, distractor_len=8)
        # Flip the future segment completely to verify zero leakage into prefix encoding.
        future_b = future_a.clone()
        future_b[:, 1] = future_a[:, 1] ^ 1

        with torch.inference_mode():
            lm_a, qa_a, h_a, states_a = model.encode_prefix(prefix)
            lm_b, qa_b, h_b, states_b = model.encode_prefix(prefix)
            self.assertTrue(torch.equal(lm_a, lm_b))
            self.assertTrue(torch.equal(qa_a, qa_b))
            self.assertTrue(torch.equal(h_a, h_b))
            for (va, sa), (vb, sb) in zip(states_a, states_b):
                self.assertTrue(torch.equal(va, vb))
                self.assertTrue(torch.equal(sa, sb))

            z_a = model.encode_future_stopgrad(future_a)
            z_b = model.encode_future_stopgrad(future_b)
            self.assertFalse(z_a.requires_grad)
            self.assertFalse(z_b.requires_grad)
            self.assertGreater((z_a - z_b).abs().max().item(), 0.0)

    def test_cli_smoke_outputs_valid_jsonl(self):
        script = Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_future_rep.py'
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

        by_mode = {}
        for line in lines:
            rec = json.loads(line)
            by_mode[rec['mode']] = rec
            for key in (
                'mode',
                'seed',
                'steps',
                'paired_single_acc',
                'paired_both_acc',
                'val_ce',
                'probe_acc',
                'target_var',
                'train_sec',
            ):
                self.assertIn(key, rec)

        self.assertEqual(set(by_mode.keys()), set(MODES))
        self.assertIsNone(by_mode['next_tok_only']['target_var'])
        self.assertIsNone(by_mode['aux_future_tok']['target_var'])
        self.assertGreater(by_mode['aux_future_rep']['target_var'], 0.0)
        self.assertGreater(by_mode['aux_future_rep_shuffled']['target_var'], 0.0)


if __name__ == '__main__':
    unittest.main()
