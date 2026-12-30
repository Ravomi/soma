import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from benchmark_topk_read import TopKMemoryReader, generate_batch


class TestTopKRead(unittest.TestCase):
    def test_topk_does_not_use_ground_truth(self):
        torch.manual_seed(0)
        model = TopKMemoryReader(dim=16).eval()
        gen = torch.Generator().manual_seed(1)
        keys, vals, q_key, _, _ = generate_batch(8, 8, gen)
        with torch.no_grad():
            logits1, idx1 = model(keys, vals, q_key, k=2)
            # Permute values completely (target value changes) — top-k indices must stay identical!
            vals_perm = (vals + 1) % 4
            _, idx2 = model(keys, vals_perm, q_key, k=2)
        self.assertEqual(idx1.shape, (8, 2))
        self.assertTrue(torch.equal(idx1, idx2))
        self.assertEqual(logits1.shape, (8, 4))

    def test_unseen_scale_unique_keys(self):
        gen = torch.Generator().manual_seed(5)
        keys, vals, q_key, target_idx, target_val = generate_batch(16, 16, gen)
        for b in range(16):
            self.assertEqual(keys[b].unique().numel(), 16)
            self.assertEqual(q_key[b].item(), keys[b, target_idx[b]].item())
            self.assertEqual(target_val[b].item(), vals[b, target_idx[b]].item())

    def test_full_matches_topk_when_k_equals_n(self):
        torch.manual_seed(3)
        model = TopKMemoryReader(dim=16).eval()
        gen = torch.Generator().manual_seed(9)
        keys, vals, q_key, _, _ = generate_batch(4, 8, gen)
        with torch.no_grad():
            l_full, idx_full = model(keys, vals, q_key, k=None)
            l_all, idx_all = model(keys, vals, q_key, k=8)
        self.assertIsNone(idx_full)
        self.assertIsNone(idx_all)
        self.assertTrue(torch.allclose(l_full, l_all, atol=1e-6))

    def test_cli_smoke(self):
        res = subprocess.run(
            [
                sys.executable,
                '-B',
                str(Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_topk_read.py'),
                '--seeds',
                '42',
                '--ks',
                '2',
                '--smoke',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        json_lines = [line for line in res.stdout.splitlines() if line.startswith('{')]
        self.assertEqual(len(json_lines), 8)  # 2 train * 2 eval * 2 scales
        for line in json_lines:
            row = json.loads(line)
            self.assertEqual(row['scoring_cost'], row['eval_records'])
            for key in ('accuracy', 'target_in_topk', 'acc_given_hit', 'read_count', 'params'):
                self.assertIn(key, row)


if __name__ == '__main__':
    unittest.main()
