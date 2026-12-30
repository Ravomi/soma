import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from benchmark_core_decay import (
    ALL_MODES,
    build_model,
    count_params,
    find_matched_static_width,
)


class TestBenchmarkCoreDecay(unittest.TestCase):
    def test_static_matched_closely_matches_dynamic_params(self):
        width, layers = 24, 2
        dyn = build_model('dynamic', seed=0, width=width, layers=layers)
        static = build_model('static', seed=0, width=width, layers=layers)
        matched = build_model('static_matched', seed=0, width=width, layers=layers)

        dyn_params = count_params(dyn)
        static_params = count_params(static)
        matched_params = count_params(matched)

        self.assertGreater(dyn_params, static_params)
        self.assertGreater(matched.width, width)
        self.assertLess(abs(matched_params - dyn_params), abs(static_params - dyn_params))

        # Verify no adjacent static width is strictly closer.
        self.assertEqual(find_matched_static_width(dyn_params, layers), matched.width)
        for delta in (-1, 1):
            neighbor = matched.width + delta
            if neighbor < 1:
                continue
            neighbor_model = build_model('static', seed=0, width=neighbor, layers=layers)
            self.assertLessEqual(
                abs(matched_params - dyn_params),
                abs(count_params(neighbor_model) - dyn_params),
            )

    def test_multi_collab_vs_multi_iso(self):
        collab = build_model('multi_collab', seed=7, width=12, layers=1, bus_width=16).eval()
        iso = build_model('multi_iso', seed=7, width=12, layers=1, bus_width=16).eval()

        self.assertEqual(count_params(collab), count_params(iso))
        self.assertEqual(collab.bus_bytes_per_step, 2)
        self.assertEqual(iso.bus_bytes_per_step, 0)
        self.assertEqual(collab.state_bytes(element_bytes=4), iso.state_bytes(element_bytes=4))

        tokens = torch.tensor([[0, 2, 8, 4, 6, 9, 5, 7]])
        logits_collab, _, _ = collab(tokens)
        logits_iso, _, _ = iso(tokens)

        self.assertEqual(logits_collab.shape, (1, 8, 10))
        self.assertEqual(logits_iso.shape, (1, 8, 10))
        self.assertGreater((logits_collab - logits_iso).abs().max().item(), 0.0)

        # Ensure both paths support backward pass.
        for model in (collab.train(), iso.train()):
            model.zero_grad(set_to_none=True)
            logits, _, _ = model(tokens)
            logits.pow(2).mean().backward()
            self.assertIsNotNone(model.embedding.weight.grad)

    def test_cli_smoke_outputs_valid_jsonl(self):
        script = Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_core_decay.py'
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / 'smoke.jsonl'
            cmd = [
                sys.executable,
                '-B',
                str(script),
                '--modes',
                *ALL_MODES,
                '--seeds',
                '42',
                '--width',
                '12',
                '--layers',
                '1',
                '--bus-width',
                '16',
                '--lag',
                '32',
                '--update-span',
                '64',
                '--smoke',
                '--out',
                str(out_path),
            ]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(proc.stdout.strip(), '')

            lines = out_path.read_text(encoding='utf-8').strip().splitlines()
            self.assertEqual(len(lines), len(ALL_MODES))

            by_mode = {}
            for line in lines:
                rec = json.loads(line)
                by_mode[rec['mode']] = rec
                for key in (
                    'mode',
                    'seed',
                    'width',
                    'layers',
                    'params',
                    'state_bytes',
                    'train_steps',
                    'cross_entropy',
                    'natural_accuracy',
                    'pair_scores',
                ):
                    self.assertIn(key, rec)
                self.assertEqual(set(rec['natural_accuracy'].keys()), {'1-4', '5-12', '13+'})
                self.assertEqual(set(rec['pair_scores'].keys()), {'4', '16', '32', '64'})
                for age_scores in rec['pair_scores'].values():
                    self.assertEqual(set(age_scores.keys()), {'single', 'both'})
                self.assertGreater(rec['train_steps'], 0)
                self.assertGreater(rec['params'], 0)
                self.assertGreater(rec['state_bytes'], 0)

            self.assertEqual(set(by_mode.keys()), set(ALL_MODES))
            self.assertNotIn('bus_bytes_per_step', by_mode['static'])
            self.assertEqual(by_mode['multi_collab']['bus_bytes_per_step'], 2)
            self.assertEqual(by_mode['multi_iso']['bus_bytes_per_step'], 0)
            self.assertEqual(
                by_mode['multi_collab']['params'],
                by_mode['multi_iso']['params'],
            )


if __name__ == '__main__':
    unittest.main()
