import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from benchmark_interest import (
    ALL_MODES,
    IDX_GAP,
    PHASE_DRIFT,
    PHASE_REVISIT,
    PHASE_STABLE,
    build_neural,
    count_params,
    eval_heuristic,
    find_matched_gru_hidden,
    generate_sessions,
    majority_shortcut_acc,
    split_seed,
)


class TestBenchmarkInterest(unittest.TestCase):
    def test_deterministic_and_isolated_session_splits(self):
        x1, y1, p1, ids_train_a = generate_sessions(
            8, 48, seed=split_seed(42, 'train', 0), return_ids=True
        )
        x2, y2, p2, ids_train_b = generate_sessions(
            8, 48, seed=split_seed(42, 'train', 0), return_ids=True
        )
        self.assertTrue(torch.equal(x1, x2))
        self.assertTrue(torch.equal(y1, y2))
        self.assertTrue(torch.equal(p1, p2))
        self.assertEqual(ids_train_a, ids_train_b)

        _, _, _, ids_val = generate_sessions(
            8, 48, seed=split_seed(42, 'val'), return_ids=True
        )
        _, _, _, ids_test = generate_sessions(
            8, 48, seed=split_seed(42, 'test'), return_ids=True
        )
        self.assertTrue(set(ids_train_a).isdisjoint(ids_val))
        self.assertTrue(set(ids_train_a).isdisjoint(ids_test))
        self.assertTrue(set(ids_val).isdisjoint(ids_test))

    def test_label_correctness_and_heuristic_separation(self):
        x, y, phases = generate_sessions(64, 64, seed=split_seed(7, 'test'))

        self.assertGreater(int((phases == PHASE_STABLE).sum()), 0)
        self.assertGreater(int((phases == PHASE_DRIFT).sum()), 0)
        self.assertGreater(int((phases == PHASE_REVISIT).sum()), 0)
        self.assertGreater(int((x[:, :, IDX_GAP] > 0.5).sum()), 0)

        recency, recency_bytes, _ = eval_heuristic('recency_profile', x, y, phases)
        self.assertEqual(recency['stable_acc'], 100.0)
        self.assertEqual(recency['drift_acc'], 100.0)
        self.assertEqual(recency['revisit_acc'], 100.0)
        self.assertEqual(recency['overall_acc'], 100.0)
        self.assertEqual(recency_bytes, 1)

        static, static_bytes, _ = eval_heuristic('static_profile', x, y, phases)
        self.assertEqual(static['stable_acc'], 100.0)
        self.assertLess(static['drift_acc'], 60.0)
        self.assertGreater(static_bytes, recency_bytes)

        maj = majority_shortcut_acc(y)
        self.assertLess(maj, 60.0)

    def test_gru_parameter_matching(self):
        width, layers = 32, 2
        soma = build_neural('soma_static', seed=0, width=width, layers=layers)
        gru = build_neural('gru_matched', seed=0, width=width, layers=layers)

        soma_params = count_params(soma)
        gru_params = count_params(gru)
        self.assertEqual(find_matched_gru_hidden(soma_params, layers), gru.width)

        # Ensure no adjacent GRU hidden size is strictly closer.
        diff = abs(gru_params - soma_params)
        for delta in (-1, 1):
            neighbor = gru.width + delta
            if neighbor < 1:
                continue
            from benchmark_interest import GRUMatchedInterestModel

            n_params = count_params(GRUMatchedInterestModel(neighbor, layers))
            self.assertLessEqual(diff, abs(n_params - soma_params))

    def test_cli_smoke_outputs_valid_jsonl(self):
        script = Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_interest.py'
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / 'interest_smoke.jsonl'
            cmd = [
                sys.executable,
                '-B',
                str(script),
                '--modes',
                *ALL_MODES,
                '--seeds',
                '42',
                '--width',
                '16',
                '--layers',
                '1',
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
                    'params',
                    'state_bytes_fp16',
                    'step_ms',
                    'stable_acc',
                    'drift_acc',
                    'revisit_acc',
                    'overall_acc',
                ):
                    self.assertIn(key, rec)
                self.assertGreaterEqual(rec['step_ms'], 0.0)

            self.assertEqual(set(by_mode.keys()), set(ALL_MODES))
            self.assertEqual(by_mode['recency_profile']['overall_acc'], 100.0)
            self.assertEqual(by_mode['static_profile']['params'], 0)
            self.assertGreater(by_mode['soma_static']['params'], 0)
            self.assertGreater(by_mode['gru_matched']['params'], 0)


if __name__ == '__main__':
    unittest.main()
