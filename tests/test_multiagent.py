import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import torch

import benchmark_multiagent as bm


class TestMultiAgentBenchmark(unittest.TestCase):
    def test_parameter_matching_close_to_multi(self):
        for bus_width in (16, 32, 64):
            multi = bm.MultiAgentInterestModel(
                width=24,
                num_hidden_layers=1,
                bus_width=bus_width,
                collaborative=True,
            )
            target = bm.count_params(multi)
            matched_w = bm.find_matched_mono_width(target, num_hidden_layers=1)
            mono = bm.MonoInterestModel(matched_w, num_hidden_layers=1)
            mono_params = bm.count_params(mono)
            rel_diff = abs(mono_params - target) / target
            self.assertLess(
                rel_diff,
                0.08,
                f'bus_width={bus_width}: mono={mono_params} vs multi={target}',
            )

    def test_zero_bus_isolation(self):
        torch.manual_seed(7)
        model = bm.MultiAgentInterestModel(
            width=16,
            num_hidden_layers=1,
            bus_width=32,
            collaborative=False,
        ).eval()
        self.assertEqual(model.bus_bytes_per_step, 0)

        x0 = torch.randn(2, 10, 16)
        x1_a = torch.randn(2, 10, 16)
        x1_b = torch.randn(2, 10, 16) * 10.0

        iso_a, _, _, _ = model.multi([x0, x1_a], collaborative=False)
        iso_b, _, _, _ = model.multi([x0, x1_b], collaborative=False)
        self.assertTrue(torch.equal(iso_a[0], iso_b[0]))

        collab_a, _, _, _ = model.multi([x0, x1_a], collaborative=True)
        collab_b, _, _, _ = model.multi([x0, x1_b], collaborative=True)
        self.assertGreater((collab_a[0] - collab_b[0]).abs().max().item(), 0.0)

    def test_stream_has_stable_and_drift_queries(self):
        x, targets, stable_mask, drift_mask = bm.generate_interest_batch(
            batch=16,
            seq_len=64,
            seed=42,
        )
        self.assertEqual(x.shape, (16, 64, bm.INPUT_DIM))
        self.assertEqual(targets.shape, (16, 64))
        self.assertGreater(int(stable_mask.sum().item()), 0)
        self.assertGreater(int(drift_mask.sum().item()), 0)
        self.assertFalse((stable_mask & drift_mask).any())
        query_mask = stable_mask | drift_mask
        self.assertTrue((targets[query_mask] >= 0).all())
        self.assertTrue((targets[query_mask] < bm.NUM_VALUES).all())
        self.assertTrue((targets[~query_mask] == -100).all())

    def test_cli_smoke_produces_valid_jsonl(self):
        required_keys = {
            'mode',
            'seed',
            'bus_width',
            'params',
            'state_bytes_fp16',
            'bus_bytes_per_step',
            'mean_spike_rate',
            'train_steps',
            'test_loss',
            'overall_acc',
            'stable_acc',
            'drift_acc',
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'multiagent.jsonl'
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bm.main([
                    '--seeds', '0',
                    '--width', '16',
                    '--layers', '1',
                    '--bus-widths', '16', '32',
                    '--smoke',
                    '--out', str(out_path),
                ])
            self.assertEqual(rc, 0)
            stdout_lines = [ln for ln in buf.getvalue().strip().splitlines() if ln]
            file_lines = [ln for ln in out_path.read_text(encoding='utf-8').strip().splitlines() if ln]
            self.assertEqual(stdout_lines, file_lines)
            # 1 seed * 2 bus_widths * 3 modes = 6 lines
            self.assertEqual(len(file_lines), 6)

            for line in file_lines:
                row = json.loads(line)
                self.assertTrue(required_keys.issubset(row.keys()))
                self.assertEqual(row['train_steps'], 2)
                self.assertIn(row['mode'], bm.ALL_MODES)
                if row['mode'] in ('mono', 'multi_iso'):
                    self.assertEqual(row['bus_bytes_per_step'], 0)
                else:
                    self.assertGreater(row['bus_bytes_per_step'], 0)
                self.assertGreaterEqual(row['overall_acc'], 0.0)
                self.assertLessEqual(row['overall_acc'], 1.0)
                self.assertGreaterEqual(row['stable_acc'], 0.0)
                self.assertLessEqual(row['stable_acc'], 1.0)
                self.assertGreaterEqual(row['drift_acc'], 0.0)
                self.assertLessEqual(row['drift_acc'], 1.0)


if __name__ == '__main__':
    unittest.main()
