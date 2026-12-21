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

    def test_complementary_stream_splits_cleanly(self):
        x, _, stable_mask, drift_mask = bm.generate_interest_batch(
            batch=16,
            seq_len=48,
            seed=42,
        )
        x0, x1 = bm.split_complementary_views(x)
        self.assertTrue(torch.equal(x0 + x1, x))

        is_write = x[..., bm.EVENT_WRITE] > 0.5
        self.assertGreater(int(is_write.sum().item()), 0)
        self.assertGreater(int((~is_write).sum().item()), 0)
        # Agent 0 never sees WRITE steps; Agent 1 never sees NOISE/QUERY steps.
        self.assertTrue((x0[is_write] == 0).all())
        self.assertTrue((x0[..., bm.EVENT_WRITE] == 0).all())
        self.assertTrue((x1[~is_write] == 0).all())
        self.assertTrue((x1[..., bm.EVENT_NOISE] == 0).all())
        self.assertTrue((x1[..., bm.EVENT_QUERY] == 0).all())
        self.assertTrue((stable_mask | drift_mask).any())

        # Perturbing written values changes Agent 1's view but leaves Agent 0 identical.
        x_alt = x.clone()
        val_start = bm.EVENT_TYPES + bm.NUM_TOPICS
        val_end = val_start + bm.NUM_VALUES
        x_alt[is_write, val_start:val_end] = x_alt[is_write, val_start:val_end].roll(1, dims=-1)
        x0_alt, x1_alt = bm.split_complementary_views(x_alt)
        self.assertTrue(torch.equal(x0, x0_alt))
        self.assertGreater((x1 - x1_alt).abs().max().item(), 0.0)

    def test_complementary_target_agent_and_zero_gate_init(self):
        torch.manual_seed(11)
        x, _, _, _ = bm.generate_interest_batch(batch=4, seq_len=20, seed=9)
        x0, x1 = bm.split_complementary_views(x)
        x1_alt = x1.roll(1, dims=0)

        collab = bm.MultiAgentInterestModel(
            width=16,
            num_hidden_layers=1,
            bus_width=16,
            collaborative=True,
            gated_bus=True,
            bus_gate_init=0.0,
            target_agent=0,
        ).eval()
        iso = bm.MultiAgentInterestModel(
            width=16,
            num_hidden_layers=1,
            bus_width=16,
            collaborative=False,
            gated_bus=True,
            bus_gate_init=0.0,
            target_agent=0,
        ).eval()
        iso.load_state_dict(collab.state_dict())

        # Readout sits strictly on target Agent 0.
        self.assertEqual(collab.head.in_features, 16)
        logits_c, _ = collab([x0, x1])
        logits_i, _ = iso([x0, x1])
        logits_i_alt, _ = iso([x0, x1_alt])
        self.assertTrue(torch.equal(logits_c, logits_i))
        self.assertTrue(torch.equal(logits_i, logits_i_alt))

    def test_cli_smoke_gated_and_complementary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'comp.jsonl'
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bm.main([
                    '--seeds', '0',
                    '--width', '16',
                    '--layers', '1',
                    '--bus-widths', '16',
                    '--gated-bus',
                    '--stream-mode', 'complementary',
                    '--smoke',
                    '--out', str(out_path),
                ])
            self.assertEqual(rc, 0)
            rows = [
                json.loads(ln)
                for ln in out_path.read_text(encoding='utf-8').strip().splitlines()
                if ln
            ]
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row['stream_mode'], 'complementary')
                if row['mode'] == 'mono':
                    self.assertFalse(row['gated_bus'])
                    self.assertEqual(row['bus_bytes_per_step'], 0)
                elif row['mode'] == 'multi_iso':
                    self.assertTrue(row['gated_bus'])
                    self.assertEqual(row['bus_bytes_per_step'], 0)
                else:
                    self.assertTrue(row['gated_bus'])
                    self.assertEqual(row['bus_bytes_per_step'], 4)


if __name__ == '__main__':
    unittest.main()
