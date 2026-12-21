import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.neurips.e3_readout import (
    CONDITIONS,
    DECISION_AGE,
    DECISION_DIFFS,
    KeyedReadout,
    assert_disjoint_prefixes,
    fit_readout,
    permute_features_across_prefixes,
    summarize,
    summarize_records,
    verify_batch_order_invariance,
)


def _make_record(seed, acc_by_cond, age=64, mode='binary', updates=256, lr=0.003):
    return dict(
        seed=seed,
        mode=mode,
        updates=updates,
        lr=lr,
        metrics={
            str(age): {
                c: dict(accuracy=acc_by_cond[c], both=acc_by_cond[c], margin=0.0, ce=1.0, ranking=0.5)
                for c in CONDITIONS
            }
        },
    )


class E3ReadoutTests(unittest.TestCase):
    def test_readout_signature_ignores_distance_and_labels(self):
        params = list(inspect.signature(KeyedReadout.__call__).parameters)
        self.assertEqual(params, ['self', 'features', 'keys', 'base_logits'])
        score_params = list(inspect.signature(KeyedReadout.score).parameters)
        self.assertEqual(score_params, ['self', 'features', 'keys'])

    def test_zero_weight_reduces_to_bias_only_and_zero_raw_is_key_constant(self):
        torch.manual_seed(0)
        w = torch.randn(2, 6, dtype=torch.float64)
        b = torch.randn(2, dtype=torch.float64)
        c = torch.randn(2, 6, dtype=torch.float64)
        x = torch.randn(16, 6, dtype=torch.float64)
        keys = torch.arange(16) % 2
        base = torch.randn(16, 10, dtype=torch.float64)

        ro_zero_w = KeyedReadout(torch.zeros_like(w), b, c)
        expected = base.clone()
        expected[:, 7] += b[keys]
        expected[:, 6] -= b[keys]
        torch.testing.assert_close(ro_zero_w(x, keys, base), expected)
        torch.testing.assert_close(ro_zero_w(x * 5 + 3, keys, base), expected)
        # Non-answer logits untouched.
        ro = KeyedReadout(w, b, c)
        out = ro(x, keys, base)
        keep = [i for i in range(10) if i not in (6, 7)]
        torch.testing.assert_close(out[:, keep], base[:, keep])
        # Zero raw features produce a constant per-key shift (no within-key feature signal).
        zero_out = ro(torch.zeros_like(x), keys, base)
        delta = zero_out[:, 7] - base[:, 7]
        for k in (0, 1):
            mask = keys == k
            torch.testing.assert_close(delta[mask], torch.full_like(delta[mask], -(c[k] * w[k]).sum() + b[k]))

    def test_batch_order_invariance(self):
        torch.manual_seed(7)
        ro = KeyedReadout(torch.randn(2, 8), torch.randn(2), torch.randn(2, 8))
        x = torch.randn(32, 8)
        keys = torch.arange(32) % 2
        base = torch.randn(32, 10)
        verify_batch_order_invariance(ro, x, keys, base, seed=123)

    def test_synthetic_linear_signal_recovered(self):
        torch.manual_seed(11)
        n_fit, n_cal, n_test, d = 256, 128, 256, 8

        def make_split(n, key_shift=0.0):
            keys = torch.arange(n) % 2
            bits = (torch.arange(n) // 2) % 2
            labels = 6 + bits
            signal = (2 * bits - 1).double()
            x = torch.randn(n, d, dtype=torch.float64) * 0.2
            # Key 0 encodes bit on dim 0, key 1 encodes bit on dim 1 (with opposite sign).
            x[keys == 0, 0] += 2.0 * signal[keys == 0]
            x[keys == 1, 1] -= 2.0 * signal[keys == 1]
            x += key_shift
            base = torch.randn(n, 10, dtype=torch.float64) * 0.1
            return x, keys, base, labels

        fx, fk, fz, fy = make_split(n_fit)
        cx, ck, cz, cy = make_split(n_cal)
        tx, tk, tz, ty = make_split(n_test)

        ro, pen, _, _, _ = fit_readout(fx, fk, fz, fy, cx, ck, cz, cy)
        self.assertIn(pen, (1e-4, 1e-3, 1e-2, 1e-1))
        pred = ro(tx, tk, tz).argmax(dim=-1)
        acc = (pred == ty).double().mean().item()
        self.assertGreater(acc, 0.95)

    def test_disjoint_prefix_assertion_triggers_on_overlap(self):
        fit = {4: torch.arange(35).unsqueeze(0).repeat(4, 1)}
        calib = {4: torch.arange(100, 135).unsqueeze(0).repeat(4, 1)}
        test_ok = {4: torch.arange(200, 235).unsqueeze(0).repeat(4, 1)}
        assert_disjoint_prefixes(fit, calib, test_ok)

        test_overlap = {4: torch.cat([test_ok[4], fit[4][:1]], dim=0)}
        with self.assertRaises(AssertionError):
            assert_disjoint_prefixes(fit, calib, test_overlap)

    def test_permute_features_across_prefixes_changes_prefix_within_key(self):
        # 64 pairs per key, 2 rows per pair sharing the same prefix and alternating bit 0/1.
        n_pairs = 128
        prefixes = torch.arange(n_pairs).unsqueeze(1).repeat_interleave(2, dim=0).repeat(1, 31)
        keys = (torch.arange(n_pairs) % 2).repeat_interleave(2)
        bits = torch.tensor([0, 1]).repeat(n_pairs)
        # Encode (prefix_id, bit) in features so we can check both prefix move and bit breaking.
        features = torch.stack([prefixes[:, 0].float(), (2 * bits - 1).float()], dim=1)
        permuted = permute_features_across_prefixes(features, keys, prefixes, seed=9)
        # Every row must get a feature from a different prefix of the same key.
        self.assertFalse(bool((permuted[:, 0] == features[:, 0]).any()))
        for k in (0, 1):
            mask = keys == k
            self.assertEqual(sorted(permuted[mask, 0].tolist()), sorted(features[mask, 0].tolist()))
        # Bit-sign agreement must drop to near chance (~0.5), NOT stay 1.0.
        same_bit_frac = (permuted[:, 1] == features[:, 1]).double().mean().item()
        self.assertLess(abs(same_bit_frac - 0.5), 0.15)

    def test_summarize_decision_logic(self):
        base = dict(
            original=0.50,
            bias=0.50,
            spike=0.55,
            voltage=0.70,
            voltage_shuffled=0.51,
            voltage_permuted=0.50,
            voltage_zero=0.50,
        )
        # Case 1: all four required lower bounds > 0 (even if spike equals voltage) -> True
        case_pass = [
            _make_record(s, dict(base, voltage=0.70 + 0.01 * s, spike=0.70 + 0.01 * s))
            for s in range(5)
        ]
        summary_pass = summarize_records(case_pass, bootstrap_samples=1000, bootstrap_seed=0)
        self.assertEqual(len(summary_pass), 1)
        row = summary_pass[0]
        self.assertEqual(row['age'], DECISION_AGE)
        self.assertTrue(row['decision'])
        for k in DECISION_DIFFS:
            self.assertGreater(row['diffs'][k][1], 0.0)
        self.assertIn('voltage_minus_spike', row['diffs'])

        # Case 2: permuted control matches voltage -> decision False
        case_fail_perm = [
            _make_record(s, dict(base, voltage=0.70 + 0.01 * s, voltage_permuted=0.70 + 0.01 * s))
            for s in range(5)
        ]
        self.assertFalse(
            summarize_records(case_fail_perm, bootstrap_samples=1000, bootstrap_seed=0)[0]['decision']
        )

        # Case 3: noisy bias control whose lower bound crosses 0 -> decision False
        case_fail_ci = [
            _make_record(s, dict(base, voltage=0.70, bias=0.80 if s == 0 else 0.65))
            for s in range(5)
        ]
        self.assertFalse(
            summarize_records(case_fail_ci, bootstrap_samples=1000, bootstrap_seed=0)[0]['decision']
        )

        # Case 4: non-64 age has diffs but no decision field
        case_age16 = [_make_record(s, base, age=16) for s in range(3)]
        row16 = summarize_records(case_age16, bootstrap_samples=500, bootstrap_seed=0)[0]
        self.assertNotIn('decision', row16)
        self.assertIn('voltage_minus_original', row16['diffs'])

        # Exercise JSONL path via summarize().
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'r.jsonl'
            p.write_text('\n'.join(json.dumps(r) for r in case_pass) + '\n')
            self.assertTrue(summarize([str(p)], bootstrap_samples=500, bootstrap_seed=0)[0]['decision'])

    def test_cli_rejects_unsupported_mode(self):
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'experiments.neurips.e3_readout', '--mode', 'gru', '--smoke'],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)


if __name__ == '__main__':
    unittest.main()
