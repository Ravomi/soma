import json
import tempfile
import unittest

import torch

from benchmark_silent import MODES, best_probe, bootstrap, build, chunks, state_bytes, summarize, train
from benchmark_probe import diagnose
from benchmark_stream import stream


class SilentTests(unittest.TestCase):
    def test_matched_state_bytes(self):
        for mode in MODES:
            self.assertEqual(state_bytes(build(mode, 0)), 768, mode)

    def test_chunked_equals_full(self):
        rows, _ = stream(3, 4, 64)
        for mode in ('lstm', 'gru'):
            model = build(mode, 0).eval()
            with torch.inference_mode():
                full = model(rows[:, :-1])[0]
                parts = torch.cat([z for z, _ in chunks(model, rows, 16)], 1)
            torch.testing.assert_close(full, parts, msg=mode)

    def test_train_and_frozen_diagnose(self):
        rows, _ = stream(1, 2, 128)
        for mode in ('lstm', 'gru'):
            model = build(mode, 0)
            steps, loss = train(model, rows, 64)
            self.assertEqual(steps, 2)
            self.assertTrue(loss > 0)
            model.eval().requires_grad_(False)
            weights = {k: v.clone() for k, v in model.state_dict().items()}
            result = diagnose(model, 4, (32, 16, 16), {})
            expected = {'lstm': {'L1V', 'L1S', 'L2V', 'L2S'}, 'gru': {'L1V', 'L2V'}}[mode]
            self.assertEqual(set(result['interventions']), expected)
            torch.testing.assert_close(weights, model.state_dict())

    def test_binary_build_matches_stream_build(self):
        from benchmark_stream import build as original
        a, b = build('binary', 7).state_dict(), original('binary', 7).state_dict()
        torch.testing.assert_close(a, b)

    def test_summary_paired_gap(self):
        def record(mode, seed, acc, probe):
            return dict(mode=mode, seed=seed, updates=1, lr=.1, age=64, accuracy=acc, both=0.,
                        probes={'beforeL1V': [[probe, .5], [probe, .5]], 'afterL1V': [[1., .5], [1., .5]]})
        rows = [record('binary', s, .5, .7) for s in (1, 2)] + [record('gru', s, .5, .55) for s in (1, 2)]
        with tempfile.NamedTemporaryFile('w', suffix='.jsonl') as f:
            f.write('\n'.join(map(json.dumps, rows)))
            f.flush()
            out = {r['mode']: r for r in summarize([f.name])}
        self.assertEqual(best_probe(rows[0]), ('L1V', .7))
        self.assertAlmostEqual(out['gru']['gap_binary_minus_mode'][0], .15)
        self.assertAlmostEqual(out['binary']['gap'][0], .2)
        self.assertEqual(bootstrap([1., 1.]), (1., 1., 1.))


if __name__ == '__main__':
    unittest.main()
