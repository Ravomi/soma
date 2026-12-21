import json
import tempfile
import unittest

import torch

from benchmark_silent import (
    MODES,
    NoResetBinaryBlock,
    NoResetSoftBlock,
    best_probe,
    bootstrap,
    build,
    chunks,
    state_bytes,
    summarize,
    train,
)
from benchmark_probe import diagnose
from benchmark_stream import SoftBlock, stream
from model.model_soma import Spike, SpikingBlock


class SilentTests(unittest.TestCase):
    def test_matched_state_bytes(self):
        for width in (12, 24, 48, 96):
            for mode in MODES:
                self.assertEqual(state_bytes(build(mode, 0, width=width)), 16 * width, (mode, width))

    def test_chunked_equals_full(self):
        rows, _ = stream(3, 4, 64)
        for mode in ('lstm', 'gru', 'ssm', 'binary-noreset', 'soft-noreset'):
            model = build(mode, 0).eval()
            with torch.inference_mode():
                full = model(rows[:, :-1])[0]
                parts = torch.cat([z for z, _ in chunks(model, rows, 16)], 1)
            torch.testing.assert_close(full, parts, msg=mode)

    def test_noreset_matches_reset_without_spikes_and_differs_only_by_reset(self):
        width = 8
        for reset_cls, noreset_cls in ((SpikingBlock, NoResetBinaryBlock), (SoftBlock, NoResetSoftBlock)):
            torch.manual_seed(11)
            reset_block = reset_cls(width).eval()
            noreset_block = noreset_cls(width).eval()
            noreset_block.load_state_dict(reset_block.state_dict())

            # Nonzero subthreshold inputs: scale projections so voltage stays below 1.0 (nothing fires).
            sub_r = reset_cls(width).eval()
            sub_n = noreset_cls(width).eval()
            with torch.no_grad():
                sub_r.current.weight.mul_(1e-3)
                sub_r.recurrent.weight.mul_(1e-3)
            sub_n.load_state_dict(sub_r.state_dict())
            tiny = torch.randn(2, 6, width)
            with torch.inference_mode():
                out_r, state_r, rate_r = sub_r(tiny, None)
                out_n, state_n, rate_n = sub_n(tiny, None)
            if reset_cls is SpikingBlock:
                self.assertEqual(rate_r.item(), 0.0)
            torch.testing.assert_close(out_r, out_n)
            torch.testing.assert_close(state_r[0], state_n[0])
            torch.testing.assert_close(state_r[1], state_n[1])
            torch.testing.assert_close(rate_r, rate_n)

            # Single step above threshold: voltage differs by exactly fired.
            big = torch.ones(2, 1, width) * 5.0
            with torch.inference_mode():
                current = reset_block.current(reset_block.norm(big))[:, 0]
                fired = Spike.apply(current - 1.0)
                self.assertTrue((fired > 0).any())
                out_r, (v_r, s_r), _ = reset_block(big, None)
                out_n, (v_n, s_n), _ = noreset_block(big, None)
            torch.testing.assert_close(v_n - v_r, fired)
            torch.testing.assert_close(s_n, s_r)
            torch.testing.assert_close(out_n, out_r)

    def test_train_and_frozen_diagnose(self):
        rows, _ = stream(1, 2, 128)
        for mode in ('lstm', 'gru', 'ssm'):
            model = build(mode, 0)
            steps, loss = train(model, rows, 64)
            self.assertEqual(steps, 2)
            self.assertTrue(loss > 0)
            model.eval().requires_grad_(False)
            weights = {k: v.clone() for k, v in model.state_dict().items()}
            result = diagnose(model, 4, (32, 16, 16), {})
            expected = {'lstm': {'L1V', 'L1S', 'L2V', 'L2S'}, 'gru': {'L1V', 'L2V'}, 'ssm': {'L1V', 'L2V'}}[mode]
            self.assertEqual(set(result['interventions']), expected)
            torch.testing.assert_close(weights, model.state_dict())

    def test_width48_soma_builds_match_stream_build(self):
        from benchmark_stream import build as original
        for mode in ('binary', 'four', 'soft'):
            a, b = build(mode, 7).state_dict(), original(mode, 7).state_dict()
            torch.testing.assert_close(a, b, msg=mode)

    def test_summary_paired_gap(self):
        def record(mode, seed, acc, probe, width=None):
            row = dict(mode=mode, seed=seed, updates=1, lr=.1, age=64, accuracy=acc, both=0.,
                       probes={'beforeL1V': [[probe, .5], [probe, .5]], 'afterL1V': [[1., .5], [1., .5]]})
            if width is not None:
                row['width'] = width
            return row

        # Records without 'width' belong to width=48.
        rows = (
            [record('binary', s, .5, .7) for s in (1, 2)]
            + [record('gru', s, .5, .55, width=48) for s in (1, 2)]
            + [record('binary', s, .5, .8, width=24) for s in (1, 2)]
            + [record('gru', s, .5, .6, width=24) for s in (1, 2)]
        )
        with tempfile.NamedTemporaryFile('w', suffix='.jsonl') as f:
            f.write('\n'.join(map(json.dumps, rows)))
            f.flush()
            out = {(r['mode'], r['width']): r for r in summarize([f.name])}
        self.assertEqual(best_probe(rows[0]), ('L1V', .7))
        self.assertAlmostEqual(out['gru', 48]['gap_binary_minus_mode'][0], .15)
        self.assertAlmostEqual(out['binary', 48]['gap'][0], .2)
        self.assertAlmostEqual(out['gru', 24]['gap_binary_minus_mode'][0], .2)
        self.assertAlmostEqual(out['binary', 24]['gap'][0], .3)
        self.assertEqual(bootstrap([1., 1.]), (1., 1., 1.))


if __name__ == '__main__':
    unittest.main()
