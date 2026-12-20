import unittest

import torch

from benchmark_probe import diagnose, probe
from benchmark_stream import build


class ProbeTests(unittest.TestCase):
    def test_held_out_labels(self):
        y = torch.arange(64) % 2
        x = y[:, None].float()
        sizes = (32, 16, 16)
        pred, acc = probe(x, y, sizes)
        self.assertEqual(acc, 1.)
        y[-16:] = 1 - y[-16:]
        other, acc = probe(x, y, sizes)
        self.assertEqual(acc, 0.)
        torch.testing.assert_close(pred, other)
        self.assertEqual(probe(x, y, sizes, target=1-x[-16:])[1], 1.)

    def test_frozen_and_transfer(self):
        model = build('binary', 42).eval().requires_grad_(False)
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        ref = {}
        result = diagnose(model, 4, (64, 32, 32), ref)
        for key, scores in result['transfer'].items():
            self.assertEqual(scores, [p[0] for p in result['probes']['before'+key]])
        diagnose(model, 16, (64, 32, 32), ref)
        torch.testing.assert_close(weights, model.state_dict())
