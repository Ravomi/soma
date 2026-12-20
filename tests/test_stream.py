import unittest

import torch

from benchmark_stream import build, chunks, stream
from model.model_soma import Spike


class StreamTests(unittest.TestCase):
    def test_query_labels_and_ages(self):
        rows, ages = stream(1001, 8, 256)
        for row, age in zip(rows.tolist(), ages.tolist()):
            last = {}
            for t, token in enumerate(row[:-1]):
                if token < 4:
                    last[token // 2] = (t, token % 2)
                if token in (4, 5):
                    pos, bit = last[token - 4]
                    self.assertEqual(row[t + 1], 6 + bit)
                    self.assertEqual(age[t], t - pos)
                    last[token - 4] = (t + 1, bit)
                else:
                    self.assertEqual(age[t], -1)

    def test_signal_gradients(self):
        for mode in ('binary', 'four', 'soft'):
            drive = torch.linspace(-3, 3, 25, requires_grad=True)
            signal = build(mode, 42).layers[0].communicate(drive, Spike.apply(drive))
            signal.sum().backward()
            torch.testing.assert_close(drive.grad, (1 + 2 * drive.abs()).pow(-2))
            self.assertEqual(signal.unique().numel(), {'binary': 2, 'four': 4, 'soft': 25}[mode])

    @torch.no_grad()
    def test_matched_weights_and_state(self):
        rows, _ = stream(42, 4, 37)
        weights = build('binary', 42).state_dict()
        for mode in ('binary', 'four', 'soft'):
            model = build(mode, 42)
            torch.testing.assert_close(weights, model.state_dict())
            for reset in (False, True):
                outputs, labels = zip(*chunks(model, rows, 8, reset))
                torch.testing.assert_close(torch.cat(labels, 1), rows[:, 1:])
                inputs = rows[:, :-1].split(8 if reset else 37, 1)
                expected = torch.cat([model(x)[0] for x in inputs], 1)
                torch.testing.assert_close(torch.cat(outputs, 1), expected)
