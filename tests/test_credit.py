import unittest

import torch

from benchmark_credit import measure, pairs, train
from benchmark_stream import build, stream


class CreditTests(unittest.TestCase):
    def test_fixed_budget(self):
        rows, _ = stream(42, 2, 128)
        for lag in (8, 32, 64):
            self.assertEqual(train(build('binary', 42), rows, lag), 2)
        with self.assertRaises(ValueError):
            train(build('binary', 42), rows, 12)

    def test_pair_and_reset(self):
        model = build('binary', 42)
        for age in (4, 16, 32, 64):
            rows = pairs(age, count=16)
            self.assertEqual(rows.size(1), 33 + age)
            diff = (rows[::2] != rows[1::2]).nonzero()[:, 1].reshape(-1, 2)
            self.assertTrue((diff == torch.tensor([31, 32 + age])).all())
            for row in rows.tolist():
                key = row[-2] - 4
                self.assertEqual(row[31], 2 * key + row[-1] - 6)
                self.assertFalse(any(t // 2 == key for t in row[32:-2]))
            self.assertEqual(measure(model, rows, reset=True)[1], 0.)
