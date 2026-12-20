import unittest

import torch

from benchmark_calibration import compare, metrics, threshold


class CalibrationTests(unittest.TestCase):
    def test_shift_and_test_isolation(self):
        sizes = (32, 16, 16)
        y = torch.arange(sum(sizes)) % 2
        ref = y[:, None].float()
        x = ref + 10
        scores, cut = compare(ref, x, y, sizes)
        self.assertEqual(scores[0], [.5, 0., 1.])
        self.assertEqual(scores[1], [1., 1., 1.])
        x[-16:] += 50
        changed, new_cut = compare(ref, x, y, sizes)
        self.assertEqual(cut, new_cut)
        self.assertEqual(changed[1], [.5, 0., 1.])

    def test_rank_ties_and_reversal(self):
        y = torch.tensor([0, 1, 0, 1])
        scores = torch.tensor([1., 1., 1., -1.])
        for cut in (-2., 0., threshold(scores, y), 2.):
            self.assertEqual(metrics(scores, y, cut)[2], .25)
