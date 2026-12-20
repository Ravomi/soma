import random
import unittest

import torch

from benchmark_overwrite import batch, last_write_gap, position_shortcut_acc
from model.event_memory import EventMemory
from model.model_soma import SomaConfig, SomaForCausalLM


class OverwriteTests(unittest.TestCase):
    def test_versions(self):
        rng = random.Random(43)
        for n in (0, 1, 2, 4, 8):
            x, histories = batch(rng, 128, n)
            for row, history in zip(x.tolist(), histories):
                records = list(zip(row[1:-2:4], row[3:-2:4]))
                self.assertEqual(len(records), 13)
                self.assertNotEqual(records[-1][0], row[-1])
                self.assertEqual(len(history), n + 1)
                self.assertEqual(history, [v for k, v in records if k == row[-1]])
                self.assertEqual(dict(records)[row[-1]], history[-1])

    def test_randomized_last_removes_shortcut(self):
        rng = random.Random(43)
        for n in (1, 2, 4, 8):
            x, histories = batch(rng, 128, n, randomize_last=True, slots=12)
            for row, history in zip(x.tolist(), histories):
                records = list(zip(row[1:-2:4], row[3:-2:4]))
                self.assertEqual(len(records), 17)
                self.assertNotEqual(records[-1][0], row[-1])
                self.assertEqual(history, [v for k, v in records if k == row[-1]])
                self.assertEqual(dict(records)[row[-1]], history[-1])
                self.assertGreaterEqual(last_write_gap(row), 1)
            # Legacy shortcut must fail substantially when final write position varies.
            self.assertLess(position_shortcut_acc(x, histories), 90.0)

    @torch.inference_mode()
    def test_dual_prefix(self):
        torch.manual_seed(42)
        model = EventMemory(SomaForCausalLM(SomaConfig(35, 64, 2)), dual=True).eval()
        x, _ = batch(random.Random(43), 4, 2)
        for mute in (True, False):
            scores, gates = model(x, mute_slow=mute)
            torch.testing.assert_close(model(x[:, :13], mute_slow=mute),
                                       (scores[:, :13], gates[:, :13]))
            torch.testing.assert_close(model(x, last=True, mute_slow=mute)[0], scores[:, -1:])
