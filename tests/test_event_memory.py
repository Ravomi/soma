import random
import unittest

import torch

from benchmark_entities import batch
from model.event_memory import EventMemory
from model.model_soma import SomaConfig, SomaForCausalLM


class EventMemoryTests(unittest.TestCase):
    def test_last_write_and_pair(self):
        x, y = batch(random.Random(43), 8, 128)
        self.assertTrue(((x[::2] != x[1::2]).sum(1) == 1).all())
        for row, label in zip(x.tolist(), y.tolist()):
            records = dict(zip(row[1:-2:5], row[4:-2:5]))
            self.assertEqual(records[row[-1]], label)

    @torch.inference_mode()
    def test_causal_and_skipped_outputs(self):
        torch.manual_seed(42)
        model = EventMemory(SomaForCausalLM(SomaConfig(35, 16, 2))).eval()
        x, _ = batch(random.Random(43), 2, 4)
        logits, gates = model(x)
        self.assertTrue((gates == 0).any() and (gates == 1).any())
        torch.testing.assert_close(model(x, skip=True), (logits, gates))
        torch.testing.assert_close(model(x[:, :7]), (logits[:, :7], gates[:, :7]))
        torch.testing.assert_close(model(x, last=True)[0], logits[:, -1:])
