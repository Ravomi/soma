import random
import unittest

import torch
from torch.nn import functional as F

from model.associative import AssociativeReadout
from model.model_soma import SomaConfig, SomaForCausalLM
from benchmark_memory import GROUPS, render, sample, train_batch


class MemoryTests(unittest.TestCase):
    def test_associative_overwrite(self):
        model = AssociativeReadout(SomaForCausalLM(SomaConfig(8, 16, 1)), rank=8)
        with torch.no_grad():
            model.address.weight.copy_(torch.eye(8))
            model.write.weight.zero_()
            model.write.bias.fill_(30)
            ids = torch.tensor([[1, 4, 2, 5, 1], [1, 4, 1, 5, 1]])
            values = model.backbone.embedding(torch.tensor([4, 5]))
            torch.testing.assert_close(model.recall(ids), F.rms_norm(values, (16,)))
            torch.testing.assert_close(model.recall(ids[:, :1]), torch.zeros_like(values))
            model.write.bias.fill_(-100)
            torch.testing.assert_close(model(ids), model.backbone(ids)[0][:, -1])

    def test_associative_gradients(self):
        model = AssociativeReadout(SomaForCausalLM(SomaConfig(8, 16, 1)))
        model(torch.tensor([[1, 4, 2, 5, 1]])).sum().backward()
        for p in (model.address.weight, model.write.weight):
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_last_write(self):
        rng = random.Random(43)
        for _ in range(128):
            record = sample(rng)
            old, new = record[1][:2]
            for _, gap, count, slots in GROUPS:
                base, keep, update = render(record, gap, count, slots)
                self.assertEqual(len(base), len(keep))
                self.assertEqual(len(keep), len(update))
                self.assertEqual([i for i, (a, b) in enumerate(zip(keep, update)) if a != b],
                                 [2 + 2 * slots])
                for row, answer in zip((base, keep, update), (old, old, new)):
                    writes = dict(zip(row[:4+2*slots:2], row[1:4+2*slots:2]))
                    self.assertEqual(writes[row[-1]], answer)

    def test_exclude_held_out_rows(self):
        x, _ = train_batch(random.Random(42), set())
        excluded = set(map(tuple, x.tolist()))
        other, _ = train_batch(random.Random(42), excluded)
        self.assertTrue(excluded.isdisjoint(map(tuple, other.tolist())))
