import unittest

import torch

from eval_llm import generate
from model.model_soma import SomaConfig, SomaForCausalLM
from model.prefix_cache import PrefixCache


class CacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = SomaForCausalLM(SomaConfig(32, 16, 2)).eval()
        self.cache = PrefixCache(self.model, 2)

    def check_branch(self, ids, n):
        expected, final, _ = self.model(torch.tensor([ids]))
        logits, state, _ = self.cache.prefill(ids, n)
        torch.testing.assert_close(logits, expected[:, n if n < len(ids) else 0:])
        torch.testing.assert_close(state, final)

    def test_branches(self):
        for order in ([4, 5], [5, 4]):
            self.cache.clear()
            for token in order:
                ids = [1, 2, 3, token, 6]
                self.check_branch(ids, 3)
                self.assertEqual(generate(self.model, ids, 4, 0),
                                 generate(self.model, ids, 4, 0, cache=self.cache, prefix_len=3))
        self.check_branch([1, 2, 3], 3)
        self.check_branch([1, 2, 3], 0)

    def test_lru_and_reload(self):
        lengths = []
        self.model.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
        for key in [1, 2, 1, 3, 1, 2]:
            self.check_branch([4, key, 5], 2)
        # Full reference (3), optional prefix (2), suffix (1).
        self.assertEqual(lengths, [3,2,1, 3,2,1, 3,1, 3,2,1, 3,1, 3,2,1])
        with torch.no_grad():
            self.model.embedding.weight.zero_()
        self.check_branch([4, 2, 5], 2)
        self.assertEqual(lengths[-3:], [3, 2, 1])
