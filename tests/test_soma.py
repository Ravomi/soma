import unittest

import torch

from dataset.lm_dataset import BOS, EOS, IGNORE, chat_prompt, encode, example
from model.model_soma import SomaConfig, SomaForCausalLM, Spike


class SomaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = SomaForCausalLM(SomaConfig(32, 16, 2))
        self.ids = torch.randint(0, 32, (2, 12))

    def test_spike(self):
        x = torch.tensor([-1., 0., 1.], requires_grad=True)
        spikes = Spike.apply(x)
        self.assertEqual(spikes.tolist(), [0, 1, 1])
        spikes.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([1/9, 1., 1/9]))

    def test_streaming_matches_full_sequence(self):
        full, final, _ = self.model(self.ids)
        state, chunks = None, []
        for token in self.ids.split(1, dim=1):
            logits, state, _ = self.model(token, state)
            chunks.append(logits)
        torch.testing.assert_close(full, torch.cat(chunks, dim=1))
        torch.testing.assert_close(final, state)
        self.assertEqual(state[0][0].shape, (2, 16))

    def test_recurrent_gradient(self):
        logits, _, _ = self.model(self.ids)
        logits[:, -1].sum().backward()
        for layer in self.model.layers:
            for p in (layer.recurrent.weight, layer.decay_logit):
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_pretraining_shift(self):
        x, y = example({'text': '你好'}, 128)
        self.assertEqual(x.tolist(), [BOS] + encode('你好'))
        self.assertEqual(y.tolist(), encode('你好') + [EOS])

    def test_chat_mask_and_prompt(self):
        row = {'conversations': [{'role': 'user', 'content': '你好'},
                                 {'role': 'assistant', 'content': '您好'}]}
        x, y = example(row, 128)
        prefix = chat_prompt('你好')
        self.assertEqual(x[:len(prefix)].tolist(), prefix)
        self.assertTrue((y[:len(prefix)-1] == IGNORE).all())
        self.assertEqual(y[y != IGNORE].tolist(), encode('您好') + [EOS])
