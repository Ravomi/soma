import random
import unittest

import torch

from benchmark_binding import Binding, batch


class BindingTests(unittest.TestCase):
    def test_causal_gates_and_blocked_readout(self):
        ids, _ = batch(random.Random(43), 4, 3)
        for mode in ('continuous', 'spike', 'sparse'):
            model = Binding(mode).eval()
            with torch.no_grad():
                _, gates = model(ids)
                _, prefix = model(ids[:, :7])
                torch.testing.assert_close(prefix, gates[:, :6])
                if mode != 'continuous':
                    self.assertTrue(((gates == 0) | (gates == 1)).all())
                scores, blocked = model(ids, block=True)
                self.assertEqual(blocked.count_nonzero().item(), 0)
                torch.testing.assert_close(scores, model.backbone(ids)[0][:, -1])

    def test_events_match_streaming(self):
        model = Binding('spike').backbone.eval()
        ids, _ = batch(random.Random(43), 2, 2)
        with torch.no_grad():
            logits, state, rates, events = model(ids, return_events=True)
            torch.testing.assert_close((logits, state, rates), model(ids))
            _, initial, _, first = model(ids[:, :3], return_events=True)
            _, _, _, rest = model(ids[:, 3:], initial, return_events=True)
            torch.testing.assert_close(events, torch.cat([first, rest], dim=1))
