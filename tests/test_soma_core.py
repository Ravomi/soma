import unittest

import torch

from model.model_soma_core import (
    MultiAgentSoma,
    SomaCore,
    SomaCoreConfig,
    _activate_gate,
)


class TestSomaCore(unittest.TestCase):
    def test_streaming_matches_full_forward(self):
        torch.manual_seed(0)
        cfg = SomaCoreConfig(width=16, num_hidden_layers=2, dynamic_decay=True, voltage_clamp=4.0)
        core = SomaCore(cfg).eval()
        x = torch.randn(2, 7, 16)
        full_out, _, full_rates = core(x)

        state = None
        step_outs = []
        for t in range(x.size(1)):
            out_t, state, _ = core(x[:, t:t + 1], state)
            step_outs.append(out_t)
        stream_out = torch.cat(step_outs, dim=1)
        self.assertTrue(torch.allclose(full_out, stream_out, atol=1e-5))
        self.assertEqual(full_rates.shape, (2,))

    def test_dynamic_decay_receives_gradient(self):
        torch.manual_seed(1)
        cfg = SomaCoreConfig(width=16, num_hidden_layers=2, dynamic_decay=True)
        core = SomaCore(cfg)
        x = torch.randn(2, 6, 16)
        out, _, _ = core(x)
        loss = out.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(core.layers[0].decay_proj.weight.grad)
        self.assertGreater(core.layers[0].decay_proj.weight.grad.abs().sum().item(), 0.0)

    def test_static_decay_disables_projection(self):
        cfg = SomaCoreConfig(width=16, num_hidden_layers=2, dynamic_decay=False)
        core = SomaCore(cfg)
        self.assertIsNone(core.layers[0].decay_proj)

    def test_voltage_clamp_prevents_overflow(self):
        torch.manual_seed(2)
        cfg = SomaCoreConfig(width=16, num_hidden_layers=2, voltage_clamp=3.0)
        core = SomaCore(cfg).eval()
        huge = torch.full((1, 20, 16), 50.0)
        out, states, _ = core(huge)
        self.assertTrue(torch.isfinite(out).all())
        for voltage, spikes in states:
            self.assertLessEqual(voltage.abs().max().item(), 3.0)
            self.assertTrue(torch.isfinite(spikes).all())

    def test_hard_sigmoid_bounded(self):
        z = torch.linspace(-20, 20, 100)
        y = _activate_gate(z, hard=True)
        self.assertGreaterEqual(y.min().item(), 0.0)
        self.assertLessEqual(y.max().item(), 1.0)
        self.assertEqual(y[0].item(), 0.0)
        self.assertEqual(y[-1].item(), 1.0)

    def test_state_bytes_accounting(self):
        cfg = SomaCoreConfig(width=64, num_hidden_layers=3)
        core = SomaCore(cfg)
        self.assertEqual(core.state_bytes(element_bytes=4), 2 * 3 * 64 * 4)
        self.assertEqual(core.state_bytes(element_bytes=2), 2 * 3 * 64 * 2)


class TestMultiAgentSoma(unittest.TestCase):
    def _build_pair(self, bus_width=32):
        fast = SomaCoreConfig(
            width=16,
            num_hidden_layers=1,
            dynamic_decay=True,
            decay_init_range=(-1.0, 1.0),
        )
        slow = SomaCoreConfig(
            width=16,
            num_hidden_layers=1,
            dynamic_decay=True,
            decay_init_range=(2.0, 4.0),
        )
        return MultiAgentSoma([fast, slow], bus_width=bus_width)

    def test_streaming_matches_full_forward(self):
        torch.manual_seed(3)
        model = self._build_pair(bus_width=32).eval()
        x = torch.randn(2, 6, 16)
        full_outs, _, _, full_bus = model(x, collaborative=True)

        state = None
        chunks = [[], []]
        bus_chunks = []
        for t in range(x.size(1)):
            outs_t, state, _, bus_t = model(x[:, t:t + 1], state, collaborative=True)
            chunks[0].append(outs_t[0])
            chunks[1].append(outs_t[1])
            bus_chunks.append(bus_t)

        self.assertTrue(torch.allclose(full_outs[0], torch.cat(chunks[0], dim=1), atol=1e-5))
        self.assertTrue(torch.allclose(full_outs[1], torch.cat(chunks[1], dim=1), atol=1e-5))
        self.assertTrue(torch.equal(full_bus, torch.cat(bus_chunks, dim=1)))

    def test_bus_is_binary_and_affects_output(self):
        torch.manual_seed(4)
        model = self._build_pair(bus_width=24).eval()
        x = torch.randn(2, 8, 16)
        collab_outs, _, _, bus = model(x, collaborative=True)
        iso_outs, _, _, _ = model(x, collaborative=False)

        self.assertTrue(torch.all((bus == 0) | (bus == 1)))
        self.assertEqual(model.bus_bytes_per_step, 3)
        # Bus messages start arriving at step 1, so collaborative and isolated diverge.
        diff = (collab_outs[0] - iso_outs[0]).abs().max().item() + (
            collab_outs[1] - iso_outs[1]
        ).abs().max().item()
        self.assertGreater(diff, 0.0)

    def test_budget_report_and_backward(self):
        torch.manual_seed(5)
        model = self._build_pair(bus_width=32)
        budget = model.report_budget(weight_bytes=1, state_element_bytes=2)
        self.assertEqual(budget['bus_bytes_per_agent_step'], 4)
        self.assertEqual(budget['total_bus_bytes_per_step'], 8)
        self.assertGreater(budget['params'], 0)

        x = torch.randn(2, 5, 16)
        outs, _, _, _ = model(x, collaborative=True)
        loss = (outs[0].pow(2).mean() + outs[1].pow(2).mean())
        loss.backward()
        self.assertIsNotNone(model.bus_out[0].weight.grad)
        self.assertIsNotNone(model.bus_in[1].weight.grad)


if __name__ == '__main__':
    unittest.main()
