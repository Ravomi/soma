"""Vocabulary-free spiking core and low-bitrate multi-agent bus prototype.

This module sits alongside ``model/model_soma.py`` without altering it so
baseline experiments (and their SHA-256 fingerprints) stay reproducible.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn

from model.model_soma import Spike


def _activate_gate(logits, *, hard=False):
    if hard:
        # Piecewise-linear approximation: zero exp() calls on MCU targets.
        return (0.2 * logits + 0.5).clamp(0.0, 1.0)
    return logits.sigmoid()


@dataclass
class SomaCoreConfig:
    width: int = 128
    num_hidden_layers: int = 2
    # Default to static decay per confirm28 (dynamic hurt throughput 15.7% / VRAM 8.7%).
    dynamic_decay: bool = False
    voltage_clamp: float | None = 4.0
    hard_sigmoid: bool = False
    residual_scale: float | None = None
    decay_init_range: tuple[float, float] = (0.0, 4.0)

    def __post_init__(self):
        if min(self.width, self.num_hidden_layers) < 1:
            raise ValueError('width and num_hidden_layers must be positive')
        if self.voltage_clamp is not None and self.voltage_clamp <= 0:
            raise ValueError('voltage_clamp must be positive or None')
        lo, hi = self.decay_init_range
        if lo > hi:
            raise ValueError('decay_init_range must satisfy low <= high')


class CoreSpikingBlock(nn.Module):
    """Recurrent LIF block with optional dynamic decay, clamp and scaling."""

    def __init__(self, config: SomaCoreConfig):
        super().__init__()
        w = config.width
        self.dynamic_decay = config.dynamic_decay
        self.voltage_clamp = config.voltage_clamp
        self.hard_sigmoid = config.hard_sigmoid
        self.residual_scale = (
            1.0 / math.sqrt(config.num_hidden_layers)
            if config.residual_scale is None
            else config.residual_scale
        )

        self.norm = nn.RMSNorm(w)
        self.current = nn.Linear(w, w, bias=False)
        self.recurrent = nn.Linear(w, w, bias=False)
        self.readout = nn.Linear(w, w, bias=False)

        lo, hi = config.decay_init_range
        self.decay_logit = nn.Parameter(torch.linspace(lo, hi, w))
        if self.dynamic_decay:
            self.decay_proj = nn.Linear(w, w, bias=False)
            # Start near the static decay profile for clean single-variable comparisons.
            nn.init.zeros_(self.decay_proj.weight)
        else:
            self.decay_proj = None

    def communicate(self, drive, fired):
        return fired

    def forward(self, x, state=None, *, return_events=False):
        normed = self.norm(x)
        currents = self.current(normed)
        if state is None:
            voltage = spikes = torch.zeros_like(currents[:, 0])
        else:
            voltage, spikes = state

        if self.dynamic_decay:
            decays = _activate_gate(
                self.decay_proj(normed) + self.decay_logit,
                hard=self.hard_sigmoid,
            )
            decay_steps = decays.unbind(dim=1)
        else:
            static_decay = _activate_gate(self.decay_logit, hard=self.hard_sigmoid)
            decay_steps = None

        events = []
        for t, current in enumerate(currents.unbind(dim=1)):
            decay = decay_steps[t] if decay_steps is not None else static_decay
            voltage = decay * voltage + current + self.recurrent(spikes)
            if self.voltage_clamp is not None:
                voltage = voltage.clamp(-self.voltage_clamp, self.voltage_clamp)
            drive = voltage - 1.0
            fired = Spike.apply(drive)
            voltage = voltage - fired
            if self.voltage_clamp is not None:
                voltage = voltage.clamp(-self.voltage_clamp, self.voltage_clamp)
            spikes = self.communicate(drive, fired)
            events.append(spikes)

        events = torch.stack(events, dim=1)
        out = x + self.residual_scale * self.readout(events)
        result = out, (voltage, spikes), events.detach().mean()
        return (*result, events) if return_events else result


class SomaCore(nn.Module):
    """Vocabulary-free spiking backbone for embedded / multi-agent deployment."""

    def __init__(self, config: SomaCoreConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            CoreSpikingBlock(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(config.width)

    def forward(self, inputs, state=None, *, return_events=False):
        if state is not None and len(state) != len(self.layers):
            raise ValueError('Expected one state per layer')
        x = inputs
        states, rates = [], []
        last_events = None
        for i, layer in enumerate(self.layers):
            previous = None if state is None else state[i]
            if return_events and i == len(self.layers) - 1:
                x, next_state, rate, last_events = layer(x, previous, return_events=True)
            else:
                x, next_state, rate = layer(x, previous)
            states.append(next_state)
            rates.append(rate)
        result = self.norm(x), states, torch.stack(rates)
        return (*result, last_events) if return_events else result

    def state_bytes(self, element_bytes=4):
        """Per-session persistent state bytes (voltage + last spikes per layer)."""
        return 2 * self.config.num_hidden_layers * self.config.width * element_bytes


class MultiAgentSoma(nn.Module):
    """Fast/slow multi-agent Soma instances linked by a binary spike bus.

    At each time step, agents emit binary spikes onto a shared fixed-width bus
    of ``bus_width`` bits (``ceil(bus_width / 8)`` bytes/step). On the next step,
    each agent reads the other agents' bus spikes projected into its core width.
    """

    def __init__(
        self,
        agent_configs: list[SomaCoreConfig],
        bus_width: int = 64,
        *,
        hard_sigmoid: bool = False,
        gated_bus: bool = False,
        bus_gate_init: float = 0.0,
    ):
        super().__init__()
        if len(agent_configs) < 2:
            raise ValueError('MultiAgentSoma requires at least two agents')
        if bus_width < 1:
            raise ValueError('bus_width must be positive')
        widths = {cfg.width for cfg in agent_configs}
        if len(widths) != 1:
            raise ValueError('All agents must share the same core width in this prototype')

        self.width = agent_configs[0].width
        self.bus_width = bus_width
        self.hard_sigmoid = hard_sigmoid
        self.gated_bus = gated_bus
        self.agents = nn.ModuleList(SomaCore(cfg) for cfg in agent_configs)
        self.bus_out = nn.ModuleList(
            nn.Linear(self.width, bus_width, bias=False) for _ in agent_configs
        )
        self.bus_in = nn.ModuleList(
            nn.Linear(bus_width, self.width, bias=False) for _ in agent_configs
        )
        if gated_bus:
            self.bus_scale = nn.ParameterList(
                nn.Parameter(torch.full((self.width,), float(bus_gate_init)))
                for _ in agent_configs
            )
        else:
            self.bus_scale = None

    @property
    def bus_bytes_per_step(self):
        """Packed binary payload bytes per agent per step."""
        return math.ceil(self.bus_width / 8)

    def forward(self, inputs, state=None, *, collaborative=True):
        """Run all agents over ``inputs`` of shape ``(B, T, width)``.

        Args:
            inputs: Shared input stream or list of per-agent streams.
            state: Optional tuple ``(agent_states, prev_bus)``.
            collaborative: If False, zero out cross-agent bus messages (ablation).
        """
        n_agents = len(self.agents)
        if isinstance(inputs, (list, tuple)):
            if len(inputs) != n_agents:
                raise ValueError('Expected one input tensor per agent')
            agent_inputs = inputs
        else:
            agent_inputs = [inputs] * n_agents

        batch, seq_len, _ = agent_inputs[0].shape
        if state is None:
            agent_states = [None] * n_agents
            prev_bus = [
                agent_inputs[0].new_zeros(batch, self.bus_width) for _ in range(n_agents)
            ]
        else:
            agent_states, prev_bus = state

        outputs = [[] for _ in range(n_agents)]
        bus_history = []
        all_rates = []

        for t in range(seq_len):
            total_bus = sum(prev_bus)
            next_bus = []
            step_rates = []
            for i in range(n_agents):
                x_t = agent_inputs[i][:, t:t + 1]
                if collaborative:
                    other_bus = (total_bus - prev_bus[i]).unsqueeze(1)
                    bus_msg = self.bus_in[i](other_bus)
                    if self.bus_scale is not None:
                        bus_msg = self.bus_scale[i] * bus_msg
                    x_t = x_t + bus_msg
                h_t, agent_states[i], rates_t, events_t = self.agents[i](
                    x_t, agent_states[i], return_events=True
                )
                outputs[i].append(h_t)
                step_rates.append(rates_t.mean())
                raw_bus = self.bus_out[i](events_t.squeeze(1))
                # Binary spike packet on the shared bus.
                next_bus.append(Spike.apply(raw_bus))
            prev_bus = next_bus
            bus_history.append(torch.stack(prev_bus, dim=1))
            all_rates.append(torch.stack(step_rates))

        stacked_outputs = [torch.cat(o, dim=1) for o in outputs]
        bus_packets = torch.stack(bus_history, dim=1)  # (B, T, n_agents, bus_width)
        mean_rates = torch.stack(all_rates, dim=0).mean(dim=0)
        return stacked_outputs, (agent_states, prev_bus), mean_rates, bus_packets

    def report_budget(self, weight_bytes=1, state_element_bytes=2):
        params = sum(p.numel() for p in self.parameters())
        state_bytes = sum(a.state_bytes(state_element_bytes) for a in self.agents)
        # Include previous binary bus vector held per agent (1 bit/channel, packed).
        bus_state_bytes = len(self.agents) * self.bus_bytes_per_step
        return {
            'params': params,
            'estimated_weight_bytes': params * weight_bytes,
            'state_bytes_per_session': state_bytes + bus_state_bytes,
            'bus_bytes_per_agent_step': self.bus_bytes_per_step,
            'total_bus_bytes_per_step': len(self.agents) * self.bus_bytes_per_step,
        }
