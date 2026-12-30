"""Vocabulary-free spiking core with continuous-time decay and multi-agent bus.

This is the standalone recurrent state primitive powering Soma's decision brain
and embedded C99/RV1106 exports. It has zero dependency on any token vocabulary
or language-model embedding table.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn


class Spike(torch.autograd.Function):
    """Binary threshold activation with fast-sigmoid surrogate gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad / (1.0 + 2.0 * x.abs()).square()


def _activate_gate(logits: torch.Tensor, *, hard: bool = False) -> torch.Tensor:
    if hard:
        # Piecewise-linear approximation: zero exp() calls on MCU/embedded targets.
        return (0.2 * logits + 0.5).clamp(0.0, 1.0)
    return logits.sigmoid()


def _apply_dt_decay(
    base_decay: torch.Tensor,
    dt_step: torch.Tensor | float | None,
    dt_ref: float,
) -> torch.Tensor:
    """Closed-form continuous-time decay: alpha(dt) = alpha_0 ** (dt / dt_ref)."""
    if dt_step is None:
        return base_decay
    if isinstance(dt_step, (int, float)):
        scale = max(0.0, float(dt_step)) / dt_ref
        if scale == 1.0:
            return base_decay
        return base_decay.clamp(min=1e-4, max=1.0 - 1e-6).pow(scale)
    scale = dt_step.clamp(min=0.0).to(base_decay.dtype) / dt_ref
    if scale.ndim == 1:
        scale = scale.unsqueeze(-1)
    return base_decay.clamp(min=1e-4, max=1.0 - 1e-6).pow(scale)


@dataclass
class SomaCoreConfig:
    width: int = 128
    num_hidden_layers: int = 2
    # Default to static decay (lower Flash/MAC cost; matches embedded C99 baseline).
    dynamic_decay: bool = False
    voltage_clamp: float | None = 4.0
    hard_sigmoid: bool = False
    residual_scale: float | None = None
    decay_init_range: tuple[float, float] = (0.0, 4.0)
    dt_ref: float = 1.0

    def __post_init__(self) -> None:
        if min(self.width, self.num_hidden_layers) < 1:
            raise ValueError('width and num_hidden_layers must be positive')
        if self.voltage_clamp is not None and self.voltage_clamp <= 0:
            raise ValueError('voltage_clamp must be positive or None')
        lo, hi = self.decay_init_range
        if lo > hi:
            raise ValueError('decay_init_range must satisfy low <= high')
        if self.dt_ref <= 0:
            raise ValueError('dt_ref must be positive')


class CoreSpikingBlock(nn.Module):
    """Recurrent LIF block with optional dynamic decay, continuous-time dt, clamp and scaling."""

    def __init__(self, config: SomaCoreConfig):
        super().__init__()
        w = config.width
        self.dynamic_decay = config.dynamic_decay
        self.voltage_clamp = config.voltage_clamp
        self.hard_sigmoid = config.hard_sigmoid
        self.dt_ref = config.dt_ref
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
            nn.init.zeros_(self.decay_proj.weight)
        else:
            self.decay_proj = None

    def communicate(self, drive: torch.Tensor, fired: torch.Tensor) -> torch.Tensor:
        return fired

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        dt: torch.Tensor | float | None = None,
        return_events: bool = False,
    ):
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
            static_decay = None
        else:
            static_decay = _activate_gate(self.decay_logit, hard=self.hard_sigmoid)
            decay_steps = None

        dt_steps = None
        if isinstance(dt, torch.Tensor):
            if dt.ndim == 2:
                dt_steps = dt.unbind(dim=1)
            elif dt.ndim == 1 and dt.shape[0] == currents.shape[1]:
                dt_steps = dt.unbind(dim=0)
            else:
                raise ValueError(f'Expected dt shape (B, T) or (T,), got {tuple(dt.shape)}')

        events = []
        for t, current in enumerate(currents.unbind(dim=1)):
            base_decay = decay_steps[t] if decay_steps is not None else static_decay
            dt_t = dt_steps[t] if dt_steps is not None else dt
            decay = _apply_dt_decay(base_decay, dt_t, self.dt_ref)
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
    """Vocabulary-free spiking backbone for decision state tracking & embedded deployment."""

    def __init__(self, config: SomaCoreConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            CoreSpikingBlock(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(config.width)

    def forward(
        self,
        inputs: torch.Tensor,
        state: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        dt: torch.Tensor | float | None = None,
        return_events: bool = False,
    ):
        if state is not None and len(state) != len(self.layers):
            raise ValueError('Expected one state per layer')
        x = inputs
        states, rates = [], []
        last_events = None
        for i, layer in enumerate(self.layers):
            previous = None if state is None else state[i]
            if return_events and i == len(self.layers) - 1:
                x, next_state, rate, last_events = layer(
                    x, previous, dt=dt, return_events=True
                )
            else:
                x, next_state, rate = layer(x, previous, dt=dt)
            states.append(next_state)
            rates.append(rate)
        result = self.norm(x), states, torch.stack(rates)
        return (*result, last_events) if return_events else result

    def state_bytes(self, element_bytes: int = 4) -> int:
        """Per-session persistent state bytes (voltage + last spikes per layer)."""
        return 2 * self.config.num_hidden_layers * self.config.width * element_bytes


class MultiAgentSoma(nn.Module):
    """Multi-timescale Soma agents linked by a fixed-width binary spike bus."""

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
            raise ValueError('All agents must share the same core width')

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
    def bus_bytes_per_step(self) -> int:
        return math.ceil(self.bus_width / 8)

    def forward(self, inputs, state=None, *, dt=None, collaborative: bool = True):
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
            dt_t = dt[:, t:t + 1] if isinstance(dt, torch.Tensor) and dt.ndim == 2 else dt
            for i in range(n_agents):
                x_t = agent_inputs[i][:, t:t + 1]
                if collaborative:
                    other_bus = (total_bus - prev_bus[i]).unsqueeze(1)
                    bus_msg = self.bus_in[i](other_bus)
                    if self.bus_scale is not None:
                        bus_msg = self.bus_scale[i] * bus_msg
                    x_t = x_t + bus_msg
                h_t, agent_states[i], rates_t, events_t = self.agents[i](
                    x_t, agent_states[i], dt=dt_t, return_events=True
                )
                outputs[i].append(h_t)
                step_rates.append(rates_t.mean())
                raw_bus = self.bus_out[i](events_t.squeeze(1))
                next_bus.append(Spike.apply(raw_bus))
            prev_bus = next_bus
            bus_history.append(torch.stack(prev_bus, dim=1))
            all_rates.append(torch.stack(step_rates))

        stacked_outputs = [torch.cat(o, dim=1) for o in outputs]
        bus_packets = torch.stack(bus_history, dim=1)
        mean_rates = torch.stack(all_rates, dim=0).mean(dim=0)
        return stacked_outputs, (agent_states, prev_bus), mean_rates, bus_packets

    def report_budget(self, weight_bytes: int = 1, state_element_bytes: int = 2) -> dict[str, int]:
        params = sum(p.numel() for p in self.parameters())
        state_bytes = sum(a.state_bytes(state_element_bytes) for a in self.agents)
        bus_state_bytes = len(self.agents) * self.bus_bytes_per_step
        return {
            'params': params,
            'estimated_weight_bytes': params * weight_bytes,
            'state_bytes_per_session': state_bytes + bus_state_bytes,
            'bus_bytes_per_agent_step': self.bus_bytes_per_step,
            'total_bus_bytes_per_step': len(self.agents) * self.bus_bytes_per_step,
        }
