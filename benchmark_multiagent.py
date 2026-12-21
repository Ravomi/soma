"""Equal-budget benchmark comparing mono vs fast/slow multi-agent Soma cores.

Evaluates three modes on a lightweight, vocabulary-free dynamic user-interest
and short-term noise stream (stable preference topics, occasional drift
overwrites, and frequent distractor/noise events):

  1. ``mono``: single ``SomaCore(dynamic_decay=False)`` whose width is sized
     so total parameters closely match the corresponding two-agent model.
  2. ``multi_collab``: fast/slow ``MultiAgentSoma(collaborative=True)`` linked
     by a binary spike bus of width ``--bus-widths``.
  3. ``multi_iso``: fast/slow ``MultiAgentSoma(collaborative=False)`` ablation
     with zero cross-agent bus communication.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma_core import MultiAgentSoma, SomaCore, SomaCoreConfig

NUM_TOPICS = 4
NUM_VALUES = 4
NOISE_DIM = 4
EVENT_TYPES = 3  # 0: WRITE, 1: NOISE, 2: QUERY
INPUT_DIM = EVENT_TYPES + NUM_TOPICS + NUM_VALUES + NOISE_DIM

EVENT_WRITE = 0
EVENT_NOISE = 1
EVENT_QUERY = 2

DEFAULT_BUS_WIDTHS = (16, 32, 64)
ALL_MODES = ('mono', 'multi_collab', 'multi_iso')
ALL_STREAM_MODES = ('homogeneous', 'complementary')


def split_complementary_views(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an interest event stream into complementary partial observations.

    Agent 0 (fast / readout target) observes NOISE and QUERY steps only; WRITE
    steps are masked to zeros. Agent 1 (slow / attribute memory) observes WRITE
    steps only; NOISE and QUERY steps are masked to zeros.
    """
    is_write = x[..., EVENT_WRITE:EVENT_WRITE + 1] > 0.5
    x_agent0 = torch.where(is_write, torch.zeros_like(x), x)
    x_agent1 = torch.where(is_write, x, torch.zeros_like(x))
    return x_agent0, x_agent1


def _prepare_model_input(x: torch.Tensor, *, mode: str, stream_mode: str):
    if stream_mode == 'homogeneous':
        return x
    if stream_mode == 'complementary':
        x0, x1 = split_complementary_views(x)
        return x0 if mode == 'mono' else [x0, x1]
    raise ValueError(f'Unknown stream_mode: {stream_mode}')


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def generate_interest_batch(
    batch: int,
    seq_len: int,
    seed: int,
    *,
    num_topics: int = NUM_TOPICS,
    num_values: int = NUM_VALUES,
    noise_dim: int = NOISE_DIM,
    p_write: float = 0.18,
    p_noise: float = 0.47,
    device: str | torch.device = 'cpu',
):
    """Generate a vocabulary-free user-interest + short-term noise batch.

    Sequence layout:
      - Steps ``0 .. min(num_topics, seq_len) - 1``: initial WRITE for each
        topic so every preference starts defined.
      - Remaining steps: stochastic mix of WRITE (drift overwrite that flips
        the topic to a different value), NOISE (distractor event that must not
        alter any preference), and QUERY (readout of the topic's current value).

    Returns:
        x: ``(B, T, INPUT_DIM)`` float tensor of event features.
        targets: ``(B, T)`` long tensor of ground-truth values (``-100`` on
            non-QUERY steps).
        stable_mask: ``(B, T)`` bool mask for QUERY steps before a topic's
            preference has ever drifted.
        drift_mask: ``(B, T)`` bool mask for QUERY steps after a topic's
            preference has been overwritten.
    """
    if seq_len < 1 or batch < 1:
        raise ValueError('batch and seq_len must be positive')

    gen = torch.Generator(device='cpu').manual_seed(seed)
    in_dim = EVENT_TYPES + num_topics + num_values + noise_dim
    x = torch.zeros(batch, seq_len, in_dim, dtype=torch.float32)
    targets = torch.full((batch, seq_len), -100, dtype=torch.long)
    stable_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    drift_mask = torch.zeros(batch, seq_len, dtype=torch.bool)

    current_val = torch.zeros(batch, num_topics, dtype=torch.long)
    drifted = torch.zeros(batch, num_topics, dtype=torch.bool)
    topic_offset = EVENT_TYPES
    value_offset = topic_offset + num_topics
    noise_offset = value_offset + num_values

    warmup = min(num_topics, seq_len)
    for t in range(warmup):
        vals = torch.randint(0, num_values, (batch,), generator=gen)
        current_val[:, t] = vals
        b_idx = torch.arange(batch)
        x[b_idx, t, EVENT_WRITE] = 1.0
        x[b_idx, t, topic_offset + t] = 1.0
        x[b_idx, t, value_offset + vals] = 1.0

    for t in range(warmup, seq_len):
        u = torch.rand(batch, generator=gen)
        topics = torch.randint(0, num_topics, (batch,), generator=gen)
        write_mask = u < p_write
        noise_mask = (u >= p_write) & (u < p_write + p_noise)
        query_mask = ~(write_mask | noise_mask)

        if write_mask.any():
            b_idx = write_mask.nonzero(as_tuple=False).squeeze(-1)
            tp = topics[b_idx]
            old = current_val[b_idx, tp]
            # Guarantee drift overwrites actually change the preference value.
            delta = torch.randint(1, num_values, (b_idx.numel(),), generator=gen)
            new_val = (old + delta) % num_values
            current_val[b_idx, tp] = new_val
            drifted[b_idx, tp] = True
            x[b_idx, t, EVENT_WRITE] = 1.0
            x[b_idx, t, topic_offset + tp] = 1.0
            x[b_idx, t, value_offset + new_val] = 1.0

        if noise_mask.any():
            b_idx = noise_mask.nonzero(as_tuple=False).squeeze(-1)
            tp = topics[b_idx]
            rand_val = torch.randint(0, num_values, (b_idx.numel(),), generator=gen)
            x[b_idx, t, EVENT_NOISE] = 1.0
            x[b_idx, t, topic_offset + tp] = 1.0
            x[b_idx, t, value_offset + rand_val] = 1.0
            x[b_idx, t, noise_offset:noise_offset + noise_dim] = torch.randn(
                b_idx.numel(), noise_dim, generator=gen
            )

        if query_mask.any():
            b_idx = query_mask.nonzero(as_tuple=False).squeeze(-1)
            tp = topics[b_idx]
            x[b_idx, t, EVENT_QUERY] = 1.0
            x[b_idx, t, topic_offset + tp] = 1.0
            targets[b_idx, t] = current_val[b_idx, tp]
            is_drifted = drifted[b_idx, tp]
            drift_mask[b_idx, t] = is_drifted
            stable_mask[b_idx, t] = ~is_drifted

    return (
        x.to(device),
        targets.to(device),
        stable_mask.to(device),
        drift_mask.to(device),
    )


class MonoInterestModel(nn.Module):
    """Single ``SomaCore(dynamic_decay=False)`` for vocabulary-free streams."""

    def __init__(
        self,
        width: int,
        num_hidden_layers: int,
        *,
        in_dim: int = INPUT_DIM,
        num_values: int = NUM_VALUES,
        voltage_clamp: float | None = 4.0,
    ):
        super().__init__()
        self.width = width
        self.num_hidden_layers = num_hidden_layers
        self.in_proj = nn.Linear(in_dim, width)
        self.core = SomaCore(
            SomaCoreConfig(
                width=width,
                num_hidden_layers=num_hidden_layers,
                dynamic_decay=False,
                voltage_clamp=voltage_clamp,
            )
        )
        self.head = nn.Linear(width, num_values)

    @property
    def bus_bytes_per_step(self) -> int:
        return 0

    @property
    def state_bytes_fp16(self) -> int:
        return self.core.state_bytes(element_bytes=2)

    def forward(self, x):
        h = self.in_proj(x)
        out, _, rates = self.core(h)
        return self.head(out), rates.mean()


class MultiAgentInterestModel(nn.Module):
    """Fast/slow ``MultiAgentSoma`` wrapper for vocabulary-free streams."""

    def __init__(
        self,
        width: int,
        num_hidden_layers: int,
        bus_width: int,
        *,
        collaborative: bool = True,
        gated_bus: bool = False,
        bus_gate_init: float = 0.0,
        target_agent: int | None = None,
        in_dim: int = INPUT_DIM,
        num_values: int = NUM_VALUES,
        voltage_clamp: float | None = 4.0,
    ):
        super().__init__()
        if target_agent is not None and target_agent not in (0, 1):
            raise ValueError('target_agent must be 0, 1, or None')
        self.width = width
        self.num_hidden_layers = num_hidden_layers
        self.bus_width = bus_width
        self.collaborative = collaborative
        self.gated_bus = gated_bus
        self.target_agent = target_agent
        self.in_proj = nn.Linear(in_dim, width)
        fast = SomaCoreConfig(
            width=width,
            num_hidden_layers=num_hidden_layers,
            dynamic_decay=False,
            voltage_clamp=voltage_clamp,
            decay_init_range=(-1.0, 1.0),
        )
        slow = SomaCoreConfig(
            width=width,
            num_hidden_layers=num_hidden_layers,
            dynamic_decay=False,
            voltage_clamp=voltage_clamp,
            decay_init_range=(2.0, 4.0),
        )
        self.multi = MultiAgentSoma(
            [fast, slow],
            bus_width=bus_width,
            gated_bus=gated_bus,
            bus_gate_init=bus_gate_init,
        )
        head_in = width if target_agent is not None else 2 * width
        self.head = nn.Linear(head_in, num_values)

    @property
    def bus_bytes_per_step(self) -> int:
        if not self.collaborative:
            return 0
        return len(self.multi.agents) * self.multi.bus_bytes_per_step

    @property
    def state_bytes_fp16(self) -> int:
        return self.multi.report_budget(weight_bytes=1, state_element_bytes=2)[
            'state_bytes_per_session'
        ]

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            h = [self.in_proj(view) for view in x]
        else:
            h = self.in_proj(x)
        outputs, _, rates, _ = self.multi(h, collaborative=self.collaborative)
        if self.target_agent is not None:
            feat = outputs[self.target_agent]
        else:
            feat = torch.cat(outputs, dim=-1)
        return self.head(feat), rates.mean()


def find_matched_mono_width(
    target_params: int,
    num_hidden_layers: int,
    *,
    in_dim: int = INPUT_DIM,
    num_values: int = NUM_VALUES,
    voltage_clamp: float | None = 4.0,
) -> int:
    """Find the mono ``SomaCore`` width whose total params best match target."""
    lo, hi = 1, max(8, int(math.sqrt(max(target_params, 1))) * 2)

    def params_for(w: int) -> int:
        m = MonoInterestModel(
            w,
            num_hidden_layers,
            in_dim=in_dim,
            num_values=num_values,
            voltage_clamp=voltage_clamp,
        )
        return count_params(m)

    while params_for(hi) < target_params:
        hi *= 2

    while lo < hi:
        mid = (lo + hi) // 2
        if params_for(mid) < target_params:
            lo = mid + 1
        else:
            hi = mid

    candidates = [w for w in (lo - 1, lo, lo + 1) if w >= 1]
    return min(candidates, key=lambda w: abs(params_for(w) - target_params))


def _masked_accuracy(preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> float:
    count = int(mask.sum().item())
    if count == 0:
        return 0.0
    correct = int((preds[mask] == targets[mask]).sum().item())
    return correct / count


def evaluate_model(
    model: nn.Module,
    seed: int,
    batch: int,
    seq_len: int,
    device: str | torch.device,
    *,
    mode: str = 'mono',
    stream_mode: str = 'homogeneous',
) -> dict:
    model.eval()
    with torch.no_grad():
        x, targets, stable_mask, drift_mask = generate_interest_batch(
            batch=batch,
            seq_len=seq_len,
            seed=seed,
            device=device,
        )
        model_input = _prepare_model_input(x, mode=mode, stream_mode=stream_mode)
        logits, spike_rate = model(model_input)
        query_mask = stable_mask | drift_mask
        if query_mask.any():
            loss = F.cross_entropy(logits[query_mask], targets[query_mask]).item()
        else:
            loss = 0.0
        preds = logits.argmax(dim=-1)
        overall_acc = _masked_accuracy(preds, targets, query_mask)
        stable_acc = _masked_accuracy(preds, targets, stable_mask)
        drift_acc = _masked_accuracy(preds, targets, drift_mask)
    return {
        'test_loss': round(float(loss), 6),
        'overall_acc': round(float(overall_acc), 6),
        'stable_acc': round(float(stable_acc), 6),
        'drift_acc': round(float(drift_acc), 6),
        'mean_spike_rate': round(float(spike_rate.item()), 6),
    }


def run_single(
    mode: str,
    seed: int,
    width: int,
    layers: int,
    bus_width: int,
    steps: int,
    batch: int,
    seq_len: int,
    lr: float,
    device: str | torch.device,
    *,
    gated_bus: bool = False,
    bus_gate_init: float = 0.0,
    stream_mode: str = 'homogeneous',
) -> dict:
    if stream_mode not in ALL_STREAM_MODES:
        raise ValueError(f'Unknown stream_mode: {stream_mode}')
    target_agent = 0 if stream_mode == 'complementary' else None
    torch.manual_seed(seed)
    if mode == 'mono':
        ref_multi = MultiAgentInterestModel(
            width,
            layers,
            bus_width,
            collaborative=True,
            gated_bus=gated_bus,
            bus_gate_init=bus_gate_init,
            target_agent=target_agent,
        )
        matched_width = find_matched_mono_width(count_params(ref_multi), layers)
        model = MonoInterestModel(matched_width, layers).to(device)
        reported_bus_width = 0
    elif mode == 'multi_collab':
        model = MultiAgentInterestModel(
            width,
            layers,
            bus_width,
            collaborative=True,
            gated_bus=gated_bus,
            bus_gate_init=bus_gate_init,
            target_agent=target_agent,
        ).to(device)
        reported_bus_width = bus_width
    elif mode == 'multi_iso':
        model = MultiAgentInterestModel(
            width,
            layers,
            bus_width,
            collaborative=False,
            gated_bus=gated_bus,
            bus_gate_init=bus_gate_init,
            target_agent=target_agent,
        ).to(device)
        reported_bus_width = bus_width
    else:
        raise ValueError(f'Unknown mode: {mode}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    base_train_seed = seed * 100000 + 1
    for step in range(steps):
        x, targets, stable_mask, drift_mask = generate_interest_batch(
            batch=batch,
            seq_len=seq_len,
            seed=base_train_seed + step,
            device=device,
        )
        model_input = _prepare_model_input(x, mode=mode, stream_mode=stream_mode)
        logits, _ = model(model_input)
        query_mask = stable_mask | drift_mask
        if not query_mask.any():
            continue
        loss = F.cross_entropy(logits[query_mask], targets[query_mask])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    test_seed = seed * 100000 + 99999
    metrics = evaluate_model(
        model,
        test_seed,
        max(batch, 8),
        seq_len,
        device,
        mode=mode,
        stream_mode=stream_mode,
    )

    return {
        'mode': mode,
        'stream_mode': stream_mode,
        'gated_bus': bool(gated_bus) if mode != 'mono' else False,
        'seed': seed,
        'width': model.width,
        'layers': layers,
        'bus_width': reported_bus_width,
        'params': count_params(model),
        'state_bytes_fp16': model.state_bytes_fp16,
        'bus_bytes_per_step': model.bus_bytes_per_step,
        'mean_spike_rate': metrics['mean_spike_rate'],
        'train_steps': steps,
        'test_loss': metrics['test_loss'],
        'overall_acc': metrics['overall_acc'],
        'stable_acc': metrics['stable_acc'],
        'drift_acc': metrics['drift_acc'],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Equal-budget mono vs fast/slow multi-agent Soma benchmark.'
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument(
        '--bus-widths',
        nargs='+',
        type=int,
        default=list(DEFAULT_BUS_WIDTHS),
    )
    parser.add_argument(
        '--gated-bus',
        action='store_true',
        help='Enable learnable per-channel zero-init bus reception scaling.',
    )
    parser.add_argument(
        '--bus-gate-init',
        type=float,
        default=0.0,
        help='Initial value for bus_scale when --gated-bus is set.',
    )
    parser.add_argument(
        '--stream-mode',
        choices=ALL_STREAM_MODES,
        default='homogeneous',
        help='homogeneous (shared input) or complementary (partial views, target readout).',
    )
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--seq-len', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--smoke', action='store_true', help='Tiny CPU sanity run')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--out', type=str, default=None, help='Optional JSONL output path')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    steps = 2 if args.smoke else args.steps
    batch = 4 if args.smoke else args.batch
    seq_len = 24 if args.smoke else args.seq_len

    lines = []
    for seed in args.seeds:
        for bus_width in args.bus_widths:
            for mode in ALL_MODES:
                record = run_single(
                    mode=mode,
                    seed=seed,
                    width=args.width,
                    layers=args.layers,
                    bus_width=bus_width,
                    steps=steps,
                    batch=batch,
                    seq_len=seq_len,
                    lr=args.lr,
                    device=args.device,
                    gated_bus=args.gated_bus,
                    bus_gate_init=args.bus_gate_init,
                    stream_mode=args.stream_mode,
                )
                line = json.dumps(record, sort_keys=False)
                lines.append(line)
                print(line, flush=True)

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
