"""Benchmark step-count decay vs continuous-time (dt) decay (Issue #12).

Compares:
  - ``step_decay``: ``decay * v`` (baseline matching ``SpikingBlock``)
  - ``dt_decay``:   ``decay^dt * v`` via ``exp(dt * logsigmoid(decay_logit))``
    where ``dt > 0`` is event elapsed time (NOT wall-clock time).

Two evaluations are performed:
  1. Paired silent-jump invariance: single jump ``dt = 8.0`` vs eight jumps
     ``dt = 1.0`` starting from the same membrane voltage, measuring the
     final voltage L-inf difference.
  2. Synthetic irregular-timestamp recall task: a bit is written at ``t = 0``
     followed by a silent gap whose total elapsed time ``T`` is split into a
     random number of irregular ``dt`` intervals (with optional ``T``-dependent
     expiration). Evaluates whether the model tracks elapsed time ``T``
     rather than event count.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma import Spike

# 3-class prediction target at QUERY: bit 0, bit 1, or EXPIRED (T > cutoff)
CLASS_BIT_0 = 0
CLASS_BIT_1 = 1
CLASS_EXPIRED = 2
NUM_CLASSES = 3

# Input features per event: [is_bit_0, is_bit_1, is_silent, is_query]
FEAT_DIM = 4


@dataclass
class DtDecayConfig:
    width: int = 32
    num_hidden_layers: int = 1
    decay_init_range: tuple[float, float] = (-2.0, 2.0)
    use_dt_decay: bool = False


class DtSpikingBlock(nn.Module):
    """SpikingBlock-equivalent LIF layer with optional continuous-time decay."""

    def __init__(self, width: int, *, use_dt_decay: bool = False, decay_init_range=(-2.0, 2.0)):
        super().__init__()
        self.width = width
        self.use_dt_decay = use_dt_decay
        self.norm = nn.RMSNorm(width)
        self.current = nn.Linear(width, width, bias=False)
        self.recurrent = nn.Linear(width, width, bias=False)
        self.readout = nn.Linear(width, width, bias=False)
        lo, hi = decay_init_range
        self.decay_logit = nn.Parameter(torch.linspace(lo, hi, width))

    def step_decay_factor(self, dt: torch.Tensor) -> torch.Tensor:
        """Compute per-step multiplicative decay factor of shape (B, width)."""
        if self.use_dt_decay:
            # Stable equivalent of sigmoid(decay_logit) ** dt
            log_d = F.logsigmoid(self.decay_logit).unsqueeze(0)
            return torch.exp(dt.unsqueeze(-1) * log_d)
        return self.decay_logit.sigmoid().unsqueeze(0).expand(dt.size(0), -1)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, state=None):
        """Run ``x`` of shape ``(B, T, width)`` with elapsed times ``dt`` of shape ``(B, T)``."""
        currents = self.current(self.norm(x))
        if state is None:
            voltage = torch.zeros_like(currents[:, 0])
            spikes = torch.zeros_like(currents[:, 0])
        else:
            voltage, spikes = state

        events = []
        for t in range(currents.size(1)):
            decay = self.step_decay_factor(dt[:, t])
            voltage = decay * voltage + currents[:, t] + self.recurrent(spikes)
            drive = voltage - 1.0
            fired = Spike.apply(drive)
            voltage = voltage - fired
            spikes = fired
            events.append(spikes)

        events = torch.stack(events, dim=1)
        out = x + self.readout(events)
        return out, (voltage, spikes), events.detach().mean()


class DtDecayClassifier(nn.Module):
    """Minimal event-stream classifier using step-count or continuous-time decay."""

    def __init__(self, cfg: DtDecayConfig):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(FEAT_DIM, cfg.width, bias=False)
        self.layers = nn.ModuleList(
            DtSpikingBlock(
                cfg.width,
                use_dt_decay=cfg.use_dt_decay,
                decay_init_range=cfg.decay_init_range,
            )
            for _ in range(cfg.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(cfg.width)
        self.head = nn.Linear(cfg.width, NUM_CLASSES)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, state=None):
        h = self.in_proj(x)
        states = []
        for i, layer in enumerate(self.layers):
            prev = None if state is None else state[i]
            h, next_s, _ = layer(h, dt, prev)
            states.append(next_s)
        logits = self.head(self.norm(h))
        return logits, states

    def state_bytes(self, element_bytes: int = 4) -> int:
        return 2 * self.cfg.num_hidden_layers * self.cfg.width * element_bytes


def measure_silent_jump_invariance(
    *,
    width: int = 16,
    use_dt_decay: bool,
    jump_total: float = 8.0,
    num_substeps: int = 8,
    seed: int = 0,
) -> float:
    """Measure final membrane voltage L-inf diff: single jump vs subdivided jumps.

    Starts from identical nonzero initial voltage ``v0`` (sub-threshold so no
    spike reset interferes), ``spikes = 0``, and zero input events.
    """
    torch.manual_seed(seed)
    block = DtSpikingBlock(
        width,
        use_dt_decay=use_dt_decay,
        decay_init_range=(-1.0, 2.0),
    ).eval()
    v0 = torch.empty(1, width).uniform_(0.2, 0.8)
    s0 = torch.zeros(1, width)

    x_one = torch.zeros(1, 1, width)
    dt_one = torch.tensor([[jump_total]], dtype=torch.float32)

    x_many = torch.zeros(1, num_substeps, width)
    dt_many = torch.full((1, num_substeps), jump_total / num_substeps, dtype=torch.float32)

    with torch.no_grad():
        _, (v_one, _), _ = block(x_one, dt_one, state=(v0.clone(), s0.clone()))
        _, (v_many, _), _ = block(x_many, dt_many, state=(v0.clone(), s0.clone()))

    return (v_one - v_many).abs().max().item()


def generate_irregular_recall_batch(
    batch_size: int,
    *,
    max_substeps: int = 8,
    fresh_range: tuple[float, float] = (0.5, 4.0),
    expired_range: tuple[float, float] = (6.0, 14.0),
    cutoff: float = 5.0,
    generator: torch.Generator | None = None,
    fixed_substeps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a batch of irregular-timestamp bit-recall sequences.

    Each sequence has padded length ``max_substeps + 2``:
      - step 0: ``WRITE(bit)`` with ``dt = 0`` (initial write)
      - steps ``1 .. k``: ``k`` silent intervals whose ``dt`` sum to ``T``
      - step ``k + 1``: ``QUERY`` with ``dt = 0`` (readout at time ``T``)

    Crucially, fresh sequences (``T <= cutoff``) can have *many* small silent
    steps while expired sequences (``T > cutoff``) can have *few* large steps,
    so event-count alone cannot distinguish fresh from expired.

    Returns:
        ``(x, dt, query_pos, targets, is_expired)``
    """
    seq_len = max_substeps + 2
    x = torch.zeros(batch_size, seq_len, FEAT_DIM, dtype=torch.float32)
    dt = torch.zeros(batch_size, seq_len, dtype=torch.float32)
    query_pos = torch.zeros(batch_size, dtype=torch.long)
    targets = torch.zeros(batch_size, dtype=torch.long)
    is_expired = torch.rand(batch_size, generator=generator) < 0.5
    bits = torch.randint(0, 2, (batch_size,), generator=generator)

    for b in range(batch_size):
        exp = bool(is_expired[b].item())
        bit = int(bits[b].item())
        x[b, 0, bit] = 1.0  # WRITE bit 0 or 1

        lo, hi = expired_range if exp else fresh_range
        total_t = lo + float(torch.rand(1, generator=generator).item()) * (hi - lo)

        if fixed_substeps is not None:
            k = fixed_substeps
            gaps = torch.full((k,), total_t / k, dtype=torch.float32)
        else:
            k = int(torch.randint(1, max_substeps + 1, (1,), generator=generator).item())
            raw = torch.rand(k, generator=generator) + 0.1
            gaps = raw * (total_t / raw.sum())

        for j in range(k):
            x[b, 1 + j, 2] = 1.0  # SILENT
            dt[b, 1 + j] = gaps[j]

        q_idx = 1 + k
        x[b, q_idx, 3] = 1.0  # QUERY
        query_pos[b] = q_idx
        targets[b] = CLASS_EXPIRED if exp else bit

    return x, dt, query_pos, targets, is_expired


def generate_paired_subdivision_batch(
    batch_size: int,
    *,
    num_substeps: int = 8,
    fresh_range: tuple[float, float] = (0.5, 4.0),
    expired_range: tuple[float, float] = (6.0, 14.0),
    generator: torch.Generator | None = None,
):
    """Same ``(bit, T)`` examples rendered as 1 jump vs ``num_substeps`` jumps."""
    bits = torch.randint(0, 2, (batch_size,), generator=generator)
    is_expired = torch.rand(batch_size, generator=generator) < 0.5
    seq_len = num_substeps + 2

    x_one = torch.zeros(batch_size, seq_len, FEAT_DIM, dtype=torch.float32)
    dt_one = torch.zeros(batch_size, seq_len, dtype=torch.float32)
    q_one = torch.full((batch_size,), 2, dtype=torch.long)

    x_many = torch.zeros(batch_size, seq_len, FEAT_DIM, dtype=torch.float32)
    dt_many = torch.zeros(batch_size, seq_len, dtype=torch.float32)
    q_many = torch.full((batch_size,), num_substeps + 1, dtype=torch.long)

    for b in range(batch_size):
        exp = bool(is_expired[b].item())
        bit = int(bits[b].item())
        lo, hi = expired_range if exp else fresh_range
        total_t = lo + float(torch.rand(1, generator=generator).item()) * (hi - lo)

        x_one[b, 0, bit] = 1.0
        x_one[b, 1, 2] = 1.0
        dt_one[b, 1] = total_t
        x_one[b, 2, 3] = 1.0

        x_many[b, 0, bit] = 1.0
        for j in range(num_substeps):
            x_many[b, 1 + j, 2] = 1.0
            dt_many[b, 1 + j] = total_t / num_substeps
        x_many[b, num_substeps + 1, 3] = 1.0

    return (x_one, dt_one, q_one), (x_many, dt_many, q_many)


def _gather_query_logits(logits: torch.Tensor, query_pos: torch.Tensor) -> torch.Tensor:
    idx = query_pos.view(-1, 1, 1).expand(-1, 1, logits.size(-1))
    return logits.gather(dim=1, index=idx).squeeze(1)


def run_single(
    *,
    mode: str,
    seed: int,
    steps: int = 200,
    batch_size: int = 32,
    width: int = 32,
    layers: int = 1,
    lr: float = 1e-2,
    eval_size: int = 256,
) -> dict:
    if mode not in ('step_decay', 'dt_decay'):
        raise ValueError(f'Unknown mode: {mode}')

    use_dt = mode == 'dt_decay'
    torch.manual_seed(seed)
    cfg = DtDecayConfig(width=width, num_hidden_layers=layers, use_dt_decay=use_dt)
    model = DtDecayClassifier(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    train_gen = torch.Generator().manual_seed(seed * 1000 + 1)
    model.train()
    for _ in range(steps):
        x, dt, q_pos, targets, _ = generate_irregular_recall_batch(
            batch_size, generator=train_gen
        )
        logits, _ = model(x, dt)
        q_logits = _gather_query_logits(logits, q_pos)
        loss = F.cross_entropy(q_logits, targets)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    eval_gen = torch.Generator().manual_seed(seed * 1000 + 999)
    with torch.no_grad():
        x, dt, q_pos, targets, is_expired = generate_irregular_recall_batch(
            eval_size, generator=eval_gen
        )
        logits, _ = model(x, dt)
        preds = _gather_query_logits(logits, q_pos).argmax(dim=-1)
        correct = preds == targets
        accuracy = correct.float().mean().item() * 100.0
        fresh_acc = correct[~is_expired].float().mean().item() * 100.0
        expired_acc = correct[is_expired].float().mean().item() * 100.0

        pair_gen = torch.Generator().manual_seed(seed * 1000 + 777)
        (x1, dt1, q1), (x8, dt8, q8) = generate_paired_subdivision_batch(
            eval_size, generator=pair_gen
        )
        l1 = _gather_query_logits(model(x1, dt1)[0], q1).argmax(dim=-1)
        l8 = _gather_query_logits(model(x8, dt8)[0], q8).argmax(dim=-1)
        subdivision_flip_rate = (l1 != l8).float().mean().item() * 100.0

    inv_linf = measure_silent_jump_invariance(
        width=width,
        use_dt_decay=use_dt,
        jump_total=8.0,
        num_substeps=8,
        seed=seed,
    )

    return {
        'mode': mode,
        'seed': seed,
        'steps': steps,
        'width': width,
        'layers': layers,
        'params': sum(p.numel() for p in model.parameters()),
        'state_bytes_fp32': model.state_bytes(element_bytes=4),
        'invariance_linf': round(inv_linf, 8),
        'accuracy': round(accuracy, 2),
        'fresh_acc': round(fresh_acc, 2),
        'expired_acc': round(expired_acc, 2),
        'subdivision_flip_rate': round(subdivision_flip_rate, 2),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Compare step-count decay vs dt decay.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--smoke', action='store_true', help='Quick smoke run (10 steps)')
    parser.add_argument('--out', type=str, default=None, help='Optional JSONL output path')
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    steps = 10 if args.smoke else args.steps
    eval_size = 64 if args.smoke else 256

    rows = []
    for mode in ('step_decay', 'dt_decay'):
        for seed in args.seeds:
            row = run_single(
                mode=mode,
                seed=seed,
                steps=steps,
                batch_size=args.batch,
                width=args.width,
                layers=args.layers,
                lr=args.lr,
                eval_size=eval_size,
            )
            rows.append(row)
            print(json.dumps(row))

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')

    if len(args.seeds) > 1:
        print('--- summary (mean across seeds) ---')
        for mode in ('step_decay', 'dt_decay'):
            subset = [r for r in rows if r['mode'] == mode]
            print(
                f"{mode}: acc={statistics.mean(r['accuracy'] for r in subset):.2f}% "
                f"(fresh={statistics.mean(r['fresh_acc'] for r in subset):.2f}%, "
                f"expired={statistics.mean(r['expired_acc'] for r in subset):.2f}%) | "
                f"inv_linf={statistics.mean(r['invariance_linf'] for r in subset):.6e} | "
                f"subdiv_flip={statistics.mean(r['subdivision_flip_rate'] for r in subset):.2f}% | "
                f"params={subset[0]['params']} | state_fp32={subset[0]['state_bytes_fp32']}B"
            )


if __name__ == '__main__':
    main()
