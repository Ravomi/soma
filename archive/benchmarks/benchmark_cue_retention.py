"""Benchmark task-cue modulation of membrane decay speed (Issue #13).

Compares paired event streams with IDENTICAL distractor length and noise
tokens, differing only in a task cue token placed before the distractor span:
  - ``CUE_HOLD``: retain the pre-cue bit across the distractor span
  - ``CUE_RESET``: forget/suppress the pre-cue bit (predict ``FORGOT``)
  - ``CUE_NEUTRAL``: neutral control cue (probe-only, not trained)

Also includes a post-distractor cue leak-check control where the cue appears
only AFTER the distractor span; membrane potential differences before the cue
must be exactly ``0.0``.

Models:
  - ``static_decay``: ``decay = sigmoid(decay_logit)``
  - ``cue_gated_decay``: ``decay = sigmoid(decay_logit + decay_proj(norm(x)))``
    (zero-initialized ``decay_proj`` for clean single-variable comparison)
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma import Spike

TOK_BIT_0 = 0
TOK_BIT_1 = 1
TOK_CUE_HOLD = 2
TOK_CUE_RESET = 3
TOK_CUE_NEUTRAL = 4
TOK_NOISE_A = 5
TOK_NOISE_B = 6
TOK_QUERY = 7
VOCAB_SIZE = 8

CLASS_BIT_0 = 0
CLASS_BIT_1 = 1
CLASS_FORGOT = 2
NUM_CLASSES = 3


@dataclass
class CueRetentionConfig:
    width: int = 32
    num_hidden_layers: int = 1
    dynamic_decay: bool = False
    decay_init_range: tuple[float, float] = (-1.0, 2.0)


class CueSpikingBlock(nn.Module):
    """Minimal LIF block with optional input/cue-modulated decay."""

    def __init__(self, cfg: CueRetentionConfig):
        super().__init__()
        w = cfg.width
        self.dynamic_decay = cfg.dynamic_decay
        self.norm = nn.RMSNorm(w)
        self.current = nn.Linear(w, w, bias=False)
        self.recurrent = nn.Linear(w, w, bias=False)
        self.readout = nn.Linear(w, w, bias=False)
        lo, hi = cfg.decay_init_range
        self.decay_logit = nn.Parameter(torch.linspace(lo, hi, w))
        if self.dynamic_decay:
            self.decay_proj = nn.Linear(w, w, bias=False)
            nn.init.zeros_(self.decay_proj.weight)
        else:
            self.decay_proj = None

    def forward(self, x: torch.Tensor, state=None, *, return_traces: bool = False):
        normed = self.norm(x)
        currents = self.current(normed)
        if state is None:
            voltage = torch.zeros_like(currents[:, 0])
            spikes = torch.zeros_like(currents[:, 0])
        else:
            voltage, spikes = state

        if self.dynamic_decay:
            decays = (self.decay_proj(normed) + self.decay_logit).sigmoid()
        else:
            static_d = self.decay_logit.sigmoid().unsqueeze(0).expand(x.size(0), -1)

        events = []
        v_traces = [] if return_traces else None
        d_traces = [] if return_traces else None

        for t in range(currents.size(1)):
            decay = decays[:, t] if self.dynamic_decay else static_d
            voltage = decay * voltage + currents[:, t] + self.recurrent(spikes)
            drive = voltage - 1.0
            fired = Spike.apply(drive)
            voltage = voltage - fired
            spikes = fired
            events.append(spikes)
            if return_traces:
                v_traces.append(voltage)
                d_traces.append(decay)

        events = torch.stack(events, dim=1)
        out = x + self.readout(events)
        if return_traces:
            return (
                out,
                (voltage, spikes),
                torch.stack(v_traces, dim=1),
                torch.stack(d_traces, dim=1),
            )
        return out, (voltage, spikes)


class CueRetentionModel(nn.Module):
    def __init__(self, cfg: CueRetentionConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(VOCAB_SIZE, cfg.width)
        nn.init.normal_(self.embed.weight, std=0.2)
        self.layers = nn.ModuleList(
            CueSpikingBlock(cfg) for _ in range(cfg.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(cfg.width)
        self.head = nn.Linear(cfg.width, NUM_CLASSES)

    def forward(self, tokens: torch.Tensor, *, return_layer0_traces: bool = False):
        h = self.embed(tokens)
        v0_trace = None
        d0_trace = None
        for i, layer in enumerate(self.layers):
            if return_layer0_traces and i == 0:
                h, _, v0_trace, d0_trace = layer(h, return_traces=True)
            else:
                h, _ = layer(h)
        logits = self.head(self.norm(h))
        if return_layer0_traces:
            return logits, v0_trace, d0_trace
        return logits

    def state_bytes(self, element_bytes: int = 4) -> int:
        return 2 * self.cfg.num_hidden_layers * self.cfg.width * element_bytes


def generate_paired_streams(
    num_pairs: int,
    *,
    distractor_len: int = 12,
    cue_after_distractor: bool = False,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Generate paired HOLD / RESET / NEUTRAL streams sharing identical noise.

    Layout (``cue_after_distractor=False``):
      ``[BIT_b, CUE, NOISE_1, ..., NOISE_L, QUERY]``
    Layout (``cue_after_distractor=True`` — leak check):
      ``[BIT_b, NOISE_1, ..., NOISE_L, CUE, QUERY]``
    """
    seq_len = distractor_len + 3
    bits = torch.randint(0, 2, (num_pairs,), generator=generator)
    noise = torch.randint(TOK_NOISE_A, TOK_NOISE_B + 1, (num_pairs, distractor_len), generator=generator)

    def _build(cue_tok: int) -> torch.Tensor:
        seq = torch.empty(num_pairs, seq_len, dtype=torch.long)
        seq[:, 0] = bits
        if cue_after_distractor:
            seq[:, 1:1 + distractor_len] = noise
            seq[:, 1 + distractor_len] = cue_tok
        else:
            seq[:, 1] = cue_tok
            seq[:, 2:2 + distractor_len] = noise
        seq[:, -1] = TOK_QUERY
        return seq

    return {
        'bits': bits,
        'hold_tokens': _build(TOK_CUE_HOLD),
        'reset_tokens': _build(TOK_CUE_RESET),
        'neutral_tokens': _build(TOK_CUE_NEUTRAL),
        'hold_targets': bits.clone(),
        'reset_targets': torch.full((num_pairs,), CLASS_FORGOT, dtype=torch.long),
    }


def fit_eval_linear_probe(
    v_train: torch.Tensor,
    y_train: torch.Tensor,
    v_eval: torch.Tensor,
    y_eval: torch.Tensor,
    *,
    reg: float = 1e-2,
) -> float:
    """Closed-form ridge linear probe predicting binary bit {0, 1} from voltage."""
    x_tr = torch.cat([v_train, torch.ones(v_train.size(0), 1)], dim=1)
    x_ev = torch.cat([v_eval, torch.ones(v_eval.size(0), 1)], dim=1)
    target_tr = y_train.float().unsqueeze(1) * 2.0 - 1.0  # {-1, +1}
    eye = torch.eye(x_tr.size(1))
    eye[-1, -1] = 0.0  # don't regularize bias
    w = torch.linalg.solve(x_tr.T @ x_tr + reg * eye, x_tr.T @ target_tr)
    pred = (x_ev @ w).squeeze(1) >= 0.0
    return (pred.long() == y_eval).float().mean().item() * 100.0


def run_leak_check(model: CueRetentionModel, *, distractor_len: int = 12, seed: int = 0) -> float:
    """Verify membrane potential before a post-distractor cue has 0.0 diff."""
    gen = torch.Generator().manual_seed(seed)
    batch = generate_paired_streams(
        16, distractor_len=distractor_len, cue_after_distractor=True, generator=gen
    )
    cue_pos = 1 + distractor_len
    model.eval()
    with torch.no_grad():
        _, v_hold, _ = model(batch['hold_tokens'], return_layer0_traces=True)
        _, v_reset, _ = model(batch['reset_tokens'], return_layer0_traces=True)
    return (v_hold[:, :cue_pos] - v_reset[:, :cue_pos]).abs().max().item()


def run_single(
    *,
    mode: str,
    seed: int,
    steps: int = 250,
    batch_pairs: int = 16,
    distractor_len: int = 12,
    width: int = 32,
    layers: int = 1,
    lr: float = 1e-2,
    eval_pairs: int = 128,
) -> dict:
    if mode not in ('static_decay', 'cue_gated_decay'):
        raise ValueError(f'Unknown mode: {mode}')

    dynamic = mode == 'cue_gated_decay'
    torch.manual_seed(seed)
    cfg = CueRetentionConfig(width=width, num_hidden_layers=layers, dynamic_decay=dynamic)
    model = CueRetentionModel(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    train_gen = torch.Generator().manual_seed(seed * 1000 + 1)
    model.train()
    for _ in range(steps):
        pair = generate_paired_streams(
            batch_pairs, distractor_len=distractor_len, generator=train_gen
        )
        tokens = torch.cat([pair['hold_tokens'], pair['reset_tokens']], dim=0)
        targets = torch.cat([pair['hold_targets'], pair['reset_targets']], dim=0)
        logits = model(tokens)[:, -1, :]
        loss = F.cross_entropy(logits, targets)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    probe_tr_gen = torch.Generator().manual_seed(seed * 1000 + 500)
    eval_gen = torch.Generator().manual_seed(seed * 1000 + 999)
    end_idx = 1 + distractor_len  # last distractor step before QUERY

    with torch.no_grad():
        tr_pair = generate_paired_streams(
            eval_pairs, distractor_len=distractor_len, generator=probe_tr_gen
        )
        ev_pair = generate_paired_streams(
            eval_pairs, distractor_len=distractor_len, generator=eval_gen
        )

        _, v_tr_hold, _ = model(tr_pair['hold_tokens'], return_layer0_traces=True)
        _, v_tr_reset, _ = model(tr_pair['reset_tokens'], return_layer0_traces=True)
        _, v_tr_neut, _ = model(tr_pair['neutral_tokens'], return_layer0_traces=True)

        l_hold, v_ev_hold, d_ev_hold = model(ev_pair['hold_tokens'], return_layer0_traces=True)
        l_reset, v_ev_reset, d_ev_reset = model(ev_pair['reset_tokens'], return_layer0_traces=True)
        _, v_ev_neut, d_ev_neut = model(ev_pair['neutral_tokens'], return_layer0_traces=True)

        hold_acc = (l_hold[:, -1].argmax(dim=-1) == ev_pair['hold_targets']).float().mean().item() * 100.0
        reset_acc = (l_reset[:, -1].argmax(dim=-1) == ev_pair['reset_targets']).float().mean().item() * 100.0
        overall_acc = 0.5 * (hold_acc + reset_acc)

        probe_hold = fit_eval_linear_probe(
            v_tr_hold[:, end_idx], tr_pair['bits'], v_ev_hold[:, end_idx], ev_pair['bits']
        )
        probe_reset = fit_eval_linear_probe(
            v_tr_reset[:, end_idx], tr_pair['bits'], v_ev_reset[:, end_idx], ev_pair['bits']
        )
        probe_neut = fit_eval_linear_probe(
            v_tr_neut[:, end_idx], tr_pair['bits'], v_ev_neut[:, end_idx], ev_pair['bits']
        )

        mean_decay_hold = d_ev_hold[:, 1:end_idx + 1].mean().item()
        mean_decay_reset = d_ev_reset[:, 1:end_idx + 1].mean().item()
        mean_decay_neut = d_ev_neut[:, 1:end_idx + 1].mean().item()

    leak_diff = run_leak_check(model, distractor_len=distractor_len, seed=seed * 1000 + 777)

    return {
        'mode': mode,
        'seed': seed,
        'steps': steps,
        'distractor_len': distractor_len,
        'params': sum(p.numel() for p in model.parameters()),
        'state_bytes_fp32': model.state_bytes(4),
        'hold_acc': round(hold_acc, 2),
        'reset_acc': round(reset_acc, 2),
        'overall_acc': round(overall_acc, 2),
        'probe_acc_hold_end': round(probe_hold, 2),
        'probe_acc_reset_end': round(probe_reset, 2),
        'probe_acc_neutral_end': round(probe_neut, 2),
        'probe_gap_hold_minus_reset': round(probe_hold - probe_reset, 2),
        'mean_decay_hold': round(mean_decay_hold, 4),
        'mean_decay_reset': round(mean_decay_reset, 4),
        'mean_decay_neutral': round(mean_decay_neut, 4),
        'leak_check_max_diff': leak_diff,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Benchmark cue-modulated decay retention.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--distractor-len', type=int, default=12)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--smoke', action='store_true', help='Quick smoke run (10 steps)')
    parser.add_argument('--out', type=str, default=None, help='Optional JSONL output path')
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    steps = 10 if args.smoke else args.steps
    eval_pairs = 32 if args.smoke else 128

    rows = []
    for mode in ('static_decay', 'cue_gated_decay'):
        for seed in args.seeds:
            row = run_single(
                mode=mode,
                seed=seed,
                steps=steps,
                distractor_len=args.distractor_len,
                width=args.width,
                layers=args.layers,
                lr=args.lr,
                eval_pairs=eval_pairs,
            )
            rows.append(row)
            print(json.dumps(row))

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')

    if len(args.seeds) > 1:
        print('--- summary (mean across seeds) ---')
        for mode in ('static_decay', 'cue_gated_decay'):
            subset = [r for r in rows if r['mode'] == mode]
            print(
                f"{mode}: overall={statistics.mean(r['overall_acc'] for r in subset):.2f}% "
                f"(hold={statistics.mean(r['hold_acc'] for r in subset):.2f}%, "
                f"reset={statistics.mean(r['reset_acc'] for r in subset):.2f}%) | "
                f"probe_hold={statistics.mean(r['probe_acc_hold_end'] for r in subset):.2f}%, "
                f"probe_reset={statistics.mean(r['probe_acc_reset_end'] for r in subset):.2f}%, "
                f"probe_neutral={statistics.mean(r['probe_acc_neutral_end'] for r in subset):.2f}% | "
                f"decay(H/R/N)={statistics.mean(r['mean_decay_hold'] for r in subset):.3f}/"
                f"{statistics.mean(r['mean_decay_reset'] for r in subset):.3f}/"
                f"{statistics.mean(r['mean_decay_neutral'] for r in subset):.3f} | "
                f"leak_max_diff={max(r['leak_check_max_diff'] for r in subset):.1f} | "
                f"params={subset[0]['params']}"
            )


if __name__ == '__main__':
    main()
