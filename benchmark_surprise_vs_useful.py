"""Spike-budget allocation benchmark: surprise vs useful events (Issue #24).

Two-channel stream with task marker deciding which channel is recalled:
  - t=0: task marker (0 or 1; or revealed at t=9 in leak-check mode)
  - t=3: channel 0 event (value ±1, common 80% / surprise 20% during training)
  - t=6: channel 1 event (value ±1, common 80% / surprise 20% during training)
  - t=15: query step (predict value bit of the marked / useful channel)

Compares ``unconstrained`` vs ``spike_budgeted`` (light L1 spike-rate penalty).
"""
import argparse
import json
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma_core import SomaCore, SomaCoreConfig

FEAT_DIM = 8
SEQ_LEN = 16
T_MARKER_EARLY = 0
T_CH0 = 3
T_CH1 = 6
T_MARKER_LATE = 9
T_QUERY = 15

IDX_M0, IDX_M1 = 0, 1
IDX_C0_EV, IDX_C0_VAL = 2, 3
IDX_C1_EV, IDX_C1_VAL = 4, 5
IDX_SURPRISE = 6
IDX_QUERY = 7

MODES = ('unconstrained', 'spike_budgeted')


def generate_batch(
    batch: int,
    seed: int,
    *,
    surprise_prob: float = 0.2,
    marker_late: bool = False,
):
    rng = random.Random(seed)
    x = torch.zeros(batch, SEQ_LEN, FEAT_DIM, dtype=torch.float32)
    y = torch.zeros(batch, dtype=torch.long)
    markers = torch.zeros(batch, dtype=torch.long)
    ch0_surprise = torch.zeros(batch, dtype=torch.long)
    ch1_surprise = torch.zeros(batch, dtype=torch.long)

    t_marker = T_MARKER_LATE if marker_late else T_MARKER_EARLY
    for b in range(batch):
        marker = rng.randrange(2)
        v0, v1 = rng.randrange(2), rng.randrange(2)
        s0 = int(rng.random() < surprise_prob)
        s1 = int(rng.random() < surprise_prob)

        x[b, t_marker, IDX_M0 if marker == 0 else IDX_M1] = 1.0
        x[b, T_CH0, IDX_C0_EV] = 1.0
        x[b, T_CH0, IDX_C0_VAL] = 1.0 if v0 == 1 else -1.0
        if s0:
            x[b, T_CH0, IDX_SURPRISE] = 1.0
        x[b, T_CH1, IDX_C1_EV] = 1.0
        x[b, T_CH1, IDX_C1_VAL] = 1.0 if v1 == 1 else -1.0
        if s1:
            x[b, T_CH1, IDX_SURPRISE] = 1.0
        x[b, T_QUERY, IDX_QUERY] = 1.0

        markers[b] = marker
        ch0_surprise[b] = s0
        ch1_surprise[b] = s1
        y[b] = v0 if marker == 0 else v1

    return x, y, markers, ch0_surprise, ch1_surprise


def generate_balanced_test(pairs_per_cell: int, seed: int):
    """Balanced 2×2 test matrix: {common, surprise} × {useful, useless}."""
    rng = random.Random(seed)
    xs, ys, markers, s0s, s1s = [], [], [], [], []
    # Four balanced combinations of (s0, s1); swapping marker keeps events identical.
    for s0 in (0, 1):
        for s1 in (0, 1):
            for _ in range(pairs_per_cell):
                v0, v1 = rng.randrange(2), rng.randrange(2)
                for marker in (0, 1):
                    row = torch.zeros(SEQ_LEN, FEAT_DIM, dtype=torch.float32)
                    row[T_MARKER_EARLY, IDX_M0 if marker == 0 else IDX_M1] = 1.0
                    row[T_CH0, IDX_C0_EV] = 1.0
                    row[T_CH0, IDX_C0_VAL] = 1.0 if v0 == 1 else -1.0
                    if s0:
                        row[T_CH0, IDX_SURPRISE] = 1.0
                    row[T_CH1, IDX_C1_EV] = 1.0
                    row[T_CH1, IDX_C1_VAL] = 1.0 if v1 == 1 else -1.0
                    if s1:
                        row[T_CH1, IDX_SURPRISE] = 1.0
                    row[T_QUERY, IDX_QUERY] = 1.0
                    xs.append(row)
                    ys.append(v0 if marker == 0 else v1)
                    markers.append(marker)
                    s0s.append(s0)
                    s1s.append(s1)
    return (
        torch.stack(xs),
        torch.tensor(ys, dtype=torch.long),
        torch.tensor(markers, dtype=torch.long),
        torch.tensor(s0s, dtype=torch.long),
        torch.tensor(s1s, dtype=torch.long),
    )


class SurpriseUsefulModel(nn.Module):
    """``SomaCore(dynamic_decay=False)`` exposing layer-0 spikes and window masking."""

    def __init__(self, width: int = 32, layers: int = 2):
        super().__init__()
        self.width = width
        self.layers = layers
        self.in_proj = nn.Linear(FEAT_DIM, width, bias=False)
        self.core = SomaCore(
            SomaCoreConfig(
                width=width,
                num_hidden_layers=layers,
                dynamic_decay=False,
                voltage_clamp=4.0,
            )
        )
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x, mask_times=None):
        """Optional ``mask_times``: 1D LongTensor of per-sample event step to zero in layer 0."""
        h = self.in_proj(x)
        layer0 = self.core.layers[0]
        _, _, rate0, events0 = layer0(h, state=None, return_events=True)
        if mask_times is not None:
            events_used = events0.clone()
            batch_idx = torch.arange(h.size(0), device=h.device)
            events_used[batch_idx, mask_times, :] = 0.0
        else:
            events_used = events0
        h = h + layer0.residual_scale * layer0.readout(events_used)

        rates = [rate0]
        for layer in self.core.layers[1:]:
            h, _, rate_l = layer(h, state=None)
            rates.append(rate_l)
        h = self.core.norm(h)
        logits = self.head(h[:, -1])
        return logits, torch.stack(rates), events0


def train_mode(
    mode: str,
    seed: int,
    *,
    width: int = 32,
    layers: int = 2,
    steps: int = 250,
    batch: int = 32,
    lr: float = 0.005,
    spike_l1: float = 0.5,
):
    torch.manual_seed(seed)
    model = SurpriseUsefulModel(width=width, layers=layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    for step in range(steps):
        x, y, _, _, _ = generate_batch(batch, seed=seed * 10000 + step, surprise_prob=0.2)
        logits, _, events0 = model(x)
        loss = F.cross_entropy(logits, y)
        if mode == 'spike_budgeted':
            # Use non-detached events0 so Spike.backward carries the budget gradient.
            loss = loss + spike_l1 * events0.mean()
        elif mode != 'unconstrained':
            raise ValueError(f'Unknown mode: {mode}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return model


@torch.inference_mode()
def evaluate(model: SurpriseUsefulModel, test_data):
    model.eval()
    x, y, markers, s0, s1 = test_data
    logits, rates, events0 = model(x)
    base_loss = F.cross_entropy(logits, y).item()
    preds = logits.argmax(dim=-1)
    ok = preds == y

    useful_s = torch.where(markers == 0, s0, s1)
    useless_s = torch.where(markers == 0, s1, s0)

    def pct(mask):
        return round(100.0 * ok[mask].float().mean().item(), 2)

    cell_acc = {
        'common_useful': pct(useful_s == 0),
        'surprise_useful': pct(useful_s == 1),
        'common_useless': pct(useless_s == 0),
        'surprise_useless': pct(useless_s == 1),
    }

    # Layer-0 mean spike count on channel 0 and channel 1 event steps.
    c0_spikes = events0[:, T_CH0, :].sum(dim=-1)
    c1_spikes = events0[:, T_CH1, :].sum(dim=-1)
    useful_spikes = torch.where(markers == 0, c0_spikes, c1_spikes)
    useless_spikes = torch.where(markers == 0, c1_spikes, c0_spikes)

    all_ev_spikes = torch.cat([c0_spikes, c1_spikes])
    all_ev_surp = torch.cat([s0, s1])
    common_mean = all_ev_spikes[all_ev_surp == 0].mean().item()
    surprise_mean = all_ev_spikes[all_ev_surp == 1].mean().item()

    # Matched-layer spike masking intervention (zeroing useful vs useless event step).
    useful_t = torch.where(markers == 0, torch.full_like(markers, T_CH0), torch.full_like(markers, T_CH1))
    useless_t = torch.where(markers == 0, torch.full_like(markers, T_CH1), torch.full_like(markers, T_CH0))
    both_have_spikes = (useful_spikes > 0) & (useless_spikes > 0)
    if int(both_have_spikes.sum()) > 0:
        x_m, y_m = x[both_have_spikes], y[both_have_spikes]
        u_t, ul_t = useful_t[both_have_spikes], useless_t[both_have_spikes]
        l_base = F.cross_entropy(model(x_m)[0], y_m).item()
        l_mask_u = F.cross_entropy(model(x_m, mask_times=u_t)[0], y_m).item()
        l_mask_ul = F.cross_entropy(model(x_m, mask_times=ul_t)[0], y_m).item()
        delta_useful = round(l_mask_u - l_base, 4)
        delta_useless = round(l_mask_ul - l_base, 4)
    else:
        delta_useful, delta_useless = 0.0, 0.0

    # Leak-check control: swap marker revealed strictly after both events (t=9).
    x_late_0, _, _, _, _ = generate_batch(16, seed=777, marker_late=True)
    x_late_0[:, T_MARKER_LATE, IDX_M0] = 1.0
    x_late_0[:, T_MARKER_LATE, IDX_M1] = 0.0
    x_late_1 = x_late_0.clone()
    x_late_1[:, T_MARKER_LATE, IDX_M0] = 0.0
    x_late_1[:, T_MARKER_LATE, IDX_M1] = 1.0
    ev_late_0 = model(x_late_0)[2][:, :T_MARKER_LATE, :]
    ev_late_1 = model(x_late_1)[2][:, :T_MARKER_LATE, :]
    leak_diff = (ev_late_0 - ev_late_1).abs().max().item()

    return {
        'overall_acc': round(100.0 * ok.float().mean().item(), 2),
        'base_loss': round(base_loss, 4),
        'mean_spike_rate': round(rates.mean().item(), 4),
        'cell_acc': cell_acc,
        'spikes_useful': round(useful_spikes.mean().item(), 3),
        'spikes_useless': round(useless_spikes.mean().item(), 3),
        'spikes_common': round(common_mean, 3),
        'spikes_surprise': round(surprise_mean, 3),
        'delta_loss_mask_useful': delta_useful,
        'delta_loss_mask_useless': delta_useless,
        'leak_pre_reveal_max_diff': leak_diff,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--spike-l1', type=float, default=0.5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    torch.set_num_threads(1)

    steps = 10 if args.smoke else args.steps
    batch = 8 if args.smoke else args.batch
    pairs_per_cell = 8 if args.smoke else 32

    test_data = generate_balanced_test(pairs_per_cell=pairs_per_cell, seed=2024)
    for seed in args.seeds:
        for mode in args.modes:
            model = train_mode(
                mode,
                seed,
                width=args.width,
                layers=args.layers,
                steps=steps,
                batch=batch,
                lr=args.lr,
                spike_l1=args.spike_l1,
            )
            metrics = evaluate(model, test_data)
            print(
                json.dumps(
                    {
                        'mode': mode,
                        'seed': seed,
                        'steps': steps,
                        'spike_l1': args.spike_l1 if mode == 'spike_budgeted' else 0.0,
                        **metrics,
                    }
                ),
                flush=True,
            )


if __name__ == '__main__':
    main(sys.argv[1:])
