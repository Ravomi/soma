"""BPTT-free on-device online adaptation for user-interest drift & revisit (Issue #35).

Compares under matched budgets on the four-phase interest stream
(formation -> reinforcement/stable -> drift -> irregular cross-session dt gap -> revisit):
  - ``soma_frozen``: frozen ``SomaCore(dynamic_decay=False)`` backbone
  - ``soma_dt_frozen``: frozen backbone + continuous-time ``dt`` decay across silent gaps
  - ``soma_online_nlms``: frozen backbone + ``torch.no_grad()`` causal delayed-feedback
    NLMS / three-factor online readout calibration (explicit SRAM & MAC accounting)
  - ``soma_state_matched``: frozen wider ``SomaCore`` matching total SRAM bytes
    (recurrent state + plastic readout weights) of ``soma_online_nlms``
  - ``gru_matched``: parameter-matched ``nn.GRU`` baseline (frozen at eval)
"""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from benchmark_interest import (
    FEAT_DIM,
    GRUMatchedInterestModel,
    IDX_GAP,
    IDX_QUERY,
    NUM_TOPICS,
    PHASE_DRIFT,
    PHASE_REVISIT,
    PHASE_STABLE,
    SomaStaticInterestModel,
    _phase_accuracies,
    count_params,
    find_matched_gru_hidden,
    generate_sessions,
    split_seed,
)

ALL_MODES = (
    'soma_frozen',
    'soma_dt_frozen',
    'soma_online_nlms',
    'soma_state_matched',
    'gru_matched',
)


def generate_sessions_with_dt(
    batch: int,
    seq_len: int,
    seed: int,
    num_topics: int = NUM_TOPICS,
    gap_dt_choices=(2.0, 5.0, 10.0),
):
    """Wrap ``benchmark_interest.generate_sessions`` with irregular wall-clock ``dt``."""
    features, labels, phases = generate_sessions(batch, seq_len, seed, num_topics=num_topics)
    rng = random.Random(f'dt:{seed}')
    dt = torch.ones(batch, seq_len, dtype=torch.float32)
    g_idx = num_topics + 3
    for b in range(batch):
        for t in range(seq_len):
            if features[b, t, g_idx] > 0.5:
                dt[b, t] = float(rng.choice(gap_dt_choices))
    return features, labels, phases, dt


@torch.no_grad()
def forward_soma_core_dt(core, inputs, dt=None, state=None, use_dt_decay=False):
    """Run ``SomaCore`` with optional per-step continuous-time ``dt`` decay (no grad)."""
    x = inputs
    next_states = []
    for i, layer in enumerate(core.layers):
        currents = layer.current(layer.norm(x))
        if state is None:
            voltage = torch.zeros_like(currents[:, 0])
            spikes = torch.zeros_like(currents[:, 0])
        else:
            voltage, spikes = state[i]
        base_decay = layer.decay_logit.sigmoid()
        events = []
        seq_len = currents.size(1)
        for t in range(seq_len):
            u_t = currents[:, t]
            if use_dt_decay and dt is not None:
                dt_t = dt[:, t : t + 1]
                decay = base_decay.unsqueeze(0).pow(dt_t)
            else:
                decay = base_decay
            voltage = decay * voltage + u_t + layer.recurrent(spikes)
            if layer.voltage_clamp is not None:
                voltage = voltage.clamp(-layer.voltage_clamp, layer.voltage_clamp)
            drive = voltage - 1.0
            fired = (drive >= 0).to(u_t.dtype)
            voltage = voltage - fired
            if layer.voltage_clamp is not None:
                voltage = voltage.clamp(-layer.voltage_clamp, layer.voltage_clamp)
            spikes = fired
            events.append(spikes)
        events = torch.stack(events, dim=1)
        x = x + layer.residual_scale * layer.readout(events)
        next_states.append((voltage, spikes))
    return x, next_states


@torch.no_grad()
def eval_online_nlms(
    model: SomaStaticInterestModel,
    features: torch.Tensor,
    labels: torch.Tensor,
    phases: torch.Tensor,
    dt: torch.Tensor,
    *,
    use_dt_decay: bool = False,
    online_lr: float = 0.0,
    anchor_lambda: float = 0.02,
    eps: float = 1e-4,
    device: torch.device = torch.device('cpu'),
):
    """Strictly causal evaluation with optional ``dt`` decay and BPTT-free NLMS adaptation.

    At step ``t``:
      1. Predict ``logits_t = h_t @ W_{b,t}^T`` BEFORE seeing ``labels[b, t]``.
      2. Only if ``labels[b, t] != -100`` (feedback arrives after prediction), update
         per-session plastic readout ``W_{b,t}`` using normalized LMS (error-modulated
         Hebbian / three-factor delta rule) plus gentle anchoring toward frozen ``W_0``.
    Zero autograd graph, O(1) memory per session step, strictly isolated across batch rows.
    """
    model.eval()
    x = features.to(device)
    y = labels.to(device)
    p = phases.to(device)
    dt_d = dt.to(device)
    batch, seq_len, _ = x.shape
    width = model.width
    num_classes = model.head.out_features

    # Per-session plastic readout weights W[b]: (B, C, W). When online_lr == 0, stays equal to W_0.
    w0 = model.head.weight.detach().clone()  # (C, W)
    w_sess = w0.unsqueeze(0).expand(batch, -1, -1).clone()  # (B, C, W)

    # Backbone forward is frozen; we run step-by-step only for causal readout + update accounting.
    # For efficiency, run the frozen backbone once under no_grad (its weights never change).
    h_in = model.in_proj(x)
    t0 = time.perf_counter()
    h_seq, _ = forward_soma_core_dt(model.core, h_in, dt=dt_d, use_dt_decay=use_dt_decay)

    preds = torch.zeros(batch, seq_len, dtype=torch.long, device=device)
    update_count = 0
    for t in range(seq_len):
        h_t = h_seq[:, t, :]  # (B, W)
        # Step 1: predict STRICTLY before observing label[b, t].
        logits_t = torch.einsum('bw,bcw->bc', h_t, w_sess)
        preds[:, t] = logits_t.argmax(dim=-1)

        # Step 2: delayed feedback arrives after prediction; update W_sess with zero autograd.
        if online_lr > 0.0:
            y_t = y[:, t]
            mask = y_t != -100
            if mask.any():
                hm = h_t[mask]  # (K, W)
                lm = logits_t[mask]  # (K, C)
                ym = y_t[mask]  # (K,)
                probs = F.softmax(lm, dim=-1)
                target = F.one_hot(ym, num_classes=num_classes).to(probs.dtype)
                err = target - probs  # (K, C)
                norm = hm.square().sum(dim=-1, keepdim=True) + eps  # (K, 1)
                step_scale = (online_lr / norm).unsqueeze(-1)  # (K, 1, 1)
                delta = step_scale * err.unsqueeze(-1) * hm.unsqueeze(1)  # (K, C, W)
                # Anchor gently toward frozen W_0 to avoid catastrophic forgetting.
                w_m = w_sess[mask]
                w_sess[mask] = w_m + delta - anchor_lambda * (w_m - w0.unsqueeze(0))
                update_count += int(mask.sum().item())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    step_ms = elapsed_ms / max(1, batch * seq_len)

    # Online update MACs per feedback step: C*W (dot) + C*W (outer) + W (norm) + C*W (anchor)
    macs_per_feedback = (3 * num_classes * width + width) if online_lr > 0.0 else 0
    avg_update_macs_per_step = macs_per_feedback * (update_count / max(1, batch * seq_len))

    plastic_bytes_fp16 = (num_classes * width * 2) if online_lr > 0.0 else 0
    state_bytes_fp16 = model.state_bytes_fp16()
    total_sram_fp16 = state_bytes_fp16 + plastic_bytes_fp16

    accs = _phase_accuracies(preds.cpu(), labels, phases)
    return {
        **accs,
        'state_bytes_fp16': state_bytes_fp16,
        'plastic_bytes_fp16': plastic_bytes_fp16,
        'total_sram_fp16': total_sram_fp16,
        'avg_update_macs_per_step': round(avg_update_macs_per_step, 2),
        'step_ms': round(step_ms, 5),
        'feedback_updates': update_count,
    }


def train_backbone(model, seed: int, steps: int, batch: int, seq_len: int, lr: float, device: torch.device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    last_loss = 0.0
    for step in range(steps):
        x, y, _, _ = generate_sessions_with_dt(batch, seq_len, seed=split_seed(seed, 'train', step))
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    return last_loss


def find_state_matched_soma_width(base_width: int, layers: int, num_classes: int = 2) -> int:
    """Smallest Soma width whose recurrent state bytes >= base_state + plastic head bytes."""
    target_elements = 2 * layers * base_width + num_classes * base_width
    return math.ceil(target_elements / (2 * layers))


def eval_gru(model, features, labels, phases, device):
    model.eval()
    x = features.to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, _ = model(x)
    step_ms = (time.perf_counter() - t0) * 1000.0 / max(1, x.size(0) * x.size(1))
    accs = _phase_accuracies(logits.argmax(dim=-1).cpu(), labels, phases)
    sram = model.state_bytes_fp16()
    return {
        **accs,
        'state_bytes_fp16': sram,
        'plastic_bytes_fp16': 0,
        'total_sram_fp16': sram,
        'avg_update_macs_per_step': 0.0,
        'step_ms': round(step_ms, 5),
        'feedback_updates': 0,
    }


def run_seed(args, seed: int, device: torch.device):
    records = []
    te_x, te_y, te_p, te_dt = generate_sessions_with_dt(
        args.eval_batch, args.seq_len, seed=split_seed(seed, 'test')
    )

    # Train one shared frozen SomaCore backbone for soma_frozen / soma_dt_frozen / soma_online_nlms.
    need_shared = any(m in args.modes for m in ('soma_frozen', 'soma_dt_frozen', 'soma_online_nlms'))
    shared_soma = None
    shared_loss = 0.0
    if need_shared:
        torch.manual_seed(seed)
        shared_soma = SomaStaticInterestModel(args.width, args.layers).to(device)
        shared_loss = train_backbone(
            shared_soma, seed, args.steps, args.batch, args.seq_len, args.lr, device
        )
        shared_soma.eval().requires_grad_(False)

    for mode in args.modes:
        if mode == 'soma_frozen':
            res = eval_online_nlms(shared_soma, te_x, te_y, te_p, te_dt, use_dt_decay=False, online_lr=0.0, device=device)
            params, loss = count_params(shared_soma), shared_loss
        elif mode == 'soma_dt_frozen':
            res = eval_online_nlms(shared_soma, te_x, te_y, te_p, te_dt, use_dt_decay=True, online_lr=0.0, device=device)
            params, loss = count_params(shared_soma), shared_loss
        elif mode == 'soma_online_nlms':
            res = eval_online_nlms(
                shared_soma,
                te_x,
                te_y,
                te_p,
                te_dt,
                use_dt_decay=True,
                online_lr=args.online_lr,
                anchor_lambda=args.anchor_lambda,
                device=device,
            )
            params, loss = count_params(shared_soma), shared_loss
        elif mode == 'soma_state_matched':
            w_match = find_state_matched_soma_width(args.width, args.layers)
            torch.manual_seed(seed)
            m = SomaStaticInterestModel(w_match, args.layers).to(device)
            loss = train_backbone(m, seed, args.steps, args.batch, args.seq_len, args.lr, device)
            m.eval().requires_grad_(False)
            res = eval_online_nlms(m, te_x, te_y, te_p, te_dt, use_dt_decay=True, online_lr=0.0, device=device)
            params = count_params(m)
        elif mode == 'gru_matched':
            base_params = count_params(SomaStaticInterestModel(args.width, args.layers))
            h_gru = find_matched_gru_hidden(base_params, args.layers)
            torch.manual_seed(seed)
            g = GRUMatchedInterestModel(h_gru, args.layers).to(device)
            loss = train_backbone(g, seed, args.steps, args.batch, args.seq_len, args.lr, device)
            res = eval_gru(g, te_x, te_y, te_p, device)
            params = count_params(g)
        else:
            raise ValueError(f'Unknown mode: {mode}')

        records.append({
            'mode': mode,
            'seed': seed,
            'width': args.width,
            'layers': args.layers,
            'steps': args.steps,
            'online_lr': args.online_lr if mode == 'soma_online_nlms' else 0.0,
            'params': params,
            'last_train_loss': round(loss, 5),
            **res,
        })
    return records


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', default=list(ALL_MODES), choices=ALL_MODES)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 44, 45])
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--eval-batch', type=int, default=128)
    parser.add_argument('--seq-len', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--online-lr', type=float, default=0.5)
    parser.add_argument('--anchor-lambda', type=float, default=0.02)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--out', default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        args.steps = 3
        args.batch = 8
        args.eval_batch = 16
        args.seq_len = 32
    device = torch.device(args.device)
    torch.set_num_threads(1)
    all_records = []
    for seed in args.seeds:
        all_records.extend(run_seed(args, seed, device))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text('\n'.join(json.dumps(r) for r in all_records) + '\n', encoding='utf-8')
    else:
        for r in all_records:
            print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
