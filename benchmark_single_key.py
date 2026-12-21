"""Single-key, zero-interference diagnostic for write / hold / readout bottlenecks.

Tokens (vocab=6):
    0: write bit 0
    1: write bit 1
    2: silent pad (no interference)
    3: query
    4: answer 0
    5: answer 1
"""
import argparse
import json
import random

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma_core import SomaCore, SomaCoreConfig

WRITE_0, WRITE_1, PAD_TOK, QUERY, ANS_0, ANS_1 = 0, 1, 2, 3, 4, 5
VOCAB_SIZE = 6


class SingleKeySomaLM(nn.Module):
    def __init__(self, config: SomaCoreConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(VOCAB_SIZE, config.width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.core = SomaCore(config)

    def forward(self, input_ids, state=None):
        x = self.embedding(input_ids)
        h, next_state, rates = self.core(x, state)
        logits = F.linear(h, self.embedding.weight)
        return logits, next_state, rates


def make_episodes(count, max_dist, seed, *, min_dist=1, overwrite=False):
    """Build single-key sequences with zero distractor keys.

    If ``overwrite`` is True, sample two independent bits. The write gap is one
    or two steps independent of retention distance, including the evaluation
    gap of two even for immediate queries.
    """
    rng = random.Random(seed)
    rows = []
    # Distance measured from the *last* write token to the query token.
    dists = []
    for _ in range(count):
        dist = rng.randint(min_dist, max_dist)
        bit = rng.randrange(2)
        if overwrite:
            first_bit = rng.randrange(2)
            pre = rng.randint(1, 2)
            row = [first_bit] + [PAD_TOK] * (pre - 1) + [bit] + [PAD_TOK] * (dist - 1) + [QUERY, ANS_0 + bit]
        else:
            row = [bit] + [PAD_TOK] * (dist - 1) + [QUERY, ANS_0 + bit]
        rows.append(row)
        dists.append(dist)
    return rows, dists


def make_fixed_distance_batch(dist, count, seed, *, overwrite_opposite=False):
    rng = random.Random(seed)
    rows, bits = [], []
    for _ in range(count):
        bit = rng.randrange(2)
        if overwrite_opposite:
            first_bit = 1 - bit
            # Keep total pad identical after the *final* write at dist steps before QUERY.
            row = [first_bit, PAD_TOK, bit] + [PAD_TOK] * (dist - 1) + [QUERY, ANS_0 + bit]
        else:
            row = [bit] + [PAD_TOK] * (dist - 1) + [QUERY, ANS_0 + bit]
        rows.append(row)
        bits.append(bit)
    return torch.tensor(rows), torch.tensor(bits)


def _pad_batch(rows):
    max_len = max(len(r) for r in rows)
    x = torch.full((len(rows), max_len - 1), PAD_TOK, dtype=torch.long)
    y = torch.full((len(rows), max_len - 1), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        seq = torch.tensor(r, dtype=torch.long)
        x[i, : len(r) - 1] = seq[:-1]
        # Only supervise the answer token right after QUERY.
        y[i, len(r) - 2] = seq[-1]
    return x, y


def train_model(model, *, steps, batch_size, max_dist, seed, lr, device, overwrite=False):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    last_loss = 0.0
    for step in range(steps):
        rows, _ = make_episodes(batch_size, max_dist, seed + step * 31, overwrite=overwrite)
        x, y = _pad_batch(rows)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = loss.item()
    return last_loss


def fit_ridge_probe(x_train, y_train, x_test, y_test, lam=1e-2):
    """Linear ridge probe with binary labels {0, 1}."""
    x_mu = x_train.mean(dim=0, keepdim=True)
    xc_tr = x_train - x_mu
    xc_te = x_test - x_mu
    y_f = y_train.float() * 2.0 - 1.0
    d = xc_tr.size(1)
    a = xc_tr.t() @ xc_tr + lam * torch.eye(d, dtype=xc_tr.dtype)
    b = xc_tr.t() @ y_f
    w = torch.linalg.solve(a, b)
    pred = (xc_te @ w >= 0).long()
    return (pred == y_test).float().mean().item()


@torch.inference_mode()
def evaluate_distance(model, dist, count, seed, device, *, overwrite_opposite=False):
    model.eval()
    tr_rows, tr_bits = make_fixed_distance_batch(
        dist, count, seed, overwrite_opposite=overwrite_opposite
    )
    te_rows, te_bits = make_fixed_distance_batch(
        dist, count, seed + 10000, overwrite_opposite=overwrite_opposite
    )

    def extract(rows):
        inp = rows[:, :-1].to(device)
        # Pre-query state: everything up to (excluding) QUERY.
        pre_inp = rows[:, :-2].to(device)
        logits, _, _ = model(inp)
        # Backbone predicts the answer token at QUERY position (last step of inp).
        ans_logits = logits[:, -1, ANS_0:ANS_1 + 1]
        preds = ans_logits.argmax(dim=-1).cpu()
        _, states, _ = model(pre_inp)
        # Inspect layer-0 voltage and spikes (and last-layer voltage if >1 layer).
        v0, s0 = states[0][0].cpu().float(), states[0][1].cpu().float()
        return preds, v0, s0

    _, v0_tr, s0_tr = extract(tr_rows)
    preds_te, v0_te, s0_te = extract(te_rows)

    backbone_acc = (preds_te == te_bits).float().mean().item()
    v_probe = fit_ridge_probe(v0_tr, tr_bits, v0_te, te_bits)
    s_probe = fit_ridge_probe(s0_tr, tr_bits, s0_te, te_bits)
    return {
        'distance': dist,
        'backbone_acc': round(100.0 * backbone_acc, 2),
        'l0_voltage_probe_acc': round(100.0 * v_probe, 2),
        'l0_spike_probe_acc': round(100.0 * s_probe, 2),
        'readout_gap': round(100.0 * (v_probe - backbone_acc), 2),
    }


def diagnose_mode(args, mode, seed, device):
    torch.manual_seed(seed)
    dynamic = mode == 'dynamic'
    cfg = SomaCoreConfig(
        width=args.width,
        num_hidden_layers=args.layers,
        dynamic_decay=dynamic,
        voltage_clamp=args.voltage_clamp,
        hard_sigmoid=args.hard_sigmoid,
    )
    model = SingleKeySomaLM(cfg).to(device)
    train_loss = train_model(
        model,
        steps=args.steps,
        batch_size=args.batch,
        max_dist=max(args.distances),
        seed=seed * 1000,
        lr=args.lr,
        device=device,
        overwrite=args.overwrite,
    )
    results = [
        evaluate_distance(
            model,
            d,
            args.eval_count,
            seed * 1000 + 50000 + d,
            device,
            overwrite_opposite=args.overwrite,
        )
        for d in args.distances
    ]
    return {
        'mode': mode,
        'seed': seed,
        'overwrite': args.overwrite,
        'width': args.width,
        'layers': args.layers,
        'hard_sigmoid': args.hard_sigmoid,
        'voltage_clamp': args.voltage_clamp,
        'params': sum(p.numel() for p in model.parameters()),
        'state_bytes_fp32': model.core.state_bytes(4),
        'train_steps': args.steps,
        'last_train_loss': round(train_loss, 4),
        'results': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', default=['static', 'dynamic'], choices=('static', 'dynamic'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--distances', type=int, nargs='+', default=[1, 4, 8, 16, 32, 64])
    parser.add_argument('--width', type=int, default=48)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--eval-count', type=int, default=512)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--overwrite', action='store_true', help='Train with random prior writes and evaluate opposite prior writes')
    parser.add_argument('--hard-sigmoid', action='store_true')
    parser.add_argument('--voltage-clamp', type=float, default=4.0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out', help='Optional JSONL output path')
    args = parser.parse_args()

    out_fh = open(args.out, 'w', encoding='utf-8') if args.out else None
    try:
        for seed in args.seeds:
            for mode in args.modes:
                row = diagnose_mode(args, mode, seed, torch.device(args.device))
                line = json.dumps(row, ensure_ascii=False)
                print(line, flush=True)
                if out_fh:
                    out_fh.write(line + '\n')
                    out_fh.flush()
    finally:
        if out_fh:
            out_fh.close()


if __name__ == '__main__':
    main()
