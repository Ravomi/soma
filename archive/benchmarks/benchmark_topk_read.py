"""Benchmark train-time vs eval-time top-k memory read restriction (Issue #22).

2x2 factorial comparison on a candidate-record retrieval task:
  - Train modes: ``train_full`` vs ``train_topk`` (same initial weights,
    sample order, write rule, and training steps)
  - Eval modes:  ``eval_full`` vs ``eval_topk``
  - Evaluated on both in-distribution ``num_records=8`` and unseen scale
    ``num_records=16`` across ``k in (1, 2, 4)`` and seeds ``42 44 45``.

The scorer selects top-k records strictly from predicted scores (never using
the ground-truth target). Note that ``scoring_cost`` is always ``num_records``
because top-k still scores every candidate before filtering.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics

import torch
from torch import nn
from torch.nn import functional as F

MAX_KEYS = 24
NUM_VALS = 4


class TopKMemoryReader(nn.Module):
    """Minimal key-value memory bank with learned bilinear scorer."""

    def __init__(self, dim: int = 24):
        super().__init__()
        self.dim = dim
        self.key_embed = nn.Embedding(MAX_KEYS, dim)
        self.val_embed = nn.Embedding(NUM_VALS, dim)
        self.score_q = nn.Linear(dim, dim, bias=False)
        self.score_k = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, NUM_VALS)
        nn.init.normal_(self.key_embed.weight, std=0.3)
        nn.init.normal_(self.val_embed.weight, std=0.3)

    def score_all(self, keys: torch.Tensor, q_key: torch.Tensor) -> torch.Tensor:
        """Score all ``N`` records against ``q_key`` -> shape ``(B, N)``."""
        k_vec = self.score_k(self.key_embed(keys))           # (B, N, D)
        q_vec = self.score_q(self.key_embed(q_key)).unsqueeze(1)  # (B, 1, D)
        return (q_vec * k_vec).sum(dim=-1) / math.sqrt(self.dim)

    def forward(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        q_key: torch.Tensor,
        *,
        k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(logits, topk_indices)`` where ``topk_indices`` is ``None`` for full read."""
        scores = self.score_all(keys, q_key)  # (B, N)
        val_vecs = self.val_embed(vals)       # (B, N, D)

        if k is None or k >= keys.size(1):
            weights = scores.softmax(dim=-1)
            retrieved = torch.bmm(weights.unsqueeze(1), val_vecs).squeeze(1)
            return self.head(retrieved), None

        # Select top-k strictly from predicted scores (no ground-truth leak).
        top_scores, top_idx = torch.topk(scores, k=k, dim=-1)
        weights = top_scores.softmax(dim=-1)
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, self.dim)
        top_vals = val_vecs.gather(dim=1, index=gather_idx)
        retrieved = torch.bmm(weights.unsqueeze(1), top_vals).squeeze(1)
        return self.head(retrieved), top_idx


def generate_batch(
    batch_size: int,
    num_records: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate ``(keys, vals, q_key, target_idx, target_val)`` with unique keys."""
    if num_records > MAX_KEYS:
        raise ValueError(f'num_records ({num_records}) exceeds MAX_KEYS ({MAX_KEYS})')
    keys = torch.empty(batch_size, num_records, dtype=torch.long)
    for b in range(batch_size):
        perm = torch.randperm(MAX_KEYS, generator=generator)[:num_records]
        keys[b] = perm
    vals = torch.randint(0, NUM_VALS, (batch_size, num_records), generator=generator)
    target_idx = torch.randint(0, num_records, (batch_size,), generator=generator)
    row_idx = torch.arange(batch_size)
    q_key = keys[row_idx, target_idx]
    target_val = vals[row_idx, target_idx]
    return keys, vals, q_key, target_idx, target_val


def evaluate(
    model: TopKMemoryReader,
    *,
    num_records: int,
    eval_k: int | None,
    seed: int,
    eval_size: int = 256,
) -> dict:
    gen = torch.Generator().manual_seed(seed * 1000 + 999 + num_records)
    keys, vals, q_key, target_idx, target_val = generate_batch(eval_size, num_records, gen)
    model.eval()
    with torch.no_grad():
        logits, top_idx = model(keys, vals, q_key, k=eval_k)
        preds = logits.argmax(dim=-1)
        correct = preds == target_val
        accuracy = correct.float().mean().item() * 100.0
        if top_idx is None:
            in_topk = torch.ones(eval_size, dtype=torch.bool)
            read_count = num_records
        else:
            in_topk = (top_idx == target_idx.unsqueeze(1)).any(dim=1)
            read_count = eval_k
        target_in_topk = in_topk.float().mean().item() * 100.0
        if in_topk.any():
            acc_given_hit = correct[in_topk].float().mean().item() * 100.0
        else:
            acc_given_hit = 0.0

    return {
        'accuracy': round(accuracy, 2),
        'target_in_topk': round(target_in_topk, 2),
        'acc_given_hit': round(acc_given_hit, 2),
        'read_count': read_count,
        'scoring_cost': num_records,
    }


def train_model(
    *,
    seed: int,
    train_k: int | None,
    steps: int = 250,
    batch_size: int = 32,
    train_records: int = 8,
    dim: int = 24,
    lr: float = 1e-2,
) -> TopKMemoryReader:
    torch.manual_seed(seed)
    model = TopKMemoryReader(dim=dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed * 1000 + 1)

    model.train()
    for _ in range(steps):
        keys, vals, q_key, _, target_val = generate_batch(batch_size, train_records, gen)
        logits, _ = model(keys, vals, q_key, k=train_k)
        loss = F.cross_entropy(logits, target_val)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return model


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='2x2 train/eval top-k memory read benchmark.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--dim', type=int, default=24)
    parser.add_argument('--ks', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--eval-records', type=int, nargs='+', default=[8, 16])
    parser.add_argument('--smoke', action='store_true', help='Quick smoke run (10 steps)')
    parser.add_argument('--out', type=str, default=None, help='Optional JSONL output path')
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    steps = 10 if args.smoke else args.steps
    eval_size = 64 if args.smoke else 256

    rows = []
    for k in args.ks:
        for seed in args.seeds:
            m_full = train_model(
                seed=seed, train_k=None, steps=steps, batch_size=args.batch, dim=args.dim
            )
            m_topk = train_model(
                seed=seed, train_k=k, steps=steps, batch_size=args.batch, dim=args.dim
            )
            params = sum(p.numel() for p in m_full.parameters())
            for train_mode, model in (('train_full', m_full), ('train_topk', m_topk)):
                for eval_mode, eval_k in (('eval_full', None), ('eval_topk', k)):
                    for n_rec in args.eval_records:
                        metrics = evaluate(
                            model,
                            num_records=n_rec,
                            eval_k=eval_k,
                            seed=seed,
                            eval_size=eval_size,
                        )
                        row = {
                            'k': k,
                            'train_mode': train_mode,
                            'eval_mode': eval_mode,
                            'eval_records': n_rec,
                            'seed': seed,
                            'params': params,
                            **metrics,
                        }
                        rows.append(row)
                        print(json.dumps(row))

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')

    if len(args.seeds) > 1:
        print('--- summary (mean across seeds) ---')
        for n_rec in args.eval_records:
            for k in args.ks:
                print(f'[N={n_rec}, k={k}] (scoring_cost={n_rec})')
                for tm in ('train_full', 'train_topk'):
                    for em in ('eval_full', 'eval_topk'):
                        sub = [
                            r for r in rows
                            if r['eval_records'] == n_rec and r['k'] == k
                            and r['train_mode'] == tm and r['eval_mode'] == em
                        ]
                        print(
                            f"  {tm:10s} -> {em:9s}: acc={statistics.mean(r['accuracy'] for r in sub):6.2f}% | "
                            f"in_topk={statistics.mean(r['target_in_topk'] for r in sub):6.2f}% | "
                            f"acc|hit={statistics.mean(r['acc_given_hit'] for r in sub):6.2f}% | "
                            f"reads={sub[0]['read_count']}"
                        )


if __name__ == '__main__':
    main()
