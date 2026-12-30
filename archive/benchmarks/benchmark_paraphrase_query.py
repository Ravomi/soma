"""Benchmark paraphrase-invariant memory retrieval (Issue #15).

Facts are written with canonical key tokens ``(OP_WRITE, KEY_i, VAL_v)``,
followed by distractors, then queried using one of three phrasings:
  1. ``canonical``:        ``[Q_CANON,    KEY_i, Q_END]`` (exact token match)
  2. ``seen_paraphrase``:  ``[Q_PARA_A,   SYN_i, Q_ASK_A]`` (synonym token + phrasing A)
  3. ``heldout_paraphrase``: ``[Q_PARA_B, SYN_i, Q_ASK_B]`` (unseen combination:
     synonym ``SYN_i`` in template B; template B is trained only with
     canonical ``KEY_j`` tokens so individual tokens are all in-vocab while
     the ``(template_B, SYN_i)`` paraphrase pair is strictly held out!)

Compares:
  - ``token_id_address``: exact token-ID keyed table (fails when surface token != KEY_i)
  - ``learned_context_address``: learned key/query projection over written (k, v) memory
  - ``soma_static``: plain ``SomaCore(dynamic_decay=False)``
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma_core import SomaCore, SomaCoreConfig

NUM_KEYS = 4
NUM_VALS = 4

OP_WRITE = 0
TOK_KEYS = [1, 2, 3, 4]          # canonical key tokens
TOK_SYNS = [5, 6, 7, 8]          # synonym key tokens (different token IDs!)
TOK_VALS = [9, 10, 11, 12]       # value tokens
TOK_DIST_A = 13
TOK_DIST_B = 14
TOK_Q_CANON = 15
TOK_Q_END = 16
TOK_Q_PARA_A = 17
TOK_Q_ASK_A = 18
TOK_Q_PARA_B = 19
TOK_Q_ASK_B = 20
VOCAB_SIZE = 21

DISTRACTOR_LEN = 6
# 4 writes * 3 tokens + 6 distractors + 3 query tokens = 21
SEQ_LEN = NUM_KEYS * 3 + DISTRACTOR_LEN + 3
WRITE_SPAN_END = NUM_KEYS * 3
QUERY_KEY_POS = SEQ_LEN - 2


def build_sequence(
    key_order: list[int],
    vals: list[int],
    distractors: list[int],
    query_key_idx: int,
    query_style: str,
) -> list[int]:
    seq: list[int] = []
    for k_idx in key_order:
        seq.extend([OP_WRITE, TOK_KEYS[k_idx], TOK_VALS[vals[k_idx]]])
    seq.extend(distractors)
    if query_style == 'canonical':
        seq.extend([TOK_Q_CANON, TOK_KEYS[query_key_idx], TOK_Q_END])
    elif query_style == 'canonical_tmpl_b':
        # Seen during training so Q_PARA_B / Q_ASK_B are known framing tokens,
        # without ever pairing them with SYN_i during training.
        seq.extend([TOK_Q_PARA_B, TOK_KEYS[query_key_idx], TOK_Q_ASK_B])
    elif query_style == 'seen_paraphrase':
        seq.extend([TOK_Q_PARA_A, TOK_SYNS[query_key_idx], TOK_Q_ASK_A])
    elif query_style == 'heldout_paraphrase':
        seq.extend([TOK_Q_PARA_B, TOK_SYNS[query_key_idx], TOK_Q_ASK_B])
    else:
        raise ValueError(f'Unknown query_style: {query_style}')
    return seq


def generate_batch(
    batch_size: int,
    *,
    query_style: str,
    generator: torch.Generator,
    force_alt_vals: bool = False,
    base_vals: torch.Tensor | None = None,
    base_orders: list[list[int]] | None = None,
    base_dists: list[list[int]] | None = None,
    base_qkeys: list[int] | None = None,
):
    seqs = []
    targets = []
    orders = []
    dists = []
    qkeys = []
    all_vals = []

    for b in range(batch_size):
        if base_orders is not None:
            order = base_orders[b]
        else:
            order = torch.randperm(NUM_KEYS, generator=generator).tolist()
        if base_vals is not None:
            vals = base_vals[b].tolist()
            if force_alt_vals:
                vals = [(v + 1) % NUM_VALS for v in vals]
        else:
            vals = torch.randint(0, NUM_VALS, (NUM_KEYS,), generator=generator).tolist()
        if base_dists is not None:
            dist = base_dists[b]
        else:
            dist = torch.randint(
                TOK_DIST_A, TOK_DIST_B + 1, (DISTRACTOR_LEN,), generator=generator
            ).tolist()
        if base_qkeys is not None:
            q_idx = base_qkeys[b]
        else:
            q_idx = int(torch.randint(0, NUM_KEYS, (1,), generator=generator).item())

        style = query_style
        if query_style == 'train_mix':
            r = float(torch.rand(1, generator=generator).item())
            if r < 0.35:
                style = 'canonical'
            elif r < 0.65:
                style = 'seen_paraphrase'
            else:
                style = 'canonical_tmpl_b'

        seqs.append(build_sequence(order, vals, dist, q_idx, style))
        targets.append(vals[q_idx])
        orders.append(order)
        dists.append(dist)
        qkeys.append(q_idx)
        all_vals.append(vals)

    return (
        torch.tensor(seqs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        {
            'orders': orders,
            'dists': dists,
            'qkeys': qkeys,
            'vals': torch.tensor(all_vals, dtype=torch.long),
        },
    )


class TokenIdAddressModel:
    """Zero-parameter exact token-ID keyed memory table."""

    def parameters(self):
        return []

    def state_bytes(self, element_bytes: int = 2) -> int:
        # 4 entries storing (key_token_id, val_id)
        return NUM_KEYS * 2 * element_bytes

    def predict(self, tokens: torch.Tensor) -> torch.Tensor:
        preds = []
        for b in range(tokens.size(0)):
            seq = tokens[b].tolist()
            table: dict[int, int] = {}
            for pos in range(0, WRITE_SPAN_END, 3):
                if seq[pos] == OP_WRITE:
                    table[seq[pos + 1]] = seq[pos + 2] - TOK_VALS[0]
            q_tok = seq[QUERY_KEY_POS]
            # Exact token-ID lookup: misses when q_tok is a synonym token!
            preds.append(table.get(q_tok, 0))
        return torch.tensor(preds, dtype=torch.long)


class LearnedContextAddressModel(nn.Module):
    """Associative memory with learned key/query embeddings + dot-product addressing."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.width = width
        self.embed = nn.Embedding(VOCAB_SIZE, width)
        self.key_proj = nn.Linear(width, width, bias=False)
        self.query_proj = nn.Linear(width, width, bias=False)
        self.val_proj = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, NUM_VALS)
        nn.init.normal_(self.embed.weight, std=0.2)

    def state_bytes(self, element_bytes: int = 2) -> int:
        # 4 stored (key, val) vectors of size width
        return NUM_KEYS * 2 * self.width * element_bytes

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # Extract written (key_tok, val_tok) pairs
        k_toks = tokens[:, 1:WRITE_SPAN_END:3]  # (B, NUM_KEYS)
        v_toks = tokens[:, 2:WRITE_SPAN_END:3]  # (B, NUM_KEYS)
        keys = F.normalize(self.key_proj(self.embed(k_toks)), dim=-1)  # (B, K, W)
        vals = self.val_proj(self.embed(v_toks))  # (B, K, W)

        # Readout query token embedding directly (plus minimal template context)
        q_tok = tokens[:, QUERY_KEY_POS]
        q_vec = F.normalize(self.query_proj(self.embed(q_tok)), dim=-1).unsqueeze(1)  # (B, 1, W)
        attn = (q_vec @ keys.transpose(-1, -2)).squeeze(1) * 8.0  # (B, K)
        weights = attn.softmax(dim=-1)  # (B, K)
        retrieved = torch.bmm(weights.unsqueeze(1), vals).squeeze(1)  # (B, W)
        return self.head(retrieved)


class SomaStaticLM(nn.Module):
    """Plain SomaCore(dynamic_decay=False) over the discrete token stream."""

    def __init__(self, width: int = 32, layers: int = 1):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, width)
        nn.init.normal_(self.embed.weight, std=0.2)
        self.core = SomaCore(
            SomaCoreConfig(width=width, num_hidden_layers=layers, dynamic_decay=False)
        )
        self.head = nn.Linear(width, NUM_VALS)

    def state_bytes(self, element_bytes: int = 2) -> int:
        return self.core.state_bytes(element_bytes=element_bytes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        h, _, _ = self.core(x)
        return self.head(h[:, -1, :])


def _eval_model(mode: str, model, seed: int, eval_size: int = 256) -> dict:
    gen = torch.Generator().manual_seed(seed * 1000 + 999)
    # Generate one shared base set of facts/orders/distractors/query-keys
    tok_canon, y_true, meta = generate_batch(eval_size, query_style='canonical', generator=gen)
    tok_seen, _, _ = generate_batch(
        eval_size,
        query_style='seen_paraphrase',
        generator=gen,
        base_vals=meta['vals'],
        base_orders=meta['orders'],
        base_dists=meta['dists'],
        base_qkeys=meta['qkeys'],
    )
    tok_held, _, _ = generate_batch(
        eval_size,
        query_style='heldout_paraphrase',
        generator=gen,
        base_vals=meta['vals'],
        base_orders=meta['orders'],
        base_dists=meta['dists'],
        base_qkeys=meta['qkeys'],
    )
    tok_opp, y_opp, _ = generate_batch(
        eval_size,
        query_style='seen_paraphrase',
        generator=gen,
        base_vals=meta['vals'],
        force_alt_vals=True,
        base_orders=meta['orders'],
        base_dists=meta['dists'],
        base_qkeys=meta['qkeys'],
    )

    def _pred(toks: torch.Tensor) -> torch.Tensor:
        if mode == 'token_id_address':
            return model.predict(toks)
        with torch.no_grad():
            return model(toks).argmax(dim=-1)

    p_canon = _pred(tok_canon)
    p_seen = _pred(tok_seen)
    p_held = _pred(tok_held)
    p_opp = _pred(tok_opp)

    return {
        'canonical_acc': (p_canon == y_true).float().mean().item() * 100.0,
        'seen_paraphrase_acc': (p_seen == y_true).float().mean().item() * 100.0,
        'heldout_paraphrase_acc': (p_held == y_true).float().mean().item() * 100.0,
        'same_fact_phrase_consistency': (p_canon == p_seen).float().mean().item() * 100.0,
        'opposite_fact_paired_acc': ((p_seen == y_true) & (p_opp == y_opp)).float().mean().item() * 100.0,
    }


def run_single(
    *,
    mode: str,
    seed: int,
    steps: int = 250,
    batch_size: int = 32,
    width: int = 32,
    layers: int = 1,
    lr: float = 1e-2,
    eval_size: int = 256,
) -> dict:
    torch.manual_seed(seed)
    if mode == 'token_id_address':
        model = TokenIdAddressModel()
        params = 0
        state_fp16 = model.state_bytes(2)
    elif mode == 'learned_context_address':
        model = LearnedContextAddressModel(width=width)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        tr_gen = torch.Generator().manual_seed(seed * 1000 + 1)
        model.train()
        for _ in range(steps):
            toks, y, _ = generate_batch(batch_size, query_style='train_mix', generator=tr_gen)
            loss = F.cross_entropy(model(toks), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        params = sum(p.numel() for p in model.parameters())
        state_fp16 = model.state_bytes(2)
    elif mode == 'soma_static':
        model = SomaStaticLM(width=width, layers=layers)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        tr_gen = torch.Generator().manual_seed(seed * 1000 + 1)
        model.train()
        for _ in range(steps):
            toks, y, _ = generate_batch(batch_size, query_style='train_mix', generator=tr_gen)
            loss = F.cross_entropy(model(toks), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        params = sum(p.numel() for p in model.parameters())
        state_fp16 = model.state_bytes(2)
    else:
        raise ValueError(f'Unknown mode: {mode}')

    metrics = _eval_model(mode, model, seed=seed, eval_size=eval_size)
    return {
        'mode': mode,
        'seed': seed,
        'steps': steps,
        'params': params,
        'state_bytes_fp16': state_fp16,
        **{k: round(v, 2) for k, v in metrics.items()},
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Benchmark paraphrase-invariant memory retrieval.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--steps', type=int, default=250)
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
    for mode in ('token_id_address', 'learned_context_address', 'soma_static'):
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
        for mode in ('token_id_address', 'learned_context_address', 'soma_static'):
            subset = [r for r in rows if r['mode'] == mode]
            print(
                f"{mode}: canon={statistics.mean(r['canonical_acc'] for r in subset):.2f}% | "
                f"seen_para={statistics.mean(r['seen_paraphrase_acc'] for r in subset):.2f}% | "
                f"heldout_para={statistics.mean(r['heldout_paraphrase_acc'] for r in subset):.2f}% | "
                f"consist={statistics.mean(r['same_fact_phrase_consistency'] for r in subset):.2f}% | "
                f"opp_pair={statistics.mean(r['opposite_fact_paired_acc'] for r in subset):.2f}% | "
                f"params={subset[0]['params']} | state_fp16={subset[0]['state_bytes_fp16']}B"
            )


if __name__ == '__main__':
    main()
