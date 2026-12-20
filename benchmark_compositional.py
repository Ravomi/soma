"""Benchmark Issue #14: compositional (entity, attribute) query readout.

Dataset of multiple entities (``E=4``) x attributes (``A=4``) -> values (``V=4``),
written in random order as 4-token events ``(op, entity, attr, val)`` mixed with
``OP_DIST`` distractors and ending in a compositional query ``(OP_QUERY, entity, attr)``.
Every sequence contains competing writes sharing the exact same attribute token
for two different entities, so an ``attr_only`` shortcut fails ~50% of the time.

A diagonal held-out split reserves 4 ``(entity, attr)`` combinations strictly
unseen during training (every entity and every attribute still appears in training
paired with other partners).

Compares:
  1. ``soma_static``: ``SomaCore(dynamic_decay=False)`` causal token backbone.
  2. ``factored_kv``: factored ``addr_e(entity) ⊗ addr_a(attr)`` gated-delta
     associative memory.
  Plus reports ``attr_only`` shortcut accuracy on both splits.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma_core import SomaCore, SomaCoreConfig

OP_WRITE = 0
OP_DIST = 1
OP_QUERY = 2

ENTITIES = (3, 4, 5, 6)
ATTRS = (7, 8, 9, 10)
VALUES = (11, 12, 13, 14)
VOCAB_SIZE = 15

NUM_ENTITIES = len(ENTITIES)
NUM_ATTRS = len(ATTRS)
NUM_VALUES = len(VALUES)

HELD_OUT_PAIRS = frozenset((ENTITIES[i], ATTRS[i]) for i in range(NUM_ENTITIES))
IN_DIST_PAIRS = tuple(
    (e, a)
    for e in ENTITIES
    for a in ATTRS
    if (e, a) not in HELD_OUT_PAIRS
)
HELD_OUT_LIST = tuple(sorted(HELD_OUT_PAIRS))

ALL_MODELS = ('soma_static', 'factored_kv')


def replay_label(ids: list[int]) -> int:
    """Reference interpreter returning ground-truth value for ``(OP_QUERY, e, a)``."""
    store: dict[tuple[int, int], int] = {}
    i = 0
    while i < len(ids):
        op = ids[i]
        if op == OP_QUERY:
            return store[(ids[i + 1], ids[i + 2])]
        ent, attr, val = ids[i + 1], ids[i + 2], ids[i + 3]
        if op == OP_WRITE:
            store[(ent, attr)] = val
        i += 4
    raise ValueError('Sequence missing OP_QUERY token')


def attr_only_predict(ids: list[int]) -> int:
    """Shortcut baseline: return the last value written for the queried attribute."""
    q_attr = ids[-1]
    last_val = VALUES[0]
    i = 0
    while i < len(ids):
        op = ids[i]
        if op == OP_QUERY:
            return last_val
        _, attr, val = ids[i + 1], ids[i + 2], ids[i + 3]
        if op == OP_WRITE and attr == q_attr:
            last_val = val
        i += 4
    return last_val


def generate_compositional_batch(
    batch: int,
    split: str,
    seed: int,
    *,
    n_extra_writes: int = 2,
    n_distractors: int = 4,
    device: str | torch.device = 'cpu',
):
    """Generate a compositional ``(entity, attr) -> value`` batch.

    Args:
        split: ``'train'`` (only in-distribution combos appear in writes & query),
            ``'in_dist'`` (queried pair from ``IN_DIST_PAIRS``), or
            ``'held_out'`` (queried pair strictly from ``HELD_OUT_PAIRS``).
    """
    if split not in ('train', 'in_dist', 'held_out'):
        raise ValueError(f'Unknown split: {split}')

    gen = torch.Generator(device='cpu').manual_seed(seed)
    n_events = 2 + n_extra_writes + n_distractors
    seq_len = n_events * 4 + 3

    ids = torch.empty(batch, seq_len, dtype=torch.long)
    targets = torch.empty(batch, dtype=torch.long)

    query_pool = HELD_OUT_LIST if split == 'held_out' else IN_DIST_PAIRS
    for b in range(batch):
        e_q, a_q = query_pool[int(torch.randint(0, len(query_pool), (1,), generator=gen).item())]
        other_entities = [e for e in ENTITIES if e != e_q]
        # For train/in_dist, ensure competing (e_other, a_q) stays inside IN_DIST_PAIRS.
        valid_others = [e for e in other_entities if (e, a_q) not in HELD_OUT_PAIRS]
        e_other = valid_others[int(torch.randint(0, len(valid_others), (1,), generator=gen).item())]

        v_target_idx = int(torch.randint(0, NUM_VALUES, (1,), generator=gen).item())
        v_other_idx = (v_target_idx + int(torch.randint(1, NUM_VALUES, (1,), generator=gen).item())) % NUM_VALUES
        v_target = VALUES[v_target_idx]
        v_other = VALUES[v_other_idx]

        events: list[tuple[int, int, int, int]] = [
            (OP_WRITE, e_q, a_q, v_target),
            (OP_WRITE, e_other, a_q, v_other),
        ]

        used_pairs = {(e_q, a_q), (e_other, a_q)}
        extra_pool = [p for p in IN_DIST_PAIRS if p not in used_pairs]
        extra_perm = torch.randperm(len(extra_pool), generator=gen).tolist()
        for idx in extra_perm[:n_extra_writes]:
            ee, aa = extra_pool[idx]
            vv = VALUES[int(torch.randint(0, NUM_VALUES, (1,), generator=gen).item())]
            events.append((OP_WRITE, ee, aa, vv))

        for _ in range(n_distractors):
            de, da = IN_DIST_PAIRS[int(torch.randint(0, len(IN_DIST_PAIRS), (1,), generator=gen).item())]
            dv = VALUES[int(torch.randint(0, NUM_VALUES, (1,), generator=gen).item())]
            events.append((OP_DIST, de, da, dv))

        order = torch.randperm(len(events), generator=gen).tolist()
        flat: list[int] = []
        for idx in order:
            flat.extend(events[idx])
        flat.extend((OP_QUERY, e_q, a_q))

        ids[b] = torch.tensor(flat, dtype=torch.long)
        targets[b] = v_target

    return ids.to(device), targets.to(device)


class SomaStaticCompositional(nn.Module):
    """Causal ``SomaCore(dynamic_decay=False)`` reading the final query token."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        width: int = 32,
        num_hidden_layers: int = 2,
    ):
        super().__init__()
        self.width = width
        self.embedding = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.core = SomaCore(
            SomaCoreConfig(
                width=width,
                num_hidden_layers=num_hidden_layers,
                dynamic_decay=False,
                voltage_clamp=4.0,
            )
        )
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.embedding.weight

    @property
    def state_bytes_fp16(self) -> int:
        return self.core.state_bytes(element_bytes=2)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        out, _, _ = self.core(x)
        return self.head(out[:, -1])


class FactoredKVMemory(nn.Module):
    """Factored ``addr_e(entity) ⊗ addr_a(attr)`` gated-delta associative memory."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        width: int = 16,
        ent_rank: int = 4,
        attr_rank: int = 4,
    ):
        super().__init__()
        self.width = width
        self.ent_rank = ent_rank
        self.attr_rank = attr_rank
        self.key_rank = ent_rank * attr_rank
        self.embedding = nn.Embedding(vocab_size, width)
        self.addr_e = nn.Embedding(vocab_size, ent_rank)
        self.addr_a = nn.Embedding(vocab_size, attr_rank)
        self.write_gate = nn.Linear(width, 1)
        nn.init.normal_(self.embedding.weight, std=0.2)
        nn.init.normal_(self.addr_e.weight, std=0.2)
        nn.init.normal_(self.addr_a.weight, std=0.2)

    @property
    def state_bytes_fp16(self) -> int:
        return self.key_rank * self.width * 2

    def _factored_key(self, ents: torch.Tensor, attrs: torch.Tensor) -> torch.Tensor:
        ke = F.normalize(self.addr_e(ents), dim=-1)
        ka = F.normalize(self.addr_a(attrs), dim=-1)
        # Outer product per example/step: (..., ent_rank, attr_rank) -> (..., key_rank)
        return (ke.unsqueeze(-1) * ka.unsqueeze(-2)).flatten(-2)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        event_part = ids[:, :-3].view(ids.size(0), -1, 4)
        ops = event_part[:, :, 0]
        ents = event_part[:, :, 1]
        attrs = event_part[:, :, 2]
        vals = event_part[:, :, 3]
        q_ent = ids[:, -2]
        q_attr = ids[:, -1]

        b, n_events = ops.shape
        keys = self._factored_key(ents, attrs)
        val_norm = F.rms_norm(self.embedding(vals), (self.width,))
        gates = self.write_gate(self.embedding(ops)).sigmoid()

        memory = val_norm.new_zeros(b, self.key_rank, self.width)
        for t in range(n_events):
            k_t = keys[:, t:t + 1]
            v_t = val_norm[:, t:t + 1]
            g_t = gates[:, t:t + 1]
            err = v_t - k_t.bmm(memory)
            memory = memory + k_t.transpose(1, 2).bmm(g_t * err)

        q_key = self._factored_key(q_ent, q_attr).unsqueeze(1)
        retrieved = q_key.bmm(memory).squeeze(1)
        return F.linear(retrieved, self.embedding.weight)


def build_model(name: str, *, width: int = 32, layers: int = 2) -> nn.Module:
    if name == 'soma_static':
        return SomaStaticCompositional(VOCAB_SIZE, width=width, num_hidden_layers=layers)
    if name == 'factored_kv':
        return FactoredKVMemory(VOCAB_SIZE, width=16, ent_rank=4, attr_rank=4)
    raise ValueError(f'Unknown model: {name}')


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def evaluate_split(
    model: nn.Module,
    split: str,
    batch: int,
    seed: int,
    device: str | torch.device,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        ids, targets = generate_compositional_batch(batch=batch, split=split, seed=seed, device=device)
        preds = model(ids).argmax(dim=-1)
        acc = (preds == targets).float().mean().item()
        shortcut_preds = torch.tensor(
            [attr_only_predict(ids[b].tolist()) for b in range(batch)],
            dtype=torch.long,
            device=device,
        )
        shortcut_acc = (shortcut_preds == targets).float().mean().item()
    return float(acc), float(shortcut_acc)


def run_single(
    model_name: str,
    seed: int,
    *,
    steps: int,
    batch: int,
    eval_batch: int,
    width: int,
    layers: int,
    lr: float,
    device: str | torch.device,
) -> dict:
    torch.manual_seed(seed)
    model = build_model(model_name, width=width, layers=layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    base_train_seed = seed * 100000 + 1
    for step in range(steps):
        ids, targets = generate_compositional_batch(
            batch=batch,
            split='train',
            seed=base_train_seed + step,
            device=device,
        )
        loss = F.cross_entropy(model(ids), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    in_dist_acc, in_dist_shortcut = evaluate_split(
        model, 'in_dist', eval_batch, seed * 100000 + 80000, device
    )
    held_out_acc, held_out_shortcut = evaluate_split(
        model, 'held_out', eval_batch, seed * 100000 + 90000, device
    )

    return {
        'model': model_name,
        'seed': seed,
        'params': count_params(model),
        'state_bytes_fp16': model.state_bytes_fp16,
        'train_steps': steps,
        'in_dist_acc': round(in_dist_acc, 6),
        'held_out_combo_acc': round(held_out_acc, 6),
        'attr_only_in_dist_acc': round(in_dist_shortcut, 6),
        'attr_only_held_out_acc': round(held_out_shortcut, 6),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Issue #14 benchmark: compositional (entity, attr) query.'
    )
    parser.add_argument('--models', nargs='+', default=list(ALL_MODELS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 44, 45])
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--eval-batch', type=int, default=128)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--out', type=str, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    steps = 2 if args.smoke else args.steps
    batch = 4 if args.smoke else args.batch
    eval_batch = 16 if args.smoke else args.eval_batch

    lines = []
    for model_name in args.models:
        for seed in args.seeds:
            row = run_single(
                model_name=model_name,
                seed=seed,
                steps=steps,
                batch=batch,
                eval_batch=eval_batch,
                width=args.width,
                layers=args.layers,
                lr=args.lr,
                device=args.device,
            )
            line = json.dumps(row, sort_keys=False)
            lines.append(line)
            print(line, flush=True)

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
