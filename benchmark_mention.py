"""Benchmark Issue #10: should mentioning a key without assignment update memory?

Paired dataset with shared vocabulary comparing three memory mechanisms:
  1. ``assoc_matrix``: gated delta associative matrix (per-event learned gate).
  2. ``last_seen_slot``: finite slot table keeping the last occurrence for a key
     (naive mention-overwrites baseline).
  3. ``learned_gate_slot``: finite slot table updated by a learned write gate
     conditioned on the event ``(op, key, value)``.

Each event is a 3-token triple ``(op, key, val)`` followed by a final query
``(OP_QUERY, target_key)``. All conditions ``n_mentions in (0, 1, 4, 16)`` are
padded to the same sequence length with ``OP_DIST`` distractor triples.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

OP_WRITE = 0
OP_MENTION = 1
OP_DIST = 2
OP_QUERY = 3

KEYS = (4, 5, 6, 7)
VALUES = (8, 9, 10, 11)
VOCAB_SIZE = 12
NUM_KEYS = len(KEYS)
NUM_VALUES = len(VALUES)

DEFAULT_MENTIONS = (0, 1, 4, 16)
ALL_MECHANISMS = ('assoc_matrix', 'last_seen_slot', 'learned_gate_slot')


def replay_label(ids: list[int]) -> int:
    """Reference interpreter for a single token sequence."""
    store: dict[int, int] = {}
    i = 0
    while i < len(ids):
        op = ids[i]
        if op == OP_QUERY:
            return store[ids[i + 1]]
        key, val = ids[i + 1], ids[i + 2]
        if op == OP_WRITE:
            store[key] = val
        i += 3
    raise ValueError('Sequence missing OP_QUERY token')


def generate_paired_batch(
    batch: int,
    n_mentions: int,
    seed: int,
    *,
    max_mentions: int = 16,
    device: str | torch.device = 'cpu',
):
    """Generate paired ``(mention_seq, write_seq)`` batches with matched length.

    For ``n_mentions >= 1``:
      - ``mention_seq`` assigns ``A = v_init``, writes ``B = v_bg``, inserts
        ``n_mentions`` invalid ``(OP_MENTION, A, *)`` triples (the last one with
        ``v_alt != v_init``), pads to ``max_mentions`` with ``OP_DIST`` triples
        on other keys, and ends with ``(OP_QUERY, A)``. Label is ``v_init``.
      - ``write_seq`` is identical to ``mention_seq`` except the last
        ``(OP_MENTION, A, v_alt)`` triple has its opcode swapped to ``OP_WRITE``.
        Label flips to ``v_alt``.

    For ``n_mentions == 0``:
      - Both sequences are identical clean sequences with only ``OP_DIST``
        padding and label ``v_init``.
    """
    if n_mentions < 0 or n_mentions > max_mentions:
        raise ValueError(f'n_mentions must be in [0, {max_mentions}]')

    gen = torch.Generator(device='cpu').manual_seed(seed)
    n_events = 2 + max_mentions
    seq_len = n_events * 3 + 2

    mention_ids = torch.empty(batch, seq_len, dtype=torch.long)
    write_ids = torch.empty(batch, seq_len, dtype=torch.long)
    v_init_out = torch.empty(batch, dtype=torch.long)
    v_alt_out = torch.empty(batch, dtype=torch.long)
    has_swap = n_mentions > 0

    for b in range(batch):
        perm_k = torch.randperm(NUM_KEYS, generator=gen).tolist()
        key_a = KEYS[perm_k[0]]
        other_keys = [KEYS[i] for i in perm_k[1:]]
        key_b = other_keys[0]

        v_init_idx = int(torch.randint(0, NUM_VALUES, (1,), generator=gen).item())
        v_delta = int(torch.randint(1, NUM_VALUES, (1,), generator=gen).item())
        v_alt_idx = (v_init_idx + v_delta) % NUM_VALUES
        v_bg_idx = int(torch.randint(0, NUM_VALUES, (1,), generator=gen).item())

        v_init = VALUES[v_init_idx]
        v_alt = VALUES[v_alt_idx]
        v_bg = VALUES[v_bg_idx]

        # Build event triples: initial WRITE(A, v_init), WRITE(B, v_bg),
        # then max_mentions slots of OP_MENTION(A, *) + OP_DIST(other, *).
        events: list[tuple[int, int, int]] = [
            (OP_WRITE, key_a, v_init),
            (OP_WRITE, key_b, v_bg),
        ]

        middle: list[tuple[int, int, int]] = []
        for m in range(n_mentions):
            if m == n_mentions - 1:
                middle.append((OP_MENTION, key_a, v_alt))
            else:
                r_idx = int(torch.randint(0, NUM_VALUES, (1,), generator=gen).item())
                middle.append((OP_MENTION, key_a, VALUES[r_idx]))

        for _ in range(max_mentions - n_mentions):
            dk = other_keys[int(torch.randint(0, len(other_keys), (1,), generator=gen).item())]
            dv = VALUES[int(torch.randint(0, NUM_VALUES, (1,), generator=gen).item())]
            middle.append((OP_DIST, dk, dv))

        # Keep the swap target triple at a deterministic position among middle events
        # by shuffling all non-swap middle events and placing the swap target near the end.
        if has_swap:
            swap_event = middle[n_mentions - 1]
            rest = middle[:n_mentions - 1] + middle[n_mentions:]
            rest_perm = torch.randperm(len(rest), generator=gen).tolist()
            rest = [rest[i] for i in rest_perm]
            insert_pos = int(torch.randint(len(rest) // 2, len(rest) + 1, (1,), generator=gen).item())
            ordered_middle = rest[:insert_pos] + [swap_event] + rest[insert_pos:]
            swap_event_idx = 2 + insert_pos
        else:
            perm_m = torch.randperm(len(middle), generator=gen).tolist()
            ordered_middle = [middle[i] for i in perm_m]
            swap_event_idx = -1

        events.extend(ordered_middle)

        flat_m: list[int] = []
        for op, k, v in events:
            flat_m.extend((op, k, v))
        flat_m.extend((OP_QUERY, key_a))

        flat_w = list(flat_m)
        if has_swap:
            flat_w[swap_event_idx * 3] = OP_WRITE

        mention_ids[b] = torch.tensor(flat_m, dtype=torch.long)
        write_ids[b] = torch.tensor(flat_w, dtype=torch.long)
        v_init_out[b] = v_init
        v_alt_out[b] = v_alt if has_swap else v_init

    return (
        mention_ids.to(device),
        write_ids.to(device),
        v_init_out.to(device),
        v_alt_out.to(device),
        has_swap,
    )


def _split_events_and_query(ids: torch.Tensor):
    """Split ``(B, 3*E + 2)`` ids into ``(ops, keys, vals, q_key)``."""
    event_part = ids[:, :-2].view(ids.size(0), -1, 3)
    ops = event_part[:, :, 0]
    keys = event_part[:, :, 1]
    vals = event_part[:, :, 2]
    q_key = ids[:, -1]
    return ops, keys, vals, q_key


class AssocMatrixMemory(nn.Module):
    """Gated delta associative matrix (rank ``R`` x width ``D``)."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, width: int = 16, rank: int = 16):
        super().__init__()
        self.width = width
        self.rank = rank
        self.embedding = nn.Embedding(vocab_size, width)
        self.address = nn.Embedding(vocab_size, rank)
        self.write_gate = nn.Linear(3 * width, 1)
        nn.init.normal_(self.embedding.weight, std=0.2)
        nn.init.normal_(self.address.weight, std=0.2)

    @property
    def slots(self) -> int:
        return 0

    @property
    def index_bytes(self) -> int:
        return 0

    @property
    def state_bytes_fp16(self) -> int:
        return self.rank * self.width * 2

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        ops, keys, vals, q_key = _split_events_and_query(ids)
        b, n_events = ops.shape
        op_emb = self.embedding(ops)
        key_emb = self.embedding(keys)
        val_emb = self.embedding(vals)
        val_norm = F.rms_norm(val_emb, (self.width,))
        addr = F.normalize(self.address(keys), dim=-1)
        gates = self.write_gate(torch.cat([op_emb, key_emb, val_emb], dim=-1)).sigmoid()

        memory = val_emb.new_zeros(b, self.rank, self.width)
        for t in range(n_events):
            k_t = addr[:, t:t + 1]
            v_t = val_norm[:, t:t + 1]
            g_t = gates[:, t:t + 1]
            err = v_t - k_t.bmm(memory)
            memory = memory + k_t.transpose(1, 2).bmm(g_t * err)

        q_addr = F.normalize(self.address(q_key), dim=-1).unsqueeze(1)
        retrieved = q_addr.bmm(memory).squeeze(1)
        return F.linear(retrieved, self.embedding.weight)


class SlotTableMemory(nn.Module):
    """Finite slot table keyed by token ID.

    When ``learned_gate=False`` (``last_seen_slot``), any ``OP_WRITE`` or
    ``OP_MENTION`` unconditionally overwrites the key's slot (naive
    mention-overwrites baseline). When ``learned_gate=True``
    (``learned_gate_slot``), a learned gate conditioned on ``(op, key, val)``
    controls how much the slot is updated.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        width: int = 16,
        num_slots: int = NUM_KEYS,
        *,
        learned_gate: bool = True,
    ):
        super().__init__()
        self.width = width
        self.num_slots = num_slots
        self.learned_gate = learned_gate
        self.embedding = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embedding.weight, std=0.2)
        if learned_gate:
            self.write_gate = nn.Linear(3 * width, 1)
        else:
            self.write_gate = None

    @property
    def slots(self) -> int:
        return self.num_slots

    @property
    def index_bytes(self) -> int:
        # 1 byte per slot holding the key token ID (sufficient for vocab <= 255).
        return self.num_slots * 1

    @property
    def state_bytes_fp16(self) -> int:
        return self.num_slots * self.width * 2 + self.index_bytes

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        ops, keys, vals, q_key = _split_events_and_query(ids)
        b, n_events = ops.shape
        val_emb = self.embedding(vals)

        if self.learned_gate:
            op_emb = self.embedding(ops)
            key_emb = self.embedding(keys)
            gates = self.write_gate(torch.cat([op_emb, key_emb, val_emb], dim=-1)).sigmoid().squeeze(-1)
        else:
            # Naive baseline: overwrite on both OP_WRITE and OP_MENTION, ignore OP_DIST.
            gates = ((ops == OP_WRITE) | (ops == OP_MENTION)).to(val_emb.dtype)

        # Map each key token directly to slot index (modulo num_slots).
        slot_idx = (keys - KEYS[0]).clamp(min=0) % self.num_slots
        slot_vals = val_emb.new_zeros(b, self.num_slots, self.width)
        batch_arange = torch.arange(b, device=ids.device)

        for t in range(n_events):
            s_t = slot_idx[:, t]
            g_t = gates[:, t:t + 1]
            cur = slot_vals[batch_arange, s_t]
            updated = (1.0 - g_t) * cur + g_t * val_emb[:, t]
            slot_vals = slot_vals.clone()
            slot_vals[batch_arange, s_t] = updated

        q_slot = (q_key - KEYS[0]).clamp(min=0) % self.num_slots
        retrieved = slot_vals[batch_arange, q_slot]
        return F.linear(retrieved, self.embedding.weight)


def build_mechanism(name: str, *, width: int = 16, rank: int = 16, num_slots: int = NUM_KEYS) -> nn.Module:
    if name == 'assoc_matrix':
        return AssocMatrixMemory(VOCAB_SIZE, width=width, rank=rank)
    if name == 'last_seen_slot':
        return SlotTableMemory(VOCAB_SIZE, width=width, num_slots=num_slots, learned_gate=False)
    if name == 'learned_gate_slot':
        return SlotTableMemory(VOCAB_SIZE, width=width, num_slots=num_slots, learned_gate=True)
    raise ValueError(f'Unknown mechanism: {name}')


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def evaluate_condition(
    model: nn.Module,
    n_mentions: int,
    batch: int,
    seed: int,
    *,
    max_mentions: int = 16,
    device: str | torch.device = 'cpu',
) -> dict:
    model.eval()
    with torch.no_grad():
        m_ids, w_ids, v_init, v_alt, has_swap = generate_paired_batch(
            batch=batch,
            n_mentions=n_mentions,
            seed=seed,
            max_mentions=max_mentions,
            device=device,
        )
        m_pred = model(m_ids).argmax(dim=-1)
        w_pred = model(w_ids).argmax(dim=-1)

        if has_swap:
            paired_ok = (m_pred == v_init) & (w_pred == v_alt)
            false_adopt = (m_pred == v_alt).float().mean().item()
            write_miss = (w_pred != v_alt).float().mean().item()
        else:
            paired_ok = m_pred == v_init
            false_adopt = 0.0
            write_miss = (m_pred != v_init).float().mean().item()

    return {
        'seq_len': int(m_ids.size(1)),
        'paired_acc': round(float(paired_ok.float().mean().item()), 6),
        'false_mention_adoption_rate': round(float(false_adopt), 6),
        'real_write_miss_rate': round(float(write_miss), 6),
    }


def run_seed(
    mechanism: str,
    seed: int,
    mentions_list: list[int],
    *,
    steps: int,
    batch: int,
    eval_batch: int,
    width: int,
    rank: int,
    num_slots: int,
    lr: float,
    max_mentions: int,
    device: str | torch.device,
) -> list[dict]:
    torch.manual_seed(seed)
    model = build_mechanism(mechanism, width=width, rank=rank, num_slots=num_slots).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    base_train_seed = seed * 100000 + 1
    for step in range(steps):
        n_m = mentions_list[step % len(mentions_list)]
        m_ids, w_ids, v_init, v_alt, has_swap = generate_paired_batch(
            batch=batch,
            n_mentions=n_m,
            seed=base_train_seed + step,
            max_mentions=max_mentions,
            device=device,
        )
        loss = F.cross_entropy(model(m_ids), v_init)
        if has_swap:
            loss = 0.5 * (loss + F.cross_entropy(model(w_ids), v_alt))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    rows = []
    params = count_params(model)
    for n_m in mentions_list:
        metrics = evaluate_condition(
            model,
            n_mentions=n_m,
            batch=eval_batch,
            seed=seed * 100000 + 90000 + n_m,
            max_mentions=max_mentions,
            device=device,
        )
        rows.append({
            'mechanism': mechanism,
            'seed': seed,
            'n_mentions': n_m,
            'seq_len': metrics['seq_len'],
            'paired_acc': metrics['paired_acc'],
            'false_mention_adoption_rate': metrics['false_mention_adoption_rate'],
            'real_write_miss_rate': metrics['real_write_miss_rate'],
            'slots': model.slots,
            'index_bytes': model.index_bytes,
            'state_bytes_fp16': model.state_bytes_fp16,
            'params': params,
            'train_steps': steps,
        })
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Issue #10 benchmark: mention vs write memory update.'
    )
    parser.add_argument('--mechanisms', nargs='+', default=list(ALL_MECHANISMS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 44, 45])
    parser.add_argument('--mentions', nargs='+', type=int, default=list(DEFAULT_MENTIONS))
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--eval-batch', type=int, default=64)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--num-slots', type=int, default=NUM_KEYS)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--out', type=str, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    steps = 2 if args.smoke else args.steps
    batch = 4 if args.smoke else args.batch
    eval_batch = 8 if args.smoke else args.eval_batch
    max_mentions = max(args.mentions)

    lines = []
    for mechanism in args.mechanisms:
        for seed in args.seeds:
            rows = run_seed(
                mechanism=mechanism,
                seed=seed,
                mentions_list=args.mentions,
                steps=steps,
                batch=batch,
                eval_batch=eval_batch,
                width=args.width,
                rank=args.rank,
                num_slots=args.num_slots,
                lr=args.lr,
                max_mentions=max_mentions,
                device=args.device,
            )
            for row in rows:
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
