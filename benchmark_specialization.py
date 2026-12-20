"""Benchmark Issue #18: emergent timescale specialization in SomaCore.

Trains ``SomaCore(dynamic_decay=False)`` on a joint task containing BOTH:
  - A distant fact bit (``TOK_FACT_0`` / ``TOK_FACT_1``) placed 16..24 steps
    before the query.
  - A local pair order (``TOK_A`` vs ``TOK_B``) placed within the last 4 steps
    before the query.

Compares:
  - ``uniform``: identical decay initialization ``decay_init_range=(2.0, 2.0)``
    (zero hand-assigned timescale prior).
  - ``heterogeneous``: standard spread ``decay_init_range=(0.0, 4.0)``.

After training, measures learned ``sigmoid(decay_logit)`` spread and performs
single-group spike/event ablation (via a forward pre-hook on ``readout``) for
the fast-decay half vs slow-decay half, reporting accuracy drops on local order
and distant fact recall.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma_core import SomaCore, SomaCoreConfig

TOK_A = 0
TOK_B = 1
TOK_FACT_0 = 2
TOK_FACT_1 = 3
NOISE_TOKS = (4, 5, 6, 7)
Q_ORDER = 8
Q_FACT = 9
VOCAB_SIZE = 10

DEFAULT_SEQ_LEN = 26  # query at t=25; distant in [1..9] (age 16..24); local in [21..24] (age 1..4)


def generate_batch(
    batch: int,
    query_mode: str,
    seed: int,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    device: str | torch.device = 'cpu',
):
    """Generate joint sequences containing BOTH distant fact and local order.

    Args:
        query_mode: ``'mixed'`` (50/50 ``Q_ORDER`` / ``Q_FACT``),
            ``'local'`` (all ``Q_ORDER``), or ``'distant'`` (all ``Q_FACT``).
    """
    if query_mode not in ('mixed', 'local', 'distant'):
        raise ValueError(f'Unknown query_mode: {query_mode}')
    if seq_len < 26:
        raise ValueError('seq_len must be >= 26 for distant age 16..24 and local age 1..4')

    q_pos = seq_len - 1
    gen = torch.Generator(device='cpu').manual_seed(seed)
    ids = torch.empty(batch, seq_len, dtype=torch.long)
    targets = torch.empty(batch, dtype=torch.long)

    for b in range(batch):
        noise_idx = torch.randint(0, len(NOISE_TOKS), (seq_len,), generator=gen)
        seq = torch.tensor([NOISE_TOKS[i] for i in noise_idx.tolist()], dtype=torch.long)

        # Distant fact at age 16..24 before q_pos.
        dist_age = int(torch.randint(16, 25, (1,), generator=gen).item())
        dist_pos = q_pos - dist_age
        fact_bit = int(torch.randint(0, 2, (1,), generator=gen).item())
        seq[dist_pos] = TOK_FACT_0 if fact_bit == 0 else TOK_FACT_1

        # Local A/B pair within last 4 steps [q_pos - 4, q_pos - 1].
        perm = torch.randperm(4, generator=gen)[:2].tolist()
        p_a = (q_pos - 4) + perm[0]
        p_b = (q_pos - 4) + perm[1]
        seq[p_a] = TOK_A
        seq[p_b] = TOK_B

        if query_mode == 'local':
            is_local = True
        elif query_mode == 'distant':
            is_local = False
        else:
            is_local = bool(torch.rand(1, generator=gen).item() < 0.5)

        if is_local:
            seq[q_pos] = Q_ORDER
            targets[b] = 0 if p_a < p_b else 1
        else:
            seq[q_pos] = Q_FACT
            targets[b] = fact_bit

        ids[b] = seq

    return ids.to(device), targets.to(device)


class SomaSpecModel(nn.Module):
    def __init__(
        self,
        width: int = 32,
        layers: int = 1,
        decay_init_range: tuple[float, float] = (2.0, 2.0),
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.decay_init_range = decay_init_range
        self.embedding = nn.Embedding(VOCAB_SIZE, width)
        nn.init.normal_(self.embedding.weight, std=0.05)
        self.core = SomaCore(
            SomaCoreConfig(
                width=width,
                num_hidden_layers=layers,
                dynamic_decay=False,
                voltage_clamp=4.0,
                decay_init_range=decay_init_range,
            )
        )
        self.head = nn.Linear(width, 2)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        out, _, _ = self.core(x)
        return self.head(out[:, -1])


def _eval_acc(
    model: SomaSpecModel,
    query_mode: str,
    batch: int,
    seed: int,
    seq_len: int,
    device: str | torch.device,
    ablate_indices: torch.Tensor | None = None,
) -> float:
    model.eval()
    hook = None
    if ablate_indices is not None:
        target_layer = model.core.layers[-1]

        def _pre_hook(_mod, args):
            events = args[0]
            masked = events.clone()
            masked[:, :, ablate_indices] = 0.0
            return (masked,)

        hook = target_layer.readout.register_forward_pre_hook(_pre_hook)

    try:
        with torch.no_grad():
            ids, targets = generate_batch(batch, query_mode, seed, seq_len=seq_len, device=device)
            preds = model(ids).argmax(dim=-1)
            return float((preds == targets).float().mean().item())
    finally:
        if hook is not None:
            hook.remove()


def run_single(
    init_name: str,
    decay_init_range: tuple[float, float],
    seed: int,
    *,
    width: int,
    layers: int,
    steps: int,
    batch: int,
    eval_batch: int,
    seq_len: int,
    lr: float,
    device: str | torch.device,
) -> dict:
    torch.manual_seed(seed)
    model = SomaSpecModel(width=width, layers=layers, decay_init_range=decay_init_range).to(device)
    init_decay = model.core.layers[-1].decay_logit.detach().sigmoid()
    decay_init_std = float(init_decay.std(unbiased=False).item())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    base_train_seed = seed * 100000 + 1
    for step in range(steps):
        ids, targets = generate_batch(
            batch=batch,
            query_mode='mixed',
            seed=base_train_seed + step,
            seq_len=seq_len,
            device=device,
        )
        loss = F.cross_entropy(model(ids), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    learned_decay = model.core.layers[-1].decay_logit.detach().sigmoid()
    order = torch.argsort(learned_decay)
    half = width // 2
    fast_idx = order[:half].to(device)
    slow_idx = order[half:].to(device)

    local_seed = seed * 100000 + 81000
    dist_seed = seed * 100000 + 82000

    base_local = _eval_acc(model, 'local', eval_batch, local_seed, seq_len, device)
    base_dist = _eval_acc(model, 'distant', eval_batch, dist_seed, seq_len, device)

    ablate_fast_local = _eval_acc(model, 'local', eval_batch, local_seed, seq_len, device, fast_idx)
    ablate_fast_dist = _eval_acc(model, 'distant', eval_batch, dist_seed, seq_len, device, fast_idx)
    ablate_slow_local = _eval_acc(model, 'local', eval_batch, local_seed, seq_len, device, slow_idx)
    ablate_slow_dist = _eval_acc(model, 'distant', eval_batch, dist_seed, seq_len, device, slow_idx)

    drop_local_fast = base_local - ablate_fast_local
    drop_dist_fast = base_dist - ablate_fast_dist
    drop_local_slow = base_local - ablate_slow_local
    drop_dist_slow = base_dist - ablate_slow_dist
    spec_index = (drop_local_fast - drop_dist_fast) + (drop_dist_slow - drop_local_slow)

    return {
        'init': init_name,
        'seed': seed,
        'width': width,
        'layers': layers,
        'train_steps': steps,
        'decay_init_std': round(decay_init_std, 6),
        'decay_learned_std': round(float(learned_decay.std(unbiased=False).item()), 6),
        'decay_min': round(float(learned_decay.min().item()), 6),
        'decay_max': round(float(learned_decay.max().item()), 6),
        'base_local_acc': round(base_local, 6),
        'base_distant_acc': round(base_dist, 6),
        'drop_local_fast': round(drop_local_fast, 6),
        'drop_distant_fast': round(drop_dist_fast, 6),
        'drop_local_slow': round(drop_local_slow, 6),
        'drop_distant_slow': round(drop_dist_slow, 6),
        'specialization_index': round(spec_index, 6),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Issue #18 benchmark: emergent neuron timescale specialization.'
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 44, 45])
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--eval-batch', type=int, default=128)
    parser.add_argument('--seq-len', type=int, default=DEFAULT_SEQ_LEN)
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

    inits = (
        ('uniform', (2.0, 2.0)),
        ('heterogeneous', (0.0, 4.0)),
    )
    lines = []
    for init_name, d_range in inits:
        for seed in args.seeds:
            row = run_single(
                init_name=init_name,
                decay_init_range=d_range,
                seed=seed,
                width=args.width,
                layers=args.layers,
                steps=steps,
                batch=batch,
                eval_batch=eval_batch,
                seq_len=args.seq_len,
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
