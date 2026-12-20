"""Benchmark Issue #16: raw input ring buffer under a fixed FP16 state budget.

Compares ``pure_soma`` (``SomaCore(dynamic_decay=False)``, no raw ring buffer)
against ``soma_plus_buf`` (smaller ``SomaCore`` + raw ring buffer of the last
``buf_len`` input token IDs for ``buf_len in (2, 4, 8)``) with exact total
persistent state bytes constrained to ``<= pure_soma`` state bytes:

    soma_state_bytes_fp16 = 2 * layers * core_width * 2
    buf_bytes_fp16        = buf_len * 2  (uint16/FP16 per raw token ID)
    total_state_bytes     = soma_state_bytes_fp16 + buf_bytes_fp16 <= budget

Tasks (binary classification, ``SEQ_LEN = 24``):
  - ``Q_ORDER``: did ``TOK_A`` appear before ``TOK_B``? Evaluated both inside
    each buffer window (``inside_buf_acc``) and just outside it
    (``outside_buf_acc``).
  - ``Q_LONG``: recall the early token placed at ``t = 0`` (always well outside
    every buffer window) to measure long-range retention cost.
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
TOK_LONG_0 = 2
TOK_LONG_1 = 3
NOISE_TOKS = (4, 5, 6, 7)
Q_ORDER = 8
Q_LONG = 9
VOCAB_SIZE = 10

DEFAULT_SEQ_LEN = 24
DEFAULT_BUF_LENS = (2, 4, 8)


def state_bytes_for_core(width: int, layers: int) -> int:
    """FP16 persistent state bytes for ``SomaCore`` (voltage + last spikes)."""
    return 2 * layers * width * 2


def matched_core_width_for_buffer(budget_bytes: int, layers: int, buf_len: int) -> int:
    """Largest ``core_width`` such that ``core_state + buf_bytes <= budget_bytes``."""
    buf_bytes = buf_len * 2
    remaining = budget_bytes - buf_bytes
    per_unit = 2 * layers * 2
    core_width = remaining // per_unit
    if core_width < 1:
        raise ValueError(
            f'budget_bytes={budget_bytes} too small for layers={layers}, buf_len={buf_len}'
        )
    return core_width


def generate_batch(
    batch: int,
    mode: str,
    seed: int,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    buf_len: int = 4,
    device: str | torch.device = 'cpu',
):
    """Generate a batch for ``train``, ``inside``, ``outside``, or ``long``.

    Modes:
      - ``train``: mix of ``Q_ORDER`` (with ``A, B`` placed anywhere in
        ``[seq_len - 14, seq_len - 2]``) and ``Q_LONG``.
      - ``inside``: ``Q_ORDER`` with BOTH ``A`` and ``B`` inside the last
        ``buf_len`` steps before query (``[q_pos - buf_len, q_pos - 1]``).
      - ``outside``: ``Q_ORDER`` with BOTH ``A`` and ``B`` just outside the
        buffer window (``[q_pos - buf_len - 4, q_pos - buf_len - 1]``).
      - ``long``: ``Q_LONG`` recalling the bit placed at ``t = 0``.
    """
    if mode not in ('train', 'inside', 'outside', 'long'):
        raise ValueError(f'Unknown mode: {mode}')
    q_pos = seq_len - 1
    gen = torch.Generator(device='cpu').manual_seed(seed)
    ids = torch.empty(batch, seq_len, dtype=torch.long)
    targets = torch.empty(batch, dtype=torch.long)

    for b in range(batch):
        noise_idx = torch.randint(0, len(NOISE_TOKS), (seq_len,), generator=gen)
        seq = torch.tensor([NOISE_TOKS[i] for i in noise_idx.tolist()], dtype=torch.long)
        long_bit = int(torch.randint(0, 2, (1,), generator=gen).item())
        seq[0] = TOK_LONG_0 if long_bit == 0 else TOK_LONG_1

        if mode == 'long':
            is_long = True
        elif mode in ('inside', 'outside'):
            is_long = False
        else:
            is_long = bool(torch.rand(1, generator=gen).item() < 0.35)

        if is_long:
            seq[q_pos] = Q_LONG
            targets[b] = long_bit
        else:
            if mode == 'inside':
                lo = max(1, q_pos - buf_len)
                hi = q_pos  # exclusive
            elif mode == 'outside':
                hi = max(3, q_pos - buf_len)
                lo = max(1, hi - 4)
            else:
                lo = max(1, q_pos - 12)
                hi = q_pos

            span = hi - lo
            if span < 2:
                raise ValueError(f'Window [{lo}, {hi}) too small for mode={mode}, buf_len={buf_len}')
            perm = torch.randperm(span, generator=gen)[:2].tolist()
            p_a, p_b = lo + perm[0], lo + perm[1]
            seq[p_a] = TOK_A
            seq[p_b] = TOK_B
            seq[q_pos] = Q_ORDER
            # 0 = A before B, 1 = B before A
            targets[b] = 0 if p_a < p_b else 1

        ids[b] = seq

    return ids.to(device), targets.to(device)


class SomaOrderModel(nn.Module):
    """``SomaCore(dynamic_decay=False)`` with optional raw input ring buffer."""

    def __init__(
        self,
        core_width: int,
        layers: int,
        *,
        buf_len: int = 0,
        buf_dim: int = 8,
        vocab_size: int = VOCAB_SIZE,
    ):
        super().__init__()
        self.core_width = core_width
        self.layers = layers
        self.buf_len = buf_len
        self.buf_dim = buf_dim
        self.embedding = nn.Embedding(vocab_size, core_width)
        nn.init.normal_(self.embedding.weight, std=0.05)
        self.core = SomaCore(
            SomaCoreConfig(
                width=core_width,
                num_hidden_layers=layers,
                dynamic_decay=False,
                voltage_clamp=4.0,
            )
        )
        if buf_len > 0:
            self.buf_emb = nn.Embedding(vocab_size, buf_dim)
            nn.init.normal_(self.buf_emb.weight, std=0.05)
            head_in = core_width + buf_len * buf_dim
        else:
            self.buf_emb = None
            head_in = core_width
        self.head = nn.Linear(head_in, 2)

    @property
    def core_state_bytes_fp16(self) -> int:
        return self.core.state_bytes(element_bytes=2)

    @property
    def buf_bytes_fp16(self) -> int:
        return self.buf_len * 2

    @property
    def total_state_bytes_fp16(self) -> int:
        return self.core_state_bytes_fp16 + self.buf_bytes_fp16

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        out, _, _ = self.core(x)
        h = out[:, -1]
        if self.buf_len > 0:
            raw_buf = ids[:, -1 - self.buf_len:-1]
            b_feat = self.buf_emb(raw_buf).flatten(1)
            h = torch.cat([h, b_feat], dim=-1)
        return self.head(h)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def evaluate_mode(
    model: nn.Module,
    mode: str,
    batch: int,
    seed: int,
    *,
    seq_len: int,
    buf_len: int,
    device: str | torch.device,
) -> float:
    model.eval()
    with torch.no_grad():
        ids, targets = generate_batch(
            batch=batch,
            mode=mode,
            seed=seed,
            seq_len=seq_len,
            buf_len=buf_len,
            device=device,
        )
        preds = model(ids).argmax(dim=-1)
        return float((preds == targets).float().mean().item())


def run_config(
    name: str,
    core_width: int,
    buf_len: int,
    seed: int,
    *,
    layers: int,
    steps: int,
    batch: int,
    eval_batch: int,
    seq_len: int,
    lr: float,
    device: str | torch.device,
) -> dict:
    torch.manual_seed(seed)
    model = SomaOrderModel(core_width=core_width, layers=layers, buf_len=buf_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    base_train_seed = seed * 100000 + 1
    for step in range(steps):
        ids, targets = generate_batch(
            batch=batch,
            mode='train',
            seed=base_train_seed + step,
            seq_len=seq_len,
            buf_len=max(buf_len, 2),
            device=device,
        )
        loss = F.cross_entropy(model(ids), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    eval_buf = buf_len if buf_len > 0 else 4
    inside_acc = evaluate_mode(
        model, 'inside', eval_batch, seed * 100000 + 81000,
        seq_len=seq_len, buf_len=eval_buf, device=device,
    )
    outside_acc = evaluate_mode(
        model, 'outside', eval_batch, seed * 100000 + 82000,
        seq_len=seq_len, buf_len=eval_buf, device=device,
    )
    long_acc = evaluate_mode(
        model, 'long', eval_batch, seed * 100000 + 83000,
        seq_len=seq_len, buf_len=eval_buf, device=device,
    )

    return {
        'mode': name,
        'seed': seed,
        'core_width': core_width,
        'layers': layers,
        'buf_len': buf_len,
        'params': count_params(model),
        'core_state_bytes_fp16': model.core_state_bytes_fp16,
        'buf_bytes_fp16': model.buf_bytes_fp16,
        'total_state_bytes_fp16': model.total_state_bytes_fp16,
        'train_steps': steps,
        'inside_buf_acc': round(inside_acc, 6),
        'outside_buf_acc': round(outside_acc, 6),
        'long_range_acc': round(long_acc, 6),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Issue #16 benchmark: raw input ring buffer under fixed FP16 state budget.'
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 44, 45])
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--buf-lens', nargs='+', type=int, default=list(DEFAULT_BUF_LENS))
    parser.add_argument('--steps', type=int, default=250)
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
    budget_bytes = state_bytes_for_core(args.width, args.layers)

    configs = [('pure_soma', args.width, 0)]
    for buf_len in args.buf_lens:
        cw = matched_core_width_for_buffer(budget_bytes, args.layers, buf_len)
        configs.append(('soma_plus_buf', cw, buf_len))

    lines = []
    for name, cw, buf_len in configs:
        for seed in args.seeds:
            row = run_config(
                name=name,
                core_width=cw,
                buf_len=buf_len,
                seed=seed,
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
