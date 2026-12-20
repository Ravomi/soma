"""Benchmark static vs dynamic decay and low-bitrate multi-agent Soma cores.

Reuses the two-bit overwrite stream from ``benchmark_stream`` and fixed-distance
pair probes from ``benchmark_credit`` with minimal embedding + tied LM head
wrappers around ``SomaCore`` and ``MultiAgentSoma``.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from benchmark_credit import pairs
from benchmark_stream import stream
from model.model_soma_core import MultiAgentSoma, SomaCore, SomaCoreConfig

VOCAB_SIZE = 10
PAIR_AGES = (4, 16, 32, 64)
ALL_MODES = ('static', 'dynamic', 'static_matched', 'multi_collab', 'multi_iso')


def count_params(module):
    return sum(p.numel() for p in module.parameters())


class SomaCoreLM(nn.Module):
    """Minimal causal LM wrapper around vocabulary-free ``SomaCore``."""

    def __init__(self, config: SomaCoreConfig, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.vocab_size = vocab_size
        self.width = config.width
        self.embedding = nn.Embedding(vocab_size, config.width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.core = SomaCore(config)
        self.head = nn.Linear(config.width, vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        self.bus_bytes_per_step = None

    def forward(self, tokens, state=None):
        x = self.embedding(tokens)
        hidden, next_state, rates = self.core(x, state)
        return self.head(hidden), next_state, rates

    def detach_state(self, state, reset=False):
        if reset or state is None:
            return None
        return [(v.detach(), s.detach()) for v, s in state]

    def state_bytes(self, element_bytes=4):
        return self.core.state_bytes(element_bytes=element_bytes)


class MultiAgentSomaLM(nn.Module):
    """Minimal causal LM wrapper around fast/slow ``MultiAgentSoma``."""

    def __init__(
        self,
        width: int,
        num_hidden_layers: int,
        bus_width: int,
        *,
        collaborative: bool = True,
        voltage_clamp: float | None = 4.0,
        hard_sigmoid: bool = False,
        vocab_size: int = VOCAB_SIZE,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.width = width
        self.bus_width = bus_width
        self.collaborative = collaborative
        self.embedding = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        fast = SomaCoreConfig(
            width=width,
            num_hidden_layers=num_hidden_layers,
            dynamic_decay=True,
            voltage_clamp=voltage_clamp,
            hard_sigmoid=hard_sigmoid,
            decay_init_range=(-1.0, 1.0),
        )
        slow = SomaCoreConfig(
            width=width,
            num_hidden_layers=num_hidden_layers,
            dynamic_decay=True,
            voltage_clamp=voltage_clamp,
            hard_sigmoid=hard_sigmoid,
            decay_init_range=(2.0, 4.0),
        )
        self.multi = MultiAgentSoma(
            [fast, slow],
            bus_width=bus_width,
            hard_sigmoid=hard_sigmoid,
        )
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.embedding.weight

    @property
    def bus_bytes_per_step(self):
        # Packed binary payload bytes transferred per agent per step (0 when isolated).
        if not self.collaborative:
            return 0
        return self.multi.bus_bytes_per_step

    def forward(self, tokens, state=None):
        x = self.embedding(tokens)
        outputs, next_state, rates, _ = self.multi(
            x,
            state,
            collaborative=self.collaborative,
        )
        hidden = 0.5 * (outputs[0] + outputs[1])
        return self.head(hidden), next_state, rates

    def detach_state(self, state, reset=False):
        if reset or state is None:
            return None
        agent_states, prev_bus = state
        detached_agents = [
            [(v.detach(), s.detach()) for v, s in st] for st in agent_states
        ]
        detached_bus = [b.detach() for b in prev_bus]
        return (detached_agents, detached_bus)

    def state_bytes(self, element_bytes=4):
        agent_bytes = sum(
            a.state_bytes(element_bytes=element_bytes) for a in self.multi.agents
        )
        bus_state_bytes = len(self.multi.agents) * self.multi.bus_bytes_per_step
        return agent_bytes + bus_state_bytes


def find_matched_static_width(
    target_params: int,
    layers: int,
    *,
    vocab_size: int = VOCAB_SIZE,
) -> int:
    """Return the static ``SomaCoreLM`` width closest in parameter count to ``target_params``."""
    def static_params(w: int) -> int:
        # Tied embedding/head (vocab * w) + per layer (3*w^2 + 2*w) + final RMSNorm (w).
        return vocab_size * w + layers * (3 * w * w + 2 * w) + w

    lo, hi = 1, 1
    while static_params(hi) < target_params:
        hi *= 2

    while lo < hi:
        mid = (lo + hi) // 2
        if static_params(mid) < target_params:
            lo = mid + 1
        else:
            hi = mid

    candidates = [lo]
    if lo > 1:
        candidates.append(lo - 1)
    return min(candidates, key=lambda w: (abs(static_params(w) - target_params), w))


def build_model(
    mode: str,
    seed: int,
    *,
    width: int = 48,
    layers: int = 2,
    bus_width: int = 32,
    voltage_clamp: float | None = 4.0,
    hard_sigmoid: bool = False,
):
    if mode not in ALL_MODES:
        raise ValueError(f'Unknown mode: {mode}')

    if mode == 'static_matched':
        dyn_cfg = SomaCoreConfig(
            width=width,
            num_hidden_layers=layers,
            dynamic_decay=True,
            voltage_clamp=voltage_clamp,
            hard_sigmoid=hard_sigmoid,
        )
        target_params = count_params(SomaCoreLM(dyn_cfg))
        model_width = find_matched_static_width(target_params, layers)
    else:
        model_width = width

    torch.manual_seed(seed)
    if mode in ('static', 'static_matched', 'dynamic'):
        cfg = SomaCoreConfig(
            width=model_width,
            num_hidden_layers=layers,
            dynamic_decay=(mode == 'dynamic'),
            voltage_clamp=voltage_clamp,
            hard_sigmoid=hard_sigmoid,
        )
        return SomaCoreLM(cfg)

    return MultiAgentSomaLM(
        width=model_width,
        num_hidden_layers=layers,
        bus_width=bus_width,
        collaborative=(mode == 'multi_collab'),
        voltage_clamp=voltage_clamp,
        hard_sigmoid=hard_sigmoid,
    )


def chunks(model, rows, window, reset=False):
    state = None
    for start in range(0, rows.size(1) - 1, window):
        x = rows[:, start:start + window + 1]
        logits, state, _ = model(x[:, :-1], state)
        state = model.detach_state(state, reset=reset)
        yield logits, x[:, 1:]


def train(model, rows, lag, update_span=64, lr=0.003):
    if lag <= 0 or update_span <= 0 or update_span % lag or (rows.size(1) - 1) % update_span:
        raise ValueError('lag must divide update_span, which must divide stream length')
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    steps = 0
    for i, (logits, labels) in enumerate(chunks(model.train(), rows, lag, False), 1):
        loss = F.cross_entropy(logits.transpose(1, 2), labels)
        (loss * (lag / update_span)).backward()
        if i * lag % update_span == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
    return steps


def _bucket_accuracy(correct, mask):
    if int(mask.sum()) == 0:
        return None
    return round(100.0 * correct[mask].float().mean().item(), 2)


@torch.inference_mode()
def evaluate_stream(model, test, window=32):
    rows, ages = test
    model.eval()
    all_logits = []
    for batch in rows.split(128):
        all_logits.append(torch.cat([z for z, _ in chunks(model, batch, window, False)], dim=1))
    logits = torch.cat(all_logits, dim=0)
    labels = rows[:, 1:]
    loss = F.cross_entropy(logits.transpose(1, 2), labels).item()
    correct = logits.argmax(-1) == labels
    buckets = {
        '1-4': _bucket_accuracy(correct, (ages >= 1) & (ages <= 4)),
        '5-12': _bucket_accuracy(correct, (ages >= 5) & (ages <= 12)),
        '13+': _bucket_accuracy(correct, ages >= 13),
    }
    return round(loss, 4), buckets


@torch.inference_mode()
def evaluate_pairs(model, probes, window=32):
    model.eval()
    scores = {}
    for age, rows in probes.items():
        predictions = []
        for batch in rows.split(128):
            last_logits = list(chunks(model, batch, window, False))[-1][0]
            predictions.append(last_logits[:, -1].argmax(-1))
        ok = (torch.cat(predictions) == rows[:, -1]).view(-1, 2)
        scores[str(age)] = {
            'single': round(100.0 * ok.float().mean().item(), 2),
            'both': round(100.0 * ok.all(1).float().mean().item(), 2),
        }
    return scores


def _parse_voltage_clamp(value):
    if value.lower() == 'none':
        return None
    clamp = float(value)
    if clamp <= 0:
        raise argparse.ArgumentTypeError('voltage_clamp must be positive or "none"')
    return clamp


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', choices=ALL_MODES, default=list(ALL_MODES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--width', type=int, default=48)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--bus-width', type=int, default=32)
    parser.add_argument('--lag', type=int, default=32)
    parser.add_argument('--update-span', type=int, default=64)
    parser.add_argument('--hard-sigmoid', action='store_true')
    parser.add_argument('--voltage-clamp', type=_parse_voltage_clamp, default=4.0)
    parser.add_argument('--smoke', action='store_true', help='tiny batch/length for fast CPU verification')
    parser.add_argument('--out', type=Path, default=None, help='optional JSONL output path (defaults to stdout)')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)

    if args.smoke:
        train_batch, train_len = 4, 128
        test_batch, test_len = 8, 128
        pair_count = 8
    else:
        train_batch, train_len = 16, 4096
        test_batch, test_len = 128, 256
        pair_count = 128

    test = stream(1001, test_batch, test_len)
    probes = {age: pairs(age, count=pair_count, seed=1002) for age in PAIR_AGES}
    eval_window = min(32, args.lag) if args.smoke else 32

    out_fh = args.out.open('w', encoding='utf-8') if args.out is not None else None
    try:
        for seed in args.seeds:
            train_rows, _ = stream(-seed - 10000, train_batch, train_len)
            for mode in args.modes:
                model = build_model(
                    mode,
                    seed,
                    width=args.width,
                    layers=args.layers,
                    bus_width=args.bus_width,
                    voltage_clamp=args.voltage_clamp,
                    hard_sigmoid=args.hard_sigmoid,
                )
                steps = train(model, train_rows, args.lag, update_span=args.update_span)
                loss, buckets = evaluate_stream(model, test, window=eval_window)
                pair_scores = evaluate_pairs(model, probes, window=eval_window)

                record = {
                    'mode': mode,
                    'seed': seed,
                    'width': model.width,
                    'layers': args.layers,
                    'params': count_params(model),
                    'state_bytes': model.state_bytes(element_bytes=4),
                    'train_steps': steps,
                    'lag': args.lag,
                    'update_span': args.update_span,
                    'hard_sigmoid': args.hard_sigmoid,
                    'voltage_clamp': args.voltage_clamp,
                    'cross_entropy': loss,
                    'natural_accuracy': buckets,
                    'pair_scores': pair_scores,
                }
                if mode in ('multi_collab', 'multi_iso'):
                    record['bus_width'] = args.bus_width
                    record['bus_bytes_per_step'] = model.bus_bytes_per_step
                    record['collaborative'] = model.collaborative

                line = json.dumps(record)
                if out_fh is not None:
                    out_fh.write(line + '\n')
                    out_fh.flush()
                else:
                    print(line, flush=True)
    finally:
        if out_fh is not None:
            out_fh.close()


if __name__ == '__main__':
    main(sys.argv[1:])
