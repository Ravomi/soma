"""Silent memory: is the frozen readout gap specific to binary spikes?

Every mode sees the same training stream, update budget and test pairs, then is
frozen and diagnosed with benchmark_probe.diagnose. Per-sequence state is 768 B
FP32 in every mode: Soma 2 x 48 x (voltage, transmitted), LSTM 2 x 48 x
(cell, hidden), GRU 2 x 96 hidden. Where two components exist, the tuple order is
(internal, transmitted), so probe names ending in V are internal and S are sent.
"""
import argparse
import json
import random
import time
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from benchmark_probe import diagnose
from benchmark_stream import FourLevelBlock, SoftBlock, build as build_soma, stream
from model.model_soma import SomaConfig, SomaForCausalLM, Spike, SpikingBlock


class NoResetMixin:
    """SpikingBlock.forward without subtractive reset (voltage = voltage - fired)."""

    def forward(self, x, state, *, return_events=False):
        currents = self.current(self.norm(x))
        if state is None:
            voltage = spikes = torch.zeros_like(currents[:, 0])
        else:
            voltage, spikes = state
        decay = self.decay_logit.sigmoid()
        events = []
        for current in currents.unbind(dim=1):
            voltage = decay * voltage + current + self.recurrent(spikes)
            drive = voltage - 1.0
            fired = Spike.apply(drive)
            spikes = self.communicate(drive, fired)
            events.append(spikes)
        events = torch.stack(events, dim=1)
        result = x + self.readout(events), (voltage, spikes), events.detach().mean()
        return (*result, events) if return_events else result


class NoResetBinaryBlock(NoResetMixin, SpikingBlock):
    pass


class NoResetSoftBlock(NoResetMixin, SoftBlock):
    pass


SOMA_BLOCKS = {
    'four': FourLevelBlock,
    'soft': SoftBlock,
    'binary-noreset': NoResetBinaryBlock,
    'soft-noreset': NoResetSoftBlock,
}
SOMA_MODES = ('binary', 'four', 'soft', 'binary-noreset', 'soft-noreset')
MODES = SOMA_MODES + ('lstm', 'gru', 'ssm')
WIDTH, LAYERS, VOCAB = 48, 2, 10


class SSMBlock(nn.Module):
    """Pre-norm residual block with a diagonal linear time-invariant recurrence."""

    def __init__(self, width, hidden):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.input_proj = nn.Linear(width, hidden, bias=False)
        self.readout = nn.Linear(hidden, width, bias=False)
        self.decay_logit = nn.Parameter(torch.linspace(0, 4, hidden))

    def forward(self, x, state):
        inputs = self.input_proj(self.norm(x))
        h = torch.zeros_like(inputs[:, 0]) if state is None else state[0]
        decay = self.decay_logit.sigmoid()
        outputs = []
        for u in inputs.unbind(dim=1):
            h = decay * h + u
            outputs.append(h)
        outputs = torch.stack(outputs, dim=1)
        return x + self.readout(outputs), (h,), x.new_zeros(())


class RecurrentBlock(nn.Module):
    """Pre-norm residual block matching SpikingBlock, with a gated recurrent cell."""

    def __init__(self, kind, width, hidden):
        super().__init__()
        self.kind = kind
        self.norm = nn.RMSNorm(width)
        self.rnn = (nn.LSTM if kind == 'lstm' else nn.GRU)(width, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, width, bias=False)

    def forward(self, x, state):
        if state is None:
            hx = None
        elif self.kind == 'lstm':
            cell, hidden = state
            hx = (hidden[None].contiguous(), cell[None].contiguous())
        else:
            hx = state[0][None].contiguous()
        out, hn = self.rnn(self.norm(x), hx)
        new = (hn[1][0], hn[0][0]) if self.kind == 'lstm' else (hn[0],)
        return x + self.readout(out), new, x.new_zeros(())


class RecurrentLM(nn.Module):
    def __init__(self, kind, width=WIDTH):
        super().__init__()
        hidden = width if kind == 'lstm' else 2 * width
        self.embedding = nn.Embedding(VOCAB, width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.layers = nn.ModuleList(
            (SSMBlock(width, hidden) if kind == 'ssm' else RecurrentBlock(kind, width, hidden))
            for _ in range(LAYERS)
        )
        self.norm = nn.RMSNorm(width)

    def forward(self, input_ids, state=None):
        if state is not None and len(state) != len(self.layers):
            raise ValueError('Expected one state per layer')
        x = self.embedding(input_ids)
        states, rates = [], []
        for i, layer in enumerate(self.layers):
            x, new, rate = layer(x, None if state is None else state[i])
            states.append(new)
            rates.append(rate)
        return F.linear(self.norm(x), self.embedding.weight), states, torch.stack(rates)


def build(mode, seed, width=WIDTH):
    if mode in SOMA_MODES:
        if width == WIDTH and mode in ('binary', 'four', 'soft'):
            return build_soma(mode, seed)
        torch.manual_seed(seed)
        model = SomaForCausalLM(SomaConfig(VOCAB, width, LAYERS))
        if mode != 'binary':
            block = SOMA_BLOCKS[mode]
            for i, original in enumerate(model.layers):
                replacement = block(width)
                replacement.load_state_dict(original.state_dict())
                model.layers[i] = replacement
        return model
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode}')
    torch.manual_seed(seed)
    return RecurrentLM(mode, width=width)


@torch.inference_mode()
def state_bytes(model):
    device = model.embedding.weight.device
    _, states, _ = model(torch.zeros(1, 1, dtype=torch.long, device=device))
    return sum(t.numel() * 4 for layer in states for t in layer)


def chunks(model, rows, window):
    state = None
    for start in range(0, rows.size(1) - 1, window):
        x = rows[:, start:start + window + 1]
        logits, state, _ = model(x[:, :-1], state)
        state = [tuple(t.detach() for t in layer) for layer in state]
        yield logits, x[:, 1:]


def train(model, rows, lag=64, update_span=64, lr=0.003):
    """Same schedule as benchmark_credit.train, with state of any tuple length."""
    if lag <= 0 or update_span <= 0 or update_span % lag or (rows.size(1) - 1) % update_span:
        raise ValueError('lag must divide update_span, which must divide stream length')
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    steps, recent, acc = 0, [], 0.
    for i, (z, y) in enumerate(chunks(model.train(), rows, lag), 1):
        loss = F.cross_entropy(z.transpose(1, 2), y)
        (loss * (lag / update_span)).backward()
        acc += loss.item() * lag / update_span
        if i * lag % update_span == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
            recent = (recent + [acc])[-16:]
            acc = 0.
    return steps, sum(recent) / len(recent)


def run(mode, seed, updates, ages, lr, device, width=WIDTH):
    torch.set_num_threads(1)
    rows, _ = stream(-seed - 10000, 16, 64 * updates)
    model = build(mode, seed, width=width).to(device)
    start = time.perf_counter()
    steps, loss = train(model, rows.to(device), 64, lr=lr)
    seconds = time.perf_counter() - start
    assert steps == updates
    model.eval().requires_grad_(False)
    meta = dict(seed=seed, mode=mode, updates=updates, lr=lr, width=width, device=device,
                params=sum(p.numel() for p in model.parameters()), state_bytes=state_bytes(model),
                train_loss=round(loss, 5), train_seconds=round(seconds, 1))
    reference = {}
    for age in ages:
        yield dict(meta, **diagnose(model, age, reference=reference))


def best_probe(record, stage='before'):
    """Highest mean-over-keys test accuracy among this stage's state components."""
    scores = {k[len(stage):]: sum(a for a, _ in v) / len(v)
              for k, v in record['probes'].items() if k.startswith(stage)}
    name = max(scores, key=scores.get)
    return name, scores[name]


def bootstrap(values, samples=10000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples))
    return sum(values) / len(values), means[int(.025 * samples)], means[int(.975 * samples) - 1]


def summarize(paths, reference='binary'):
    table = defaultdict(dict)
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                width = r.get('width', WIDTH)
                table[r['mode'], width, r['updates'], r['lr'], r['age']][r['seed']] = r
    out = []
    for (mode, width, updates, lr, age), by_seed in sorted(table.items()):
        gaps = {s: best_probe(r)[1] - r['accuracy'] for s, r in by_seed.items()}
        row = dict(mode=mode, width=width, updates=updates, lr=lr, age=age, seeds=len(by_seed),
                   backbone=sum(r['accuracy'] for r in by_seed.values()) / len(by_seed),
                   both=sum(r['both'] for r in by_seed.values()) / len(by_seed),
                   probe=sum(best_probe(r)[1] for r in by_seed.values()) / len(by_seed),
                   probe_names=sorted({best_probe(r)[0] for r in by_seed.values()}),
                   gap=bootstrap(list(gaps.values())))
        ref = table.get((reference, width, updates, lr, age), {})
        shared = sorted(set(ref) & set(by_seed))
        if mode != reference and shared:
            diff = [best_probe(ref[s])[1] - ref[s]['accuracy'] - gaps[s] for s in shared]
            row[f'gap_{reference}_minus_mode'] = bootstrap(diff)
        out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', default=list(MODES), choices=MODES)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(51, 61)))
    parser.add_argument('--updates', type=int, default=256)
    parser.add_argument('--ages', nargs='+', type=int, default=[4, 16, 32, 64])
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--width', type=int, default=WIDTH)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--summarize', nargs='+', metavar='JSONL')
    args = parser.parse_args()
    if args.summarize:
        for row in summarize(args.summarize):
            print(json.dumps(row), flush=True)
        return
    if args.ages[0] != 4:
        raise ValueError('the first age must be 4: it fits the transfer reference')
    for seed in args.seeds:
        for mode in args.modes:
            for record in run(mode, seed, args.updates, args.ages, args.lr, args.device, width=args.width):
                print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
