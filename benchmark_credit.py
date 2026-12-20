"""Fixed-budget binary Soma: change gradient horizon, never the update cadence."""
import argparse
import random

import torch
from torch.nn import functional as F

from benchmark_stream import build, chunks, stream


def train(model, rows, lag, update_span=64):
    if lag <= 0 or update_span <= 0 or update_span % lag or (rows.size(1)-1) % update_span:
        raise ValueError('lag must divide update_span, which must divide stream length')
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    opt.zero_grad(set_to_none=True)
    steps = 0
    for i, (z, y) in enumerate(chunks(model.train(), rows, lag, False), 1):
        loss = F.cross_entropy(z.transpose(1, 2), y)
        (loss * (lag / update_span)).backward()
        if i * lag % update_span == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
    return steps


def pairs(age, count=512, seed=1002):
    # Write at position 31, query at 31+age. Only the other bit can change in between.
    if age < 1:
        raise ValueError('age must be positive')
    rng = random.Random(seed)
    prefixes, _ = stream(seed + 1, count, 31)
    rows = []
    for i in range(count):
        key = i % 2
        other = 1 - key
        # Keep the prefix valid: never insert a write between a query and its answer.
        prefix = prefixes[i, :31].tolist()
        if prefix[-1] in (4, 5):
            prefix[-1] = 8
        tail = [rng.choice((8, 9, 8, 9, 2*other, 2*other+1)) for _ in range(age-1)]
        for bit in (0, 1):
            rows.append(prefix + [2*key+bit] + tail + [4+key, 6+bit])
    return torch.tensor(rows)


@torch.inference_mode()
def measure(model, rows, reset=False):
    model.eval()
    predictions = []
    for batch in rows.split(128):
        last_logits = list(chunks(model, batch, 32, reset))[-1][0]
        predictions.append(last_logits[:, -1].argmax(-1))
    ok = (torch.cat(predictions) == rows[:, -1]).view(-1, 2)
    return ok.float().mean().item(), ok.all(1).float().mean().item()


@torch.inference_mode()
def natural(model, test, reset):
    rows, ages = test
    far = ages >= 13
    cross = ages > torch.arange(ages.size(1)) % 32
    predictions = []
    for batch in rows.split(128):
        predictions.append(torch.cat([z.argmax(-1) for z, _ in chunks(model.eval(), batch, 32, reset)], 1))
    ok = torch.cat(predictions) == rows[:, 1:]
    return [(int(ok[m].sum()), int(m.sum())) for m in (far & cross, far & ~cross, ages > 32)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lags', type=int, nargs='+', default=[8, 32, 64])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    args = parser.parse_args()
    torch.set_num_threads(1)
    test = stream(1001, 2048, 256)
    probes = {a: pairs(a) for a in (4, 16, 32, 64)}
    print('seed lag steps reset | cross32 within32 age>32 (correct,total) | ages 4/16/32/64 (single%,both%)')
    for seed in args.seeds:
        rows, _ = stream(-seed-10000, 16, 16384)
        for lag in args.lags:
            model = build('binary', seed)
            steps = train(model, rows, lag)
            for reset in (False, True):
                scores = [tuple(round(100*x, 2) for x in measure(model, p, reset)) for p in probes.values()]
                print(seed, lag, steps, reset, natural(model, test, reset), scores, flush=True)


if __name__ == '__main__':
    main()
