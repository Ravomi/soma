"""Shared-vocabulary paired updates and CPU write skipping."""
import random
import statistics
import time

import torch
from torch.nn import functional as F

from model.event_memory import EventMemory
from model.model_soma import SomaConfig, SomaForCausalLM


def batch(rng, count, pairs, excluded=()):
    rows, labels = [], []
    while len(rows) < pairs * 2:
        keys = rng.sample(range(32), count)
        values = rng.sample(range(32), count + 1)
        q, other = rng.sample(range(count), 2)
        prefix = []
        for key, value in zip(keys, values):
            prefix.extend([32, key, rng.randrange(32), 33, value])
        tail = [rng.randrange(32), 33, values[-1], 34, keys[q]]
        pair = [prefix + [32, keys[i]] + tail for i in (other, q)]
        if any(tuple(row) in excluded for row in pair):
            continue
        rows.extend(pair)
        labels.extend([values[q], values[-1]])
    return torch.tensor(rows), torch.tensor(labels)


@torch.inference_mode()
def measure(model, x):
    dense, gates = model(x, last=True)
    sparse, _ = model(x, skip=True, last=True)
    torch.testing.assert_close(dense, sparse)
    timings = [[], []]
    for i in range(13):
        for skip in (False, True):
            start = time.perf_counter()
            model(x, last=True, skip=skip)
            if i >= 2:
                timings[skip].append(time.perf_counter() - start)
    print('batch, skip%, dense/skip tokens/s:', len(x), round(100*(1-gates.mean().item()), 2),
          *(round(x.numel()/statistics.median(t)) for t in timings))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng, test = random.Random(42), random.Random(43)
    tests = {n: batch(test, n, 128) for n in (2, 4, 8)}
    excluded = {tuple(row) for x, _ in tests.values() for row in x.tolist()}
    model = EventMemory(SomaForCausalLM(SomaConfig(35, 64, 2)))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(1000):
        x, y = batch(rng, rng.choice((2, 3, 4)), 32, excluded)
        logits, gates = model(x, last=True)
        loss = F.cross_entropy(logits[:, 0], y) + 0.05 * gates.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    model.eval()
    with torch.inference_mode():
        print('entities retain update both recent_both')
        for n, (x, y) in tests.items():
            pred = model(x, last=True)[0][:, 0].argmax(-1)
            hits = (pred == y).reshape(-1, 2)
            recent = (x[:, -3] == y).reshape(-1, 2)
            print(n, *(round(m.float().mean().item()*100, 1) for m in
                       (*hits.unbind(1), hits.all(1), recent.all(1))))
        for size in (1, 32):
            measure(model, tests[8][0][:size])


if __name__ == '__main__':
    main()
