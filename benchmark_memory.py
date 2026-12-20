"""Paired last-write recall on CPU. Each record is two tokens: key, value."""
import argparse
import random

import torch
from torch.nn import functional as F

from model.associative import AssociativeReadout
from model.model_soma import SomaConfig, SomaForCausalLM


# 0 is filler, 1..24 are keys, 25..40 are values. Final key asks the question.
def sample(rng):
    return rng.sample(range(1, 25), 10), rng.sample(range(25, 41), 10)


def render(record, gap, count, slots):
    keys, values = record
    key, other = keys[:2]
    old, new = values[:2]
    start = [key, old]
    for i in range(slots):
        start.extend([keys[i+2], values[i+2]] if i < count else [0, 0])
    end = [0] * gap + [key]
    baseline = [key, old] + [0] * (2 * slots + 2) + end
    return baseline, start + [other, new] + end, start + [key, new] + end


GROUPS = [('short', 0, 0, 0)] + [('distance', gap, 1, 1) for gap in (0, 16, 64, 128)] + [
    ('interference', 0, count, 8) for count in (0, 1, 4, 8)]


def train_batch(rng, excluded):
    gap, slots = rng.choice([(0, 0), (0, 0), (0, 1), (4, 1), (16, 1), (0, 8)])
    rows, labels = [], []
    while len(rows) < 96:
        record = sample(rng)
        triple = render(record, gap, rng.randint(0, slots), slots)
        if any(tuple(row) in excluded for row in triple):
            continue
        rows.extend(triple)
        old, new = record[1][:2]
        labels.extend([old, old, new])
    return torch.tensor(rows), torch.tensor(labels)


def scores(model, ids):
    if isinstance(model, AssociativeReadout):
        return model(ids)
    return model(ids)[0][:, -1]


@torch.inference_mode()
def evaluate(model, records):
    print('group gap count baseline retain update both false_update stale (%)')
    old, new = torch.tensor([values[:2] for _, values in records]).T
    for name, gap, count, slots in GROUPS:
        rows = [row for r in records for row in render(r, gap, count, slots)]
        preds = [scores(model, batch).argmax(-1) for batch in torch.tensor(rows).split(96)]
        base, keep, update = torch.cat(preds).reshape(-1, 3).T
        metrics = (base == old, keep == old, update == new, (keep == old) & (update == new),
                   keep == new, update == old)
        print(name, gap, count, *(f'{m.float().mean().item()*100:.1f}' for m in metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--associative', action='store_true', help='add a gated associative readout')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng, test_rng = random.Random(42), random.Random(43)
    records = [sample(test_rng) for _ in range(128)]
    excluded = {tuple(row) for r in records for _, *params in GROUPS for row in render(r, *params)}
    model = SomaForCausalLM(SomaConfig(41, 64, 2))
    if args.associative:
        model = AssociativeReadout(model)
    print('parameters:', sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(args.steps):
        x, y = train_batch(rng, excluded)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(scores(model, x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    evaluate(model.eval(), records)
    if args.associative:
        print('Same trained weights, associative readout disabled:')
        evaluate(model.backbone, records)


if __name__ == '__main__':
    main()
