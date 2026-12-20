"""Continuous prediction with matched binary, four-level and soft communication."""
import argparse
import random

import torch
from torch.nn import functional as F

from model.model_soma import SomaConfig, SomaForCausalLM, SpikingBlock


class SoftBlock(SpikingBlock):
    levels = None

    def communicate(self, drive, fired):
        # This curve's derivative matches Spike.backward, including at zero.
        soft = 0.5 + drive / (1 + 2 * drive.abs())
        if self.levels is None:
            return soft
        hard = (soft * (self.levels - 1)).round() / (self.levels - 1)
        return hard.detach() + (soft - soft.detach())


class FourLevelBlock(SoftBlock):
    levels = 4


def build(mode, seed):
    torch.manual_seed(seed)
    model = SomaForCausalLM(SomaConfig(10, 48, 2))
    if mode != 'binary':
        block = {'four': FourLevelBlock, 'soft': SoftBlock}[mode]
        for i, original in enumerate(model.layers):
            replacement = block(48)
            replacement.load_state_dict(original.state_dict())
            model.layers[i] = replacement
    return model


def stream(seed, batch, length):
    """Write 0..3, ask 4..5, answer 6..7, noise 8..9. Ages index answer targets."""
    rng = random.Random(seed)
    rows, ages = [], []
    for _ in range(batch):
        bits = [rng.randrange(2), rng.randrange(2)]
        row, seen = [bits[0], 2 + bits[1]], [0, 1]
        age = [-1] * length
        while len(row) <= length:
            event, key = rng.random(), rng.randrange(2)
            if event < 0.2:
                bits[key] = rng.randrange(2)
                seen[key] = len(row)
                row.append(2 * key + bits[key])
            elif event < 0.4:
                if len(row) < length:
                    age[len(row)] = len(row) - seen[key]
                row.append(4 + key)
                seen[key] = len(row)
                row.append(6 + bits[key])
            else:
                row.append(8 + rng.randrange(2))
        rows.append(row[:length+1])
        ages.append(age)
    return torch.tensor(rows), torch.tensor(ages)


def chunks(model, rows, window, reset):
    state = None
    for start in range(0, rows.size(1)-1, window):
        x = rows[:, start:start+window+1]
        logits, state, _ = model(x[:, :-1], state)
        state = None if reset else [(v.detach(), s.detach()) for v, s in state]
        yield logits, x[:, 1:]


@torch.inference_mode()
def evaluate(model, test, window, reset):
    rows, ages = test
    logits = torch.cat([z for z, _ in chunks(model.eval(), rows, window, reset)], 1)
    labels = rows[:, 1:]
    loss = F.cross_entropy(logits.transpose(1, 2), labels).item()
    correct = logits.argmax(-1) == labels
    masks = [(ages >= 1) & (ages <= 4), (ages >= 5) & (ages <= 12), ages >= 13]
    return loss, [100 * correct[m].float().mean().item() for m in masks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window', type=int, default=32, choices=(8, 16, 32, 64, 128))
    parser.add_argument('--reset', action='store_true', help='discard state at each window boundary')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    args = parser.parse_args()
    torch.set_num_threads(1)
    test = stream(1001, 128, 256)
    a = test[1]
    print('query counts:', *[int(m.sum()) for m in ((a>=1)&(a<=4), (a>=5)&(a<=12), a>=13)])
    print('seed mode nats/token accuracy% by age: 1-4 5-12 13+')
    for seed in args.seeds:
        train, _ = stream(-seed-10000, 32, 8192)
        for mode in ('binary', 'four', 'soft'):
            model = build(mode, seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
            for logits, labels in chunks(model, train, args.window, args.reset):
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(logits.transpose(1, 2), labels).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            loss, acc = evaluate(model, test, args.window, args.reset)
            print(seed, mode, round(loss, 4), *(round(x, 2) for x in acc), flush=True)


if __name__ == '__main__':
    main()
