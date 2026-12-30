"""Non-adjacent paired recall with matched LIF-driven write gates."""
import argparse
import random

import torch
from torch import nn
from torch.nn import functional as F

from model.associative import AssociativeReadout
from model.model_soma import SomaConfig, SomaForCausalLM, Spike


class Binding(AssociativeReadout):
    def __init__(self, mode):
        super().__init__(SomaForCausalLM(SomaConfig(49, 64, 2)))
        self.mode = mode
        self.select = nn.Linear(64, 1)

    def forward(self, ids, block=False):
        logits, _, _, events = self.backbone(ids, return_events=True)
        values = F.rms_norm(self.backbone.embedding(ids), (64,))
        keys = F.normalize(self.address(ids), dim=-1)
        select = self.select(values).sigmoid()
        drive = self.write(events)
        gates = Spike.apply(drive) if self.mode in ('spike', 'sparse') else drive.sigmoid()
        if block:
            gates = torch.zeros_like(gates)
        memory = values.new_zeros(len(ids), keys.size(-1), values.size(-1))
        pending = keys[:, :1]
        for t in range(1, ids.size(1)):
            error = values[:, t:t+1] - pending.bmm(memory)
            memory = memory + pending.transpose(1, 2).bmm(gates[:, t:t+1] * error)
            if self.mode == 'adjacent':
                pending = keys[:, t:t+1]
            else:
                pending = torch.lerp(pending, keys[:, t:t+1], select[:, t:t+1])
        read = keys[:, -1:].bmm(memory).squeeze(1)
        scores = logits[:, -1] + F.linear(read, self.backbone.embedding.weight)
        return scores, gates[:, 1:]


def batch(rng, gap, pairs, excluded=()):
    rows, targets = [], []
    while len(rows) < 2 * pairs:
        a, b = rng.sample(range(1, 25), 2)
        old, new = rng.sample(range(25, 41), 2)
        start = [a] + rng.choices(range(41, 49), k=gap) + [old]
        end = rng.choices(range(41, 49), k=gap) + [new, a]
        pair = [start + [key] + end for key in (b, a)]
        if any(tuple(row) in excluded for row in pair):
            continue
        rows.extend(pair)
        targets.extend((old, new))
    return torch.tensor(rows), torch.tensor(targets)


@torch.inference_mode()
def evaluate(model, tests):
    for gap, (x, y) in tests.items():
        scores, gates = model(x)
        correct = (scores.argmax(-1) == y).view(-1, 2)
        blocked = model(x, block=True)[0].argmax(-1) == y
        # Evaluation only: gate index 0 corresponds to input index 1.
        expected = torch.zeros_like(gates)
        expected[:, [gap, 2 * gap + 2]] = 1
        exact = (gates == expected).flatten(1).all(1)
        metrics = [*correct.unbind(1), correct.all(1), gates, blocked.view(-1, 2).all(1)]
        if model.mode in ('spike', 'sparse'):
            metrics.append(exact)
        print(model.mode, gap, *(f'{m.float().mean().item()*100:.1f}' for m in metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--modes', nargs='+', choices=('adjacent', 'continuous', 'spike', 'sparse'),
                        default=['adjacent', 'continuous', 'spike', 'sparse'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    test_rng = random.Random(43)
    tests = {gap: batch(test_rng, gap, 128) for gap in (0, 2, 4, 8, 16)}
    excluded = {tuple(row) for x, _ in tests.values() for row in x.tolist()}
    print('mode gap retain update both mean_gate blocked_both [binary_exact_writes] (%)')
    for mode in args.modes:
        torch.manual_seed(args.seed)
        rng = random.Random(args.seed)
        model = Binding(mode)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(args.steps):
            x, y = batch(rng, rng.choice((0, 1, 2, 4)), 32, excluded)
            optimizer.zero_grad(set_to_none=True)
            scores, gates = model(x)
            loss = F.cross_entropy(scores, y)
            if mode == 'sparse':
                loss = loss + 0.05 * gates.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        evaluate(model.eval(), tests)


if __name__ == '__main__':
    main()
