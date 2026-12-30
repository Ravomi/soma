"""Issue 25: frozen, per-key ridge probes and pre-query state interventions."""
import argparse
import json

import torch

from benchmark_credit import pairs, train
from benchmark_stream import build, stream


def ridge_scores(features, labels, sizes, shuffle=None, target=None):
    # CPU float64 solve; each split consists of complete pairs for one key.
    x = features.double().cpu()
    y = labels.double().cpu() * 2 - 1
    n, c, _ = sizes
    if shuffle is not None:
        rng = torch.Generator().manual_seed(shuffle)
        for part in (y[:n], y[n:n+c]):
            part.copy_(part[torch.randperm(len(part), generator=rng)])
    center = x[:n].mean(0)
    x = x - center
    gram = x[:n].T @ x[:n] / n
    rhs = x[:n].T @ y[:n] / n
    penalties = torch.tensor([1e-5, .001, .1, 1.], dtype=x.dtype)
    systems = gram + penalties[:, None, None] * torch.eye(x.size(1), dtype=x.dtype)
    weights = torch.linalg.solve(systems, rhs[:, None].expand(len(penalties), -1, -1)).squeeze(-1)
    scores = x @ weights.T
    best = (scores[n:n+c] - y[n:n+c, None]).square().mean(0).argmin()
    if target is not None:
        return ((target.double().cpu() - center) @ weights.T)[:, best]
    return scores[:, best]


def probe(features, labels, sizes, shuffle=None, target=None):
    scores = ridge_scores(features, labels, sizes, shuffle, target)
    pred = scores[-sizes[-1]:] > 0
    return pred, (pred == labels[-sizes[-1]:].cpu()).float().mean().item()


def margin(z, bits):
    return (z[:, 7] - z[:, 6]) * (2 * bits - 1)


@torch.inference_mode()
def diagnose(model, age, sizes=(1024, 256, 512), reference=None):
    device = model.embedding.weight.device
    # Each key has half the pairs, hence as many rows as total pairs per split.
    rows = torch.cat([pairs(age, n, s) for n, s in zip(sizes, (2002, 3002, 1002))])
    assert len(set(map(tuple, rows[:, :-1].tolist()))) == len(rows)
    rows = rows.to(device)
    _, written, _ = model(rows[:, :32])
    _, before, _ = model(rows[:, 32:-2], written)
    query = rows[:, -2:-1]
    logits, after, _ = model(query, before)
    end = slice(-2*sizes[-1], None)
    z = logits[end, 0]
    labels = rows[end, -1]
    bits = labels - 6
    wrong = z.argmax(1) != labels
    base = margin(z, bits)
    cleared = model(rows[end, 32:-1])[0][:, -1]
    torch.testing.assert_close(cleared[::2], cleared[1::2])
    result = dict(age=age, accuracy=(~wrong).float().mean().item(),
                  both=(~wrong).view(-1, 2).all(1).float().mean().item(),
                  margin=base.mean().item(), reset_accuracy=(cleared.argmax(1)==labels).float().mean().item(),
                  probes={}, interventions={}, transfer={})
    state = [tuple(t[end] for t in layer) for layer in before]
    idx = torch.arange(len(z), device=device)
    donors = {'paired': idx ^ 1, 'same': idx.roll(4), 'different': idx.roll(4) ^ 1}
    for stage, layers in [('written', written), ('before', before), ('after', after)]:
        for layer, components in enumerate(layers):
            for part, x in enumerate(components):
                name = f'L{layer+1}' + ('S' if part else 'V')
                stats = []
                decoded = torch.zeros_like(wrong)
                for key in (0, 1):
                    keep = query[:, 0] == 4 + key
                    y = rows[keep, -1] - 6
                    features = x[keep].cpu()
                    pred, acc = probe(features, y, sizes)
                    shuffled = sum(probe(features, y, sizes, s)[1] for s in range(101, 111)) / 10
                    if reference is not None and stage == 'before':
                        if age == 4:
                            reference[name, key] = features
                        _, transfer = probe(reference[name, key], y, sizes, target=features[-sizes[-1]:])
                        result['transfer'].setdefault(name, []).append(transfer)
                    stats.append([acc, shuffled])
                    decoded[keep[end]] = pred.to(device) == bits[keep[end]]
                result['probes'][stage + name] = stats
                if stage != 'before':
                    continue
                subset = decoded & wrong
                changes = {'n': int(subset.sum())}
                for donor, perm in donors.items():
                    swapped = [list(pair) for pair in state]
                    swapped[layer][part] = state[layer][part][perm]
                    new = model(query[end], swapped)[0][:, 0]
                    delta = margin(new, bits) - base
                    changes[donor] = [delta.mean().item(), delta[subset].mean().item() if subset.any() else None]
                result['interventions'][name] = changes
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 44, 45])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        rows, _ = stream(-seed-10000, 16, 16384)
        model = build('binary', seed).to(args.device)
        steps = train(model, rows.to(args.device), 64)
        assert steps == 256
        model.eval().requires_grad_(False)
        reference = {}
        for age in (4, 16, 32, 64):
            print(json.dumps(dict(seed=seed, **diagnose(model, age, reference=reference)), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
