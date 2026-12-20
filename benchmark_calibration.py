"""Frozen cross-distance threshold experiment. Run from the repository root."""
import json
import hashlib
import torch
from benchmark_probe import diagnose, ridge_scores, train, stream, build
from benchmark_credit import pairs

SIZES = (1024, 256, 512)


def threshold(scores, labels):
    # Maximize calibration accuracy; include constant classifiers, prefer near zero.
    v = scores.unique(sorted=True)
    candidates = torch.cat([v[:1]-1, (v[1:]+v[:-1])/2, v[-1:], v.new_zeros(1)])
    hits = ((scores[:, None] > candidates) == labels[:, None]).sum(0)
    best = candidates[hits == hits.max()]
    return best[best.abs().argmin()]


def metrics(scores, labels, cut=0.):
    assert torch.equal(labels.view(-1, 2), labels.new_tensor([0, 1]).expand(len(labels)//2, 2))
    ok = ((scores > cut) == labels).view(-1, 2)
    d = scores[1::2] - scores[::2]
    return torch.stack([ok.float().mean(), ok.all(1).float().mean(),
                        ((d > 0).float() + .5*(d == 0)).mean()]).tolist()


def compare(ref, x, y, sizes=SIZES, shuffle=None):
    n, c, t = sizes
    # Both blocks projected with identical distance-4 weights and center.
    cal, z = ridge_scores(ref, y, sizes, shuffle, target=x[n:]).split((c, t))
    labels = y[n:n+c]
    if shuffle is not None:
        labels = labels[torch.randperm(c, generator=torch.Generator().manual_seed(shuffle+1000))]
    cut = threshold(cal, labels)
    local = ridge_scores(x, y, sizes, shuffle)[-t:]
    return [metrics(z, y[-t:]), metrics(z, y[-t:], cut), metrics(local, y[-t:])], cut.item()


@torch.inference_mode()
def evaluate(model, seed):
    ref = {}
    for age in (4, 16, 32, 64):
        diag = diagnose(model, age, SIZES, ref)
        rows = torch.cat([pairs(age, n, s) for n, s in zip(SIZES, (2002, 3002, 1002))])
        _, state, _ = model(rows[:, :-2])
        results, cuts, controls = [], [], []
        for k in (0, 1):
            keep = rows[:, -2] == k+4
            x, y = state[0][0][keep], rows[keep, -1]-6
            src = ref['L1V', k]
            m, cut = compare(src, x, y)
            assert m[0][0] == diag['transfer']['L1V'][k]
            assert m[2][0] == diag['probes']['beforeL1V'][k][0]
            results.append(m)
            cuts.append(cut)
            controls.extend(compare(src, x, y, shuffle=s)[0] for s in range(101, 111))
        yield dict(seed=seed, age=age, backbone=[diag['accuracy'],diag['both']],
                   fixed_calibrated_local=torch.tensor(results).mean(0).tolist(),
                   shuffled=torch.tensor(controls).mean(0).tolist(), thresholds=cuts,
                   split_sha256=hashlib.sha256(rows.numpy().tobytes()).hexdigest())


if __name__ == '__main__':
    torch.set_num_threads(1)
    for seed in (42, 44, 45):
        model = build('binary', seed)
        rows, _ = stream(-seed-10000, 16, 16384)
        steps = train(model, rows, 64)
        assert steps == 256
        for row in evaluate(model.eval().requires_grad_(False), seed):
            print(json.dumps(row, allow_nan=False), flush=True)
