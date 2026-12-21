"""NeurIPS E4: readout geometry of pre-query layer-1 membrane voltage across ages."""
import argparse
import json
import time

import torch

from benchmark_credit import pairs
from benchmark_silent import MODES, WIDTH, build, state_bytes, train
from benchmark_stream import stream

DEFAULT_AGES = (4, 8, 16, 32, 64, 128)
DEFAULT_SIZES = (1024, 256, 512)
SPLIT_SEEDS = (2002, 3002, 1002)
SMOKE_AGES = (4, 16)
SMOKE_SIZES = (32, 16, 16)


def fit_ridge(features, labels, sizes):
    """Centred ridge direction with penalty chosen by calib MSE."""
    x = features.double().cpu()
    y = labels.double().cpu() * 2 - 1
    n, c, _ = sizes
    center = x[:n].mean(0)
    x = x - center
    gram = x[:n].T @ x[:n] / n
    rhs = x[:n].T @ y[:n] / n
    penalties = torch.tensor([1e-5, .001, .1, 1.], dtype=x.dtype)
    systems = gram + penalties[:, None, None] * torch.eye(x.size(1), dtype=x.dtype)
    weights = torch.linalg.solve(systems, rhs[:, None].expand(len(penalties), -1, -1)).squeeze(-1)
    scores = x @ weights.T
    best = int((scores[n:n + c] - y[n:n + c, None]).square().mean(0).argmin().item())
    return weights[best], center, float(penalties[best].item())


def cosine_matrix(vectors):
    """Pairwise cosine similarity matrix for a sequence of 1-D tensors."""
    mat = torch.stack([v.double() for v in vectors])
    norms = mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    unit = mat / norms
    return (unit @ unit.T).tolist()


def principal_angles_deg(u, v):
    """Principal angles (degrees) between the column spans of u and v."""
    q_u, _ = torch.linalg.qr(u.double(), mode='reduced')
    q_v, _ = torch.linalg.qr(v.double(), mode='reduced')
    sv = torch.linalg.svdvals(q_u.T @ q_v).clamp(0.0, 1.0)
    return [float(a) for a in torch.rad2deg(torch.acos(sv)).tolist()]


def projection_snr(scores, labels):
    """(mean_pos - mean_neg) / pooled_std on test projections."""
    s = scores.double()
    y = labels.bool()
    pos, neg = s[y], s[~y]
    if len(pos) < 2 or len(neg) < 2:
        return 0.0
    pooled_var = ((len(pos) - 1) * pos.var(unbiased=True) + (len(neg) - 1) * neg.var(unbiased=True)) / (
        len(pos) + len(neg) - 2
    )
    pooled_std = pooled_var.clamp_min(0.0).sqrt()
    if pooled_std.item() == 0.0:
        return 0.0
    return float(((pos.mean() - neg.mean()) / pooled_std).item())


@torch.inference_mode()
def analyze_geometry(model, ages=DEFAULT_AGES, sizes=DEFAULT_SIZES, split_seeds=SPLIT_SEEDS):
    """Fit per-key ridge directions on pre-query L1V at each age and compare geometry."""
    device = model.embedding.weight.device
    n_test = sizes[-1]
    directions = {0: [], 1: []}
    per_key = {
        key: dict(norms=[], snr=[], acc_own=[], acc_age4=[], penalties=[])
        for key in (0, 1)
    }
    ref = {}
    for age in ages:
        rows = torch.cat([pairs(age, n, s) for n, s in zip(sizes, split_seeds)])
        assert len(set(map(tuple, rows[:, :-1].tolist()))) == len(rows)
        rows = rows.to(device)
        _, written, _ = model(rows[:, :32])
        _, before, _ = model(rows[:, 32:-2], written)
        query = rows[:, -2:-1]
        l1v = before[0][0]
        for key in (0, 1):
            keep = query[:, 0] == 4 + key
            features = l1v[keep].cpu()
            labels = (rows[keep, -1] - 6).cpu()
            weight, center, penalty = fit_ridge(features, labels, sizes)
            directions[key].append(weight)
            x_test = features[-n_test:].double()
            y_test = labels[-n_test:]
            scores_own = (x_test - center) @ weight
            acc_own = float(((scores_own > 0) == y_test.bool()).double().mean().item())
            if age == ages[0]:
                ref[key] = (weight, center)
            ref_w, ref_c = ref[key]
            scores_ref = (x_test - ref_c) @ ref_w
            acc_ref = float(((scores_ref > 0) == y_test.bool()).double().mean().item())
            slot = per_key[key]
            slot['norms'].append(float(weight.norm().item()))
            slot['snr'].append(projection_snr(scores_own, y_test))
            slot['acc_own'].append(acc_own)
            slot['acc_age4'].append(acc_ref)
            slot['penalties'].append(penalty)

    keys_out = {}
    for key in (0, 1):
        keys_out[str(key)] = dict(
            cosine=cosine_matrix(directions[key]),
            **per_key[key],
        )

    n_ages = len(ages)
    angles = [[None] * n_ages for _ in range(n_ages)]
    bases = [torch.stack([directions[0][i], directions[1][i]], dim=1) for i in range(n_ages)]
    for i in range(n_ages):
        for j in range(n_ages):
            angles[i][j] = principal_angles_deg(bases[i], bases[j])

    return dict(
        ages=list(ages),
        sizes=list(sizes),
        split_seeds=dict(fit=split_seeds[0], calib=split_seeds[1], test=split_seeds[2]),
        keys=keys_out,
        principal_angles_deg=angles,
    )


def run(mode, seed, updates, lr, ages=DEFAULT_AGES, sizes=DEFAULT_SIZES,
        width=WIDTH, device='cpu', smoke=False):
    torch.set_num_threads(1)
    rows, _ = stream(-seed - 10000, 16, 64 * updates)
    model = build(mode, seed, width=width).to(device)
    start = time.perf_counter()
    steps, loss = train(model, rows.to(device), 64, lr=lr)
    seconds = time.perf_counter() - start
    assert steps == updates
    model.eval().requires_grad_(False)
    meta = dict(
        seed=seed,
        mode=mode,
        updates=updates,
        lr=lr,
        width=width,
        device=device,
        params=sum(p.numel() for p in model.parameters()),
        state_bytes=state_bytes(model),
        train_loss=round(loss, 5),
        train_seconds=round(seconds, 1),
        smoke=smoke,
    )
    return dict(meta, **analyze_geometry(model, ages=ages, sizes=sizes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', default='binary', choices=MODES)
    parser.add_argument('--seeds', nargs='+', type=int, default=[51])
    parser.add_argument('--updates', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--width', type=int, default=WIDTH)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    ages = SMOKE_AGES if args.smoke else DEFAULT_AGES
    sizes = SMOKE_SIZES if args.smoke else DEFAULT_SIZES
    for seed in args.seeds:
        record = run(
            args.mode,
            seed,
            args.updates,
            args.lr,
            ages=ages,
            sizes=sizes,
            width=args.width,
            device=args.device,
            smoke=args.smoke,
        )
        print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
