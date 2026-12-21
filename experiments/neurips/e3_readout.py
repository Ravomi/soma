"""NeurIPS E3 (issue #39): distance-free readout on a frozen backbone.

Fit a single per-key linear readout on pre-query layer-1 state using only short
distances (4/16/32) with no distance, label, pair-order, or counterfactual
partner inputs, then evaluate single-query full-vocab top-1 accuracy at held-out
readout distances (48/64/96) against matched controls and negative controls.
"""
import argparse
import hashlib
import json
import time
from collections import defaultdict

import torch
from torch.nn import functional as F

from benchmark_credit import pairs
from benchmark_silent import bootstrap, build, state_bytes, train
from benchmark_stream import stream

ALLOWED_MODES = ('binary', 'four', 'soft', 'lstm')
PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1)
DEFAULT_FIT_AGES = (4, 16, 32)
DEFAULT_CALIB_AGES = (4, 16, 32)
DEFAULT_TEST_AGES = (4, 16, 32, 48, 64, 96)
DEFAULT_SIZES = (1024, 256, 512)
SMOKE_FIT_AGES = (4, 16)
SMOKE_CALIB_AGES = (4, 16)
SMOKE_TEST_AGES = (4, 16)
SMOKE_SIZES = (32, 16, 16)
DECISION_AGE = 64
CONDITIONS = (
    'original',
    'bias',
    'spike',
    'voltage',
    'voltage_shuffled',
    'voltage_permuted',
    'voltage_zero',
)
DIFF_COMPARISONS = (
    ('voltage_minus_original', 'original'),
    ('voltage_minus_bias', 'bias'),
    ('voltage_minus_spike', 'spike'),
    ('voltage_minus_shuffled', 'voltage_shuffled'),
    ('voltage_minus_permuted', 'voltage_permuted'),
)
DECISION_DIFFS = (
    'voltage_minus_original',
    'voltage_minus_bias',
    'voltage_minus_shuffled',
    'voltage_minus_permuted',
)
NUM_KEYS = 2
ANSWER_ZERO = 6
ANSWER_ONE = 7
PREFIX_LEN = 31


class KeyedReadout:
    """Per-key linear readout modifying only answer logits (tokens 6 and 7).

    Inference accepts only (features, keys, base_logits): it has no distance,
    label, pair-order, or counterfactual-partner inputs.
    """

    def __init__(self, weights, bias, center):
        if weights.ndim != 2 or bias.ndim != 1 or center.ndim != 2:
            raise ValueError('Expected weights (K, D), bias (K,), center (K, D)')
        if weights.shape != center.shape or weights.shape[0] != bias.shape[0]:
            raise ValueError('Shape mismatch among weights, bias, and center')
        self.weights = weights.detach().double().cpu().clone()
        self.bias = bias.detach().double().cpu().clone()
        self.center = center.detach().double().cpu().clone()

    def score(self, features, keys):
        x = features.double().cpu()
        k = keys.long().cpu()
        return ((x - self.center[k]) * self.weights[k]).sum(dim=-1) + self.bias[k]

    def __call__(self, features, keys, base_logits):
        s = self.score(features, keys)
        out = base_logits.double().cpu().clone()
        out[:, ANSWER_ONE] = out[:, ANSWER_ONE] + s
        out[:, ANSWER_ZERO] = out[:, ANSWER_ZERO] - s
        return out


def data_seed(backbone_seed, split_index, age):
    return 1_000_000 + backbone_seed * 10_000 + split_index * 1_000 + age


def rows_sha256(rows_by_age):
    h = hashlib.sha256()
    for age in sorted(rows_by_age):
        t = rows_by_age[age].detach().cpu().to(torch.int64).contiguous().clone()
        h.update(f'{age}:{tuple(t.shape)}:'.encode('ascii'))
        h.update(bytes(t.untyped_storage()))
    return h.hexdigest()


def prefix_set(rows_by_age):
    seen = set()
    for rows in rows_by_age.values():
        seen.update(map(tuple, rows[:, :PREFIX_LEN].tolist()))
    return seen


def assert_disjoint_prefixes(fit_rows, calib_rows, test_rows):
    seen = prefix_set(fit_rows) | prefix_set(calib_rows)
    test = prefix_set(test_rows)
    overlap = seen & test
    if overlap:
        raise AssertionError(f'Test prefixes overlap with fit/calib prefixes: {len(overlap)} shared')


def generate_splits(backbone_seed, fit_ages, calib_ages, test_ages, sizes):
    fit_count, calib_count, test_count = sizes
    specs = (
        ('fit', 0, fit_ages, fit_count),
        ('calib', 1, calib_ages, calib_count),
        ('test', 2, test_ages, test_count),
    )
    splits = {}
    seeds = {}
    hashes = {}
    for name, split_index, ages, count in specs:
        by_age = {}
        age_seeds = {}
        for age in ages:
            s = data_seed(backbone_seed, split_index, age)
            by_age[age] = pairs(age, count, s)
            age_seeds[str(age)] = s
        splits[name] = by_age
        seeds[name] = age_seeds
        hashes[name] = rows_sha256(by_age)
    assert_disjoint_prefixes(splits['fit'], splits['calib'], splits['test'])
    return splits, seeds, hashes


@torch.inference_mode()
def extract_features(model, rows, batch_size=512):
    """Extract pre-query layer-1 state matching benchmark_probe.diagnose."""
    device = model.embedding.weight.device
    internals, transmitted, logits_list, keys_list, labels_list = [], [], [], [], []
    for batch in rows.split(batch_size):
        batch = batch.to(device)
        _, written, _ = model(batch[:, :32])
        _, before, _ = model(batch[:, 32:-2], written)
        query = batch[:, -2:-1]
        logits, _, _ = model(query, before)
        if len(before[0]) != 2:
            raise ValueError('Model layer 1 must expose (internal, transmitted) state tuple')
        internals.append(before[0][0].detach().cpu())
        transmitted.append(before[0][1].detach().cpu())
        logits_list.append(logits[:, 0].detach().cpu())
        keys_list.append((query[:, 0] - 4).detach().cpu())
        labels_list.append(batch[:, -1].detach().cpu())
    keys = torch.cat(keys_list)
    labels = torch.cat(labels_list)
    assert bool(((keys == 0) | (keys == 1)).all()), 'Unexpected query keys'
    assert bool(((labels == ANSWER_ZERO) | (labels == ANSWER_ONE)).all()), 'Unexpected answer tokens'
    return dict(
        internal=torch.cat(internals),
        transmitted=torch.cat(transmitted),
        logits=torch.cat(logits_list),
        keys=keys,
        labels=labels,
        prefixes=rows[:, :PREFIX_LEN].detach().cpu(),
    )


def pool_features(features_by_age, ages):
    return {
        field: torch.cat([features_by_age[a][field] for a in ages], dim=0)
        for field in ('internal', 'transmitted', 'logits', 'keys', 'labels')
    }


def compute_center(features, keys, num_keys=NUM_KEYS):
    x = features.double().cpu()
    k = keys.long().cpu()
    centers = []
    for key in range(num_keys):
        mask = k == key
        if not mask.any():
            raise ValueError(f'No samples for key {key}')
        centers.append(x[mask].mean(dim=0))
    return torch.stack(centers, dim=0)


def solve_readout(features, keys, base_logits, labels, center, penalty, fit_weights=True, max_iter=200):
    """Full-batch float64 CPU L-BFGS minimizing full-vocab CE + penalty * ||w||^2."""
    x = features.double().cpu()
    k = keys.long().cpu()
    z = base_logits.double().cpu()
    y = labels.long().cpu()
    c = center.double().cpu()
    num_keys, width = c.shape
    xc = x - c[k]
    b = torch.zeros(num_keys, dtype=torch.float64, requires_grad=True)
    if fit_weights:
        w = torch.zeros(num_keys, width, dtype=torch.float64, requires_grad=True)
        params = [w, b]
    else:
        w = torch.zeros(num_keys, width, dtype=torch.float64)
        params = [b]
    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=max_iter,
        history_size=20,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn='strong_wolfe',
    )

    def closure():
        opt.zero_grad()
        s = (xc * w[k]).sum(dim=-1) + b[k] if fit_weights else b[k]
        out = z.clone()
        out[:, ANSWER_ONE] = out[:, ANSWER_ONE] + s
        out[:, ANSWER_ZERO] = out[:, ANSWER_ZERO] - s
        loss = F.cross_entropy(out, y)
        if fit_weights and penalty > 0:
            loss = loss + penalty * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    assert torch.isfinite(w).all() and torch.isfinite(b).all(), 'Non-finite readout parameters'
    return KeyedReadout(w.detach(), b.detach(), c)


def fit_readout(fit_x, fit_k, fit_z, fit_y, cal_x, cal_k, cal_z, cal_y, penalties=PENALTIES):
    center = compute_center(fit_x, fit_k)
    best_ro, best_penalty, best_ce = None, None, float('inf')
    candidates = {}
    cal_y_cpu = cal_y.long().cpu()
    for p in penalties:
        ro = solve_readout(fit_x, fit_k, fit_z, fit_y, center, penalty=p, fit_weights=True)
        cal_out = ro(cal_x, cal_k, cal_z)
        ce = F.cross_entropy(cal_out, cal_y_cpu).item()
        candidates[str(p)] = ce
        if ce < best_ce:
            best_ro, best_penalty, best_ce = ro, float(p), ce
    fit_ce = F.cross_entropy(best_ro(fit_x, fit_k, fit_z), fit_y.long().cpu()).item()
    return best_ro, best_penalty, fit_ce, best_ce, candidates


def fit_bias_only(fit_x, fit_k, fit_z, fit_y, cal_x, cal_k, cal_z, cal_y):
    center = compute_center(fit_x, fit_k)
    ro = solve_readout(fit_x, fit_k, fit_z, fit_y, center, penalty=0.0, fit_weights=False)
    fit_ce = F.cross_entropy(ro(fit_x, fit_k, fit_z), fit_y.long().cpu()).item()
    cal_ce = F.cross_entropy(ro(cal_x, cal_k, cal_z), cal_y.long().cpu()).item()
    return ro, fit_ce, cal_ce


def permute_features_across_prefixes(features, keys, prefixes, seed):
    """Permute feature rows within each key so every row gets a different prefix.

    Samples a uniform row-level permutation within each key subject to
    src_prefix != dst_prefix (breaking both prefix and bit alignment while
    preserving the exact feature multiset within each key). Falls back to a
    Sattolo prefix cycle with shuffled within-prefix order if retries exhaust.
    """
    rng = torch.Generator().manual_seed(seed)
    out = features.clone()
    for key in sorted(set(keys.tolist())):
        key_idx = torch.nonzero(keys == key, as_tuple=False).squeeze(-1).tolist()
        groups = defaultdict(list)
        for i in key_idx:
            groups[tuple(prefixes[i].tolist())].append(i)
        group_lists = [groups[p] for p in sorted(groups)]
        m = len(group_lists)
        if m < 2:
            continue
        flat_idx = []
        gids = []
        for gid, grp in enumerate(group_lists):
            for idx in grp:
                flat_idx.append(idx)
                gids.append(gid)
        gid_t = torch.tensor(gids, dtype=torch.long)
        n = len(flat_idx)
        chosen = None
        for _ in range(256):
            perm = torch.randperm(n, generator=rng)
            if not bool((gid_t[perm] == gid_t).any()):
                chosen = perm.tolist()
                break
        if chosen is None:
            p_perm = list(range(m))
            for j in range(m - 1, 0, -1):
                swap = int(torch.randint(0, j, (1,), generator=rng).item())
                p_perm[j], p_perm[swap] = p_perm[swap], p_perm[j]
            for j, dst in enumerate(group_lists):
                src = group_lists[p_perm[j]]
                if len(dst) != len(src):
                    raise ValueError('Prefix groups within key must have equal size')
                inner = torch.randperm(len(src), generator=rng).tolist()
                for offset, s_local in enumerate(inner):
                    out[dst[offset]] = features[src[s_local]]
        else:
            for d_pos, s_pos in enumerate(chosen):
                out[flat_idx[d_pos]] = features[flat_idx[s_pos]]
    return out


def metrics_from_logits(logits, labels):
    z = logits.double().cpu()
    y = labels.long().cpu()
    bits = y - ANSWER_ZERO
    pred = z.argmax(dim=-1)
    ok = pred == y
    diff = z[:, ANSWER_ONE] - z[:, ANSWER_ZERO]
    margin = diff * (2 * bits - 1)
    # Pairs are laid out consecutively: (bit 0, bit 1).
    ranking = (diff[1::2] > diff[::2]).double().mean().item()
    return dict(
        accuracy=ok.double().mean().item(),
        both=ok.view(-1, 2).all(dim=1).double().mean().item(),
        margin=margin.mean().item(),
        ce=F.cross_entropy(z, y).item(),
        ranking=ranking,
    )


def verify_batch_order_invariance(readout, features, keys, base_logits, seed=0):
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(keys), generator=rng)
    orig = readout(features, keys, base_logits)
    shuf = readout(features[perm], keys[perm], base_logits[perm])
    torch.testing.assert_close(shuf, orig[perm], atol=1e-12, rtol=1e-12)
    assert torch.equal(shuf.argmax(dim=-1), orig[perm].argmax(dim=-1))


@torch.inference_mode()
def verify_backbone_order_invariance(model, rows, base_logits, seed=0):
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(rows), generator=rng)
    shuf = extract_features(model, rows[perm])
    torch.testing.assert_close(
        shuf['logits'].double(), base_logits[perm].double(), atol=1e-5, rtol=1e-5
    )


def run_seed(
    mode,
    seed,
    updates,
    lr,
    device='cpu',
    smoke=False,
    fit_ages=None,
    calib_ages=None,
    test_ages=None,
    sizes=None,
    penalties=PENALTIES,
):
    if mode not in ALLOWED_MODES:
        raise ValueError(f'Unsupported mode {mode!r}; expected one of {ALLOWED_MODES}')
    if fit_ages is None:
        fit_ages = SMOKE_FIT_AGES if smoke else DEFAULT_FIT_AGES
    if calib_ages is None:
        calib_ages = SMOKE_CALIB_AGES if smoke else DEFAULT_CALIB_AGES
    if test_ages is None:
        test_ages = SMOKE_TEST_AGES if smoke else DEFAULT_TEST_AGES
    if sizes is None:
        sizes = SMOKE_SIZES if smoke else DEFAULT_SIZES

    t_wall = time.perf_counter()
    torch.set_num_threads(1)

    rows, _ = stream(-seed - 10000, 16, 64 * updates)
    model = build(mode, seed).to(device)
    t_train = time.perf_counter()
    steps, train_loss = train(model, rows.to(device), 64, lr=lr)
    train_seconds = time.perf_counter() - t_train
    assert steps == updates
    model.eval().requires_grad_(False)
    frozen_weights = {k: v.clone() for k, v in model.state_dict().items()}
    params = sum(p.numel() for p in model.parameters())
    s_bytes = state_bytes(model)

    t_eval = time.perf_counter()
    splits, data_seeds, split_hashes = generate_splits(seed, fit_ages, calib_ages, test_ages, sizes)

    fit_feats = {a: extract_features(model, splits['fit'][a]) for a in fit_ages}
    calib_feats = {a: extract_features(model, splits['calib'][a]) for a in calib_ages}
    test_feats = {a: extract_features(model, splits['test'][a]) for a in test_ages}

    fit_pool = pool_features(fit_feats, fit_ages)
    cal_pool = pool_features(calib_feats, calib_ages)

    shuffle_seed = 2_000_000 + seed * 10_000 + 1
    batch_order_seed = 2_000_000 + seed * 10_000 + 2
    permute_seeds = {str(a): 2_000_000 + seed * 10_000 + 1000 + a for a in test_ages}

    # Verify backbone inference is invariant to batch ordering.
    check_age = DECISION_AGE if DECISION_AGE in test_feats else test_ages[-1]
    verify_backbone_order_invariance(
        model, splits['test'][check_age], test_feats[check_age]['logits'], seed=batch_order_seed
    )

    # Fit readouts on pooled fit ages, select penalty on pooled calib ages.
    orig_fit_ce = F.cross_entropy(fit_pool['logits'].double(), fit_pool['labels'].long()).item()
    orig_cal_ce = F.cross_entropy(cal_pool['logits'].double(), cal_pool['labels'].long()).item()

    bias_ro, bias_fit_ce, bias_cal_ce = fit_bias_only(
        fit_pool['internal'], fit_pool['keys'], fit_pool['logits'], fit_pool['labels'],
        cal_pool['internal'], cal_pool['keys'], cal_pool['logits'], cal_pool['labels'],
    )
    voltage_ro, voltage_pen, voltage_fit_ce, voltage_cal_ce, voltage_cands = fit_readout(
        fit_pool['internal'], fit_pool['keys'], fit_pool['logits'], fit_pool['labels'],
        cal_pool['internal'], cal_pool['keys'], cal_pool['logits'], cal_pool['labels'],
        penalties=penalties,
    )
    spike_ro, spike_pen, spike_fit_ce, spike_cal_ce, spike_cands = fit_readout(
        fit_pool['transmitted'], fit_pool['keys'], fit_pool['logits'], fit_pool['labels'],
        cal_pool['transmitted'], cal_pool['keys'], cal_pool['logits'], cal_pool['labels'],
        penalties=penalties,
    )

    # Negative control: shuffled fit+calib labels (seeded, independent per split).
    shuf_rng = torch.Generator().manual_seed(shuffle_seed)
    fit_y_shuf = fit_pool['labels'][torch.randperm(len(fit_pool['labels']), generator=shuf_rng)]
    cal_y_shuf = cal_pool['labels'][torch.randperm(len(cal_pool['labels']), generator=shuf_rng)]
    shuf_ro, shuf_pen, shuf_fit_ce, shuf_cal_ce, shuf_cands = fit_readout(
        fit_pool['internal'], fit_pool['keys'], fit_pool['logits'], fit_y_shuf,
        cal_pool['internal'], cal_pool['keys'], cal_pool['logits'], cal_y_shuf,
        penalties=penalties,
    )

    # Evaluate all conditions on identical test rows.
    metrics = {}
    for age in test_ages:
        tf = test_feats[age]
        v_perm = permute_features_across_prefixes(
            tf['internal'], tf['keys'], tf['prefixes'], seed=permute_seeds[str(age)]
        )
        v_zero = torch.zeros_like(tf['internal'])
        inputs_and_readouts = (
            ('bias', bias_ro, tf['internal']),
            ('spike', spike_ro, tf['transmitted']),
            ('voltage', voltage_ro, tf['internal']),
            ('voltage_shuffled', shuf_ro, tf['internal']),
            ('voltage_permuted', voltage_ro, v_perm),
            ('voltage_zero', voltage_ro, v_zero),
        )
        age_metrics = {'original': metrics_from_logits(tf['logits'], tf['labels'])}
        for cond, ro, feat in inputs_and_readouts:
            verify_batch_order_invariance(ro, feat, tf['keys'], tf['logits'], seed=batch_order_seed + age)
            out_logits = ro(feat, tf['keys'], tf['logits'])
            age_metrics[cond] = metrics_from_logits(out_logits, tf['labels'])
        metrics[str(age)] = age_metrics

    weights_unchanged = all(torch.equal(v, frozen_weights[k]) for k, v in model.state_dict().items())
    assert weights_unchanged, 'Frozen backbone weights changed during evaluation'

    eval_seconds = time.perf_counter() - t_eval
    wall_seconds = time.perf_counter() - t_wall

    record = dict(
        seed=seed,
        mode=mode,
        updates=updates,
        lr=lr,
        device=device,
        params=params,
        state_bytes=s_bytes,
        train_loss=round(train_loss, 5),
        train_seconds=round(train_seconds, 2),
        eval_seconds=round(eval_seconds, 2),
        wall_seconds=round(wall_seconds, 2),
        fit_ages=list(fit_ages),
        calib_ages=list(calib_ages),
        test_ages=list(test_ages),
        sizes=dict(fit_pairs=sizes[0], calib_pairs=sizes[1], test_pairs=sizes[2]),
        data_seeds=data_seeds,
        control_seeds=dict(
            shuffle_labels=shuffle_seed,
            permute_test_by_age=permute_seeds,
            batch_order=batch_order_seed,
        ),
        split_hashes=split_hashes,
        penalties=dict(voltage=voltage_pen, spike=spike_pen, voltage_shuffled=shuf_pen),
        fit_ce=dict(
            original=orig_fit_ce,
            bias=bias_fit_ce,
            voltage=voltage_fit_ce,
            spike=spike_fit_ce,
            voltage_shuffled=shuf_fit_ce,
        ),
        calib_ce=dict(
            original=orig_cal_ce,
            bias=bias_cal_ce,
            voltage=voltage_cal_ce,
            spike=spike_cal_ce,
            voltage_shuffled=shuf_cal_ce,
            candidates=dict(
                voltage=voltage_cands,
                spike=spike_cands,
                voltage_shuffled=shuf_cands,
            ),
        ),
        metrics=metrics,
        batch_order_verified=True,
        weights_unchanged=True,
    )
    if smoke:
        record['smoke'] = True
    return record


def summarize_records(records, bootstrap_samples=10000, bootstrap_seed=0):
    groups = defaultdict(dict)
    for r in records:
        groups[(r['mode'], r['updates'], r['lr'])][r['seed']] = r
    out = []
    for (mode, updates, lr), by_seed in sorted(groups.items()):
        seed_ids = sorted(by_seed)
        ages = sorted({int(a) for r in by_seed.values() for a in r['metrics']})
        for age in ages:
            age_key = str(age)
            if not all(age_key in by_seed[s]['metrics'] for s in seed_ids):
                continue
            conds = [c for c in CONDITIONS if all(c in by_seed[s]['metrics'][age_key] for s in seed_ids)]
            cond_means = {}
            for cond in conds:
                metric_keys = sorted(by_seed[seed_ids[0]]['metrics'][age_key][cond])
                cond_means[cond] = {
                    mk: sum(by_seed[s]['metrics'][age_key][cond][mk] for s in seed_ids) / len(seed_ids)
                    for mk in metric_keys
                }
            diffs = {}
            for diff_name, other in DIFF_COMPARISONS:
                if 'voltage' in cond_means and other in cond_means:
                    values = [
                        by_seed[s]['metrics'][age_key]['voltage']['accuracy']
                        - by_seed[s]['metrics'][age_key][other]['accuracy']
                        for s in seed_ids
                    ]
                    mean, lo, hi = bootstrap(values, samples=bootstrap_samples, seed=bootstrap_seed)
                    diffs[diff_name] = [mean, lo, hi]
            row = dict(
                mode=mode,
                updates=updates,
                lr=lr,
                age=age,
                seeds=len(seed_ids),
                seed_ids=seed_ids,
                conditions=cond_means,
                diffs=diffs,
            )
            if age == DECISION_AGE:
                row['decision'] = all(
                    k in diffs and diffs[k][1] > 0 for k in DECISION_DIFFS
                )
            out.append(row)
    return out


def summarize(paths, bootstrap_samples=10000, bootstrap_seed=0):
    records = []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return summarize_records(records, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', default='binary', choices=ALLOWED_MODES)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(51, 61)))
    parser.add_argument('--updates', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--summarize', nargs='+', metavar='JSONL')
    args = parser.parse_args()
    if args.summarize:
        for row in summarize(args.summarize):
            print(json.dumps(row, allow_nan=False), flush=True)
        return
    for seed in args.seeds:
        record = run_seed(args.mode, seed, args.updates, args.lr, device=args.device, smoke=args.smoke)
        print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
