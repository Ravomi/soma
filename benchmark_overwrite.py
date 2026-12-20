"""Repeated overwrites at fixed length; compare equal-size memory banks."""
import argparse
import random

import torch
from torch.nn import functional as F

from model.event_memory import EventMemory
from model.model_soma import SomaConfig, SomaForCausalLM


def batch(rng, size, updates=None, excluded=(), *, randomize_last=False, slots=8):
    rows, histories = [], []
    while len(rows) < size:
        keys = rng.sample(range(32), 4)
        target = rng.choice(keys)
        others = [k for k in keys if k != target]
        n = rng.choice((0, 1, 2, 4)) if updates is None else updates
        if n > slots:
            raise ValueError(f'updates={n} exceeds slots={slots}')
        if not n:
            positions = set()
        elif randomize_last:
            positions = set(rng.sample(range(slots), n))
        else:
            positions = set(rng.sample(range(slots - 1), n - 1) + [slots - 1])
        order = keys + [target if i in positions else rng.choice(others) for i in range(slots)]
        order.append(rng.choice(others))
        values = rng.sample(range(32), len(order))
        row = []
        history = []
        for key, value in zip(order, values):
            row.extend([32, key, 33, value])
            if key == target:
                history.append(value)
        row.extend([34, target])
        if tuple(row) not in excluded:
            rows.append(row)
            histories.append(history)
    return torch.tensor(rows), histories


def last_write_gap(row):
    """Number of trailing distractor records after the final write to query key."""
    records = list(zip(row[1:-2:4], row[3:-2:4]))
    target = row[-1]
    last_idx = max(i for i, (k, _) in enumerate(records) if k == target)
    return len(records) - 1 - last_idx


def position_shortcut_acc(x, histories):
    """Legacy shortcut from #5: check penultimate record, else initial 4 records."""
    hits = 0
    for row, h in zip(x.tolist(), histories):
        pred = row[-7] if row[-9] == row[-1] else dict(zip(row[1:16:4], row[3:16:4]))[row[-1]]
        hits += int(pred == h[-1])
    return 100.0 * hits / len(x)


@torch.inference_mode()
def evaluate(model, tests, mute=False):
    pred_map = {}
    for n, (x, histories) in tests.items():
        preds = model(x, last=True, mute_slow=mute)[0][:, 0].argmax(-1).tolist()
        pred_map[n] = preds
        counts = [0]*4
        for pred, h in zip(preds, histories):
            index = 0 if pred == h[-1] else 1 if pred in h[-2:-1] else 2 if pred in h else 3
            counts[index] += 1
            if index and sum(counts[1:]) == 1:
                print('example history, prediction:', h, pred)
        recent = sum(h[-1] == v for h, v in zip(histories, x[:, -3].tolist()))
        shortcut = position_shortcut_acc(x, histories)
        print('muted' if mute else 'dual' if model.dual else 'single', n,
              *(round(100*c/len(x), 2) for c in counts+[recent]),
              f'shortcut={round(shortcut, 2)}', flush=True)
    return pred_map


def report_mute_flips(tests, dual_preds, muted_preds):
    """Compare dual vs muted slow readout on identical samples, grouped by gap."""
    buckets = {'gap_1_3': [0, 0, 0], 'gap_4_7': [0, 0, 0], 'gap_8+': [0, 0, 0]}
    for n, (x, histories) in tests.items():
        for row, h, pd, pm in zip(x.tolist(), histories, dual_preds[n], muted_preds[n]):
            gap = last_write_gap(row)
            key = 'gap_1_3' if gap <= 3 else 'gap_4_7' if gap <= 7 else 'gap_8+'
            buckets[key][0] += 1
            ok_d = pd == h[-1]
            ok_m = pm == h[-1]
            if ok_d and not ok_m:
                buckets[key][1] += 1
            elif not ok_d and ok_m:
                buckets[key][2] += 1
    print('mute_flip_summary (bucket total dual_ok->mute_err dual_err->mute_ok):', flush=True)
    for key, vals in buckets.items():
        print(f'  {key}: total={vals[0]} ok->err={vals[1]} err->ok={vals[2]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--randomize-last', action='store_true',
                        help='Randomize final target write position to remove #5 shortcut')
    parser.add_argument('--slots', type=int, default=8,
                        help='Number of middle update slots (use >=12 when randomizing n=8)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(1)
    test = random.Random(43)
    tests = {
        n: batch(test, 128, n, randomize_last=args.randomize_last, slots=args.slots)
        for n in (0, 1, 2, 4, 8)
    }
    excluded = {tuple(row) for x, _ in tests.values() for row in x.tolist()}
    tests_dev = {n: (x.to(device), h) for n, (x, h) in tests.items()}
    print(f'seed={args.seed} steps={args.steps} randomize_last={args.randomize_last} slots={args.slots}')
    print('mode updates latest previous older other recent (%)')
    for dual in (False, True):
        torch.manual_seed(args.seed)
        rng = random.Random(args.seed)
        model = EventMemory(SomaForCausalLM(SomaConfig(35, 64, 2)), dual=dual).to(device)
        mem_bytes = 32 * 64 * 4  # total rank 32 * width 64 * FP32
        print(f'dual={dual} parameters={sum(p.numel() for p in model.parameters())} mem_state_bytes={mem_bytes}')
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(args.steps):
            x, histories = batch(
                rng, 32, excluded=excluded,
                randomize_last=args.randomize_last, slots=args.slots,
            )
            logits, gates = model(x.to(device), last=True)
            loss = F.cross_entropy(logits[:, 0], torch.tensor([h[-1] for h in histories], device=device))
            opt.zero_grad(set_to_none=True)
            (loss + 0.05*gates.mean()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        dual_preds = evaluate(model.eval(), tests_dev)
        if dual:
            muted_preds = evaluate(model, tests_dev, mute=True)
            report_mute_flips(tests, dual_preds, muted_preds)


if __name__ == '__main__':
    main()
