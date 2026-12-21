"""Export LaTeX table rows from NeurIPS JSONL outputs (never fabricates missing cells)."""
import argparse
import glob
import json
from collections import defaultdict

from benchmark_silent import best_probe, bootstrap


def summarize_e1(paths, age=64):
    """Return best-LR summary rows per (mode, updates, width) at the target age."""
    grouped = defaultdict(dict)
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get('age') != age:
                    continue
                key = (r['mode'], r['updates'], r.get('width', 48), r['lr'])
                grouped[key][r['seed']] = r

    # Pick the LR with highest mean backbone+probe or lowest train_loss?
    # Use highest mean probe accuracy (or lowest train_loss if tie) per (mode, updates, width),
    # matching E2: each mode at its own best LR.
    best_by_mode = {}
    for (mode, updates, width, lr), by_seed in sorted(grouped.items()):
        seeds = sorted(by_seed)
        backbones = [by_seed[s]['accuracy'] * 100 for s in seeds]
        probes = [best_probe(by_seed[s])[1] * 100 for s in seeds]
        gaps = [p - b for p, b in zip(probes, backbones)]
        mean_probe = sum(probes) / len(probes)
        mean_loss = sum(by_seed[s]['train_loss'] for s in seeds) / len(seeds)
        score = (mean_probe, -mean_loss)
        bucket = (mode, updates, width)
        if bucket not in best_by_mode or score > best_by_mode[bucket][0]:
            best_by_mode[bucket] = (
                score,
                {
                    'mode': mode,
                    'updates': updates,
                    'width': width,
                    'lr': lr,
                    'seeds': len(seeds),
                    'params': by_seed[seeds[0]]['params'],
                    'backbone': bootstrap(backbones),
                    'probe': bootstrap(probes),
                    'gap': bootstrap(gaps),
                },
            )
    return [v[1] for _, v in sorted(best_by_mode.items())]


def format_e1_latex(rows):
    """Format E1 summary rows as LaTeX tabular lines."""
    lines = []
    for r in rows:
        b_m, _, _ = r['backbone']
        p_m, _, _ = r['probe']
        g_m, g_lo, g_hi = r['gap']
        lines.append(
            f"{r['mode']} ($U={r['updates']}$, $W={r['width']}$) & {r['params']:,} & {r['lr']} "
            f"& {b_m:.2f} & {p_m:.2f} & {g_m:.2f} [{g_lo:.2f}, {g_hi:.2f}] \\\\"
        )
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glob_pattern', help='Glob pattern for E1/E2 JSONL files')
    parser.add_argument('--age', type=int, default=64)
    args = parser.parse_args()
    paths = sorted(glob.glob(args.glob_pattern))
    if not paths:
        raise SystemExit(f'No files matched: {args.glob_pattern}')
    rows = summarize_e1(paths, age=args.age)
    print(format_e1_latex(rows))


if __name__ == '__main__':
    main()
