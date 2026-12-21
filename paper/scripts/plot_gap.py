"""Generate vector PDF figures (via PGFPlots/pdflatex) from E1/E2 summary.jsonl.

No matplotlib dependency: uses standalone LaTeX + PGFPlots to produce publication-grade
vector PDFs matching the paper's typography.
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

MODE_LABELS = {
    "binary": "Soma (binary)",
    "four": "Soma (four-level)",
    "soft": "Soma (continuous)",
    "lstm": "LSTM ($W=48$)",
    "gru": "GRU ($2W=96$)",
}

# Okabe-Ito colorblind-safe palette
MODE_COLORS = {
    "binary": "{RGB}{213,94,0}",     # vermilion
    "four": "{RGB}{230,159,0}",      # orange
    "soft": "{RGB}{204,121,167}",    # reddish purple
    "lstm": "{RGB}{0,114,178}",      # blue
    "gru": "{RGB}{0,158,115}",       # bluish green
}

MODE_MARKERS = {
    "binary": "*",
    "four": "diamond*",
    "soft": "triangle*",
    "lstm": "square*",
    "gru": "pentagon*",
}

FIG1_MODES = ("binary", "soft", "lstm", "gru")
FIG2_MODES = ("binary", "four", "soft", "lstm", "gru")


def load_summary(path):
    """Load JSONL summary rows from disk."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_best_lr(rows, target_age=64, metric="backbone"):
    """Select best LR per (mode, updates) using target_age accuracy.

    Tie-breaks using the other accuracy metric (probe if metric='backbone',
    else backbone).
    """
    other = "probe" if metric == "backbone" else "backbone"
    grouped = defaultdict(list)
    for r in rows:
        if r.get("age") == target_age:
            grouped[(r["mode"], r["updates"])].append(r)

    best_lrs = {}
    for (mode, updates), candidates in sorted(grouped.items()):
        winner = max(candidates, key=lambda x: (x[metric], x[other]))
        best_lrs[(mode, updates)] = winner["lr"]
    return best_lrs


def extract_distance_curves(rows, updates, modes=FIG1_MODES, target_age=64, metric="backbone"):
    """Return {mode: {'lr': lr, 'points': [row sorted by age]}} for one budget."""
    best_lrs = select_best_lr(rows, target_age=target_age, metric=metric)
    out = {}
    for mode in modes:
        key = (mode, updates)
        if key not in best_lrs:
            continue
        lr = best_lrs[key]
        pts = sorted(
            (r for r in rows if r["mode"] == mode and r["updates"] == updates and r["lr"] == lr),
            key=lambda x: x["age"],
        )
        out[mode] = {"lr": lr, "points": pts}
    return out


def extract_budget_curves(rows, modes=FIG2_MODES, target_age=64, metric="backbone"):
    """Return {mode: [row sorted by updates]} at target_age using best LR per budget."""
    best_lrs = select_best_lr(rows, target_age=target_age, metric=metric)
    by_key = {(r["mode"], r["updates"], r["lr"]): r for r in rows if r.get("age") == target_age}
    out = {}
    for mode in modes:
        pts = []
        for (m, upd), lr in sorted(best_lrs.items()):
            if m == mode and (m, upd, lr) in by_key:
                pts.append(by_key[(m, upd, lr)])
        if pts:
            out[mode] = pts
    return out


def _coords(points, x_key, y_fn):
    return " ".join(f"({p[x_key]},{y_fn(p):.4f})" for p in points)


def _err_coords(points, x_positions):
    parts = []
    for p, x_pos in zip(points, x_positions):
        g, lo, hi = p["gap"][0] * 100.0, p["gap"][1] * 100.0, p["gap"][2] * 100.0
        parts.append(f"({x_pos:.3f},{g:.4f}) += (0,{hi - g:.4f}) -= (0,{g - lo:.4f})")
    return "\n        ".join(parts)


def render_fig1_tex(curves_256, curves_4096, modes=FIG1_MODES):
    """Render standalone PGFPlots LaTeX for Fig. 1 (distance curves at U=256 vs U=4096)."""
    color_defs = "\n".join(f"\\definecolor{{c{m}}}{MODE_COLORS[m]}" for m in modes)

    def _panel_plots(curves):
        lines = []
        for m in modes:
            if m not in curves:
                continue
            pts = curves[m]["points"]
            bb = _coords(pts, "age", lambda p: p["backbone"] * 100.0)
            pr = _coords(pts, "age", lambda p: p["probe"] * 100.0)
            marker = MODE_MARKERS[m]
            lines.append(
                f"      \\addplot[color=c{m}, solid, line width=1.1pt, mark={marker}, mark size=1.8pt, forget plot] "
                f"coordinates {{{bb}}};"
            )
            lines.append(
                f"      \\addplot[color=c{m}, densely dashed, line width=0.95pt, mark={marker}, "
                f"mark options={{fill=white}}, mark size=1.6pt, forget plot] coordinates {{{pr}}};"
            )
        return "\n".join(lines)

    # Shared compact legend built manually using legend image syntax
    legend_entries = []
    for m in modes:
        label = MODE_LABELS[m]
        marker = MODE_MARKERS[m]
        legend_entries.append(
            f"\\addlegendimage{{color=c{m}, solid, line width=1.1pt, mark={marker}, mark size=1.8pt}}"
            f"\\addlegendentry{{{label}}}"
        )
    legend_entries.append(
        "\\addlegendimage{color=black!75, solid, line width=1.1pt}\\addlegendentry{Backbone}"
    )
    legend_entries.append(
        "\\addlegendimage{color=black!75, densely dashed, line width=0.95pt}\\addlegendentry{Best probe}"
    )
    legend_block = "\n        ".join(legend_entries)

    return f"""\\documentclass{{article}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{lmodern}}
\\usepackage{{pgfplots}}
\\usepgfplotslibrary{{groupplots}}
\\usetikzlibrary{{calc}}
\\usepackage[active,tightpage]{{preview}}
\\PreviewEnvironment{{tikzpicture}}
\\setlength{{\\PreviewBorder}}{{4pt}}
\\pgfplotsset{{compat=1.17}}
{color_defs}

\\begin{{document}}
\\begin{{tikzpicture}}
  \\begin{{groupplot}}[
    group style={{
      group size=2 by 1,
      horizontal sep=1.15cm,
    }},
    width=6.6cm,
    height=4.8cm,
    xmin=0, xmax=132,
    ymin=45, ymax=103,
    xtick={{4,16,32,48,64,96,128}},
    ytick={{50,60,70,80,90,100}},
    grid=major,
    grid style={{dashed, gray!25}},
    tick label style={{font=\\scriptsize}},
    label style={{font=\\footnotesize}},
    title style={{font=\\footnotesize\\bfseries, yshift=-2pt}},
    xlabel={{Retention distance $d$}},
    axis line style={{gray!70}},
  ]
    \\nextgroupplot[
      title={{$U = 256$ updates (best-backbone LR)}},
      ylabel={{Single-query accuracy (\\%)}},
      legend to name=fig1legend,
      legend columns=3,
      legend style={{font=\\scriptsize, draw=gray!40, fill=white, /tikz/every even column/.append style={{column sep=0.35cm}}}},
    ]
      \\addplot[gray!60, dotted, line width=0.7pt, forget plot] coordinates {{(0,50) (132,50)}};
{_panel_plots(curves_256)}
        {legend_block}

    \\nextgroupplot[
      title={{$U = 4096$ updates (best-backbone LR)}},
      yticklabels={{}},
    ]
      \\addplot[gray!60, dotted, line width=0.7pt, forget plot] coordinates {{(0,50) (132,50)}};
{_panel_plots(curves_4096)}
  \\end{{groupplot}}

  \\node[anchor=north, yshift=-0.85cm] at ($(group c1r1.south)!0.5!(group c2r1.south)$)
    {{\\pgfplotslegendfromname{{fig1legend}}}};
\\end{{tikzpicture}}
\\end{{document}}
"""


def render_fig2_tex(budget_curves, modes=FIG2_MODES, target_age=64):
    """Render standalone PGFPlots LaTeX for Fig. 2 (gap@64 across U={256,1024,4096})."""
    color_defs = "\n".join(f"\\definecolor{{c{m}}}{MODE_COLORS[m]}" for m in modes)
    offsets = [-0.14, -0.07, 0.0, 0.07, 0.14]
    x_map = {256: 0.0, 1024: 1.0, 4096: 2.0}

    plot_blocks = []
    for idx, m in enumerate(modes):
        if m not in budget_curves:
            continue
        pts = budget_curves[m]
        offset = offsets[idx % len(offsets)]
        xs = [x_map[p["updates"]] + offset for p in pts]
        coords = _err_coords(pts, xs)
        marker = MODE_MARKERS[m]
        label = MODE_LABELS[m]
        plot_blocks.append(
            f"""    \\addplot[
      color=c{m},
      line width=1.1pt,
      mark={marker},
      mark size=2.1pt,
      error bars/.cd,
        y dir=both,
        y explicit,
        error bar style={{line width=0.8pt}},
        error mark options={{rotate=90, mark size=2pt, line width=0.8pt}},
    ] coordinates {{
        {coords}
    }};
    \\addlegendentry{{{label}}}"""
        )

    plots = "\n".join(plot_blocks)
    return f"""\\documentclass{{article}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{lmodern}}
\\usepackage{{pgfplots}}
\\usepackage[active,tightpage]{{preview}}
\\PreviewEnvironment{{tikzpicture}}
\\setlength{{\\PreviewBorder}}{{4pt}}
\\pgfplotsset{{compat=1.17}}
{color_defs}

\\begin{{document}}
\\begin{{tikzpicture}}
  \\begin{{axis}}[
    width=9.6cm,
    height=5.2cm,
    xmin=-0.35, xmax=2.35,
    ymin=-1.5, ymax=36,
    xtick={{0,1,2}},
    xticklabels={{$256$, $1024$, $4096$}},
    ytick={{0,5,10,15,20,25,30,35}},
    xlabel={{Training budget $U$ (AdamW updates)}},
    ylabel={{Probe $-$ Backbone gap @{target_age} (pp)}},
    grid=major,
    grid style={{dashed, gray!25}},
    tick label style={{font=\\scriptsize}},
    label style={{font=\\footnotesize}},
    axis line style={{gray!70}},
    legend pos=north east,
    legend style={{font=\\scriptsize, draw=gray!40, fill=white, at={{(1.03,1.0)}}, anchor=north west}},
  ]
    \\addplot[gray!65, dotted, line width=0.75pt, forget plot] coordinates {{(-0.35,0) (2.35,0)}};
{plots}
  \\end{{axis}}
\\end{{tikzpicture}}
\\end{{document}}
"""


def _compile_tex_to_pdf(tex_source, dest_pdf, save_tex=False):
    dest_pdf = Path(dest_pdf)
    dest_pdf.parent.mkdir(parents=True, exist_ok=True)
    if save_tex:
        dest_pdf.with_suffix(".tex").write_text(tex_source, encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        tex_path = Path(tmp) / "fig.tex"
        tex_path.write_text(tex_source, encoding="utf-8")
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"pdflatex failed for {dest_pdf.name}:\n{proc.stdout[-2000:]}\n{proc.stderr[-1000:]}"
            )
        shutil.copy2(Path(tmp) / "fig.pdf", dest_pdf)


def generate_figures(summary_path, out_dir, target_age=64, compile_pdf=True, save_tex=False):
    """Build both core E1/E2 figures from summary.jsonl."""
    rows = load_summary(summary_path)
    out_dir = Path(out_dir)
    c256 = extract_distance_curves(rows, 256, modes=FIG1_MODES, target_age=target_age)
    c4096 = extract_distance_curves(rows, 4096, modes=FIG1_MODES, target_age=target_age)
    budget = extract_budget_curves(rows, modes=FIG2_MODES, target_age=target_age)

    fig1_tex = render_fig1_tex(c256, c4096, modes=FIG1_MODES)
    fig2_tex = render_fig2_tex(budget, modes=FIG2_MODES, target_age=target_age)

    fig1_pdf = out_dir / "fig1_distance.pdf"
    fig2_pdf = out_dir / "fig2_budget.pdf"
    if compile_pdf:
        _compile_tex_to_pdf(fig1_tex, fig1_pdf, save_tex=save_tex)
        _compile_tex_to_pdf(fig2_tex, fig2_pdf, save_tex=save_tex)
    elif save_tex:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig1_pdf.with_suffix(".tex").write_text(fig1_tex, encoding="utf-8")
        fig2_pdf.with_suffix(".tex").write_text(fig2_tex, encoding="utf-8")

    return {"fig1_tex": fig1_tex, "fig2_tex": fig2_tex, "fig1_pdf": fig1_pdf, "fig2_pdf": fig2_pdf}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        default="out/neurips/e1/grid-v1/summary.jsonl",
        help="Path to E1/E2 summary.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        default="paper/figures",
        help="Output directory for generated PDFs",
    )
    parser.add_argument("--age", type=int, default=64)
    parser.add_argument("--save-tex", action="store_true", help="Also write standalone .tex sources")
    args = parser.parse_args()

    res = generate_figures(args.summary, args.out_dir, target_age=args.age, save_tex=args.save_tex)
    print(f"Wrote {res['fig1_pdf']} and {res['fig2_pdf']}")


if __name__ == "__main__":
    main()
