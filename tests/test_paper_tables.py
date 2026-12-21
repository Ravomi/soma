import json
import tempfile
import unittest
from pathlib import Path

from paper.scripts.export_tables import format_e1_latex, summarize_e1
from paper.scripts.plot_gap import (
    extract_budget_curves,
    extract_distance_curves,
    generate_figures,
    select_best_lr,
)


class PaperTableTests(unittest.TestCase):
    def test_summarize_e1_picks_best_lr_and_formats(self):
        records = []
        for lr, acc_b, acc_p in [(0.001, 0.50, 0.65), (0.003, 0.50, 0.72)]:
            for seed in (51, 52):
                records.append({
                    'mode': 'binary',
                    'updates': 256,
                    'width': 48,
                    'lr': lr,
                    'seed': seed,
                    'age': 64,
                    'params': 14544,
                    'train_loss': 1.5,
                    'accuracy': acc_b,
                    'probes': {'beforeL1V': [[acc_p, 0.5], [acc_p, 0.5]]},
                })
        with tempfile.NamedTemporaryFile('w', suffix='.jsonl') as f:
            f.write('\n'.join(map(json.dumps, records)))
            f.flush()
            rows = summarize_e1([f.name], age=64)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['lr'], 0.003)
        self.assertAlmostEqual(rows[0]['gap'][0], 22.0)
        tex = format_e1_latex(rows)
        self.assertIn('14,544', tex)
        self.assertIn('22.00 [22.00, 22.00]', tex)


class PlotGapTests(unittest.TestCase):
    def _synthetic_rows(self):
        rows = []
        for mode, base_bb, base_pr in [
            ('binary', 0.50, 0.67),
            ('four', 0.50, 0.74),
            ('soft', 0.50, 0.79),
            ('lstm', 0.92, 0.99),
            ('gru', 0.96, 1.00),
        ]:
            for upd, boost in [(256, 0.0), (1024, 0.15), (4096, 0.48)]:
                for lr, bonus in [(0.003, 0.0), (0.01, 0.01)]:
                    for age in (4, 64, 128):
                        bb = min(0.99, base_bb + boost + bonus)
                        pr = min(1.00, max(bb, base_pr + boost + bonus))
                        g = pr - bb
                        rows.append({
                            'mode': mode,
                            'width': 48,
                            'updates': upd,
                            'lr': lr,
                            'age': age,
                            'seeds': 10,
                            'backbone': bb,
                            'both': 0.5,
                            'probe': pr,
                            'probe_names': ['L1V'],
                            'gap': [g, max(0.0, g - 0.02), g + 0.02],
                        })
        return rows

    def test_select_best_lr_and_curves(self):
        rows = self._synthetic_rows()
        best = select_best_lr(rows, target_age=64, metric='backbone')
        self.assertEqual(best[('binary', 256)], 0.01)
        self.assertEqual(best[('gru', 256)], 0.01)
        # At U=4096 both LRs cap at bb=0.99, pr=1.00; first candidate wins tie-break.
        self.assertEqual(best[('gru', 4096)], 0.003)

        dist_256 = extract_distance_curves(rows, updates=256, target_age=64)
        self.assertEqual(set(dist_256.keys()), {'binary', 'soft', 'lstm', 'gru'})
        self.assertEqual([p['age'] for p in dist_256['binary']['points']], [4, 64, 128])

        budget = extract_budget_curves(rows, target_age=64)
        self.assertEqual(set(budget.keys()), {'binary', 'four', 'soft', 'lstm', 'gru'})
        self.assertEqual([p['updates'] for p in budget['binary']], [256, 1024, 4096])

    def test_generate_figures_tex_alignment_without_compile(self):
        rows = self._synthetic_rows()
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / 'summary.jsonl'
            summary_path.write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
            out_dir = Path(tmp) / 'figs'
            res = generate_figures(summary_path, out_dir, compile_pdf=False, save_tex=True)

            self.assertTrue((out_dir / 'fig1_distance.tex').exists())
            self.assertTrue((out_dir / 'fig2_budget.tex').exists())
            # Exact coordinate alignment for binary U=256 age=64 (bb=51.00%, pr=68.00%, gap=17.00 pp)
            self.assertIn('(64,51.0000)', res['fig1_tex'])
            self.assertIn('(64,68.0000)', res['fig1_tex'])
            self.assertIn('17.0000', res['fig2_tex'])
            self.assertIn('forget plot', res['fig1_tex'])
            self.assertNotIn('standalone', res['fig1_tex'])
            self.assertNotIn('standalone', res['fig2_tex'])


if __name__ == '__main__':
    unittest.main()
