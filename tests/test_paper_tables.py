import json
import tempfile
import unittest

from paper.scripts.export_tables import format_e1_latex, summarize_e1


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


if __name__ == '__main__':
    unittest.main()
