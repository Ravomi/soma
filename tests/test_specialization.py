import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import benchmark_specialization as bs


class TestSpecializationBenchmark(unittest.TestCase):
    def test_sequence_contains_both_local_and_distant_signals(self):
        seq_len = 26
        q_pos = seq_len - 1
        for q_mode in ('mixed', 'local', 'distant'):
            ids, targets = bs.generate_batch(32, q_mode, seed=7, seq_len=seq_len)
            for b in range(32):
                seq = ids[b].tolist()
                pa, pb = seq.index(bs.TOK_A), seq.index(bs.TOK_B)
                self.assertGreaterEqual(pa, q_pos - 4)
                self.assertGreaterEqual(pb, q_pos - 4)
                self.assertLess(pa, q_pos)
                self.assertLess(pb, q_pos)
                fact_positions = [
                    i for i, tok in enumerate(seq)
                    if tok in (bs.TOK_FACT_0, bs.TOK_FACT_1)
                ]
                self.assertEqual(len(fact_positions), 1)
                age = q_pos - fact_positions[0]
                self.assertGreaterEqual(age, 16)
                self.assertLessEqual(age, 24)
                if seq[q_pos] == bs.Q_ORDER:
                    self.assertEqual(int(targets[b].item()), 0 if pa < pb else 1)
                else:
                    self.assertEqual(seq[q_pos], bs.Q_FACT)
                    bit = 0 if seq[fact_positions[0]] == bs.TOK_FACT_0 else 1
                    self.assertEqual(int(targets[b].item()), bit)

    def test_uniform_init_has_zero_std(self):
        model = bs.SomaSpecModel(width=16, layers=1, decay_init_range=(2.0, 2.0))
        d = model.core.layers[-1].decay_logit.detach().sigmoid()
        self.assertLess(float(d.std(unbiased=False).item()), 1e-6)

    def test_cli_smoke_produces_valid_jsonl(self):
        required_keys = {
            'init',
            'seed',
            'width',
            'layers',
            'train_steps',
            'decay_init_std',
            'decay_learned_std',
            'decay_min',
            'decay_max',
            'base_local_acc',
            'base_distant_acc',
            'drop_local_fast',
            'drop_distant_fast',
            'drop_local_slow',
            'drop_distant_slow',
            'specialization_index',
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'spec.jsonl'
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bs.main([
                    '--seeds', '42',
                    '--smoke',
                    '--out', str(out_path),
                ])
            self.assertEqual(rc, 0)
            stdout_lines = [ln for ln in buf.getvalue().strip().splitlines() if ln]
            file_lines = [ln for ln in out_path.read_text(encoding='utf-8').strip().splitlines() if ln]
            self.assertEqual(stdout_lines, file_lines)
            self.assertEqual(len(file_lines), 2)
            for line in file_lines:
                row = json.loads(line)
                self.assertTrue(required_keys.issubset(row.keys()))
                self.assertEqual(row['train_steps'], 2)


if __name__ == '__main__':
    unittest.main()
