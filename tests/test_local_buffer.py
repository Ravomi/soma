import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import benchmark_local_buffer as blb


class TestLocalBufferBenchmark(unittest.TestCase):
    def test_state_budget_strictly_respected(self):
        pure_budget = blb.state_bytes_for_core(width=32, layers=1)
        self.assertEqual(pure_budget, 128)
        for buf_len in (2, 4, 8):
            cw = blb.matched_core_width_for_buffer(pure_budget, layers=1, buf_len=buf_len)
            model = blb.SomaOrderModel(core_width=cw, layers=1, buf_len=buf_len)
            self.assertEqual(model.buf_bytes_fp16, buf_len * 2)
            self.assertLessEqual(model.total_state_bytes_fp16, pure_budget)

    def test_window_placement_correctness(self):
        seq_len = 24
        q_pos = seq_len - 1
        for buf_len in (2, 4, 8):
            ids_in, tgt_in = blb.generate_batch(16, 'inside', seed=10 + buf_len, seq_len=seq_len, buf_len=buf_len)
            for b in range(16):
                seq = ids_in[b].tolist()
                pa, pb = seq.index(blb.TOK_A), seq.index(blb.TOK_B)
                self.assertGreaterEqual(pa, q_pos - buf_len)
                self.assertGreaterEqual(pb, q_pos - buf_len)
                self.assertEqual(int(tgt_in[b].item()), 0 if pa < pb else 1)

            ids_out, tgt_out = blb.generate_batch(16, 'outside', seed=20 + buf_len, seq_len=seq_len, buf_len=buf_len)
            for b in range(16):
                seq = ids_out[b].tolist()
                pa, pb = seq.index(blb.TOK_A), seq.index(blb.TOK_B)
                self.assertLess(pa, q_pos - buf_len)
                self.assertLess(pb, q_pos - buf_len)
                self.assertEqual(int(tgt_out[b].item()), 0 if pa < pb else 1)

    def test_cli_smoke_produces_valid_jsonl(self):
        required_keys = {
            'mode',
            'seed',
            'core_width',
            'layers',
            'buf_len',
            'params',
            'core_state_bytes_fp16',
            'buf_bytes_fp16',
            'total_state_bytes_fp16',
            'train_steps',
            'inside_buf_acc',
            'outside_buf_acc',
            'long_range_acc',
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'local_buf.jsonl'
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = blb.main([
                    '--seeds', '42',
                    '--smoke',
                    '--out', str(out_path),
                ])
            self.assertEqual(rc, 0)
            stdout_lines = [ln for ln in buf.getvalue().strip().splitlines() if ln]
            file_lines = [ln for ln in out_path.read_text(encoding='utf-8').strip().splitlines() if ln]
            self.assertEqual(stdout_lines, file_lines)
            # 1 pure_soma + 3 buf_lens = 4 rows
            self.assertEqual(len(file_lines), 4)
            pure_bytes = None
            for line in file_lines:
                row = json.loads(line)
                self.assertTrue(required_keys.issubset(row.keys()))
                self.assertEqual(row['train_steps'], 2)
                if row['mode'] == 'pure_soma':
                    pure_bytes = row['total_state_bytes_fp16']
                else:
                    self.assertLessEqual(row['total_state_bytes_fp16'], pure_bytes)


if __name__ == '__main__':
    unittest.main()
