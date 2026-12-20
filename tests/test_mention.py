import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import benchmark_mention as bm


class TestMentionBenchmark(unittest.TestCase):
    def test_label_replay_and_matched_length(self):
        lengths = set()
        for n_m in (0, 1, 4, 16):
            m_ids, w_ids, v_init, v_alt, has_swap = bm.generate_paired_batch(
                batch=16,
                n_mentions=n_m,
                seed=100 + n_m,
                max_mentions=16,
            )
            lengths.add(m_ids.size(1))
            lengths.add(w_ids.size(1))
            self.assertEqual(has_swap, n_m > 0)
            for b in range(m_ids.size(0)):
                self.assertEqual(bm.replay_label(m_ids[b].tolist()), int(v_init[b].item()))
                self.assertEqual(bm.replay_label(w_ids[b].tolist()), int(v_alt[b].item()))
        self.assertEqual(len(lengths), 1)

    def test_paired_flip_swaps_single_opcode(self):
        for n_m in (1, 4, 16):
            m_ids, w_ids, v_init, v_alt, has_swap = bm.generate_paired_batch(
                batch=8,
                n_mentions=n_m,
                seed=200 + n_m,
                max_mentions=16,
            )
            self.assertTrue(has_swap)
            for b in range(m_ids.size(0)):
                diffs = (m_ids[b] != w_ids[b]).nonzero(as_tuple=False).squeeze(-1)
                self.assertEqual(diffs.numel(), 1)
                idx = int(diffs.item())
                self.assertEqual(idx % 3, 0)
                self.assertEqual(int(m_ids[b, idx].item()), bm.OP_MENTION)
                self.assertEqual(int(w_ids[b, idx].item()), bm.OP_WRITE)
                self.assertNotEqual(int(v_init[b].item()), int(v_alt[b].item()))

    def test_cli_smoke_produces_valid_jsonl(self):
        required_keys = {
            'mechanism',
            'seed',
            'n_mentions',
            'seq_len',
            'paired_acc',
            'false_mention_adoption_rate',
            'real_write_miss_rate',
            'slots',
            'index_bytes',
            'state_bytes_fp16',
            'params',
            'train_steps',
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'mention.jsonl'
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bm.main([
                    '--seeds', '42',
                    '--smoke',
                    '--out', str(out_path),
                ])
            self.assertEqual(rc, 0)
            stdout_lines = [ln for ln in buf.getvalue().strip().splitlines() if ln]
            file_lines = [ln for ln in out_path.read_text(encoding='utf-8').strip().splitlines() if ln]
            self.assertEqual(stdout_lines, file_lines)
            # 3 mechanisms * 1 seed * 4 mention counts = 12 lines
            self.assertEqual(len(file_lines), 12)
            for line in file_lines:
                row = json.loads(line)
                self.assertTrue(required_keys.issubset(row.keys()))
                self.assertIn(row['mechanism'], bm.ALL_MECHANISMS)
                self.assertEqual(row['train_steps'], 2)
                self.assertGreaterEqual(row['paired_acc'], 0.0)
                self.assertLessEqual(row['paired_acc'], 1.0)


if __name__ == '__main__':
    unittest.main()
