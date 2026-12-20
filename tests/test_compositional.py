import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import benchmark_compositional as bc


class TestCompositionalBenchmark(unittest.TestCase):
    def test_label_replay_and_held_out_isolation(self):
        for split in ('train', 'in_dist', 'held_out'):
            ids, targets = bc.generate_compositional_batch(
                batch=32,
                split=split,
                seed=100 + hash(split) % 100,
            )
            for b in range(ids.size(0)):
                seq = ids[b].tolist()
                self.assertEqual(bc.replay_label(seq), int(targets[b].item()))
                q_pair = (seq[-2], seq[-1])
                if split == 'held_out':
                    self.assertIn(q_pair, bc.HELD_OUT_PAIRS)
                else:
                    self.assertNotIn(q_pair, bc.HELD_OUT_PAIRS)
                if split == 'train':
                    for i in range(0, len(seq) - 3, 4):
                        self.assertNotIn((seq[i + 1], seq[i + 2]), bc.HELD_OUT_PAIRS)

    def test_attr_only_shortcut_is_not_solvable(self):
        ids, targets = bc.generate_compositional_batch(batch=256, split='in_dist', seed=7)
        hits = sum(
            bc.attr_only_predict(ids[b].tolist()) == int(targets[b].item())
            for b in range(ids.size(0))
        )
        acc = hits / ids.size(0)
        self.assertGreater(acc, 0.35)
        self.assertLess(acc, 0.65)

    def test_cli_smoke_produces_valid_jsonl(self):
        required_keys = {
            'model',
            'seed',
            'params',
            'state_bytes_fp16',
            'train_steps',
            'in_dist_acc',
            'held_out_combo_acc',
            'attr_only_in_dist_acc',
            'attr_only_held_out_acc',
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'compositional.jsonl'
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bc.main([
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
                self.assertIn(row['model'], bc.ALL_MODELS)
                self.assertEqual(row['train_steps'], 2)


if __name__ == '__main__':
    unittest.main()
