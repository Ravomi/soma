import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import torch

from benchmark_streaming_memory import (
    MODES,
    StreamingEventMemory,
    build_model,
    check_parity,
)
from model.event_memory import EventMemory
from model.model_soma import SomaConfig, SomaForCausalLM


class TestStreamingEventMemory(unittest.TestCase):
    def test_matches_event_memory_single_bank(self):
        torch.manual_seed(0)
        bb = SomaForCausalLM(SomaConfig(10, 16, 2))
        ref = EventMemory(bb, rank=8, dual=False).eval()
        stream_mem = StreamingEventMemory(SomaForCausalLM(SomaConfig(10, 16, 2)), rank=8).eval()
        stream_mem.load_state_dict(ref.state_dict())

        ids = torch.tensor([[0, 2, 8, 4, 6, 9, 5, 7], [1, 3, 9, 5, 7, 8, 4, 6]])
        with torch.inference_mode():
            ref_logits, ref_gates = ref(ids)
            got_logits, got_gates, _ = stream_mem(ids)

        self.assertTrue(torch.allclose(ref_logits, got_logits, atol=1e-5))
        self.assertTrue(torch.equal(ref_gates, got_gates))

    def test_chunk_parity_all_split_modes_and_batches(self):
        # Construct deterministic write/query sequence:
        # 0..3 write, 4..5 query, 6..7 answer, 8..9 noise.
        base = [0, 2, 8, 9, 4, 6, 8, 1, 9, 5, 7, 8, 3, 9, 4, 7]
        for batch in (1, 3):
            model = build_model(seed=11, width=16, layers=2, rank=8).eval()
            rows = [base]
            if batch == 3:
                rows.append([2, 0, 9, 8, 5, 6, 9, 3, 8, 4, 6, 9, 1, 8, 5, 7])
                rows.append([1, 3, 8, 8, 4, 7, 8, 0, 9, 5, 7, 8, 2, 9, 4, 6])
            ids = torch.tensor(rows)

            rng = random.Random(42 + batch)
            rand_bounds = sorted(rng.sample(range(1, ids.size(1)), 5))
            cases = {
                'after_key': [1, 8],          # immediately after write key/token
                'before_value': [5, 10],      # between query token and answer value
                'mid_query': [4, 9, 14],      # entering query span
                'token_by_token': list(range(1, ids.size(1))),
                'random': rand_bounds,
            }
            for name, bounds in cases.items():
                diffs = check_parity(model, ids, bounds)
                for field, err in diffs.items():
                    self.assertLess(
                        err,
                        1e-5,
                        msg=f'batch={batch} split={name} field={field} diff={err}',
                    )

    def test_mid_stream_session_reset_matches_fresh_run(self):
        model = build_model(seed=23, width=16, layers=2, rank=8).eval()
        session_a = torch.tensor([[0, 2, 8, 4, 6, 9, 1, 3]])
        session_b = torch.tensor([[3, 1, 9, 5, 6, 8, 4, 7]])

        with torch.inference_mode():
            _, _, _ = model(session_a, state=None)
            # Reset state to None to start a brand-new session.
            reset_logits, reset_gates, reset_state = model(session_b, state=None)
            fresh_logits, fresh_gates, fresh_state = model(session_b, state=None)

        self.assertTrue(torch.equal(reset_logits, fresh_logits))
        self.assertTrue(torch.equal(reset_gates, fresh_gates))
        for i in range(1, 4):
            self.assertTrue(torch.equal(reset_state[i], fresh_state[i]))

    def test_cli_smoke_outputs_valid_jsonl(self):
        script = Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_streaming_memory.py'
        cmd = [
            sys.executable,
            '-B',
            str(script),
            '--seeds',
            '42',
            '--width',
            '16',
            '--layers',
            '1',
            '--rank',
            '8',
            '--smoke',
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(len(lines), 1 + len(MODES))

        parity_rec = json.loads(lines[0])
        self.assertEqual(parity_rec['check'], 'parity')
        for mode_diffs in parity_rec['diffs'].values():
            for err in mode_diffs.values():
                self.assertLess(err, 1e-5)

        mode_recs = [json.loads(line) for line in lines[1:]]
        self.assertEqual([r['mode'] for r in mode_recs], list(MODES))
        for rec in mode_recs:
            for key in (
                'mode',
                'seed',
                'train_steps',
                'state_bytes_fp32',
                'state_bytes_fp16',
                'cross32_acc',
                'within32_acc',
                'pair_scores',
            ):
                self.assertIn(key, rec)
        self.assertGreater(mode_recs[0]['state_bytes_fp32'], mode_recs[1]['state_bytes_fp32'])
        self.assertEqual(mode_recs[2]['state_bytes_fp32'], 0)


if __name__ == '__main__':
    unittest.main()
