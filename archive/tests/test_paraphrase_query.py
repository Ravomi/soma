import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from benchmark_paraphrase_query import (
    QUERY_KEY_POS,
    TOK_KEYS,
    TOK_Q_PARA_B,
    TOK_SYNS,
    TokenIdAddressModel,
    WRITE_SPAN_END,
    generate_batch,
)


class TestParaphraseQuery(unittest.TestCase):
    def test_paired_fact_and_phrasing_structure(self):
        gen = torch.Generator().manual_seed(7)
        tok_canon, y_true, meta = generate_batch(16, query_style='canonical', generator=gen)
        tok_seen, y_seen, _ = generate_batch(
            16,
            query_style='seen_paraphrase',
            generator=gen,
            base_vals=meta['vals'],
            base_orders=meta['orders'],
            base_dists=meta['dists'],
            base_qkeys=meta['qkeys'],
        )
        tok_held, y_held, _ = generate_batch(
            16,
            query_style='heldout_paraphrase',
            generator=gen,
            base_vals=meta['vals'],
            base_orders=meta['orders'],
            base_dists=meta['dists'],
            base_qkeys=meta['qkeys'],
        )
        tok_opp, y_opp, _ = generate_batch(
            16,
            query_style='seen_paraphrase',
            generator=gen,
            base_vals=meta['vals'],
            force_alt_vals=True,
            base_orders=meta['orders'],
            base_dists=meta['dists'],
            base_qkeys=meta['qkeys'],
        )
        # Same writes/distractors and target across phrasing changes
        self.assertTrue(torch.equal(tok_canon[:, :WRITE_SPAN_END], tok_seen[:, :WRITE_SPAN_END]))
        self.assertTrue(torch.equal(tok_canon[:, :WRITE_SPAN_END], tok_held[:, :WRITE_SPAN_END]))
        self.assertTrue(torch.equal(y_true, y_seen))
        self.assertTrue(torch.equal(y_true, y_held))
        # Different query token IDs on paraphrase vs canonical
        for b in range(16):
            self.assertIn(tok_canon[b, QUERY_KEY_POS].item(), TOK_KEYS)
            self.assertIn(tok_seen[b, QUERY_KEY_POS].item(), TOK_SYNS)
            self.assertEqual(tok_held[b, -3].item(), TOK_Q_PARA_B)
            self.assertIn(tok_held[b, QUERY_KEY_POS].item(), TOK_SYNS)
        # Same phrasing, opposite fact -> label flips
        self.assertTrue(torch.equal(tok_seen[:, -3:], tok_opp[:, -3:]))
        self.assertTrue(torch.all(y_true != y_opp))

    def test_token_id_address_baseline_behavior(self):
        gen = torch.Generator().manual_seed(11)
        tok_canon, y, meta = generate_batch(32, query_style='canonical', generator=gen)
        tok_seen, _, _ = generate_batch(
            32,
            query_style='seen_paraphrase',
            generator=gen,
            base_vals=meta['vals'],
            base_orders=meta['orders'],
            base_dists=meta['dists'],
            base_qkeys=meta['qkeys'],
        )
        model = TokenIdAddressModel()
        canon_acc = (model.predict(tok_canon) == y).float().mean().item()
        seen_acc = (model.predict(tok_seen) == y).float().mean().item()
        self.assertEqual(canon_acc, 1.0)
        self.assertLess(seen_acc, 0.5)

    def test_cli_smoke(self):
        res = subprocess.run(
            [
                sys.executable,
                '-B',
                str(Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_paraphrase_query.py'),
                '--seeds',
                '42',
                '--smoke',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        rows = [json.loads(line) for line in lines]
        self.assertEqual(
            {r['mode'] for r in rows},
            {'token_id_address', 'learned_context_address', 'soma_static'},
        )
        for r in rows:
            for key in (
                'params',
                'state_bytes_fp16',
                'canonical_acc',
                'seen_paraphrase_acc',
                'heldout_paraphrase_acc',
                'same_fact_phrase_consistency',
                'opposite_fact_paired_acc',
            ):
                self.assertIn(key, r)


if __name__ == '__main__':
    unittest.main()
