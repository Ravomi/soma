import json
from pathlib import Path
import subprocess
import sys
import unittest

from benchmark_eviction import POLICY_META_BYTES, SlotMemory, run_single


class TestEviction(unittest.TestCase):
    def test_overwrite_never_returns_stale_value(self):
        for policy in POLICY_META_BYTES:
            mem = SlotMemory(capacity=3, policy=policy)
            mem.write(1, 100, step=0)
            mem.write(2, 200, step=1)
            mem.write(1, 101, step=2)  # overwrite key 1
            mem.write(3, 300, step=3)
            self.assertEqual(mem.query(1, step=4), 101)
            mem.write(4, 400, step=5)  # force eviction
            got = mem.query(1, step=6)
            if got is not None:
                self.assertEqual(got, 101)
            self.assertLessEqual(len(mem.slots), 3)

    def test_policy_eviction_order(self):
        # FIFO evicts oldest inserted (key 0) even after key 0 is queried
        fifo = SlotMemory(capacity=2, policy='fifo')
        fifo.write(0, 10, 0)
        fifo.write(1, 20, 1)
        fifo.query(0, 2)
        fifo.write(2, 30, 3)
        self.assertIsNone(fifo.query(0, 4))
        self.assertEqual(fifo.query(1, 4), 20)

        # LRU evicts least recently accessed (key 1)
        lru = SlotMemory(capacity=2, policy='lru')
        lru.write(0, 10, 0)
        lru.write(1, 20, 1)
        lru.query(0, 2)
        lru.write(2, 30, 3)
        self.assertEqual(lru.query(0, 4), 10)
        self.assertIsNone(lru.query(1, 4))

        # LFU evicts least frequently queried (key 1 even if more recent)
        lfu = SlotMemory(capacity=2, policy='lfu')
        lfu.write(0, 10, 0)
        lfu.write(1, 20, 1)
        lfu.query(0, 2)
        lfu.query(0, 3)
        lfu.query(1, 4)
        lfu.write(2, 30, 5)
        self.assertEqual(lfu.query(0, 6), 10)
        self.assertIsNone(lfu.query(1, 6))

    def test_lfu_beats_fifo_on_zipf_stable(self):
        r_fifo = run_single(scenario='zipf_stable', policy='fifo', seed=42, num_steps=800)
        r_lfu = run_single(scenario='zipf_stable', policy='lfu', seed=42, num_steps=800)
        self.assertEqual(r_fifo['stale_count'], 0)
        self.assertEqual(r_lfu['stale_count'], 0)
        self.assertGreater(r_lfu['hit_rate'], r_fifo['hit_rate'])

    def test_cli_smoke(self):
        res = subprocess.run(
            [
                sys.executable,
                '-B',
                str(Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_eviction.py'),
                '--seeds',
                '42',
                '--steps',
                '200',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        json_lines = [line for line in res.stdout.splitlines() if line.startswith('{')]
        self.assertEqual(len(json_lines), 12)
        for line in json_lines:
            row = json.loads(line)
            self.assertEqual(row['stale_count'], 0)
            self.assertEqual(row['overwrite_consistency'], 100.0)


if __name__ == '__main__':
    unittest.main()
