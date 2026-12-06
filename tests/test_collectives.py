import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from collectives import exchange_plan, swing_peer


ROOT = Path(__file__).resolve().parents[1]


class CollectiveTests(unittest.TestCase):
    def test_exchange_schedules_double_without_overlap(self):
        for algorithm in ("recursive_doubling", "swing"):
            for p in (2, 4, 8, 16, 32):
                plans = exchange_plan(algorithm, p)
                for rank, stages in enumerate(plans):
                    self.assertEqual(len(stages), p.bit_length() - 1)
                    for step, (peer, outgoing, incoming) in enumerate(stages):
                        self.assertEqual(plans[peer][step][0], rank)
                        self.assertEqual(len(outgoing), 1 << step)
                        self.assertEqual(len(incoming), 1 << step)
                        self.assertFalse(set(outgoing) & set(incoming))
                        self.assertIn(rank, outgoing)
                    last = set(stages[-1][1]) | set(stages[-1][2])
                    self.assertEqual(last, set(range(p)))

    def test_swing_eight_rank_peer_order_matches_lecture(self):
        self.assertEqual([swing_peer(0, 8, step) for step in range(3)], [3, 7, 1])
        self.assertEqual([swing_peer(1, 8, step) for step in range(3)], [6, 2, 0])
        for p in (3, 6):
            with self.assertRaises(ValueError):
                swing_peer(0, p, 0)

    def test_real_gloo_collectives_on_two_four_eight_ranks(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "results"
            command = [sys.executable, str(ROOT / "benchmark.py"), "--output", str(output),
                       "--ranks", "2,4,8", "--sizes", "1024,4096", "--fixed-ranks", "8",
                       "--fixed-size", "4096", "--warmups", "0", "--repetitions", "1"]
            subprocess.run(command, check=True, cwd=ROOT, timeout=120, capture_output=True, text=True)
            with (output / "raw_timings.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 20)
            self.assertEqual({row["algorithm"] for row in rows},
                             {"ring", "recursive_doubling", "swing", "binary_tree", "binomial_tree"})
            self.assertTrue(all(float(row["completion_seconds"]) > 0 for row in rows))
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["backend"], "gloo")
            self.assertEqual(metadata["samples"], 20)


if __name__ == "__main__":
    unittest.main()
