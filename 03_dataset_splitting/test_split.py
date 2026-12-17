"""End-to-end checks including independent fingerprint replay."""
import unittest
import numpy as np

from split_dataset import AUDIT, BASE, assign, collect, distances, evidence, read
from validate_split import validate


class SplitTests(unittest.TestCase):
    def test_integrity(self):
        stats = validate()["partitions"]
        self.assertEqual(stats["test"]["total"], 100)
        for key in ("labels", "sources"):
            for k, n in stats["train"][key].items():
                v = stats["validation"][key][k]
                self.assertAlmostEqual(v/(v+n), .2, delta=.035)

    def test_seed_replay(self):
        rows = read(AUDIT / "dataset_analysis.csv")
        assign(rows, read(BASE / "visual_pairs.csv"), 42)
        self.assertEqual(rows, read(BASE / "grouping_manifest.csv"))

    def test_transitive_exclusion(self):
        rows = [dict(video_id="YouTube-real/"+str(i), sha256=str(i),
                     partition="development" if i else "test") for i in range(3)]
        assign(rows, [dict(left=rows[i]["video_id"], right=rows[i+1]["video_id"]) for i in range(2)])
        self.assertEqual([r["split"] for r in rows], ["test", "excluded", "excluded"])

    def test_shift(self):
        x = np.random.default_rng(42).integers(256, size=(2, 9, 18), dtype=np.uint8)
        x[1, 2:] = x[0, :-2]
        d, lag = distances(x)
        self.assertEqual((d[0,1], lag[0,1]), (0,2))

    def test_visual_replay(self):
        rows = read(AUDIT / "dataset_analysis.csv")
        checks, pairs = evidence(rows, collect(rows))
        for records, name in [(checks, "family_checks.csv"), (pairs, "visual_pairs.csv")]:
            self.assertEqual([{k:str(v) for k,v in r.items()} for r in records], read(BASE / name))
