"""Offline release checks, using only bundled aggregate reports."""
import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "dist"

class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = json.loads((WEB / "data.json").read_text())

    def test_public_directory(self):
        self.assertEqual({p.name for p in WEB.iterdir()}, {"index.html", "style.css", "app.js", "data.json"})
        self.assertTrue(all(p.is_file() for p in WEB.iterdir()))

    def test_datasets_separate(self):
        self.assertEqual(set(self.payload["datasets"]), {"openml", "banksim"})
        for dataset, (rows, frauds, kind) in {
            "openml": (283726, 473, "Real anonymized"),
            "banksim": (594643, 7200, "Synthetic")
        }.items():
            d = self.payload["datasets"][dataset]
            self.assertEqual(d["kind"], kind)
            self.assertEqual(d["quality"]["retained_rows"], rows)
            self.assertEqual(d["quality"]["fraud_rows"], frauds)
            self.assertEqual(sum(x["transactions"] for x in d["trends"]), rows)
            self.assertEqual(sum(x["frauds"] for x in d["trends"]), frauds)
            self.assertEqual(sum(x["rows"] for x in d["split_counts"].values()), rows)

    def test_replay_reconciles(self):
        for dataset, d in self.payload["datasets"].items():
            report = json.loads((ROOT / "reports" / f"{dataset}_optimized.json").read_text())
            self.assertEqual(set(d["replay"]), {"cost", "f1", "default_0_5"})
            for policy, records in d["replay"].items():
                for record in records:
                    self.assertEqual(set(record), {"period", "tp", "fp", "tn", "fn"})
                    self.assertTrue(all(isinstance(record[k], int) and record[k] >= 0 for k in record))
                totals = {k: sum(r[k] for r in records) for k in ("tp", "tn", "fp", "fn")}
                metrics = report["policies"][policy]["test"]
                for k, v in totals.items():
                    self.assertEqual(v, metrics[k])
                self.assertEqual(sum(totals.values()), d["split_counts"]["test"]["rows"])
                self.assertEqual(totals["tp"] + totals["fn"], d["split_counts"]["test"]["frauds"])
                self.assertEqual(5 * totals["fp"] + 100 * totals["fn"], metrics["illustrative_cost_units"])

    def test_calibration_counts(self):
        for d in self.payload["datasets"].values():
            for name in ("raw_reliability", "calibrated_reliability"):
                self.assertEqual(sum(x["count"] for x in d["calibration"][name]), d["split_counts"]["test"]["rows"])
                for x in d["calibration"][name]:
                    self.assertTrue(all(math.isfinite(x[k]) for k in ("mean_score", "observed_rate")))
                    self.assertTrue(0 <= x["observed_rate"] <= 1)
                    self.assertTrue(0 <= x["mean_score"] <= 1)

if __name__ == "__main__":
    unittest.main()
