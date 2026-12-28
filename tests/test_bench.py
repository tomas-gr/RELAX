import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from planar_arm import bench
from planar_arm.metrics import compute, failed_goals

SMOKE = bench.load_config(bench.ROOT / "configs/smoke.toml")


def quiet(*args):
    pass


class TestBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "smoke"
        cls.rows = bench.run(SMOKE, cls.out, log=quiet)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_end_to_end(self):
        runs = {row["run"] for row in self.rows}
        self.assertEqual(runs, {"hidden8_seed0_pc", "hidden16_seed0_pc", "seed0_mlp", "seed0_nearest",
                                "seed0_exact"})
        for name in ("config.json", "history.json", "errors.npz", "model.pt", "run.json"):
            self.assertTrue((self.out / "hidden8_seed0_pc" / name).exists())
        with open(self.out / "results.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5)
        self.assertIn("reach.success@50", rows[0])
        exact = next(row for row in self.rows if row["model"] == "exact")
        self.assertEqual(exact["forward.rmse"], 0.0)
        self.assertEqual(exact["goals_failed"], "")

    def test_finished_runs_are_skipped(self):
        with mock.patch.object(bench, "run_one", side_effect=AssertionError("should not run")):
            rows = bench.run(SMOKE, self.out, log=quiet)
        self.assertEqual(len(rows), 5)

    def test_changed_config_is_refused(self):
        changed = {**SMOKE, "data": {**SMOKE["data"], "n_train": 128}}
        with self.assertRaises(ValueError):
            bench.run(changed, self.out, log=quiet)

    def test_metrics_and_goals_recomputed_without_rerun(self):
        cfg = {**SMOKE, "metrics": {"tolerance": 10.0, "forward": ["max_error"], "reach": ["success"]},
               "goals": {"forward.max_error": {"max": 0.0}}}
        with mock.patch.object(bench, "run_one", side_effect=AssertionError("should not run")):
            rows = {row["run"]: row for row in bench.run(cfg, self.out, log=quiet)}
        self.assertEqual(rows["seed0_mlp"]["reach.success@0"], 1.0)
        self.assertEqual(rows["seed0_mlp"]["goals_failed"], "forward.max_error")
        self.assertEqual(rows["seed0_exact"]["goals_failed"], "")


class TestSweepAndMetrics(unittest.TestCase):
    def test_expand_sweep(self):
        cfg = {"arm": {"n_joints": 2}, "models": {"pc": {"type": "pc"}},
               "sweep": {"arm.n_joints": [2, 3, 5], "models.pc.hidden": [8, 16]}}
        points = bench.expand_sweep(cfg)
        self.assertEqual(len(points), 6)
        values, point = points[-1]
        self.assertEqual(values, {"arm.n_joints": 5, "models.pc.hidden": 16})
        self.assertEqual(point["models"]["pc"]["hidden"], 16)
        self.assertNotIn("sweep", point)
        self.assertEqual(bench.run_id(values, "pc", 0), "n_joints5_hidden16_seed0_pc")
        self.assertEqual(bench.run_id(values, "mlp", 1), "n_joints5_seed1_mlp")

    def test_metrics(self):
        errors = np.array([0.0, 0.05, 0.2, 0.4])
        row = compute("reach", errors, ["success", "max_error", "rmse"], 0.1, "@7")
        self.assertEqual(row["reach.success@7"], 0.5)
        self.assertEqual(row["reach.max_error@7"], 0.4)
        self.assertAlmostEqual(row["reach.rmse@7"], math.sqrt((0.05**2 + 0.2**2 + 0.4**2) / 4))

    def test_goals(self):
        goals = {"a": {"min": 0.5}, "b": {"max": 1.0}}
        self.assertEqual(failed_goals({"a": 0.5, "b": 1.0}, goals), [])
        self.assertEqual(failed_goals({"a": 0.4, "b": 2.0}, goals), ["a", "b"])
        self.assertEqual(failed_goals({"a": math.nan, "b": 0.0}, goals), ["a"])


if __name__ == "__main__":
    unittest.main()
