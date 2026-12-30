import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from planar_arm import bench
from planar_arm.metrics import compute, failed_goals
from planar_arm.models.pc import PCModel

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
        self.assertEqual(runs, {f"hidden{h}_reach_lr_q{lr}_seed0_pc" for h in (8, 16) for lr in (0.2, 0.4)}
                         | {"seed0_mlp", "seed0_nearest", "seed0_exact"})
        for name in ("config.json", "history.json", "errors.npz", "run.json"):
            self.assertTrue((self.out / "hidden8_reach_lr_q0.2_seed0_pc" / name).exists())
        self.assertEqual(sorted(p.parent.name for p in (self.out / "trained").glob("*/model.pt")),
                         ["hidden16_seed0_pc", "hidden8_seed0_pc", "seed0_mlp"])
        with open(self.out / "results.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 7)
        self.assertIn("reach.success@50", rows[0])
        self.assertIn("reach_energy.mean@50", rows[0])
        by_run = {row["run"]: row for row in self.rows}
        self.assertEqual(by_run["seed0_exact"]["forward.rmse"], 0.0)
        self.assertEqual(by_run["seed0_exact"]["forward_energy.mean"], 0.0)
        self.assertTrue(math.isnan(by_run["seed0_nearest"]["reach_energy.mean@50"]))
        self.assertEqual(by_run["seed0_exact"]["goals_failed"], "")

    def test_saved_curves(self):
        saved = np.load(self.out / "hidden8_reach_lr_q0.2_seed0_pc" / "errors.npz")
        np.testing.assert_array_equal(saved["steps"], [0, 10, 20, 30, 40, 50])
        np.testing.assert_array_equal(saved["record"], [0, 10, 50])
        self.assertEqual(saved["reach"].shape, (6, 16))
        self.assertEqual(saved["reach_energy"].shape, (6, 16))
        self.assertEqual(saved["q"].shape, (3, 16, 2))
        self.assertEqual(saved["forward_energy"].shape, (64,))
        history = json.loads((self.out / "hidden8_reach_lr_q0.2_seed0_pc" / "history.json").read_text())
        self.assertIn("val_free_energy", history[-1])

    def test_reach_only_sweep_trains_once(self):
        a, b = (np.load(self.out / f"hidden8_reach_lr_q{lr}_seed0_pc" / "errors.npz") for lr in (0.2, 0.4))
        np.testing.assert_array_equal(a["forward"], b["forward"])
        self.assertFalse(np.allclose(a["reach"][-1], b["reach"][-1]))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(PCModel, "fit", autospec=True, side_effect=PCModel.fit) as fit:
            bench.run(SMOKE, tmp, log=quiet)
        self.assertEqual(fit.call_count, 2)

    def test_parallel_jobs_give_the_same_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = {row["run"]: row for row in bench.run(SMOKE, tmp, log=quiet, jobs=3)}
        for row in self.rows:
            for key, value in row.items():
                if key not in ("fit_seconds", "reach_seconds") and not (isinstance(value, float) and math.isnan(value)):
                    self.assertEqual(rows[row["run"]][key], value, (row["run"], key))

    def test_finished_runs_are_skipped(self):
        with mock.patch.object(bench, "run_one", side_effect=AssertionError("should not run")):
            rows = bench.run(SMOKE, self.out, log=quiet)
        self.assertEqual(len(rows), 7)

    def test_changed_config_is_refused(self):
        changed = {**SMOKE, "data": {**SMOKE["data"], "n_train": 128}}
        with self.assertRaises(ValueError):
            bench.run(changed, self.out, log=quiet)

    def test_metrics_and_goals_recomputed_without_rerun(self):
        cfg = {**SMOKE, "metrics": {"tolerance": 1000.0, "forward": ["max_error"], "reach": ["success"]},
               "goals": {"forward.max_error": {"max": 0.0}}}
        with mock.patch.object(bench, "run_one", side_effect=AssertionError("should not run")):
            rows = {row["run"]: row for row in bench.run(cfg, self.out, log=quiet)}
        self.assertEqual(rows["seed0_mlp"]["reach.success@0"], 1.0)
        self.assertEqual(rows["seed0_mlp"]["goals_failed"], "forward.max_error")
        self.assertEqual(rows["seed0_exact"]["goals_failed"], "")


class TestLimits(unittest.TestCase):
    def test_limits_reach_every_stage(self):
        limits = [[0.0, 1.0], [0.2, 2.0]]
        cfg = {**SMOKE, "arm": {"n_joints": 2, "limits": limits}, "sweep": {},
               "models": {"exact": {"type": "exact"}, "nearest": {"type": "nearest"}}}
        with tempfile.TemporaryDirectory() as tmp:
            bench.run(cfg, tmp, log=quiet)
            saved = np.load(Path(tmp) / "seed0_exact" / "errors.npz")
        low, high = np.array(limits).T
        for q in (saved["q0"], saved["q"]):
            self.assertTrue(((q >= low - 1e-6) & (q <= high + 1e-6)).all())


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
        limits = {"arm.limits": [[-1.5708, 1.5708], [0.1, 3.0416]]}
        self.assertEqual(bench.run_id(limits, "pc", 0), "limits-1.5708_1.5708_0.1_3.0416_seed0_pc")
        self.assertEqual(bench.run_id({"arm.limits": "none"}, "pc", 0), "limitsnone_seed0_pc")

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
