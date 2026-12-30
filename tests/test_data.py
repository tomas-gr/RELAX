import unittest

import numpy as np

from planar_arm.arm import tip
from planar_arm.data import make_dataset, make_reach_problem

DATA = {"sampler": "uniform", "n_train": 50, "n_val": 20, "n_test": 30}
LENGTHS = [1.0, 1.0]


class TestData(unittest.TestCase):
    def test_sizes_and_consistency(self):
        splits = make_dataset(DATA, LENGTHS, seed=0)
        for name, size in [("train", 50), ("val", 20), ("test", 30)]:
            q, x = splits[name]
            self.assertEqual(q.shape, (size, 2))
            np.testing.assert_allclose(x, tip(q, LENGTHS))
            self.assertTrue((np.abs(q) <= np.pi).all())

    def test_seed_reproducible(self):
        a, b, c = (make_dataset(DATA, LENGTHS, seed=s) for s in (3, 3, 4))
        np.testing.assert_array_equal(a["test"][0], b["test"][0])
        self.assertFalse(np.array_equal(a["test"][0], c["test"][0]))

    def test_joint_limits(self):
        limits = np.array([[0.0, 0.5], [-1.0, -0.5]])
        inside = lambda q: ((q >= limits[:, 0]) & (q <= limits[:, 1])).all()
        for sampler, extra in (("uniform", {}), ("uniform_space", {"pool": 10_000})):
            with self.subTest(sampler):
                splits = make_dataset({**DATA, "sampler": sampler, **extra}, LENGTHS, seed=0, limits=limits)
                for q, x in splits.values():
                    self.assertTrue(inside(q))
                    np.testing.assert_allclose(x, tip(q, LENGTHS))
                targets, q0 = make_reach_problem({"n_targets": 50, "targets": sampler}, LENGTHS, 1, limits)
                self.assertTrue(inside(q0))
                angles = np.arctan2(targets[:, 1], targets[:, 0])  # reachable: the base angle is bounded too
                self.assertTrue((angles >= -1.0 - 1e-9).all() and (angles <= 0.5 + 1e-9).all())
        _, zeros = make_reach_problem({"n_targets": 3, "starts": "zero"}, LENGTHS, 1, limits)
        np.testing.assert_array_equal(zeros, [[0.0, -0.5]] * 3)

    def test_noise_only_on_train_and_val(self):
        splits = make_dataset({**DATA, "noise": 0.01}, LENGTHS, seed=0)
        for name in ("train", "val"):
            q, x = splits[name]
            self.assertGreater(np.abs(x - tip(q, LENGTHS)).max(), 0)
        q, x = splits["test"]
        np.testing.assert_allclose(x, tip(q, LENGTHS))

    def test_uniform_space_covers_the_workspace_evenly(self):
        lengths = [1 / 3] * 3
        sizes = {"n_train": 4000, "n_val": 10, "n_test": 10}
        options = {"uniform": {}, "uniform_space": {"pool": 200_000}}
        radius = {}
        for sampler, extra in options.items():
            q, x = make_dataset({**sizes, "sampler": sampler, **extra}, lengths, seed=0)["train"]
            self.assertTrue((np.abs(q) <= np.pi).all())
            np.testing.assert_allclose(x, tip(q, lengths))
            radius[sampler] = np.linalg.norm(x, axis=1)
        self.assertLess((radius["uniform"] > 0.5).mean(), 0.55)                 # tips crowd the base
        self.assertAlmostEqual((radius["uniform_space"] > 0.5).mean(), 0.75, delta=0.03)   # area share
        self.assertEqual(len(np.unique(radius["uniform_space"])), 4000)          # no repeated postures

    def test_fixed_evaluation_sets(self):
        limits = np.array([[0.0, 0.5], [-1.0, -0.5]])
        inside = lambda q: ((q >= limits[:, 0]) & (q <= limits[:, 1])).all()
        base = make_dataset(DATA, LENGTHS, seed=0)
        cfg = {**DATA, "sampler": "uniform_space", "pool": 10_000, "test_sampler": "uniform",
               "test_limits": limits.tolist()}
        free = make_dataset(cfg, LENGTHS, seed=0)
        limited = make_dataset(cfg, LENGTHS, seed=0, limits=limits)
        self.assertTrue(inside(free["test"][0]) and inside(limited["test"][0]))
        self.assertFalse(inside(free["train"][0]))
        np.testing.assert_array_equal(free["test"][0], limited["test"][0])
        self.assertFalse(np.array_equal(free["test"][0], base["test"][0]))
        reach = {"n_targets": 20, "limits": limits.tolist()}
        targets_free, q0_free = make_reach_problem(reach, LENGTHS, 1)
        targets_limited, q0_limited = make_reach_problem(reach, LENGTHS, 1, np.array([[0.0, 0.2], [-1.0, 0.0]]))
        np.testing.assert_array_equal(targets_free, targets_limited)
        self.assertTrue(inside(q0_free))
        self.assertTrue((q0_limited[:, 0] <= 0.2).all())  # starts moved inside the arm's own limits

    def test_unknown_option_is_an_error(self):
        with self.assertRaises(TypeError):
            make_dataset({**DATA, "nosie": 0.1}, LENGTHS, seed=0)

    def test_reach_problem(self):
        targets, q0 = make_reach_problem({"n_targets": 7}, LENGTHS, seed=1)
        self.assertEqual(targets.shape, (7, 2))
        self.assertEqual(q0.shape, (7, 2))
        self.assertTrue((np.linalg.norm(targets, axis=1) <= 2 + 1e-12).all())
        even, _ = make_reach_problem({"n_targets": 7, "targets": "uniform_space"}, LENGTHS, seed=1)
        self.assertEqual(even.shape, (7, 2))
        self.assertFalse(np.allclose(even, targets))
        _, zeros = make_reach_problem({"n_targets": 7, "starts": "zero"}, LENGTHS, seed=1)
        np.testing.assert_array_equal(zeros, 0)


if __name__ == "__main__":
    unittest.main()
