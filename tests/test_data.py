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

    def test_limited_sampler(self):
        limits = [[0.0, 0.5], [-1.0, -0.5]]
        q, _ = make_dataset({**DATA, "sampler": "limited", "limits": limits}, LENGTHS, seed=0)["train"]
        self.assertTrue((q[:, 0] >= 0).all() and (q[:, 0] <= 0.5).all())
        self.assertTrue((q[:, 1] >= -1).all() and (q[:, 1] <= -0.5).all())

    def test_noise_only_on_train_and_val(self):
        splits = make_dataset({**DATA, "noise": 0.01}, LENGTHS, seed=0)
        for name in ("train", "val"):
            q, x = splits[name]
            self.assertGreater(np.abs(x - tip(q, LENGTHS)).max(), 0)
        q, x = splits["test"]
        np.testing.assert_allclose(x, tip(q, LENGTHS))

    def test_unknown_option_is_an_error(self):
        with self.assertRaises(TypeError):
            make_dataset({**DATA, "nosie": 0.1}, LENGTHS, seed=0)

    def test_reach_problem(self):
        targets, q0 = make_reach_problem({"n_targets": 7}, LENGTHS, seed=1)
        self.assertEqual(targets.shape, (7, 2))
        self.assertEqual(q0.shape, (7, 2))
        self.assertTrue((np.linalg.norm(targets, axis=1) <= 2 + 1e-12).all())
        _, zeros = make_reach_problem({"n_targets": 7, "starts": "zero"}, LENGTHS, seed=1)
        np.testing.assert_array_equal(zeros, 0)


if __name__ == "__main__":
    unittest.main()
