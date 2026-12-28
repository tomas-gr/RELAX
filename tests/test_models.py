import unittest

import numpy as np
import torch

from planar_arm.data import make_dataset, make_reach_problem
from planar_arm.models import MODELS, build
from planar_arm.models.torch_utils import weights

LENGTHS = [1.0, 1.0]
FAST = {"pc": {"epochs": 2, "batch_size": 16, "T": 3}, "mlp": {"epochs": 2, "batch_size": 16}}
RECORD = [0, 5, 20]


def tiny_model(kind, **params):
    return build({"type": kind, **FAST.get(kind, {}), **params}, LENGTHS, seed=0)


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_dataset({"n_train": 64, "n_val": 32, "n_test": 16}, LENGTHS, seed=0)
        cls.targets, cls.q0 = make_reach_problem({"n_targets": 5}, LENGTHS, seed=1)

    def test_contract(self):
        for kind in MODELS:
            with self.subTest(kind):
                model = tiny_model(kind)
                history = model.fit(self.data["train"], self.data["val"])
                self.assertIsInstance(history, list)
                self.assertEqual(model.predict(self.data["test"][0]).shape, (16, 2))
                q = model.reach(self.targets, self.q0, RECORD)
                self.assertEqual(q.shape, (len(RECORD), 5, 2))
                self.assertTrue(np.isfinite(q).all())
                np.testing.assert_allclose(q[0], self.q0, atol=1e-6)

    def test_reach_does_not_change_weights(self):
        for kind in ("pc", "mlp"):
            with self.subTest(kind):
                model = tiny_model(kind)
                model.fit(self.data["train"], self.data["val"])
                before = weights(model.net)
                prediction = model.predict(self.data["test"][0])
                q = model.reach(self.targets, self.q0, RECORD)
                self.assertFalse(np.allclose(q[-1], q[0]))
                for key, value in weights(model.net).items():
                    torch.testing.assert_close(value, before[key])
                np.testing.assert_array_equal(model.predict(self.data["test"][0]), prediction)

    def test_training_history_and_best_epoch(self):
        model = tiny_model("pc", epochs=3)
        history = model.fit(self.data["train"], self.data["val"])
        self.assertEqual([row["epoch"] for row in history], [0, 1, 2, 3])
        best = min(row["val_rmse"] for row in history)
        self.assertAlmostEqual(model.rmse(self.data["val"]), best, places=5)

    def test_same_seed_same_result(self):
        a, b = tiny_model("pc"), tiny_model("pc")
        a.fit(self.data["train"], self.data["val"])
        b.fit(self.data["train"], self.data["val"])
        np.testing.assert_array_equal(a.predict(self.data["test"][0]), b.predict(self.data["test"][0]))

    def test_exact_arm_is_perfect_and_reaches(self):
        model = tiny_model("exact", reach_lr_q=0.1)
        q, x = self.data["test"]
        np.testing.assert_allclose(model.predict(q), x, atol=1e-12)
        final = model.reach(self.targets, self.q0, [0, 2000])[-1]
        self.assertLess(np.linalg.norm(model.predict(final) - self.targets, axis=1).max(), 0.05)

    def test_arm_size_does_not_matter(self):
        big = [30.0, 30.0]
        data = make_dataset({"n_train": 64, "n_val": 32, "n_test": 16}, big, seed=0)
        targets, q0 = make_reach_problem({"n_targets": 5}, big, seed=1)
        for kind in ("pc", "mlp", "exact"):
            with self.subTest(kind):
                small = tiny_model(kind)
                large = build({"type": kind, **FAST.get(kind, {})}, big, seed=0)
                small.fit(self.data["train"], self.data["val"])
                large.fit(data["train"], data["val"])
                np.testing.assert_allclose(large.predict(data["test"][0]),
                                           30 * small.predict(self.data["test"][0]), rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(large.reach(targets, q0, RECORD),
                                           small.reach(self.targets, self.q0, RECORD), atol=1e-4)

    def test_angles_input(self):
        model = tiny_model("mlp", input="angles")
        self.assertEqual(model.net.layers[0].in_features, 2)

    def test_unknown_parameter_is_an_error(self):
        for kind in MODELS:
            with self.subTest(kind), self.assertRaises(TypeError):
                tiny_model(kind, hiden=3)


if __name__ == "__main__":
    unittest.main()
