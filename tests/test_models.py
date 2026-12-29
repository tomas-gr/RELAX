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
                q, energy = model.reach(self.targets, self.q0, RECORD)
                self.assertEqual(q.shape, (len(RECORD), 5, 2))
                self.assertTrue(np.isfinite(q).all())
                np.testing.assert_allclose(q[0], self.q0, atol=1e-6)
                free_energy = model.free_energy(*self.data["test"])
                if kind == "nearest":
                    self.assertIsNone(energy)
                    self.assertIsNone(free_energy)
                else:
                    self.assertEqual(energy.shape, (len(RECORD), 5))
                    self.assertTrue((energy >= 0).all())
                    self.assertEqual(free_energy.shape, (16,))

    def test_reach_does_not_change_weights(self):
        for kind in ("pc", "mlp"):
            with self.subTest(kind):
                model = tiny_model(kind)
                model.fit(self.data["train"], self.data["val"])
                before = weights(model.net)
                prediction = model.predict(self.data["test"][0])
                q, _ = model.reach(self.targets, self.q0, RECORD)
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
        model = tiny_model("exact", reach_lr_q=0.4)
        q, x = self.data["test"]
        np.testing.assert_allclose(model.predict(q), x, atol=1e-12)
        q, energy = model.reach(self.targets, self.q0, [0, 2000])
        self.assertLess(np.linalg.norm(model.predict(q[-1]) - self.targets, axis=1).max(), 0.05)
        expected = 0.5 * np.sum((model.predict(q[0]) - self.targets) ** 2, axis=1) / model.scale ** 2
        np.testing.assert_allclose(energy[0], expected, rtol=1e-5)
        np.testing.assert_array_equal(model.free_energy(q[0], model.predict(q[0])), 0)

    def test_free_energy(self):
        q, tips = self.data["test"]
        for kind in ("pc", "mlp"):
            with self.subTest(kind):
                model = tiny_model(kind)
                model.fit(self.data["train"], self.data["val"])
                feedforward = 0.5 * np.sum((model.predict(q) - tips) ** 2, axis=1) / model.scale ** 2
                if kind == "mlp":
                    np.testing.assert_allclose(model.free_energy(q, tips), feedforward, rtol=1e-4)
                else:  # relaxing the latents can only lower the energy of the feedforward state
                    self.assertTrue((model.free_energy(q, tips) <= feedforward + 1e-6).all())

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
                for a, b in zip(large.reach(targets, q0, RECORD), small.reach(self.targets, self.q0, RECORD)):
                    np.testing.assert_allclose(a, b, atol=1e-4)

    def test_reach_respects_joint_limits(self):
        limits = np.array([[0.0, 1.0], [0.2, 2.0]])
        data = make_dataset({"n_train": 64, "n_val": 32, "n_test": 16}, LENGTHS, 0, limits)
        q0 = np.full((5, 2), 0.5)
        targets = np.array([[-1.5, 0.5]] * 5)  # behind the arm: outside what the limits allow
        for kind in MODELS:
            with self.subTest(kind):
                model = build({"type": kind, **FAST.get(kind, {})}, LENGTHS, 0, limits)
                model.fit(data["train"], data["val"])
                q, _ = model.reach(targets, q0, [0, 50, 200])
                self.assertTrue(((q >= limits[:, 0] - 1e-6) & (q <= limits[:, 1] + 1e-6)).all())
        q, _ = build({"type": "exact"}, LENGTHS, 0, limits).reach(targets, q0, [0, 2000])
        np.testing.assert_allclose(q[-1, :, 0], 1.0, atol=1e-6)  # the shoulder ends at its limit

    def test_normalized_reach_is_stable_for_large_weights(self):
        rises = {}
        for normalize in (False, True):
            model = tiny_model("pc", reach_lr_q=1.0, reach_lr_z=1.0, reach_normalize=normalize)
            model.fit(self.data["train"], self.data["val"])
            with torch.no_grad():
                model.net.layers[0].weight.mul_(5)  # stiff first layer, as in wide trained nets
            _, energy = model.reach(self.targets, self.q0, [0, 50, 200])
            rises[normalize] = energy[-1].mean() > energy[0].mean()
        self.assertEqual(rises, {False: True, True: False})

    def test_angles_input(self):
        model = tiny_model("mlp", input="angles")
        self.assertEqual(model.net.layers[0].in_features, 2)

    def test_activation(self):
        for kind in ("pc", "mlp"):
            with self.subTest(kind):
                model = tiny_model(kind, activation="relu")
                self.assertEqual(sum(isinstance(m, torch.nn.ReLU) for m in model.net.layers), 2)
                self.assertFalse(any(isinstance(m, torch.nn.Tanh) for m in model.net.layers))
                model.fit(self.data["train"], self.data["val"])
                self.assertTrue(np.isfinite(model.reach(self.targets, self.q0, RECORD)[0]).all())
        with self.assertRaises(KeyError):
            tiny_model("mlp", activation="relux")

    def test_weight_optimizer(self):
        mlp, pc_model = tiny_model("mlp", optimizer="sgd"), tiny_model("pc", optimizer="sgd")
        self.assertIsInstance(mlp.optimizer, torch.optim.SGD)
        self.assertIs(pc_model.trainer._optimizer_p_fn, torch.optim.SGD)
        for model in (mlp, pc_model):
            before = weights(model.net)
            model.fit(self.data["train"], self.data["val"])
            self.assertFalse(all(torch.equal(v, before[k]) for k, v in weights(model.net).items()))
        with self.assertRaises(KeyError):
            tiny_model("pc", optimizer="adamw")

    def test_unknown_parameter_is_an_error(self):
        for kind in MODELS:
            with self.subTest(kind), self.assertRaises(TypeError):
                tiny_model(kind, hiden=3)


if __name__ == "__main__":
    unittest.main()
