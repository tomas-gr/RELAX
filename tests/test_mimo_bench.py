"""Pruebas del benchmark MIMo: simulador, datos, contrato de modelos y corrida completa.

Correr desde la raíz de RELAX:  python -m unittest tests.test_mimo_bench -v
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from mimo_bench.arm import MimoArm  # noqa: E402
from mimo_bench.benchmark import Config, run_seeds  # noqa: E402
from mimo_bench.data import generate_dataset  # noqa: E402
from mimo_bench.models import REGISTRY, ForwardModel, load_model_class  # noqa: E402

FAST = {"pc": {"epochs": 2, "infer_steps": 20, "input_infer_steps": 20},
        "backprop": {"epochs": 2, "infer_steps": 20}}


class TestMimoArm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = MimoArm()

    @classmethod
    def tearDownClass(cls):
        cls.arm.close()

    def test_mimo_environments_step(self):
        """Smoke test de instalación: MIMo se crea y avanza con acciones aleatorias."""
        env = self.arm.env
        for _ in range(20):
            obs, *_ = env.step(env.action_space.sample())
        self.assertTrue(np.isfinite(obs["observation"]).all())

    def test_normalization_roundtrip(self):
        angles = self.arm.sample_uniform(10, np.random.default_rng(0))
        unit = self.arm.normalize(angles)
        self.assertTrue((np.abs(unit) <= 1).all())
        np.testing.assert_allclose(self.arm.denormalize(unit), angles)
        np.testing.assert_allclose(self.arm.normalize(self.arm.low), -1)
        np.testing.assert_allclose(self.arm.normalize(self.arm.high), 1)

    def test_forward_is_deterministic_and_plausible(self):
        angles = self.arm.sample_uniform(5, np.random.default_rng(1))
        first, second = self.arm.forward(angles), self.arm.forward(angles)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (5, 3))
        # Un brazo de bebé: la mano está a menos de 40 cm del hombro.
        self.assertTrue((np.linalg.norm(first, axis=1) < 0.4).all())

    def test_forward_ignores_simulation_state(self):
        angles = self.arm.rest_angles[None]
        before = self.arm.forward(angles)
        for _ in range(30):
            self.arm.env.step(self.arm.env.action_space.sample())
        np.testing.assert_array_equal(before, self.arm.forward(angles))

    def test_physical_reach_matches_kinematics(self):
        """El PID lleva el brazo a una postura conocida con error de pocos mm."""
        goal = self.arm.sample_babbling(1, np.random.default_rng(2))[0]
        reached, hand = self.arm.reach(goal)
        self.assertLess(np.abs(reached - goal).max(), 0.05)
        self.assertLess(np.linalg.norm(hand - self.arm.forward(goal)[0]), 0.005)

    def test_collision_free_sampling(self):
        self.assertFalse(self.arm.in_collision(self.arm.rest_angles))
        angles = self.arm.sample_uniform(50, np.random.default_rng(3))
        self.assertEqual(angles.shape, (50, 4))
        self.assertFalse(any(self.arm.in_collision(q) for q in angles))
        raw = self.arm.sample_uniform(200, np.random.default_rng(3), collision_free=False)
        self.assertTrue(any(self.arm.in_collision(q) for q in raw))  # ~50 % chocan

    def test_dataset_is_consistent(self):
        data = generate_dataset(self.arm, (30, 10, 10), seed=0, hold_steps=2)
        self.assertEqual([len(data.train), len(data.validation), len(data.test)], [30, 10, 10])
        np.testing.assert_allclose(data.test.positions, self.arm.forward(data.test.angles))
        self.assertTrue((data.train.angles >= self.arm.low).all())
        self.assertTrue((data.train.angles <= self.arm.high).all())
        unit = data.normalize_positions(data.train.positions)
        np.testing.assert_allclose(unit.mean(0), 0, atol=1e-9)


class TestModelContract(unittest.TestCase):
    """Cada modelo registrado cumple el contrato, sin necesidad de MIMo."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.uniform(-1, 1, (64, 4))
        self.y = np.c_[np.sin(self.x[:, :2]).sum(1), self.x[:, 2] * self.x[:, 3], self.x[:, 0]]

    def test_registered_models(self):
        for name, cls in REGISTRY.items():
            with self.subTest(model=name):
                model = cls(4, 3, seed=0, **FAST.get(name, {}))
                history = model.fit(self.x, self.y, self.x[:16], self.y[:16])
                self.assertIsInstance(history, list)
                self.assertEqual(model.predict(self.x[:5]).shape, (5, 3))
                self.assertTrue(model.supports_inference)
                before = model.predict(self.x[:5])
                inferred = model.infer(self.y[:5], np.zeros((5, 4)))
                self.assertEqual(np.shape(inferred), (5, 4))
                self.assertTrue(np.isfinite(inferred).all())
                self.assertTrue((np.abs(inferred) <= 1).all(), "inferencia fuera de límites")
                # Inferir no modifica lo aprendido.
                np.testing.assert_allclose(model.predict(self.x[:5]), before)

    def test_pc_input_inference_variant(self):
        model = REGISTRY["pc"](4, 3, seed=0, infer_method="input", **FAST["pc"])
        model.fit(self.x, self.y, self.x[:16], self.y[:16])
        self.assertEqual(model.infer(self.y[:3], np.zeros((3, 4))).shape, (3, 4))

    def test_unknown_parameter_is_rejected(self):
        with self.assertRaises(ValueError):
            REGISTRY["pc"](4, 3, hiden=10)

    def test_external_model_spec(self):
        cls = load_model_class("mimo_bench.models.baselines:NearestNeighbor")
        self.assertTrue(issubclass(cls, ForwardModel))
        with self.assertRaises(TypeError):
            load_model_class("mimo_bench.benchmark:Config")
        with self.assertRaises(ValueError):
            load_model_class("no_existe")

    def test_model_without_infer_skips_stage_b(self):
        class OnlyForward(ForwardModel):
            def fit(self, x, y, x_val, y_val):
                return []

            def predict(self, x):
                return np.zeros((len(x), 3))
        self.assertFalse(OnlyForward(4, 3).supports_inference)


class TestShow(unittest.TestCase):
    def test_replay_video(self):
        """La reproducción en video genera cuadros y un archivo, sin ventana."""
        from mimo_bench.show import Scene, record, write_video
        scene = Scene(160, 120)
        try:
            target = scene.arm.forward(scene.arm.rest_angles)[0] + [0.0, 0.0, 0.05]
            replays = {"fake": {"targets": target[None], "angles": scene.arm.rest_angles[None],
                                "kinematic_error": np.array([0.05])}}
            frames = record(scene, replays, [0], fps=5, sim_speed=1.0)
            self.assertGreater(len(frames), 10)
            self.assertEqual(frames[0].shape, (120, 160, 3))
            with tempfile.TemporaryDirectory() as tmp:
                path = write_video(frames, Path(tmp) / "demo.mp4", fps=5)
                self.assertTrue(path.exists() and path.stat().st_size > 0)
        finally:
            scene.close()


class TestEndToEnd(unittest.TestCase):
    def test_tiny_run_writes_results(self):
        config = Config(models=["pc", "nearest"], params={"pc": FAST["pc"]}, n_train=40,
                        n_validation=10, n_test=10, hold_steps=2, n_targets=5, n_physical=1,
                        pd_steps=50)
        with tempfile.TemporaryDirectory() as tmp:
            agg = run_seeds(config, [0], tmp, log=lambda *_: None)
            seed_dir = Path(tmp) / "seed_0"
            for name in ["config.json", "environment.json", "dataset.npz", "metrics.json",
                         "errors.png", "stage_b_pc.npz", "learning_curves.png"]:
                self.assertTrue((seed_dir / name).exists(), name)
            self.assertTrue((Path(tmp) / "summary.md").exists())
            metrics = json.loads((seed_dir / "metrics.json").read_text())
            self.assertIn("oracle_pid", metrics)
            self.assertIn("kinematic", metrics["pc"]["stage_b"])
            self.assertIn("pc", agg)
            with self.assertRaises(ValueError):  # no pisa resultados existentes
                run_seeds(config, [0], tmp, log=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
