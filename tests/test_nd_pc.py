"""Small CPU checks for the N-joint tutorial (python -m unittest discover -s tests -p test_nd_pc.py)."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from planar_arm import PlanarArm, nd_pc as arm


class TutorialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_geometry_and_network_shapes(self):
        for n in range(1, 6):
            lengths = arm.segment_lengths(n)
            q = np.random.default_rng(n).normal(size=(2, 3, n))
            joints = arm.forward_kinematics(q, lengths)
            self.assertEqual(joints.shape, (2, 3, n+1, 2))
            expected = np.broadcast_to(lengths, (2, 3, n))
            np.testing.assert_allclose(np.linalg.norm(np.diff(joints, axis=-2), axis=-1), expected)
            np.testing.assert_allclose(arm.forward_kinematics(q[0], lengths), joints[0])
            np.testing.assert_allclose(arm.forward_kinematics(q[0, 0], lengths), joints[0, 0])
            if n == 2:
                np.testing.assert_allclose(joints[0, 0], PlanarArm().joint_positions(q[0, 0]))
            starts = arm.reference_starts(lengths)
            target = arm.axis_targets(lengths)[0]
            for initial in starts.values():
                np.testing.assert_allclose(arm.forward_kinematics(initial, lengths)[-1], target, atol=1e-12)
            if n > 1:
                self.assertFalse(np.allclose(*starts.values()))
            for rep, multiplier in [("angles", 1), ("cos_sin", 2)]:
                model = arm.ArmNet(arm.Config(lengths, representation=rep))
                self.assertEqual(model.layers[0].in_features, n * multiplier)
                self.assertEqual(arm.predict(model, q).shape, (2, 3, 2))
                if multiplier == 2:
                    np.testing.assert_allclose(arm.predict(model, q + 2*np.pi),
                                               arm.predict(model, q), atol=2e-7)
        self.assertEqual(arm.workspace((2,)), (2, 2))
        self.assertEqual(arm.workspace((3, 1)), (2, 4))

    def test_training_checkpoint_and_sequence(self):
        config = arm.Config((2/3,) * 3, hidden=6, n_train=16, n_val=8, n_test=8,
                            batch=8, epochs=1, train_steps=3)
        splits = arm.dataset(config)
        model, history, epoch, trace, snapshots = arm.fit(config, splits)
        self.assertEqual(len(history["val"]), 2)
        self.assertEqual(len(trace["overall"]), 3)
        self.assertTrue(np.isfinite(arm.rmse(model, splits["test"])))
        with TemporaryDirectory() as tmp:
            path = arm.save_model(tmp, model, epoch)
            with self.assertRaises(FileExistsError):
                arm.save_model(tmp, model, epoch)
            self.assertNotEqual(path, arm.checkpoint_path(tmp, replace(config, seed=43)))
            loaded, _ = arm.load_model(path)
            qa, _ = splits["test"]
            np.testing.assert_array_equal(arm.predict(model, qa), arm.predict(loaded, qa))
            model = arm.frozen_model(loaded)
            before = arm.weights_only(model)
            starts = list(arm.reference_starts(config.lengths).values())
            targets = arm.axis_targets(config.lengths)
            for keep in (False, True):
                phases = arm.reach_sequence(model, targets, starts[0], steps=4, keep_latents=keep)
                for previous, following in zip(phases, phases[1:]):
                    np.testing.assert_array_equal(previous["q"][-1], following["q"][0])
                    if keep:
                        np.testing.assert_array_equal(previous["relaxed"][-1], following["relaxed"][0])
                    else:
                        np.testing.assert_allclose(following["relaxed"][0], following["direct"][0], atol=1e-7)
            batch = arm.reach(model, [targets[1]] * 2, starts, steps=4)
            self.assertEqual(batch["q"].shape, (5, 2, 3))
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in arm.weights_only(model).items()))
            self.assertFalse(any(p.requires_grad or p.grad is not None
                                 for k, p in model.named_parameters() if not k.endswith("._x")))
            fig = arm.plot_reach(batch, config.lengths)
            fig.savefig(Path(tmp) / "reach.png")
            plt.close(fig)
            for name, records in [("reach", [batch]), ("sequence", phases)]:
                gif = arm.save_gif(records, config.lengths, Path(tmp) / (name + ".gif"),
                                   frames_per_phase=3)
                with Image.open(gif) as image:
                    self.assertGreater(image.n_frames, 1)

    def test_metrics(self):
        tip = np.array([[0, 1], [1, 0], [0, -1]], dtype=float)
        rec = dict(physical=tip[:, None], target=tip[-1:], direct=tip[:, None],
                   relaxed=tip[:, None], error=np.array([[2], [2**0.5], [0]]),
                   step=np.arange(3), q=np.array([0, np.pi, 2*np.pi]).reshape(3, 1, 1),
                   energy=np.zeros((3, 1)), gradient_norms=np.zeros((3, 1, 3)))
        metrics = arm.movement_metrics(rec)
        self.assertEqual(metrics["lateral"], "right")
        self.assertEqual(metrics["first_hit"], 2)
        self.assertAlmostEqual(metrics["angular_travel"], 2*np.pi)
        self.assertAlmostEqual(metrics["cartesian_length"], 2 * 2**0.5)
        self.assertTrue(metrics["converged"])
        self.assertEqual(arm.sequence_preference([metrics, {"lateral": "left"}]), "alternating")
        rec["error"][-1] = 1
        self.assertEqual(arm.movement_metrics(rec)["lateral"], "failed")


if __name__ == "__main__":
    unittest.main()
