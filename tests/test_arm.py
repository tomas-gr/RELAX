import unittest

import numpy as np
import torch

from planar_arm.arm import joint_positions, lengths_from, limits_from, tip, workspace


class TestArm(unittest.TestCase):
    def test_two_joints_closed_form(self):
        q = np.random.default_rng(0).uniform(-np.pi, np.pi, (50, 2))
        l1, l2 = 1.5, 0.5
        expected = np.stack([l1 * np.cos(q[:, 0]) + l2 * np.cos(q[:, 0] + q[:, 1]),
                             l1 * np.sin(q[:, 0]) + l2 * np.sin(q[:, 0] + q[:, 1])], axis=-1)
        np.testing.assert_allclose(tip(q, [l1, l2]), expected, atol=1e-12)

    def test_shapes_and_segment_lengths(self):
        for n in range(1, 6):
            lengths = lengths_from({"n_joints": n})
            q = np.random.default_rng(n).uniform(-np.pi, np.pi, (3, 4, n))
            joints = joint_positions(q, lengths)
            self.assertEqual(joints.shape, (3, 4, n + 1, 2))
            np.testing.assert_allclose(joints[..., 0, :], 0)
            np.testing.assert_allclose(np.linalg.norm(np.diff(joints, axis=-2), axis=-1), 100.0 / n)
            np.testing.assert_allclose(joints[..., -1, :], tip(q, lengths), atol=1e-12)

    def test_torch_matches_numpy_and_is_differentiable(self):
        lengths = [1.0, 0.7, 0.3]
        q = np.random.default_rng(1).uniform(-np.pi, np.pi, (10, 3))
        qt = torch.tensor(q, requires_grad=True)
        out = tip(qt, lengths)
        np.testing.assert_allclose(out.detach().numpy(), tip(q, lengths), atol=1e-12)
        out.sum().backward()
        self.assertTrue(torch.isfinite(qt.grad).all())

    def test_lengths_and_workspace(self):
        self.assertEqual(lengths_from({"lengths": [1, 2]}), [1.0, 2.0])
        self.assertEqual(lengths_from({"n_joints": 4, "total_length": 8.0}), [2.0] * 4)
        self.assertEqual(workspace([1, 1]), (0.0, 2.0))
        self.assertEqual(workspace([2, 0.5]), (1.5, 2.5))

    def test_limits(self):
        self.assertIsNone(limits_from({"n_joints": 2}))
        self.assertIsNone(limits_from({"n_joints": 2, "limits": "none"}))
        np.testing.assert_array_equal(limits_from({"n_joints": 2, "limits": [[-1, 1], [0, 3]]}), [[-1, 1], [0, 3]])
        for bad in ([[-1, 1]], [[-1, 1], [3, 0]]):
            with self.assertRaises(ValueError):
                limits_from({"n_joints": 2, "limits": bad})


if __name__ == "__main__":
    unittest.main()
