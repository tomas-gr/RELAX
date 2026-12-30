"""Kinematics of a planar arm with N revolute joints.

Angles q have shape (..., N) and are relative: joint i turns from the direction of segment i-1.
Lengths are in cm. The base sits at the origin.
"""
import numpy as np
import torch


def lengths_from(arm_cfg):
    """Segment lengths from the [arm] config: explicit `lengths`, or `n_joints` equal segments."""
    if "lengths" in arm_cfg:
        return [float(x) for x in arm_cfg["lengths"]]
    n = arm_cfg["n_joints"]
    return [arm_cfg.get("total_length", 100.0) / n] * n


def as_limits(value, n_joints):
    """Joint limits as a (n_joints, 2) array of [min, max] in radians, or None (joints turn freely)
    for None or "none"."""
    if value is None or value == "none":
        return None
    limits = np.asarray(value, dtype=float)
    if limits.shape != (n_joints, 2) or (limits[:, 0] >= limits[:, 1]).any():
        raise ValueError(f"limits must be one [min, max] pair per joint with min < max, got {value}")
    return limits


def limits_from(arm_cfg):
    """The arm's joint limits, from `limits` in the [arm] config."""
    return as_limits(arm_cfg.get("limits"), len(lengths_from(arm_cfg)))


def workspace(lengths):
    """Inner and outer radius of the reachable annulus."""
    lengths = np.asarray(lengths, dtype=float)
    return max(0.0, 2 * lengths.max() - lengths.sum()), float(lengths.sum())


def tip(q, lengths):
    """End-effector position (..., 2). Accepts numpy arrays or torch tensors (differentiable)."""
    if isinstance(q, torch.Tensor):
        lengths = torch.as_tensor(lengths, dtype=q.dtype)
        angles = torch.cumsum(q, dim=-1)
        return torch.stack([(lengths * angles.cos()).sum(-1), (lengths * angles.sin()).sum(-1)], dim=-1)
    lengths = np.asarray(lengths, dtype=float)
    angles = np.cumsum(q, axis=-1)
    return np.stack([(lengths * np.cos(angles)).sum(-1), (lengths * np.sin(angles)).sum(-1)], axis=-1)


def joint_positions(q, lengths):
    """Base, every joint and the tip, shape (..., N + 1, 2). Numpy only (for plots)."""
    angles = np.cumsum(q, axis=-1)
    segments = np.stack([np.cos(angles), np.sin(angles)], axis=-1) * np.asarray(lengths)[:, None]
    joints = np.cumsum(segments, axis=-2)
    return np.concatenate([np.zeros_like(joints[..., :1, :]), joints], axis=-2)
