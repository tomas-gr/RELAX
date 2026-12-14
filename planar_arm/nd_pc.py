"""Small building blocks for the N-joint planar arm tutorial."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import predictive_coding as pc
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def segment_lengths(n, mode="total", size=2.0):
    if n not in range(1, 6) or mode not in ("total", "segment"):
        raise ValueError("Use 1–5 joints and mode total or segment")
    return (size / n if mode == "total" else size,) * n


def workspace(lengths):
    lengths = np.asarray(lengths, dtype=float)
    if (lengths.ndim != 1 or not 1 <= lengths.size <= 5
            or not np.isfinite(lengths).all() or (lengths <= 0).any()):
        raise ValueError("Expected 1–5 positive finite lengths")
    outer = lengths.sum()
    return max(0.0, 2 * lengths.max() - outer), outer


def forward_kinematics(q, lengths):
    """Return shoulder through tip, shaped (..., N+1, 2)."""
    workspace(lengths)
    q = np.asarray(q, dtype=float)
    if q.ndim == 0 or q.shape[-1] != len(lengths) or not np.isfinite(q).all():
        raise ValueError("Expected finite angles with shape (..., N)")
    absolute = np.cumsum(q, axis=-1)
    segments = np.stack([np.cos(absolute), np.sin(absolute)], axis=-1)
    joints = np.cumsum(segments * np.asarray(lengths)[:, None], axis=-2)
    return np.concatenate([np.zeros_like(joints[..., :1, :]), joints], axis=-2)


def reference_starts(lengths, radius=1.0):
    """Two reflected postures at (0, radius) using two straight groups."""
    inner, outer = workspace(lengths)
    if len(lengths) == 1:
        return {"up": np.array([np.pi / 2])}
    if not inner <= radius <= outer or radius <= 0:
        raise ValueError("Choose a positive reachable reference radius")
    lengths = np.asarray(lengths)
    splits = sorted(range(1, len(lengths)), key=lambda i: abs(2 * lengths[:i].sum() - outer))
    for split in splits:
        a, b = lengths[:split].sum(), lengths[split:].sum()
        if abs(a - b) <= radius <= a + b:
            bend = np.arccos(np.clip((radius**2 - a*a - b*b) / (2*a*b), -1, 1))
            q = np.zeros(len(lengths))
            q[0] = np.pi / 2 - np.arctan2(b * np.sin(bend), a + b * np.cos(bend))
            q[split] = bend
            mirror = -q
            mirror[0] += np.pi
            return {"bend+": (q + np.pi) % (2*np.pi) - np.pi,
                    "bend-": (mirror + np.pi) % (2*np.pi) - np.pi}
    # Arbitrary unequal lengths need not admit a two-group posture at this radius.
    raise ValueError("No two-group reference at this radius. Supply custom starts.")


@dataclass(frozen=True)
class Config:
    lengths: tuple
    representation: str = "cos_sin"
    hidden: int = 32
    seed: int = 42
    n_train: int = 8000
    n_val: int = 1000
    n_test: int = 1000
    batch: int = 128
    epochs: int = 60
    train_steps: int = 30
    lr_z: float = 0.1
    lr_weights: float = 0.001

    def __post_init__(self):
        workspace(self.lengths)
        if self.representation not in ("angles", "cos_sin"):
            raise ValueError("Choose angles or cos_sin")
        if min(self.hidden, self.n_train, self.n_val, self.n_test, self.batch,
               self.epochs) < 1 or self.train_steps < 2:
            raise ValueError("Use positive sizes and at least two training steps")


class ArmNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        n, h = len(config.lengths), config.hidden
        self.layers = nn.Sequential(
            nn.Linear(n * (2 if config.representation == "cos_sin" else 1), h),
            pc.PCLayer(is_keep_energy_per_datapoint=True), nn.Tanh(),
            nn.Linear(h, h), pc.PCLayer(is_keep_energy_per_datapoint=True),
            nn.Tanh(), nn.Linear(h, 2),
        )
        self.pcs = [self.layers[1], self.layers[4]]

    def forward(self, q):
        if self.config.representation == "cos_sin":
            q = torch.cat([q.cos(), q.sin()], dim=-1)
        return self.layers(q)


def dataset(config):
    rng = np.random.default_rng(config.seed)
    splits = {}
    for name in ("train", "val", "test"):
        q = rng.uniform(-np.pi, np.pi, (getattr(config, "n_" + name), len(config.lengths)))
        tip = forward_kinematics(q, config.lengths)[..., -1, :]
        splits[name] = tuple(torch.tensor(x, dtype=torch.float32) for x in (q, tip))
    return splits


def output_energy(output, target):
    return 0.5 * (output - target).square().sum()


def predict(model, q):
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            return model(torch.as_tensor(q, dtype=torch.float32)).numpy()
    finally:
        model.train(training)


def rmse(model, split):
    q, xy = split
    return float(np.sqrt(np.mean(np.sum((predict(model, q) - xy.numpy())**2, axis=-1))))


def weights_only(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if not k.endswith("._x")}


def fit(config, splits):
    torch.manual_seed(config.seed)
    model = ArmNet(config)
    t = config.train_steps
    trainer = pc.PCTrainer(
        model, T=t, optimizer_x_fn=torch.optim.SGD,
        optimizer_x_kwargs={"lr": config.lr_z}, update_x_at=list(range(t - 1)),
        optimizer_p_fn=torch.optim.Adam, optimizer_p_kwargs={"lr": config.lr_weights},
        update_p_at="last", update_p_at_early_stop=False, plot_progress_at=[],
    )
    loader = DataLoader(TensorDataset(*splits["train"]), batch_size=config.batch,
                        shuffle=True, generator=torch.Generator().manual_seed(config.seed))
    history = {name: [rmse(model, splits[name])] for name in ("train", "val")}
    best_epoch, best = 0, weights_only(model)
    trace = None
    snapshots = {0: predict(model, splits["val"][0])}
    for epoch in range(1, config.epochs + 1):
        for i, (q, xy) in enumerate(loader):
            record = epoch == 1 and i == 0
            result = trainer.train_on_batch(q, output_energy, {"target": xy},
                                            is_return_results_every_t=record)
            if record:
                trace = result
        for name in history:
            history[name].append(rmse(model, splits[name]))
        if history["val"][-1] < history["val"][best_epoch]:
            best_epoch, best = epoch, weights_only(model)
        if epoch in (1, 3, 10, config.epochs):
            snapshots[epoch] = predict(model, splits["val"][0])
        if epoch % 10 == 0 or epoch == config.epochs:
            print(f"{epoch}: train {history['train'][-1]:.4f}, val {history['val'][-1]:.4f}")
    selected = ArmNet(config)
    selected.load_state_dict(best)
    return selected.eval(), history, best_epoch, trace, snapshots


def checkpoint_path(directory, config):
    key = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()[:16]
    return Path(directory) / f"arm_n{len(config.lengths)}_{config.representation}_{key}.pt"


def save_model(directory, model, best_epoch):
    path = checkpoint_path(directory, model.config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(dict(config=asdict(model.config), weights=weights_only(model),
                        best_epoch=best_epoch), f)
    return path


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = ArmNet(Config(**saved["config"]))
    model.load_state_dict(saved["weights"])
    return model.eval(), saved["best_epoch"]


def frozen_model(model):
    frozen = ArmNet(model.config)
    frozen.load_state_dict(weights_only(model))
    return frozen.requires_grad_(False)


def reach(model, targets, q_start, steps=2000, lr_q=0.05, lr_z=0.1, keep_latents=False):
    """Full resolution PC trace, including step 0 and the post-update endpoint."""
    if any(p.requires_grad for name, p in model.named_parameters() if not name.endswith("._x")):
        raise ValueError("Call frozen_model before reaching")
    if steps < 1 or not np.isfinite([lr_q, lr_z]).all() or min(lr_q, lr_z) <= 0:
        raise ValueError("Use positive steps and rates")
    target = torch.tensor(np.atleast_2d(targets), dtype=torch.float32)
    if target.ndim != 2 or target.shape[1] != 2 or len(target) == 0 or not target.isfinite().all():
        raise ValueError("Expected finite targets of shape (batch, 2)")
    n = len(model.config.lengths)
    start = np.broadcast_to(q_start, (len(target), n))
    q = nn.Parameter(torch.tensor(start, dtype=torch.float32))
    if not q.isfinite().all():
        raise ValueError("Expected finite starting angles")
    model.train()
    for layer in model.pcs:
        if keep_latents and (layer.get_x() is None or len(layer.get_x()) != len(q)):
            raise ValueError("Latent carry requires a preceding phase with the same batch")
        layer.set_is_sample_x(not keep_latents)
    model(q)
    z = [layer.get_x() for layer in model.pcs]
    optimizer = torch.optim.SGD([{"params": [q], "lr": lr_q}, {"params": z, "lr": lr_z}])
    rows = []
    for step in range(steps + 1):
        optimizer.zero_grad()
        relaxed = model(q)
        hidden = torch.cat([layer.energy_per_datapoint() for layer in model.pcs], dim=1)
        out = 0.5 * (relaxed - target).square().sum(dim=-1, keepdim=True)
        terms = torch.cat([hidden, out], dim=1)
        terms.sum().backward()
        grad = torch.stack([v.grad.norm(dim=1) for v in (q, *z)], dim=1)
        if not terms.isfinite().all() or not grad.isfinite().all():
            raise FloatingPointError(f"Nonfinite energy or gradient at step {step}")
        rows.append(tuple(v.detach().numpy().copy() for v in (q, relaxed, terms, grad)))
        if step < steps:
            optimizer.step()
    rec = {key: np.stack(values) for key, values in zip(
        ("q", "relaxed", "energy_terms", "gradient_norms"), zip(*rows))}
    rec["step"] = np.arange(steps + 1)
    rec["target"] = target.numpy()
    rec["joints"] = forward_kinematics(rec["q"], model.config.lengths)
    rec["physical"] = rec["joints"][..., -1, :]
    rec["direct"] = predict(model, rec["q"].reshape(-1, n)).reshape(rec["physical"].shape)
    rec["energy"] = rec["energy_terms"].sum(axis=-1)
    rec["error"] = np.linalg.norm(rec["physical"] - rec["target"], axis=-1)
    return rec


def reach_sequence(model, targets, q_start, keep_latents=False, **kwargs):
    phases = []
    for target in targets:
        rec = reach(model, target, q_start, keep_latents=bool(phases) and keep_latents, **kwargs)
        phases.append(rec)
        q_start = rec["q"][-1]
    return phases


def movement_metrics(rec, i=0, physical_tol=0.1, lateral_tol=0.05,
                     dominance=0.8, crossing_fraction=0.2, energy_tol=1e-6, grad_tol=1e-4):
    if (min(physical_tol, lateral_tol, energy_tol, grad_tol) <= 0
            or not 0 < crossing_fraction <= 0.5 or not 0.5 < dominance <= 1):
        raise ValueError("Invalid metric thresholds")
    error = rec["error"][:, i]
    tip = rec["physical"][:, i]
    steps = np.linalg.norm(np.diff(tip, axis=0), axis=1)
    x = (tip[1:, 0] + tip[:-1, 0]) / 2
    distance = steps.sum()
    left = steps[x < -lateral_tol].sum() / distance if distance else 0
    right = steps[x > lateral_tol].sum() / distance if distance else 0
    success = bool(error[-1] <= physical_tol)
    if not success:
        side = "failed"
    elif 1 - left - right >= dominance:
        side = "axis"
    elif left >= dominance:
        side = "left"
    elif right >= dominance:
        side = "right"
    elif min(left, right) >= crossing_fraction:
        side = "both"
    else:
        side = "mixed"
    hits = rec["step"][error <= physical_tol]
    energy = float(rec["energy"][-1, i])
    grad = float(np.linalg.norm(rec["gradient_norms"][-1, i]))
    # SGD records continuous, unwrapped q. Shortest-arc deltas would erase turns.
    dq = np.diff(rec["q"][:, i].astype(float), axis=0)
    return dict(success=success, lateral=side, left_fraction=float(left),
                right_fraction=float(right), cartesian_length=float(distance),
                angular_travel=float(np.abs(dq).sum()), joint_travel=np.abs(dq).sum(axis=0).tolist(),
                large_angular_step=bool(np.any(np.abs(dq) >= np.pi)),
                first_hit=int(hits[0]) if len(hits) else None, final_error=float(error[-1]),
                direct_error=float(np.linalg.norm(rec["direct"][-1, i] - rec["target"][i])),
                relaxed_error=float(np.linalg.norm(rec["relaxed"][-1, i] - rec["target"][i])),
                energy=energy, gradient=grad, converged=energy <= energy_tol and grad <= grad_tol)


def sequence_preference(metrics, began_at_first_target=False, axis_targets=True):
    legs = metrics[1:] if began_at_first_target else metrics
    labels = [m["lateral"] for m in legs]
    if not axis_targets:
        return "not_applicable"
    if not labels or "failed" in labels:
        return "incomplete"
    if len(set(labels)) == 1:
        return labels[0]
    if set(labels) == {"left", "right"} and all(a != b for a, b in zip(labels, labels[1:])):
        return "alternating"
    return "mixed"


def arm_axes(ax, lengths, title=""):
    inner, outer = workspace(lengths)
    for r in sorted({inner, outer} - {0.0}):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ls="--", color="gray"))
    span = outer * 1.15
    ax.set(xlim=(-span, span), ylim=(-span, span), aspect="equal", title=title)
    ax.grid(alpha=0.3)


def draw_arm(ax, joints, **kwargs):
    return ax.plot(*joints.T, "-o", lw=3, ms=5, **kwargs)


def plot_reach(rec, lengths, i=0, physical_tol=0.1):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    ax, angles, energy, error = axes
    arm_axes(ax, lengths, "Configuración y trayectoria")
    draw_arm(ax, rec["joints"][0, i], color="gray", alpha=0.5, label="inicio")
    draw_arm(ax, rec["joints"][-1, i], color="C0", label="final físico")
    ax.plot(*rec["physical"][:, i].T, alpha=0.55)
    for key, style in [("target", "rx"), ("direct", "C2s"), ("relaxed", "C1o")]:
        point = rec[key][i] if key == "target" else rec[key][-1, i]
        ax.plot(*point, style, label=key)
    ax.legend(fontsize=8)
    for j, q in enumerate(rec["q"][:, i].T, 1):
        angles.plot(rec["step"], q, label=f"θ{j}")
    angles.legend()
    angles.set(ylabel="rad", title="Ángulos libres")
    energy.semilogy(rec["step"], np.maximum(rec["energy"][:, i], 1e-16), "k", label="total")
    for j, label in enumerate(("z1", "z2", "salida")):
        energy.semilogy(rec["step"], np.maximum(rec["energy_terms"][:, i, j], 1e-16), label=label)
    energy.set(title="Energía PC")
    energy.legend()
    error.plot(rec["step"], rec["error"][:, i])
    error.axhline(physical_tol, ls="--", color="gray")
    error.set(title="Error físico")
    for panel in axes[1:]:
        panel.set(xlabel="iteración")
        panel.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def save_gif(phases, lengths, path, i=0, frames_per_phase=70, fps=20):
    """Geometry, physical error, and energy as in Tomás's sequence GIF."""
    fig, (ax, err, energy) = plt.subplots(1, 3, figsize=(13, 4))
    arm_axes(ax, lengths)
    for rec in phases:
        ax.plot(*rec["target"][i], "x", color="lightgray")
    arm, = draw_arm(ax, np.empty((0, 2)), color="C0")
    trail, = ax.plot([], [], color="C0", alpha=0.5)
    goal, = ax.plot([], [], "rx")
    relaxed, = ax.plot([], [], "C1o", label="relajada")
    direct, = ax.plot([], [], "C2s", label="directa")
    ax.legend()
    cursor = []
    frames, offsets = [], []
    offset = 0
    for p, rec in enumerate(phases):
        offsets.append(offset)
        frames.extend((p, int(k)) for k in np.unique(np.linspace(
            0, len(rec["step"]) - 1, max(2, frames_per_phase), dtype=int)))
        for panel, values in [(err, rec["error"]), (energy, rec["energy"])]:
            panel.semilogy(offset + rec["step"], np.maximum(values[:, i], 1e-16))
            panel.axvline(offset, color="gray", ls="--")
        offset += rec["step"][-1]
    for panel, title in [(err, "Error físico"), (energy, "Energía PC")]:
        panel.set(title=title, xlabel="iteración acumulada")
        panel.grid(alpha=0.3)
        cursor.append(panel.axvline(0, color="black"))
    fig.tight_layout()

    def update(frame):
        p, k = frame
        rec = phases[p]
        arm.set_data(*rec["joints"][k, i].T)
        trail.set_data(*rec["physical"][:k+1, i].T)
        for artist, point in [(goal, rec["target"][i]), (relaxed, rec["relaxed"][k, i]),
                              (direct, rec["direct"][k, i])]:
            artist.set_data([point[0]], [point[1]])
        t = offsets[p] + k
        for line in cursor:
            line.set_xdata([t, t])
        ax.set_title(f"Objetivo {p+1} · iteración {k}")

    try:
        FuncAnimation(fig, update, frames=frames).save(path, writer=PillowWriter(fps=fps), dpi=70)
    finally:
        plt.close(fig)
    return path


def axis_targets(lengths, radius=1.0):
    inner, outer = workspace(lengths)
    if len(lengths) == 1:
        radius = outer
    if not inner <= radius <= outer or radius <= 0:
        raise ValueError("Choose a positive reachable radius")
    return [(0, radius), (0, -radius)] * 2


def check_targets(targets, lengths):
    inner, outer = workspace(lengths)
    targets = np.asarray(targets, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 2 or not len(targets) or not np.isfinite(targets).all():
        raise ValueError("Expected at least one finite Cartesian target")
    r = np.linalg.norm(targets, axis=-1)
    if np.any((r < inner - 1e-8) | (r > outer + 1e-8)):
        warnings.warn("Some targets are physically unreachable", stacklevel=2)
    return targets
