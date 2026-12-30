"""Figures for notebooks. q for one target has shape (frames, n_joints)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .arm import joint_positions, tip, workspace


def arm_axes(ax, lengths, title=""):
    """Equal-aspect axes with the workspace boundary drawn dashed."""
    inner, outer = workspace(lengths)
    for radius in {inner, outer} - {0.0}:
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, ls="--", color="gray"))
    span = 1.15 * outer
    ax.set(xlim=(-span, span), ylim=(-span, span), aspect="equal", title=title, xlabel="x (cm)", ylabel="y (cm)")
    ax.grid(alpha=0.3)


def draw_arm(ax, q, lengths, **kwargs):
    return ax.plot(*joint_positions(q, lengths).T, "-o", lw=3, ms=5, **kwargs)


def plot_reach(q, steps, lengths, target, tolerance=0.1):
    """Start and final posture with the tip's path, and the tip error over the steps."""
    fig, (ax, err) = plt.subplots(1, 2, figsize=(10, 4.5))
    arm_axes(ax, lengths, "Reach")
    draw_arm(ax, q[0], lengths, color="gray", alpha=0.5, label="start")
    draw_arm(ax, q[-1], lengths, color="C0", label="final")
    ax.plot(*tip(q, lengths).T, color="C0", alpha=0.4)
    ax.plot(*target, "rx", ms=10, mew=2, label="target")
    ax.legend(fontsize=8)
    err.semilogy(steps, np.linalg.norm(tip(q, lengths) - target, axis=-1))
    err.axhline(tolerance, ls="--", color="gray")
    err.set(title="Tip error", xlabel="step", ylabel="cm")
    err.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def animate_reach(q, steps, lengths, target, path, fps=20):
    """GIF of the arm moving towards the target."""
    fig, ax = plt.subplots(figsize=(5, 5))
    arm_axes(ax, lengths)
    ax.plot(*target, "rx", ms=10, mew=2)
    arm, = draw_arm(ax, q[0], lengths, color="C0")
    trail, = ax.plot([], [], color="C0", alpha=0.4)
    tips = tip(q, lengths)

    def update(k):
        arm.set_data(*joint_positions(q[k], lengths).T)
        trail.set_data(*tips[:k + 1].T)
        ax.set_title(f"step {steps[k]}")

    try:
        FuncAnimation(fig, update, frames=len(q)).save(path, writer=PillowWriter(fps=fps), dpi=70)
    finally:
        plt.close(fig)
    return path


LABELS = {"val_rmse": "validation RMSE (cm)", "train_rmse": "training RMSE (cm)",
          "val_free_energy": "validation free energy", "reach": "tip error (cm)", "reach_energy": "energy"}


def learning_curves(ax, histories, key="val_rmse"):
    """A value per epoch (a key of the fit() history); histories maps a label to a history."""
    for label, history in histories.items():
        if history and key in history[0]:
            ax.semilogy([row["epoch"] for row in history], [row[key] for row in history], label=label)
    ax.set(xlabel="epoch", ylabel=LABELS.get(key, key))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def reach_curves(ax, saved, key="reach", stat=np.median):
    """A statistic over the targets of the reach errors (key "reach") or energies ("reach_energy")
    at every saved step; saved maps a label to a run's errors.npz."""
    for label, run in saved.items():
        steps = run["steps"] if "steps" in run.files else run["record"]
        if key in run.files:
            ax.semilogy(steps, stat(run[key], axis=1), label=label)
    ax.set(xlabel="reach step", ylabel=f"{stat.__name__} {LABELS.get(key, key)}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def success_curves(ax, results, by="model", metric="reach.success"):
    """A reach metric at each recorded step: mean over seeds, shaded from min to max."""
    columns = [c for c in results.columns if c.startswith(metric + "@")]
    x = range(len(columns))
    for label, group in results.groupby(by, dropna=False):  # NaN: sweep keys of other models
        label = " ".join(map(str, label)) if isinstance(label, tuple) else str(label)
        ax.plot(x, group[columns].mean(), "-o", label=label)
        ax.fill_between(x, group[columns].min(), group[columns].max(), alpha=0.2)
    ax.set(xticks=x, xticklabels=[c.split("@")[1] for c in columns], xlabel="reach steps", ylabel=metric)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
