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


def learning_curves(ax, histories):
    """Validation RMSE per epoch; histories maps a label to a model's fit() history."""
    for label, history in histories.items():
        ax.semilogy([row["epoch"] for row in history], [row["val_rmse"] for row in history], label=label)
    ax.set(xlabel="epoch", ylabel="validation RMSE (cm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def success_curves(ax, results, by="model", metric="reach.success"):
    """A reach metric at each recorded step: mean over seeds, shaded from min to max."""
    columns = [c for c in results.columns if c.startswith(metric + "@")]
    x = range(len(columns))
    for label, group in results.groupby(by):
        label = " ".join(map(str, label)) if isinstance(label, tuple) else str(label)
        ax.plot(x, group[columns].mean(), "-o", label=label)
        ax.fill_between(x, group[columns].min(), group[columns].max(), alpha=0.2)
    ax.set(xticks=x, xticklabels=[c.split("@")[1] for c in columns], xlabel="reach steps", ylabel=metric)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
