"""Gráficos de una corrida (backend Agg: no requiere ventana)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Paleta categórica de referencia (orden fijo): el color sigue al modelo, no al ranking.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#8a8a85"   # oráculo / referencias
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _colors(config):
    colors = {name: SERIES[i % len(SERIES)] for i, name in enumerate(config.models)}
    colors["oracle_pid"] = NEUTRAL
    return colors


def save_plots(output, results, config):
    output = Path(output)
    colors = _colors(config)
    _errors(output, results, colors, config)
    _learning_curves(output, config, colors)
    _cdf(output, config, colors)


def _errors(output, results, colors, config):
    """Tres paneles (misma unidad, mm): error de etapa A, B cinemático y B físico.

    El panel físico usa la mediana: ~10 % de los objetivos no se alcanzan desde el reposo
    ni con la postura verdadera (oráculo), y esos casos dominan la media."""
    panels = [("Etapa A: predicción de posición (media)", ("stage_a", "mean")),
              ("Etapa B: alcance cinemático (media)", ("stage_b", "kinematic", "mean")),
              ("Etapa B: alcance físico con PID (mediana)", ("stage_b", "physical", "median"))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (title, path) in zip(axes, panels):
        names, values = [], []
        for name, node in results.items():
            for key in path:
                node = node.get(key) if isinstance(node, dict) else None
            if node is not None:
                names.append(name)
                values.append(1000 * node)
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        if not names:
            ax.text(0.5, 0.5, "sin datos", ha="center", va="center", color=MUTED,
                    transform=ax.transAxes)
            continue
        bars = ax.bar(range(len(names)), values, width=0.6,
                      color=[colors.get(n, NEUTRAL) for n in names], edgecolor="white",
                      linewidth=2)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, color=INK, padding=2)
        ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
        ax.set_ylabel("error (mm)", fontsize=9, color=MUTED)
        if path[0] == "stage_b":
            ax.axhline(1000 * config.success_tol, color=MUTED, linestyle="--", linewidth=1)
            ax.text(ax.get_xlim()[1], 1000 * config.success_tol, " tolerancia", va="bottom",
                    ha="right", fontsize=8, color=MUTED)
    fig.suptitle("Error de posición de la mano en mm, menor es mejor (test, posturas nunca vistas)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(output / "errors.png", dpi=150)
    plt.close(fig)


def _learning_curves(output, config, colors):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    _style(ax)
    plotted = False
    for name in config.models:
        path = output / f"history_{name.replace(':', '_').replace('.', '_')}.json"
        history = json.loads(path.read_text()) if path.exists() else []
        rows = [r for r in history if "validation_mse" in r]
        if not rows:
            continue
        epochs = [r["epoch"] for r in rows]
        values = [r["validation_mse"] for r in rows]
        ax.plot(epochs, values, color=colors[name], linewidth=2, label=name)
        ax.annotate(name, (epochs[-1], values[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="center")
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_yscale("log")
    ax.set_xlabel("época", fontsize=9, color=MUTED)
    ax.set_ylabel("MSE de validación (posición normalizada)", fontsize=9, color=MUTED)
    ax.set_title("Curvas de aprendizaje (etapa A)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)


def _cdf(output, config, colors):
    """Fracción de objetivos alcanzados con error ≤ d, para cada d (curva más arriba = mejor)."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    _style(ax)
    plotted = False
    for name in config.models:
        path = output / f"stage_b_{name.replace(':', '_').replace('.', '_')}.npz"
        if not path.exists():
            continue
        errors = np.sort(np.load(path)["kinematic_error"]) * 1000
        ax.step(errors, np.arange(1, len(errors) + 1) / len(errors), where="post",
                color=colors[name], linewidth=2, label=name)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.axvline(1000 * config.success_tol, color=MUTED, linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("error cinemático de alcance (mm, escala log)", fontsize=9, color=MUTED)
    ax.set_ylabel("fracción de objetivos", fontsize=9, color=MUTED)
    ax.set_title("Etapa B: distribución del error de alcance", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "stage_b_cdf.png", dpi=150)
    plt.close(fig)
