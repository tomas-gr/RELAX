"""Figures for docs/informe_resultados.md, from runs/sweep_n2, runs/stage2_n2 and runs/sweep_n3."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("runs")
OUT = Path("docs/figures")
TOL = 0.1
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, MUTED = "#0b0b0b", "#52514e"
STYLE = {  # model -> (color, linestyle)
    "pc32": (BLUE, ":"), "pc128": (BLUE, "--"), "pc512": (BLUE, "-"),
    "mlp128": (ORANGE, "--"), "mlp512": (ORANGE, "-"),
    "exact": (AQUA, "-"), "nearest": (GRAY, "-"),
}
LIMITS = "[[-1.5708, 1.5708], [0.1, 3.0416]]"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.8, "lines.linewidth": 2, "font.size": 10,
    "legend.frameon": False, "figure.dpi": 130,
})


def save(fig, name):
    fig.tight_layout(rect=(0, 0.07 if fig.legends else 0, 1, 1))
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def curves(folder, runs):
    """Median reach error and success over the targets, per step, averaged over runs."""
    med, suc = [], []
    for run in runs:
        z = np.load(RUNS / folder / run / "errors.npz")
        steps = z["steps"]
        med.append(np.median(z["reach"], axis=1))
        suc.append(np.mean(z["reach"] <= TOL, axis=1))
    return steps, np.mean(med, axis=0), np.mean(suc, axis=0)


def learning(ax, epochs, val, color, ls, label):
    """Each epoch faint, the best so far (the weights keep_best keeps) solid."""
    ax.plot(epochs[1:], val[1:], color=color, linewidth=0.8, alpha=0.35)
    ax.plot(epochs[1:], np.minimum.accumulate(val[1:]), color=color, linestyle=ls, label=label)


def history(folder, trained, key="val_rmse"):
    h = json.load(open(RUNS / folder / "trained" / trained / "history.json"))
    return [r["epoch"] for r in h], [r[key] for r in h]


# Stage 1: best forward and reach per width
s1 = pd.read_csv(RUNS / "sweep_n2/results.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for model, color in [("pc", BLUE), ("mlp", ORANGE)]:
    d = s1[s1.model == model].groupby(f"models.{model}.hidden")
    for ax, col in zip(axes, ["forward.rmse", "reach.median_error@10000"]):
        best = d[col].min()
        ax.plot(best.index, best.values, color=color, marker="o", markersize=6, label=model.upper())
for ax, title in zip(axes, ["Modelo directo: mejor RMSE de test", "Alcance: mejor mediana del error a 10000 pasos"]):
    ax.set(xscale="log", yscale="log", xlabel="neuronas por capa oculta", ylabel="cm", title=title)
    ax.set_xticks([16, 32, 64, 128, 256, 512], [16, 32, 64, 128, 256, 512])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.title.set_size(10)
axes[0].set_yticks([0.07, 0.1, 0.15, 0.2, 0.3], ["0.07", "0.1", "0.15", "0.2", "0.3"])
axes[1].axhline(TOL, color=MUTED, linewidth=1, linestyle=":")
axes[1].text(16, TOL * 1.15, "tolerancia 0.1 cm", color=MUTED, fontsize=8)
axes[0].legend()
save(fig, "s1_ancho.png")

# Stage 2: reach curves of the best settings, uniform_space data, limited arm
s2 = pd.read_csv(RUNS / "stage2_n2/results.csv")
s2["lim"] = np.where(s2["arm.limits"].astype(str) == "none", "libre", "limitado")
s2["q"] = s2.filter(like="reach_lr_q").bfill(axis=1).iloc[:, 0]
s2["z"] = s2.filter(like="reach_lr_z").bfill(axis=1).iloc[:, 0]
best = s2[s2.q.isna() | ((s2.q == 1.0) & (s2.z == 1.0))]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
variant = best[(best["data.sampler"] == "uniform_space") & (best.lim == "limitado")]
for model in STYLE:
    steps, med, suc = curves("stage2_n2", variant[variant.model == model].run)
    color, ls = STYLE[model]
    axes[0].plot(steps[1:], med[1:], color=color, linestyle=ls, label=model)
    axes[1].plot(steps[1:], 100 * suc[1:], color=color, linestyle=ls, label=model)
axes[0].set(xscale="log", yscale="log", xlabel="pasos de inferencia", ylabel="cm",
            title="Mediana del error a la meta")
axes[0].axhline(TOL, color=MUTED, linewidth=1, linestyle=":")
axes[1].set(xscale="log", xlabel="pasos de inferencia", ylabel="%", ylim=(0, 102),
            title="Metas alcanzadas (error ≤ 0.1 cm)")
for ax in axes:
    ax.title.set_size(10)
fig.legend(*axes[0].get_legend_handles_labels(), ncol=7, fontsize=8, loc="lower center")
save(fig, "s2_alcance.png")

# Stage 2: the PC reach settings (median over all variants and seeds)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
pcs = s2[s2.model.str.startswith("pc")]
for ax, model in zip(axes, ["pc32", "pc128", "pc512"]):
    for (qv, zv), color, ls in [((1.0, 1.0), BLUE, "-"), ((1.5, 1.0), BLUE, ":"),
                                ((1.0, 1.5), ORANGE, "-"), ((1.5, 1.5), ORANGE, ":")]:
        runs = pcs[(pcs.model == model) & (pcs.q == qv) & (pcs.z == zv)].run
        steps, med, _ = curves("stage2_n2", runs)
        ax.plot(steps[1:], med[1:], color=color, linestyle=ls, label=f"q {qv}, z {zv}")
    ax.set(xscale="log", yscale="log", xlabel="pasos", title=model)
    ax.axhline(TOL, color=MUTED, linewidth=1, linestyle=":")
axes[0].set_ylabel("mediana del error (cm)")
axes[0].legend(fontsize=8)
save(fig, "s2_pasos_pc.png")

# Stage 2: variants (dot plot, one dot per seed-average, bars = seed range)
fig, ax = plt.subplots(figsize=(8, 4))
models = ["mlp512", "mlp128", "pc128", "pc32", "pc512", "nearest"]
variants = [("uniform", "libre"), ("uniform", "limitado"), ("uniform_space", "libre"), ("uniform_space", "limitado")]
marks = [(GRAY, "o"), (GRAY, "s"), (BLUE, "o"), (BLUE, "s")]
for i, model in enumerate(models):
    for j, ((sampler, lim), (color, marker)) in enumerate(zip(variants, marks)):
        v = best[(best.model == model) & (best["data.sampler"] == sampler) & (best.lim == lim)]["reach.median_error@30000"]
        y = i + (j - 1.5) * 0.16
        ax.plot([v.min(), v.max()], [y, y], color=color, linewidth=1)
        ax.plot(v.mean(), y, marker=marker, color=color, markersize=7, linestyle="none",
                label=f"{sampler} / {lim}" if i == 0 else None)
ax.set_yticks(range(len(models)), models)
ax.invert_yaxis()
ax.set(xscale="log", xlabel="mediana del error a 30000 pasos (cm), media y rango de 3 semillas",
       title="Datos (uniform / uniform_space) y límites articulares (libre / limitado)")
ax.title.set_size(10)
ax.axvline(TOL, color=MUTED, linewidth=1, linestyle=":")
ax.legend(fontsize=8, loc="upper right")
save(fig, "s2_variantes.png")

# Stage 2: learning curves (seed 0, uniform_space, limited)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for model in ["pc32", "pc128", "pc512", "mlp128", "mlp512"]:
    trained = variant[(variant.model == model) & (variant.seed == 0)].trained.iloc[0]
    epochs, val = history("stage2_n2", trained)
    color, ls = STYLE[model]
    learning(ax, epochs, val, color, ls, model)
ax.set(yscale="log", xlabel="época", ylabel="RMSE de validación (cm)",
       title="RMSE de validación por época (tenue) y mejor hasta el momento")
ax.title.set_size(10)
ax.legend(ncol=2, fontsize=8)
save(fig, "s2_aprendizaje.png")

# 3 joints: best run of each kind, reach curves and learning curves
s3 = pd.read_csv(RUNS / "sweep_n3/results.csv")
s3["kind"] = np.where(s3.model == "pc", "pc" + s3["models.pc.hidden"].fillna(0).astype(int).astype(str),
                      np.where(s3.model == "mlp", "mlp" + s3["models.mlp.hidden"].fillna(0).astype(int).astype(str), s3.model))
top = s3.sort_values("reach.median_error@30000").groupby("kind").head(1).set_index("kind")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for kind in ["pc32", "pc128", "pc512", "mlp128", "mlp512", "exact", "nearest"]:
    color, ls = STYLE[kind]
    steps, med, _ = curves("sweep_n3", [top.loc[kind, "run"]])
    axes[0].plot(steps[1:], med[1:], color=color, linestyle=ls, label=kind)
    if kind not in ("exact", "nearest"):
        epochs, val = history("sweep_n3", top.loc[kind, "trained"])
        learning(axes[1], epochs, val, color, ls, kind)
axes[0].set(xscale="log", yscale="log", xlabel="pasos de inferencia", ylabel="cm",
            title="Alcance: mediana del error a la meta")
axes[0].axhline(TOL, color=MUTED, linewidth=1, linestyle=":")
axes[1].set(yscale="log", xlabel="época", ylabel="cm", title="RMSE de validación (tenue) y mejor hasta el momento")
for ax in axes:
    ax.title.set_size(10)
fig.legend(*axes[0].get_legend_handles_labels(), ncol=7, fontsize=8, loc="lower center")
save(fig, "n3_alcance_aprendizaje.png")
