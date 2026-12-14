"""Ejecución del benchmark: datos → (por modelo) etapa A → etapa B → métricas y gráficos."""

import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import torch

from .arm import ARM4, MimoArm
from .data import generate_dataset, save_dataset
from .models import load_model_class

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    seed: int = 0
    models: list = field(default_factory=lambda: ["pc", "backprop", "nearest", "random"])
    params: dict = field(default_factory=dict)   # {"pc": {"hidden": 128}, ...}
    joints: list = field(default_factory=lambda: list(ARM4))
    n_train: int = 4000
    n_validation: int = 500
    n_test: int = 500
    sampling: str = "uniform_free"               # o "uniform", "babbling"
    hold_steps: int = 10
    n_targets: int = 200                         # objetivos de la etapa B (del test)
    n_physical: int = 30                         # cuántos se verifican con física
    pd_steps: int = 300
    success_tol: float = 0.02                    # metros
    threads: int = 4

    def validate(self):
        if len(set(self.models)) != len(self.models) or not self.models:
            raise ValueError("models debe ser una lista no vacía y sin repetidos")
        for name in ["n_train", "n_validation", "n_test", "hold_steps", "pd_steps", "threads"]:
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} debe ser entero positivo")
        if not 0 < self.n_targets <= self.n_test:
            raise ValueError("n_targets debe estar en (0, n_test]")
        if not 0 <= self.n_physical <= self.n_targets:
            raise ValueError("n_physical debe estar en [0, n_targets]")
        if self.success_tol <= 0:
            raise ValueError("success_tol debe ser positivo")
        unknown = set(self.params) - set(self.models)
        if unknown:
            raise ValueError(f"--param para modelos no seleccionados: {sorted(unknown)}")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def provenance():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    files = sorted((ROOT / "mimo_bench").rglob("*.py"))
    return {"python": platform.python_version(), "numpy": np.__version__,
            "torch": str(torch.__version__), "mujoco": mujoco.__version__,
            "cpu": platform.processor() or platform.machine(),
            "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--short"),
            "pc_commit": git("-C", "third_party/PredictiveCoding", "rev-parse", "HEAD"),
            "mimo_commit": git("-C", "third_party/MIMo", "rev-parse", "HEAD"),
            "mimo_status": git("-C", "third_party/MIMo", "status", "--short"),
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in files}}


def distance_stats(errors, tol=None):
    """Resumen de distancias euclídeas (metros)."""
    errors = np.asarray(errors)
    out = {"mean": float(errors.mean()), "median": float(np.median(errors)),
           "p90": float(np.quantile(errors, 0.9)), "max": float(errors.max())}
    if tol is not None:
        out["success_rate"] = float((errors <= tol).mean())
    return out


def evaluate_model(name, model_cls, params, arm, data, config, log):
    """Entrena y evalúa un modelo. Devuelve (métricas, historia, arrays de la etapa B)."""
    model = model_cls(arm.n_joints, 3, config.seed, **params)
    norm_x = arm.normalize
    norm_y = data.normalize_positions
    t0 = time.perf_counter()
    history = model.fit(norm_x(data.train.angles), norm_y(data.train.positions),
                        norm_x(data.validation.angles), norm_y(data.validation.positions))
    fit_seconds = time.perf_counter() - t0

    # --- Etapa A: precisión del modelo directo en posturas nunca vistas (test) ---
    predicted = data.denormalize_positions(model.predict(norm_x(data.test.angles)))
    stage_a = distance_stats(np.linalg.norm(predicted - data.test.positions, axis=1))
    spread = np.linalg.norm(data.test.positions - data.test.positions.mean(0), axis=1).mean()
    stage_a["relative_to_spread"] = stage_a["mean"] / float(spread)
    metrics = {"fit_seconds": fit_seconds, "stage_a": stage_a}
    log(f"  [{name}] A: error medio {1000 * stage_a['mean']:.1f} mm ({fit_seconds:.1f} s)")

    if not model.supports_inference:
        return metrics, history, {}

    # --- Etapa B: inferir ángulos para alcanzar objetivos nunca vistos ---
    targets = data.test.positions[:config.n_targets]
    x_init = np.repeat(norm_x(arm.rest_angles)[None], len(targets), axis=0)
    t0 = time.perf_counter()
    unit = np.asarray(model.infer(norm_y(targets), x_init), dtype=float)
    infer_seconds = time.perf_counter() - t0
    if unit.shape != x_init.shape or not np.isfinite(unit).all():
        raise RuntimeError(f"{name}.infer devolvió forma {unit.shape} o valores no finitos")
    clipped = np.abs(unit) > 1
    angles = arm.denormalize(np.clip(unit, -1, 1))
    believed = data.denormalize_positions(model.predict(arm.normalize(angles)))
    achieved = arm.forward(angles)
    kinematic = np.linalg.norm(achieved - targets, axis=1)
    stage_b = {"infer_seconds": infer_seconds,
               "clipped_fraction": float(clipped.any(axis=1).mean()),
               "believed": distance_stats(np.linalg.norm(believed - targets, axis=1)),
               "kinematic": distance_stats(kinematic, config.success_tol)}
    arrays = {"targets": targets, "angles": angles, "believed": believed, "achieved": achieved,
              "kinematic_error": kinematic}
    if config.n_physical:
        physical = np.array([arm.reach(a, config.pd_steps)[1] for a in angles[:config.n_physical]])
        arrays["physical_achieved"] = physical
        arrays["physical_error"] = np.linalg.norm(physical - targets[:config.n_physical], axis=1)
        stage_b["physical"] = distance_stats(arrays["physical_error"], config.success_tol)
    metrics["stage_b"] = stage_b
    log(f"  [{name}] B: error cinemático medio {1000 * stage_b['kinematic']['mean']:.1f} mm, "
        f"éxito {100 * stage_b['kinematic']['success_rate']:.0f}% "
        f"(tol {1000 * config.success_tol:.0f} mm)")
    return metrics, history, arrays


def run(config, output, log=print):
    """Corre una semilla completa en `output` (debe estar vacío o no existir)."""
    config.validate()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} no está vacío; elegí otro directorio para no pisar resultados")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    classes = {spec: load_model_class(spec) for spec in config.models}  # falla antes de simular

    write_json(output / "config.json", asdict(config))
    write_json(output / "environment.json", provenance())
    arm = MimoArm(config.joints, seed=config.seed)
    try:
        t0 = time.perf_counter()
        data = generate_dataset(arm, (config.n_train, config.n_validation, config.n_test),
                                config.seed, config.sampling, config.hold_steps)
        log(f"seed {config.seed}: dataset {config.sampling} generado en "
            f"{time.perf_counter() - t0:.1f} s")
        save_dataset(output / "dataset.npz", data, config.joints)

        results = {}
        if config.n_physical:
            # Oráculo: el controlador PID llevado a la postura VERDADERA de cada objetivo.
            # Mide el error que agrega el control físico, independiente de cualquier red.
            true_angles = data.test.angles[:config.n_physical]
            reached = np.array([arm.reach(a, config.pd_steps)[1] for a in true_angles])
            errors = np.linalg.norm(reached - data.test.positions[:config.n_physical], axis=1)
            results["oracle_pid"] = {"stage_b": {"physical": distance_stats(errors, config.success_tol)}}
            log(f"  [oracle_pid] B físico: error medio {1000 * errors.mean():.1f} mm")
        for spec, cls in classes.items():
            metrics, history, arrays = evaluate_model(
                spec, cls, config.params.get(spec, {}), arm, data, config, log)
            results[spec] = metrics
            safe = spec.replace(":", "_").replace(".", "_")
            write_json(output / f"history_{safe}.json", history)
            if arrays:
                np.savez_compressed(output / f"stage_b_{safe}.npz", **arrays)
            write_json(output / "metrics.json", results)
    finally:
        arm.close()
    from .plots import save_plots
    save_plots(output, results, config)
    return results


def aggregate(per_seed):
    """Media y desvío entre semillas de cada métrica numérica."""
    def walk(items):
        first = items[0]
        if isinstance(first, dict):
            return {k: walk([it[k] for it in items]) for k in first if all(k in it for it in items)}
        values = np.asarray(items, dtype=float)
        return {"mean": float(values.mean()), "std": float(values.std()), "n": len(values)}
    return walk(per_seed)


def summary_table(agg, config):
    """Tabla Markdown con las métricas principales (mm; media ± desvío entre semillas)."""
    def cell(node, scale=1000, fmt="{:.1f}"):
        if node is None:
            return "—"
        text = fmt.format(scale * node["mean"])
        return text + (f" ± {fmt.format(scale * node['std'])}" if node["n"] > 1 else "")

    def get(d, *path):
        for key in path:
            if not isinstance(d, dict) or key not in d:
                return None
            d = d[key]
        return d

    tol = f"{1000 * config.success_tol:.0f} mm"
    lines = ["| modelo | A: error medio (mm) | B cinemático: media (mm) | B cinemático: mediana (mm) | "
             f"B cinemático: éxito ≤{tol} (%) | B físico: mediana (mm) | B físico: éxito (%) |",
             "|---|---|---|---|---|---|---|"]
    for name, node in agg.items():
        lines.append("| " + " | ".join([
            name, cell(get(node, "stage_a", "mean")),
            cell(get(node, "stage_b", "kinematic", "mean")),
            cell(get(node, "stage_b", "kinematic", "median")),
            cell(get(node, "stage_b", "kinematic", "success_rate"), 100, "{:.0f}"),
            cell(get(node, "stage_b", "physical", "median")),
            cell(get(node, "stage_b", "physical", "success_rate"), 100, "{:.0f}")]) + " |")
    return "\n".join(lines) + "\n"


def run_seeds(config, seeds, output, log=print):
    """Corre varias semillas en `output/seed_<s>` y escribe el agregado."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} no está vacío; elegí otro directorio para no pisar resultados")
    per_seed = {}
    for seed in seeds:
        cfg = Config(**{**asdict(config), "seed": seed})
        per_seed[seed] = run(cfg, output / f"seed_{seed}", log)
    agg = {name: aggregate([per_seed[s][name] for s in seeds]) for name in per_seed[seeds[0]]}
    write_json(output / "aggregate.json", {"seeds": list(seeds), "metrics": agg})
    table = summary_table(agg, config)
    (output / "summary.md").write_text(f"Semillas: {list(seeds)}\n\n{table}")
    log("\n" + table)
    return agg
