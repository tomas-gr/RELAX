"""Run a benchmark described by a TOML config (see configs/ and docs/benchmark.md).

Output, in runs/<name>/ unless another folder is given:
    config.json, environment.json      the config and the software versions
    <run_id>/config.json               what defines the run (arm, data, reach, model, seed)
    <run_id>/history.json              one row per training epoch
    <run_id>/errors.npz                test errors and free energies; reach errors and energies per step
    <run_id>/run.json                  timings; written last, so it marks a finished run
    trained/<train_id>/                a trained model (model.pt, history.json), shared by the runs
                                       that differ only in the reach task or the reach_* parameters
    results.csv                        one row per run: sweep values, metrics, goals
Finished runs are skipped when the benchmark is run again, so it can be interrupted and resumed.
With jobs > 1, runs go to parallel processes, grouped so that each trained model has one owner.
Metrics and goals are computed from errors.npz, so changing them never requires new runs.
"""
import copy
import csv
import itertools
import json
import multiprocessing
import platform
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .arm import lengths_from, limits_from, tip
from .data import make_dataset, make_reach_problem
from .metrics import compute, failed_goals
from .models import build

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout.strip()


def environment():
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "command": sys.argv,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": git("status", "--short").splitlines(),
        "predictive_coding_commit": git("rev-parse", "HEAD", cwd=ROOT / "third_party/PredictiveCoding"),
    }


def expand_sweep(cfg):
    """[(values, config)] for every combination of the [sweep] lists; values maps key -> value."""
    sweep = cfg.get("sweep", {})
    base = {key: value for key, value in cfg.items() if key != "sweep"}
    points = []
    for combination in itertools.product(*sweep.values()):
        point = copy.deepcopy(base)
        for key, value in zip(sweep, combination):
            *parents, last = key.split(".")
            table = point
            for parent in parents:
                table = table[parent]
            table[last] = value
        points.append((dict(zip(sweep, combination)), point))
    return points


def values_for(values, model):
    """The sweep values that affect `model` (sweeps of other models' parameters don't)."""
    return {key: value for key, value in values.items()
            if not (key.startswith("models.") and key.split(".")[1] != model)}


def label(value):
    """A sweep value in a folder name: lists (like joint limits) as numbers joined by "_"."""
    return "_".join(f"{x:g}" for x in np.ravel(value)) if isinstance(value, list) else str(value)


def run_id(values, model, seed):
    parts = [f"{key.split('.')[-1]}{label(value)}" for key, value in values_for(values, model).items()]
    return "_".join(parts + [f"seed{seed}", model])


def reach_only(key):
    """Whether a config key only affects reaching: the [reach] table and the models' reach_* parameters."""
    return key.startswith("reach.") or key.split(".")[-1].startswith("reach_")


def training_config(run_cfg):
    model = {key: value for key, value in run_cfg["model"].items() if not reach_only(key)}
    return {"arm": run_cfg["arm"], "data": run_cfg["data"], "model": model, "seed": run_cfg["seed"]}


def same(saved, cfg):
    return saved == json.loads(json.dumps(cfg))


def train(model, run_cfg, data, trained):
    """Fit the model, or load it from `trained` if the same training was done before.

    Returns the history and the training time. model.pt is written last and marks a finished
    training; models without weights to save (nearest, exact) are simply fitted every time.
    """
    cfg = training_config(run_cfg)
    if (trained / "model.pt").exists():
        if not same(read_json(trained / "config.json"), cfg):
            raise ValueError(f"{trained} holds a different training; change `name` or delete the folder")
        model.load(trained / "model.pt")
        return read_json(trained / "history.json"), read_json(trained / "fit.json")["fit_seconds"]
    start = time.perf_counter()
    history = model.fit(data["train"], data["val"])
    fit_seconds = time.perf_counter() - start
    trained.mkdir(parents=True, exist_ok=True)
    write_json(trained / "config.json", cfg)
    write_json(trained / "history.json", history)
    write_json(trained / "fit.json", {"fit_seconds": fit_seconds})
    model.save(trained / "model.pt")
    return history, fit_seconds


def reach_steps(reach_cfg):
    """The recorded steps, plus every `curve_every` steps if set (for reach curves)."""
    record, every = reach_cfg["record"], reach_cfg.get("curve_every")
    return sorted(set(record) | (set(range(0, max(record) + 1, every)) if every else set()))


def run_one(run_cfg, folder, trained):
    """Train (or load), test and reach with one model; save the raw results in folder."""
    lengths, limits = lengths_from(run_cfg["arm"]), limits_from(run_cfg["arm"])
    seed = run_cfg["seed"]
    data = make_dataset(run_cfg["data"], lengths, seed, limits)
    targets, q0 = make_reach_problem(run_cfg["reach"], lengths, seed + 1, limits)
    record, steps = sorted(set(run_cfg["reach"]["record"])), reach_steps(run_cfg["reach"])
    model = build(run_cfg["model"], lengths, seed, limits)

    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", run_cfg)
    history, fit_seconds = train(model, run_cfg, data, trained)
    q_test, tip_test = data["test"]
    forward_errors = np.linalg.norm(model.predict(q_test) - tip_test, axis=-1)
    forward_energy = model.free_energy(q_test, tip_test)
    start = time.perf_counter()
    q, energy = model.reach(targets, q0, steps)
    reach_seconds = time.perf_counter() - start

    reach_errors = np.linalg.norm(tip(q, lengths) - targets, axis=-1)
    if forward_energy is None:
        forward_energy = np.full_like(forward_errors, np.nan)
    if energy is None:
        energy = np.full_like(reach_errors, np.nan)
    write_json(folder / "history.json", history)
    np.savez(folder / "errors.npz", forward=forward_errors, forward_energy=forward_energy,
             steps=steps, reach=reach_errors, reach_energy=energy,
             record=record, q=q[[steps.index(step) for step in record]], targets=targets, q0=q0)
    write_json(folder / "run.json", {"fit_seconds": fit_seconds, "reach_seconds": reach_seconds,
                                     "trained": trained.name})


STAGES = {"forward": ["rmse"], "forward_energy": [], "reach": ["success"], "reach_energy": []}


def summarize(folder, cfg):
    """Metrics of a finished run, as configured in [metrics] and [goals].

    Each stage of STAGES is a list of metric names in [metrics] (the defaults above if absent).
    The reach stages are computed at every recorded step.
    """
    settings = cfg.get("metrics", {})
    tolerance = settings.get("tolerance", 0.1)
    saved = dict(np.load(folder / "errors.npz"))
    saved.setdefault("steps", saved["record"])  # runs saved before the energies were added
    saved.setdefault("forward_energy", np.full_like(saved["forward"], np.nan))
    saved.setdefault("reach_energy", np.full_like(saved["reach"], np.nan))
    steps = list(saved["steps"])
    row = {}
    for stage, default in STAGES.items():
        names = settings.get(stage, default)
        if stage.startswith("forward"):
            row |= compute(stage, saved[stage], names, tolerance)
        else:
            for step in saved["record"]:
                row |= compute(stage, saved[stage][steps.index(step)], names, tolerance, f"@{step}")
    row |= read_json(folder / "run.json")
    row["goals_failed"] = " ".join(failed_goals(row, cfg.get("goals", {})))
    return row


def run_group(trained, runs, threads):
    """Runs that share one trained model, in order; `runs` is a list of (run_cfg, folder)."""
    torch.set_num_threads(threads)
    for run_cfg, folder in runs:
        run_one(run_cfg, folder, trained)


def run(cfg, out=None, log=print, jobs=1):
    """Run every (sweep point, model, seed) not finished yet, then write results.csv. Returns the rows.

    With jobs > 1, groups of runs sharing a trained model run in that many processes, one thread each.
    """
    out = Path(out) if out else ROOT / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", cfg)
    write_json(out / "environment.json", environment())
    threads = cfg.get("threads", 1) if jobs == 1 else 1

    runs = {}  # name -> (row start, run_cfg, folder, trained)
    for values, point in expand_sweep(cfg):
        for model in point["models"]:
            for seed in point.get("seeds", [0]):
                name = run_id(values, model, seed)
                if name in runs:
                    continue
                folder = out / name
                trained = out / "trained" / run_id(
                    {key: value for key, value in values.items() if not reach_only(key)}, model, seed)
                run_cfg = {key: point[key] for key in ("arm", "data", "reach")}
                run_cfg |= {"model": point["models"][model], "seed": seed}
                if (folder / "run.json").exists() and not same(read_json(folder / "config.json"), run_cfg):
                    raise ValueError(f"{folder} holds a run with a different config; "
                                     "change `name` or delete the folder")
                runs[name] = ({"run": name, "model": model, "seed": seed, **values_for(values, model)},
                              run_cfg, folder, trained)

    rows = {}

    def report(names, status):
        for name in names:
            start, _, folder, _ = runs[name]
            rows[name] = start | summarize(folder, cfg)
            log(f"{name}: {status}, " + ", ".join(
                f"{k} {v:.4g}" for k, v in rows[name].items() if k.startswith(("forward.", "reach.success"))))

    pending = {}  # trained folder -> names of its unfinished runs
    for name, (_, _, folder, trained) in runs.items():
        if (folder / "run.json").exists():
            report([name], "done before")
        else:
            pending.setdefault(trained, []).append(name)
    groups = {trained: [runs[name][1:3] for name in names] for trained, names in pending.items()}

    if jobs == 1:
        for trained, names in pending.items():
            run_group(trained, groups[trained], threads)
            report(names, "done")
    else:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_group, trained, groups[trained], threads): names
                       for trained, names in pending.items()}
            for future in as_completed(futures):
                future.result()
                report(futures[future], "done")

    rows = [rows[name] for name in runs]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows
