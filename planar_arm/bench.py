"""Run a benchmark described by a TOML config (see configs/ and docs/benchmark.md).

Output, in runs/<name>/ unless another folder is given:
    config.json, environment.json      the config and the software versions
    <run_id>/config.json               what defines the run (arm, data, reach, model, seed)
    <run_id>/history.json              one row per training epoch
    <run_id>/errors.npz                forward errors on the test set, reach errors per recorded step
    <run_id>/model.pt                  weights (torch models)
    <run_id>/run.json                  timings; written last, so it marks a finished run
    results.csv                        one row per run: sweep values, metrics, goals
Finished runs are skipped when the benchmark is run again, so it can be interrupted and resumed.
Metrics and goals are computed from errors.npz, so changing them never requires new runs.
"""
import copy
import csv
import itertools
import json
import platform
import subprocess
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .arm import lengths_from, tip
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


def run_id(values, model, seed):
    parts = [f"{key.split('.')[-1]}{value}" for key, value in values_for(values, model).items()]
    return "_".join(parts + [f"seed{seed}", model])


def run_one(run_cfg, folder):
    """Train, test and reach with one model; save the raw results in folder."""
    lengths = lengths_from(run_cfg["arm"])
    seed = run_cfg["seed"]
    data = make_dataset(run_cfg["data"], lengths, seed)
    targets, q0 = make_reach_problem(run_cfg["reach"], lengths, seed + 1)
    record = sorted(set(run_cfg["reach"]["record"]))
    model = build(run_cfg["model"], lengths, seed)

    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", run_cfg)
    start = time.perf_counter()
    history = model.fit(data["train"], data["val"])
    fit_seconds = time.perf_counter() - start
    q_test, tip_test = data["test"]
    forward_errors = np.linalg.norm(model.predict(q_test) - tip_test, axis=-1)
    start = time.perf_counter()
    q = model.reach(targets, q0, record)
    reach_seconds = time.perf_counter() - start

    write_json(folder / "history.json", history)
    np.savez(folder / "errors.npz", forward=forward_errors, record=record, targets=targets, q0=q0, q=q,
             reach=np.linalg.norm(tip(q, lengths) - targets, axis=-1))
    model.save(folder / "model.pt")
    write_json(folder / "run.json", {"fit_seconds": fit_seconds, "reach_seconds": reach_seconds})


def summarize(folder, cfg):
    """Metrics of a finished run, as configured in [metrics] and [goals]."""
    settings = cfg.get("metrics", {})
    tolerance = settings.get("tolerance", 0.1)
    errors = np.load(folder / "errors.npz")
    row = compute("forward", errors["forward"], settings.get("forward", ["rmse"]), tolerance)
    for step, reach_errors in zip(errors["record"], errors["reach"]):
        row |= compute("reach", reach_errors, settings.get("reach", ["success"]), tolerance, f"@{step}")
    row |= read_json(folder / "run.json")
    row["goals_failed"] = " ".join(failed_goals(row, cfg.get("goals", {})))
    return row


def run(cfg, out=None, log=print):
    """Run every (sweep point, model, seed) not finished yet, then write results.csv. Returns the rows."""
    out = Path(out) if out else ROOT / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", cfg)
    write_json(out / "environment.json", environment())
    torch.set_num_threads(cfg.get("threads", 1))

    rows = {}
    for values, point in expand_sweep(cfg):
        for model in point["models"]:
            for seed in point.get("seeds", [0]):
                name = run_id(values, model, seed)
                if name in rows:
                    continue
                folder = out / name
                run_cfg = {key: point[key] for key in ("arm", "data", "reach")}
                run_cfg |= {"model": point["models"][model], "seed": seed}
                if (folder / "run.json").exists():
                    if read_json(folder / "config.json") != json.loads(json.dumps(run_cfg)):
                        raise ValueError(f"{folder} holds a run with a different config; "
                                         "change `name` or delete the folder")
                    status = "done before"
                else:
                    run_one(run_cfg, folder)
                    status = "done"
                rows[name] = {"run": name, "model": model, "seed": seed,
                              **values_for(values, model), **summarize(folder, cfg)}
                log(f"{name}: {status}, " + ", ".join(
                    f"{k} {v:.4g}" for k, v in rows[name].items() if k.startswith(("forward.", "reach.success"))))

    rows = list(rows.values())
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows
