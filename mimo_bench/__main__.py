"""Línea de comandos: python -m mimo_bench --output runs/mimo_bench_v1 [opciones]."""

import argparse
import json
import os

# Sin ventana: MuJoCo renderiza fuera de pantalla si hiciera falta.
os.environ.setdefault("MUJOCO_GL", "egl")

from .benchmark import Config, run_seeds  # noqa: E402


def parse_param(text):
    """'pc.hidden=128' → ('pc', 'hidden', 128). El valor se interpreta como JSON si se puede."""
    key, sep, raw = text.partition("=")
    model, dot, name = key.rpartition(".")
    if not sep or not dot or not model or not name:
        raise argparse.ArgumentTypeError("usar --param <modelo>.<nombre>=<valor>")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return model, name, value


def main(argv=None):
    defaults = Config()
    parser = argparse.ArgumentParser(prog="python -m mimo_bench", description=__doc__)
    parser.add_argument("--output", required=True, help="directorio nuevo o vacío")
    parser.add_argument("--model", action="append", dest="models",
                        help="modelo registrado (pc, backprop, nearest, random) o modulo:Clase; "
                             "repetible. Por defecto: los cuatro registrados")
    parser.add_argument("--param", action="append", type=parse_param, default=[],
                        help="hiperparámetro, p. ej. --param pc.hidden=128 (repetible)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-train", type=int, default=defaults.n_train)
    parser.add_argument("--n-validation", type=int, default=defaults.n_validation)
    parser.add_argument("--n-test", type=int, default=defaults.n_test)
    parser.add_argument("--sampling", choices=["uniform_free", "uniform", "babbling"],
                        default=defaults.sampling)
    parser.add_argument("--n-targets", type=int, default=defaults.n_targets)
    parser.add_argument("--n-physical", type=int, default=defaults.n_physical)
    parser.add_argument("--success-tol", type=float, default=defaults.success_tol,
                        help="tolerancia de éxito en metros")
    parser.add_argument("--threads", type=int, default=defaults.threads)
    args = parser.parse_args(argv)

    params = {}
    for model, name, value in args.param:
        params.setdefault(model, {})[name] = value
    config = Config(models=args.models or defaults.models, params=params,
                    n_train=args.n_train, n_validation=args.n_validation, n_test=args.n_test,
                    sampling=args.sampling, n_targets=args.n_targets,
                    n_physical=args.n_physical, success_tol=args.success_tol,
                    threads=args.threads)
    run_seeds(config, args.seeds, args.output)


if __name__ == "__main__":
    main()
