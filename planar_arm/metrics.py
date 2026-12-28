"""Metrics and goals.

A metric is `f(errors, tolerance) -> float`, where errors are tip distances in cm. The same
functions serve the forward stage (test set) and the reach stage (targets, at each recorded
step). To add one, write the function and register it in METRICS.
"""
import math

import numpy as np


def rmse(errors, tolerance):
    return float(np.sqrt(np.mean(errors ** 2)))


def mean_error(errors, tolerance):
    return float(np.mean(errors))


def median_error(errors, tolerance):
    return float(np.median(errors))


def p90_error(errors, tolerance):
    return float(np.percentile(errors, 90))


def max_error(errors, tolerance):
    return float(np.max(errors))


def success(errors, tolerance):
    return float(np.mean(errors <= tolerance))


METRICS = {f.__name__: f for f in (rmse, mean_error, median_error, p90_error, max_error, success)}


def compute(stage, errors, names, tolerance, suffix=""):
    """{"<stage>.<name><suffix>": value} for each metric name."""
    return {f"{stage}.{name}{suffix}": METRICS[name](errors, tolerance) for name in names}


def failed_goals(row, goals):
    """Goals not met by a results row. Goals look like {"reach.success@10000": {"min": 0.9}}."""
    return [key for key, limit in goals.items()
            if not limit.get("min", -math.inf) <= row[key] <= limit.get("max", math.inf)]
