
"""Statistical metrics for historical model monitoring."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon


MIN_OBSERVATIONS = 100
EPSILON = 1e-6


def finite_values(values):
    values = np.asarray(values, dtype=np.float64)
    return values[np.isfinite(values)]


def numeric_drift(reference, current):
    reference = finite_values(reference)
    current = finite_values(current)

    result = {
        "reference_count": len(reference),
        "current_count": len(current),
        "psi": np.nan,
        "ks_statistic": np.nan,
        "status": "Insufficient Data",
    }

    if min(len(reference), len(current)) < MIN_OBSERVATIONS:
        return result

    quantiles = np.unique(
        np.quantile(reference, np.linspace(0, 1, 11))
    )

    if len(quantiles) == 1:
        value = quantiles[0]

        ref_counts = np.array([
            np.sum(reference < value),
            np.sum(reference == value),
            np.sum(reference > value),
        ])

        cur_counts = np.array([
            np.sum(current < value),
            np.sum(current == value),
            np.sum(current > value),
        ])

    else:
        edges = np.concatenate([
            [-np.inf],
            quantiles,
            [np.inf],
        ])

        ref_counts = np.histogram(reference, bins=edges)[0]
        cur_counts = np.histogram(current, bins=edges)[0]

    ref_dist = ref_counts.astype(float) + EPSILON
    cur_dist = cur_counts.astype(float) + EPSILON

    ref_dist /= ref_dist.sum()
    cur_dist /= cur_dist.sum()

    psi = float(np.sum(
        (cur_dist - ref_dist)
        * np.log(cur_dist / ref_dist)
    ))

    ks = float(
        ks_2samp(reference, current, method="asymp").statistic
    )

    status = (
        "Critical" if psi >= 0.25
        else "Warning" if psi >= 0.10
        else "Normal"
    )

    result.update({
        "psi": psi,
        "ks_statistic": ks,
        "status": status,
    })

    return result


def categorical_drift(reference, current):
    reference = pd.Series(reference).astype("string").dropna()
    current = pd.Series(current).astype("string").dropna()

    result = {
        "reference_count": len(reference),
        "current_count": len(current),
        "js_divergence": np.nan,
        "status": "Insufficient Data",
    }

    if min(len(reference), len(current)) < MIN_OBSERVATIONS:
        return result

    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()

    categories = ref_counts.index.union(cur_counts.index)

    ref_dist = ref_counts.reindex(
        categories, fill_value=0
    ).to_numpy(dtype=float)

    cur_dist = cur_counts.reindex(
        categories, fill_value=0
    ).to_numpy(dtype=float)

    js = float(
        jensenshannon(ref_dist, cur_dist, base=2) ** 2
    )

    status = (
        "Critical" if js >= 0.20
        else "Warning" if js >= 0.10
        else "Normal"
    )

    result.update({
        "js_divergence": js,
        "status": status,
    })

    return result


def performance_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.shape != predicted.shape:
        raise ValueError("Actual and prediction shapes differ.")

    valid = (
        np.isfinite(actual)
        & np.isfinite(predicted)
        & (actual >= 0)
        & (predicted >= 0)
    )

    residual = actual[valid] - predicted[valid]
    n = len(residual)

    return {
        "records": len(actual),
        "evaluated_records": n,
        "excluded_records": len(actual) - n,
        "mae": float(np.mean(np.abs(residual))) if n else np.nan,
        "rmse": float(np.sqrt(np.mean(residual ** 2))) if n else np.nan,
        "bias": float(np.mean(residual)) if n else np.nan,
        "absolute_error_sum": float(np.abs(residual).sum()),
        "squared_error_sum": float((residual ** 2).sum()),
        "residual_sum": float(residual.sum()),
    }


def performance_alert(reference_mae, current_mae, count):
    if (
        count < MIN_OBSERVATIONS
        or not np.isfinite(reference_mae)
        or not np.isfinite(current_mae)
        or reference_mae <= EPSILON
    ):
        return np.nan, "Insufficient Data"

    change = 100 * (current_mae / reference_mae - 1)

    status = (
        "Critical" if change >= 50
        else "Warning" if change >= 20
        else "Normal"
    )

    return float(change), status
