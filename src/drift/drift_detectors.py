"""Reference-window drift statistics used in the detector comparison.

KS is applied feature-wise and its p-values are adjusted together over all
features and post-baseline windows. MMD uses a fixed RBF bandwidth estimated
from the baseline sample and a permutation test. ADWIN monitors a scalar
transaction-level deviation score, so its input and alarm timing are explicit.
"""

from typing import Iterable, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    """Return BH-adjusted p-values, preserving the input shape and NaNs."""
    values = np.asarray(p_values, dtype=float)
    flat = values.ravel()
    valid = np.flatnonzero(np.isfinite(flat))
    adjusted = np.full(flat.shape, np.nan, dtype=float)
    if not len(valid):
        return adjusted.reshape(values.shape)
    order = np.argsort(flat[valid])
    sorted_idx = valid[order]
    sorted_p = flat[sorted_idx]
    ranks = np.arange(1, len(sorted_p) + 1, dtype=float)
    q = sorted_p * len(sorted_p) / ranks
    q = np.minimum.accumulate(q[::-1])[::-1]
    adjusted[sorted_idx] = np.minimum(q, 1.0)
    return adjusted.reshape(values.shape)


def ks_feature_tests(
    reference: np.ndarray, current: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided KS statistic and p-value for each column."""
    if reference.ndim != 2 or current.ndim != 2:
        raise ValueError("reference and current must be two-dimensional arrays")
    if reference.shape[1] != current.shape[1]:
        raise ValueError("reference and current must have the same features")
    statistics = np.empty(reference.shape[1], dtype=float)
    p_values = np.empty(reference.shape[1], dtype=float)
    for j in range(reference.shape[1]):
        result = ks_2samp(
            reference[:, j], current[:, j], alternative="two-sided", method="auto"
        )
        statistics[j] = result.statistic
        p_values[j] = result.pvalue
    return statistics, p_values


def robust_standardize(
    reference: np.ndarray, values: np.ndarray, clip: float = 10.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale columns using baseline median and IQR; return scaled values,
    baseline medians, and scales. Zero-IQR columns fall back to scale 1.
    """
    median = np.nanmedian(reference, axis=0)
    q25, q75 = np.nanpercentile(reference, [25, 75], axis=0)
    scale = q75 - q25
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    scaled = (np.asarray(values, dtype=float) - median) / scale
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=clip, neginf=-clip)
    return np.clip(scaled, -clip, clip), median, scale


def fixed_rbf_bandwidth(reference_sample: np.ndarray) -> float:
    """Median non-zero squared distance in a standardized baseline sample."""
    distances = cdist(reference_sample, reference_sample, metric="sqeuclidean")
    upper = distances[np.triu_indices_from(distances, k=1)]
    nonzero = upper[upper > 0]
    return float(np.median(nonzero)) if len(nonzero) else 1.0


def mmd_rbf_permutation(
    reference: np.ndarray,
    current: np.ndarray,
    bandwidth_sq: float,
    permutations: int = 199,
    seed: int = 0,
) -> tuple[float, float]:
    """Unbiased squared RBF-MMD and one-sided permutation p-value.

    Inputs must contain the same number of rows and already use a shared
    feature scaling. The RBF bandwidth is held fixed across windows.
    """
    if reference.ndim != 2 or current.ndim != 2:
        raise ValueError("reference and current must be two-dimensional arrays")
    if reference.shape != current.shape:
        raise ValueError("reference and current must have the same shape")
    n = reference.shape[0]
    if n < 2:
        return float("nan"), float("nan")
    pooled = np.vstack([reference, current])
    distances = cdist(pooled, pooled, metric="sqeuclidean")
    gamma = 0.5 / max(float(bandwidth_sq), 1e-12)
    kernel = np.exp(-gamma * distances)

    def statistic(a: np.ndarray, b: np.ndarray) -> float:
        kaa = kernel[np.ix_(a, a)]
        kbb = kernel[np.ix_(b, b)]
        kab = kernel[np.ix_(a, b)]
        within_a = (kaa.sum() - n) / (n * (n - 1))
        within_b = (kbb.sum() - n) / (n * (n - 1))
        return float(within_a + within_b - 2.0 * kab.mean())

    first = np.arange(n)
    second = np.arange(n, 2 * n)
    observed = statistic(first, second)
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(permutations):
        shuffled = rng.permutation(2 * n)
        null_stat = statistic(shuffled[:n], shuffled[n:])
        exceedances += null_stat >= observed
    p_value = (exceedances + 1) / (permutations + 1)
    return observed, float(p_value)


def adwin_stream_alarms(
    scores_by_window: Sequence[np.ndarray], delta: float = 0.002
) -> tuple[list[int], list[int | None]]:
    """Count ADWIN alarms and return each window's first alarm row offset."""
    try:
        from river.drift import ADWIN
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise ImportError(
            "ADWIN comparisons require river; install the project dependencies."
        ) from exc
    detector = ADWIN(delta=delta)
    counts = []
    first_offsets = []
    for scores in scores_by_window:
        count = 0
        first_offset = None
        for row_offset, value in enumerate(np.asarray(scores, dtype=float)):
            detector.update(float(value))
            if detector.drift_detected:
                count += 1
                if first_offset is None:
                    first_offset = row_offset
        counts.append(count)
        first_offsets.append(first_offset)
    return counts, first_offsets
