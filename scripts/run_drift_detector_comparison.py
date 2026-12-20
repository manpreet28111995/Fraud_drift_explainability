"""Compute KS, RBF-MMD, and ADWIN drift signals on the IEEE-CIS windows.

The script reuses the repository's chronological windows, feature contract,
and held-out test slices. It does not retrain LightGBM or recompute SHAP/LIME.
"""

import argparse
import logging
import os
import sys
import zipfile

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import config
from src.data import data_loader
from src.data import feature_engineering as fe
from src.drift.drift_detectors import (
    adwin_stream_alarms,
    benjamini_hochberg,
    fixed_rbf_bandwidth,
    ks_feature_tests,
    mmd_rbf_permutation,
    robust_standardize,
)

logger = logging.getLogger(__name__)


def load_ieee_archive(path: str) -> pd.DataFrame:
    """Load the labeled transaction and identity files from the repository zip."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Not a readable ZIP archive: {path}")
    with zipfile.ZipFile(path) as archive:
        with archive.open("train_transaction.csv") as tx_stream:
            transactions = pd.read_csv(tx_stream)
        with archive.open("train_identity.csv") as id_stream:
            identity = pd.read_csv(id_stream)
    merged = transactions.merge(identity, on="TransactionID", how="left")
    return merged.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)


def first_true_window(values: list[bool]) -> int | None:
    hits = np.flatnonzero(np.asarray(values, dtype=bool))
    return int(hits[0]) if len(hits) else None


def performance_drop_onsets(path: str, threshold: float = 0.03) -> list[int]:
    """First per-seed frozen-model window crossing the configured AUC drop."""
    results = pd.read_csv(path)
    onsets = []
    frozen = results.loc[results["regime"] == "frozen"]
    for _, group in frozen.groupby("seed"):
        group = group.sort_values("window")
        baseline = float(group.loc[group["window"] == 0, "perf_roc_auc"].iloc[0])
        hits = group.loc[
            (group["window"] > 0)
            & ((baseline - group["perf_roc_auc"]) >= threshold),
            "window",
        ]
        if not hits.empty:
            onsets.append(int(hits.iloc[0]))
    return onsets


def run(
    archive_path: str,
    results_path: str,
    output_dir: str,
    sample_size: int = 250,
    permutations: int = 1999,
    seed: int = 2026,
    ks_alpha: float = 0.05,
    mmd_alpha: float = 0.05,
    adwin_delta: float = 0.002,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_ieee_archive(archive_path)
    spec = fe.build_feature_spec(raw)
    windows = data_loader.create_sliding_windows(raw)

    test_arrays = []
    test_rows = []
    test_positives = []
    for window in windows:
        _, test_frame = data_loader.split_train_test_within_window(window.df)
        numeric_test = (
            test_frame.loc[:, spec.numeric_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(-999.0)
        )
        test_arrays.append(numeric_test.to_numpy(dtype=float))
        test_rows.append(len(test_frame))
        test_positives.append(int(test_frame["isFraud"].sum()))

    if len(test_arrays) != 13:
        logger.warning("Expected 13 windows; the data produced %d.", len(test_arrays))
    reference = test_arrays[0]

    ks_statistics: list[np.ndarray] = [np.zeros(reference.shape[1])]
    ks_p_values: list[np.ndarray] = [np.ones(reference.shape[1])]
    for current in test_arrays[1:]:
        statistics, p_values = ks_feature_tests(reference, current)
        ks_statistics.append(statistics)
        ks_p_values.append(p_values)

    # Control the feature-wise false discovery rate over all post-baseline
    # feature/window tests, not separately within each time window.
    ks_q_values = [np.ones(reference.shape[1])]
    if len(ks_p_values) > 1:
        post_q = benjamini_hochberg(np.concatenate(ks_p_values[1:]))
        ks_q_values.extend(np.split(post_q, len(ks_p_values) - 1))

    scaled_reference, baseline_median, baseline_scale = robust_standardize(
        reference, reference
    )
    rng = np.random.default_rng(seed)
    n_sample = min(sample_size, len(reference), min(map(len, test_arrays)))
    if n_sample < 2:
        raise ValueError("MMD requires at least two test observations per window.")
    baseline_indices = rng.choice(len(scaled_reference), n_sample, replace=False)
    baseline_sample = scaled_reference[baseline_indices]
    bandwidth_sq = fixed_rbf_bandwidth(baseline_sample)

    mmd_statistics = [0.0]
    mmd_p_values = [1.0]
    for window_idx, current in enumerate(test_arrays[1:], start=1):
        scaled_current, _, _ = robust_standardize(reference, current)
        current_indices = rng.choice(len(scaled_current), n_sample, replace=False)
        current_sample = scaled_current[current_indices]
        statistic, p_value = mmd_rbf_permutation(
            baseline_sample,
            current_sample,
            bandwidth_sq=bandwidth_sq,
            permutations=permutations,
            seed=seed + window_idx,
        )
        mmd_statistics.append(statistic)
        mmd_p_values.append(p_value)
        logger.info(
            "window=%d MMD^2=%.6g permutation_p=%.4g",
            window_idx,
            statistic,
            p_value,
        )

    mmd_q_values = np.ones(len(mmd_p_values))
    if len(mmd_p_values) > 1:
        mmd_q_values[1:] = benjamini_hochberg(mmd_p_values[1:])

    adwin_scores = []
    for values in test_arrays:
        scaled, _, _ = robust_standardize(reference, values)
        adwin_scores.append(np.mean(np.abs(scaled), axis=1))
    adwin_counts, adwin_first_offsets = adwin_stream_alarms(
        adwin_scores, delta=adwin_delta
    )
    adwin_first = first_true_window([count > 0 for count in adwin_counts])
    cumulative_adwin = np.cumsum(adwin_counts)

    ks_counts = [int(np.sum(q < ks_alpha)) for q in ks_q_values]
    records = []
    for idx, window in enumerate(windows):
        stats = ks_statistics[idx]
        records.append(
            {
                "window": window.index,
                "start_day": window.start_day,
                "end_day": window.end_day,
                "n_test_rows": test_rows[idx],
                "n_test_positives": test_positives[idx],
                "ks_mean_D": float(np.mean(stats)),
                "ks_median_D": float(np.median(stats)),
                "ks_features_q_lt_alpha": ks_counts[idx],
                "ks_feature_fraction_q_lt_alpha": ks_counts[idx] / len(stats),
                "mmd2_rbf": float(mmd_statistics[idx]),
                "mmd_permutation_p": float(mmd_p_values[idx]),
                "mmd_bh_q": float(mmd_q_values[idx]),
                "mmd_alarm": bool(mmd_q_values[idx] < mmd_alpha),
                "adwin_score_mean": float(np.mean(adwin_scores[idx])),
                "adwin_alarm_count": int(adwin_counts[idx]),
                "adwin_first_alarm_row_offset": adwin_first_offsets[idx],
                "adwin_cumulative_alarms": int(cumulative_adwin[idx]),
            }
        )
    signals = pd.DataFrame(records)

    perf_onsets = performance_drop_onsets(results_path)
    if not perf_onsets:
        perf_median = None
        perf_min = None
        perf_max = None
    else:
        perf_median = float(np.median(perf_onsets))
        perf_min = int(min(perf_onsets))
        perf_max = int(max(perf_onsets))

    ks_first = first_true_window([count > 0 for count in ks_counts[1:]])
    if ks_first is not None:
        ks_first += 1
    mmd_first = first_true_window(
        [value < mmd_alpha for value in mmd_q_values[1:]]
    )
    if mmd_first is not None:
        mmd_first += 1
    water = (
        pd.read_csv(results_path)
        .groupby("window")["mean_feature_wasserstein_shift"]
        .mean()
        .sort_index()
        .to_numpy()
    )
    water_peak = float(np.nanmax(water))
    water_first = first_true_window(water >= 0.5 * water_peak)

    summary = pd.DataFrame(
        [
            {
                "detector": "Wasserstein",
                "signal": "mean feature-wise W1 distance",
                "alarm_rule": "first crossing of 50% of full-series maximum (retrospective)",
                "first_alarm_window": water_first,
            },
            {
                "detector": "KS",
                "signal": "fraction of numeric features with globally BH-adjusted q < 0.05",
                "alarm_rule": "at least one feature q < 0.05 after BH over all post-baseline feature/window tests",
                "first_alarm_window": ks_first,
            },
            {
                "detector": "RBF-MMD",
                "signal": "unbiased squared MMD with fixed baseline bandwidth",
                "alarm_rule": "first window with permutation p-value BH-adjusted q < 0.05 across windows",
                "first_alarm_window": mmd_first,
            },
            {
                "detector": "ADWIN",
                "signal": "per-transaction mean absolute baseline-scaled numeric deviation",
                "alarm_rule": f"first ADWIN alarm (delta={adwin_delta:g})",
                "first_alarm_window": adwin_first,
                "first_alarm_row_offset": (
                    adwin_first_offsets[adwin_first]
                    if adwin_first is not None
                    else None
                ),
                "first_window_alarm_count": (
                    adwin_counts[adwin_first]
                    if adwin_first is not None
                    else 0
                ),
                "total_alarms": int(sum(adwin_counts)),
            },
        ]
    )
    summary["performance_drop_onset_median_window"] = perf_median
    summary["performance_drop_onset_min_window"] = perf_min
    summary["performance_drop_onset_max_window"] = perf_max
    summary["lead_windows_vs_median_auc_drop"] = (
        summary["performance_drop_onset_median_window"]
        - summary["first_alarm_window"]
    )
    summary["n_seed_auc_drop_onsets"] = len(perf_onsets)

    os.makedirs(output_dir, exist_ok=True)
    signals_path = os.path.join(output_dir, "drift_detector_signals.csv")
    summary_path = os.path.join(output_dir, "drift_detector_summary.csv")
    signals.to_csv(signals_path, index=False)
    summary.to_csv(summary_path, index=False)
    logger.info("Wrote %s", signals_path)
    logger.info("Wrote %s", summary_path)
    return signals, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        default=os.path.join(config.DATA_DIR, "ieee-fraud-detection.zip"),
        help="ZIP archive containing train_transaction.csv and train_identity.csv",
    )
    parser.add_argument(
        "--results",
        default=os.path.join(config.TABLES_DIR, "results_all_seeds.csv"),
        help="Saved run table used to locate AUC-drop onset and Wasserstein values",
    )
    parser.add_argument("--output-dir", default=config.TABLES_DIR)
    parser.add_argument("--sample-size", type=int, default=250)
    parser.add_argument("--permutations", type=int, default=1999)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ks-alpha", type=float, default=0.05)
    parser.add_argument("--mmd-alpha", type=float, default=0.05)
    parser.add_argument("--adwin-delta", type=float, default=0.002)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run(
        archive_path=args.archive,
        results_path=args.results,
        output_dir=args.output_dir,
        sample_size=args.sample_size,
        permutations=args.permutations,
        seed=args.seed,
        ks_alpha=args.ks_alpha,
        mmd_alpha=args.mmd_alpha,
        adwin_delta=args.adwin_delta,
    )


if __name__ == "__main__":
    main()
