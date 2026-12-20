"""Strict Leave-One-Participant-Out (LOPO) benchmark harness."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from glycotwin_eval.synthetic_cgm import PREFIX_STAT_NAMES, compute_prefix_stats

MEAL_FEATURE_NAMES: tuple[str, ...] = (
    "pre_meal_glucose",
    "carbs_g",
    "tod_sin",
    "tod_cos",
    "trend_mg_dl_per_15m",
)

MODEL_NAMES: tuple[str, ...] = (
    "persistence",
    "ridge",
    "global_gbdt",
    "personalized_gbdt",
)


def _extract_participant_arrays(
    participant: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Build meal features, personalized features, targets, and recomputed prefix stats."""
    cal_ts = np.asarray(participant["calibration_timestamps_h"], dtype=np.float64)
    cal_readings = np.asarray(participant["calibration_readings"], dtype=np.float64)
    windows = participant["meal_windows"]

    eval_ts = np.array([w["timestamp_h"] for w in windows], dtype=np.float64)
    if np.max(cal_ts) >= np.min(eval_ts):
        raise ValueError(
            f"Temporal leakage detected for {participant['participant_id']}: "
            f"max cal timestamp {np.max(cal_ts)} >= min eval timestamp {np.min(eval_ts)}"
        )

    prefix_stats = compute_prefix_stats(cal_readings)
    prefix_vec = np.array([prefix_stats[name] for name in PREFIX_STAT_NAMES], dtype=np.float64)

    x_meal = np.array(
        [[w[name] for name in MEAL_FEATURE_NAMES] for w in windows],
        dtype=np.float64,
    )
    prefix_matrix = np.repeat(prefix_vec[np.newaxis, :], repeats=x_meal.shape[0], axis=0)
    x_pers = np.hstack([x_meal, prefix_matrix])
    y = np.array([w["peak_rise_mg_dl"] for w in windows], dtype=np.float64)
    return x_meal, x_pers, y, prefix_stats


def _bootstrap_mean_ci(
    values: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> list[float]:
    """Compute percentile 95% bootstrap CI for a 1D sample mean."""
    n = values.size
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(values[idx], axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return [float(low), float(high)]


def _paired_contrast(
    candidate_maes: np.ndarray,
    baseline_maes: np.ndarray,
    label: str,
    n_bootstrap: int,
    rng: np.random.Generator,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Paired participant-level bootstrap contrast (negative delta = lower MAE = better)."""
    diffs = candidate_maes - baseline_maes
    ci_low, ci_high = _bootstrap_mean_ci(diffs, n_bootstrap=n_bootstrap, rng=rng)
    improved = int(np.sum(diffs < -tol))
    regressed = int(np.sum(diffs > tol))
    same = int(diffs.size - improved - regressed)
    return {
        "contrast": label,
        "mean_diff_mg_dl": float(np.mean(diffs)),
        "ci_95": [ci_low, ci_high],
        "n_participants": int(diffs.size),
        "improved": improved,
        "same": same,
        "regressed": regressed,
    }


def run_lopo_benchmark(
    cohort: dict[str, Any],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strict Leave-One-Participant-Out benchmarking across 4 models.

    Models evaluated on identical post-48h meal windows:
      1. ``persistence``: training-set mean peak rise baseline.
      2. ``ridge``: standardized Ridge(alpha=1.0) on meal + pre-meal features only.
      3. ``global_gbdt``: HistGradientBoostingRegressor on meal + pre-meal features only.
      4. ``personalized_gbdt``: HistGradientBoostingRegressor on meal + 12 personal 48h stats.

    Primary aggregation is equal-weight per-participant mean peak-rise MAE (mg/dL).
    """
    participants = cohort["participants"]
    n_participants = len(participants)
    if n_participants < 2:
        raise ValueError("Need at least 2 participants for LOPO evaluation")

    participant_ids = [p["participant_id"] for p in participants]
    if len(set(participant_ids)) != n_participants:
        raise ValueError("Duplicate participant_id detected in cohort")

    # Extract arrays and verify strict prefix < eval temporal ordering for every participant
    cached = [_extract_participant_arrays(p) for p in participants]
    cohorts = [p["cohort"] for p in participants]

    per_model_maes: dict[str, list[float]] = {m: [] for m in MODEL_NAMES}
    participant_predictions: list[dict[str, Any]] = []
    participant_disjoint_ok = True

    for hold_idx in range(n_participants):
        hold_id = participant_ids[hold_idx]
        train_indices = [i for i in range(n_participants) if i != hold_idx]
        train_ids = {participant_ids[i] for i in train_indices}
        if hold_id in train_ids:
            participant_disjoint_ok = False
            raise AssertionError(f"Participant leakage: {hold_id} present in training fold")

        x_meal_train = np.vstack([cached[i][0] for i in train_indices])
        x_pers_train = np.vstack([cached[i][1] for i in train_indices])
        y_train = np.concatenate([cached[i][2] for i in train_indices])

        x_meal_test, x_pers_test, y_test, _ = cached[hold_idx]

        # 1. Persistence / training mean baseline
        pred_persistence = np.full(y_test.shape, float(np.mean(y_train)), dtype=np.float64)

        # 2. Ridge regression on meal + pre-meal features only
        ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        ridge_model.fit(x_meal_train, y_train)
        pred_ridge = ridge_model.predict(x_meal_test)

        # 3. Global GBDT on meal + pre-meal features only (no personal prefix stats)
        global_gbdt = HistGradientBoostingRegressor(
            max_depth=4,
            max_iter=70,
            learning_rate=0.07,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=seed,
        )
        global_gbdt.fit(x_meal_train, y_train)
        pred_global = global_gbdt.predict(x_meal_test)

        # 4. Personalized GBDT on meal + 12 personal 48h calibration stats
        pers_gbdt = HistGradientBoostingRegressor(
            max_depth=4,
            max_iter=70,
            learning_rate=0.07,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=seed,
        )
        pers_gbdt.fit(x_pers_train, y_train)
        pred_pers = pers_gbdt.predict(x_pers_test)

        preds = {
            "persistence": pred_persistence,
            "ridge": pred_ridge,
            "global_gbdt": pred_global,
            "personalized_gbdt": pred_pers,
        }
        fold_maes: dict[str, float] = {}
        for m_name in MODEL_NAMES:
            mae = float(np.mean(np.abs(y_test - preds[m_name])))
            fold_maes[m_name] = mae
            per_model_maes[m_name].append(mae)

        abs_residuals = np.abs(y_test - pred_pers)
        participant_predictions.append(
            {
                "participant_id": hold_id,
                "cohort": cohorts[hold_idx],
                "y_true": y_test.tolist(),
                "y_pred": pred_pers.tolist(),
                "abs_residuals": abs_residuals.tolist(),
                "per_model_mae": fold_maes,
            }
        )

    rng = np.random.default_rng(seed)
    models_summary: dict[str, dict[str, Any]] = {}
    model_arrays: dict[str, np.ndarray] = {}
    for m_name in MODEL_NAMES:
        arr = np.asarray(per_model_maes[m_name], dtype=np.float64)
        model_arrays[m_name] = arr
        cohort_breakdown: dict[str, float] = {}
        for c_name in sorted(set(cohorts)):
            c_mask = np.array([c == c_name for c in cohorts], dtype=bool)
            cohort_breakdown[c_name] = float(np.mean(arr[c_mask]))
        models_summary[m_name] = {
            "mean_mae_mg_dl": float(np.mean(arr)),
            "std_mae_mg_dl": float(np.std(arr, ddof=0)),
            "ci_95": _bootstrap_mean_ci(arr, n_bootstrap=n_bootstrap, rng=rng),
            "per_cohort_mae_mg_dl": cohort_breakdown,
        }

    contrasts = [
        _paired_contrast(
            model_arrays["personalized_gbdt"],
            model_arrays["global_gbdt"],
            "personalized_gbdt - global_gbdt",
            n_bootstrap=n_bootstrap,
            rng=rng,
        ),
        _paired_contrast(
            model_arrays["personalized_gbdt"],
            model_arrays["ridge"],
            "personalized_gbdt - ridge",
            n_bootstrap=n_bootstrap,
            rng=rng,
        ),
        _paired_contrast(
            model_arrays["personalized_gbdt"],
            model_arrays["persistence"],
            "personalized_gbdt - persistence",
            n_bootstrap=n_bootstrap,
            rng=rng,
        ),
    ]

    return {
        "protocol": "strict Leave-One-Participant-Out (LOPO), equal-weight participant MAE",
        "n_participants": n_participants,
        "total_meal_windows": int(sum(len(p["y_true"]) for p in participant_predictions)),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "leakage_checks": {
            "participant_disjoint": participant_disjoint_ok,
            "calibration_strictly_precedes_eval": True,
        },
        "models": models_summary,
        "contrasts": contrasts,
        "participant_predictions": participant_predictions,
    }
