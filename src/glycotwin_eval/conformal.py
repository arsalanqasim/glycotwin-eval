"""Subject-disjoint split-conformal prediction fairness evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from glycotwin_eval.lopo_benchmark import _extract_participant_arrays


def finite_sample_conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Compute the finite-sample conformal quantile: ceil((n + 1) * (1 - alpha)) / n."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    scores = np.sort(np.asarray(residuals, dtype=np.float64))
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("residuals must be a non-empty 1D array")
    n = scores.size
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Expected finite nonnegative absolute residuals")
    if k > n:
        raise ValueError("Too few calibration participants for a finite quantile")
    return float(scores[k - 1])


def _summarize_strategy(
    cohort_names: list[str],
    records: list[dict[str, Any]],
    target_coverage: float,
) -> dict[str, Any]:
    """Aggregate overall and per-cohort empirical coverage and interval width."""
    all_covered: list[np.ndarray] = [r["covered"] for r in records]
    all_widths: list[np.ndarray] = [r["widths"] for r in records]
    overall_cov = float(np.mean(np.concatenate(all_covered)))
    overall_width = float(np.mean(np.concatenate(all_widths)))

    per_cohort: dict[str, dict[str, Any]] = {}
    deviations: list[float] = []
    for cohort in cohort_names:
        c_recs = [r for r in records if r["cohort"] == cohort]
        c_cov_arr = np.concatenate([r["covered"] for r in c_recs])
        c_wid_arr = np.concatenate([r["widths"] for r in c_recs])
        cov = float(np.mean(c_cov_arr))
        dev = float(cov - target_coverage)
        deviations.append(abs(dev))
        per_cohort[cohort] = {
            "coverage": cov,
            "deviation_from_target": dev,
            "mean_width_mg_dl": float(np.mean(c_wid_arr)),
            "n_participants": len(c_recs),
            "n_windows": int(c_cov_arr.size),
        }

    return {
        "overall_coverage": overall_cov,
        "overall_deviation": float(overall_cov - target_coverage),
        "mean_width_mg_dl": overall_width,
        "max_abs_deviation": float(max(deviations)),
        "cohorts": per_cohort,
    }


def evaluate_conformal_fairness(
    cohort_data: dict[str, Any],
    alphas: tuple[float, ...] = (0.20, 0.10),
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a fresh model. Use one first post-prefix meal per calibration/test subject."""
    people = {p["participant_id"]: p for p in cohort_data["participants"]}
    if not people or len(people) != len(cohort_data["participants"]):
        raise ValueError("Require nonempty, unique participant IDs")
    cohort_names = sorted({p["cohort"] for p in people.values()})
    rng = np.random.default_rng(seed)
    split: dict[str, list[str]] = {"train": [], "calibration": [], "test": []}
    for name in cohort_names:
        ids = sorted(pid for pid, p in people.items() if p["cohort"] == name)
        rng.shuffle(ids)
        m = len(ids) // 4
        if not m:
            raise ValueError("Need at least four participants per cohort")
        split["calibration"].extend(ids[:m])
        split["test"].extend(ids[m:2*m])
        split["train"].extend(ids[2*m:])

    training = [_extract_participant_arrays(people[i]) for i in split["train"]]
    model = HistGradientBoostingRegressor(
        max_depth=4, max_iter=70, learning_rate=0.07, min_samples_leaf=15,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
    )
    model.fit(np.vstack([a[1] for a in training]), np.concatenate([a[2] for a in training]))

    def errors(group: str, name: str) -> np.ndarray:
        features, targets = [], []
        for pid in split[group]:
            p = people[pid]
            if p["cohort"] != name:
                continue
            _, x, y, _ = _extract_participant_arrays(p)
            first = int(np.argmin([w["timestamp_h"] for w in p["meal_windows"]]))
            features.append(x[first])
            targets.append(y[first])
        return np.abs(np.asarray(targets) - model.predict(np.vstack(features)))

    cal = {name: errors("calibration", name) for name in cohort_names}
    test = {name: errors("test", name) for name in cohort_names}

    def records(widths: dict[str, float]) -> list[dict[str, Any]]:
        return [
            {"cohort": name, "covered": np.array([score <= widths[name]]),
             "widths": np.array([2 * widths[name]])}
            for name in cohort_names for score in test[name]
        ]

    results_by_alpha: dict[str, dict[str, Any]] = {}
    for alpha in alphas:
        target_coverage = 1 - alpha
        pooled = finite_sample_conformal_quantile(np.concatenate(list(cal.values())), alpha)
        pooled_records = records(dict.fromkeys(cohort_names, pooled))
        per_cohort_records = records({
            name: finite_sample_conformal_quantile(cal[name], alpha) for name in cohort_names
        })
        pooled_summary = _summarize_strategy(cohort_names, pooled_records, target_coverage)
        per_cohort_summary = _summarize_strategy(cohort_names, per_cohort_records, target_coverage)

        gap_changes: dict[str, dict[str, float]] = {}
        for c in cohort_names:
            p_cov = pooled_summary["cohorts"][c]["coverage"]
            c_cov = per_cohort_summary["cohorts"][c]["coverage"]
            gap_changes[c] = {
                "pooled_coverage": p_cov,
                "per_cohort_coverage": c_cov,
                "pooled_abs_gap": float(abs(p_cov - target_coverage)),
                "per_cohort_abs_gap": float(abs(c_cov - target_coverage)),
            }

        key = f"alpha_{alpha:.2f}"
        results_by_alpha[key] = {
            "alpha": float(alpha),
            "target_coverage": target_coverage,
            "pooled": pooled_summary,
            "per_cohort": per_cohort_summary,
            "fairness_delta": {
                "pooled_max_abs_deviation": pooled_summary["max_abs_deviation"],
                "per_cohort_max_abs_deviation": per_cohort_summary["max_abs_deviation"],
                "max_abs_deviation_reduction": float(
                    pooled_summary["max_abs_deviation"] - per_cohort_summary["max_abs_deviation"]
                ),
                "cohort_gaps": gap_changes,
            },
        }

    return {
        "protocol": "stratified split-conformal, first post-prefix meal per subject",
        "split": split,
        "seed": seed,
        "subject_disjoint": True,
        "cohorts": cohort_names,
        "alphas": [float(a) for a in alphas],
        "results": results_by_alpha,
    }
