"""Subject-disjoint split-conformal prediction fairness evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def finite_sample_conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Compute the finite-sample conformal quantile: ceil((n + 1) * (1 - alpha)) / n."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    scores = np.sort(np.asarray(residuals, dtype=np.float64))
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("residuals must be a non-empty 1D array")
    n = scores.size
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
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
    participant_predictions: list[dict[str, Any]],
    alphas: tuple[float, ...] = (0.20, 0.10),
) -> dict[str, Any]:
    """Compare pooled vs per-cohort subject-disjoint split-conformal intervals.

    For each held-out participant ``i``, calibration quantiles are computed strictly
    from absolute residuals of other participants ``j != i``:
      - ``pooled``: single quantile across all cohorts mixed together.
      - ``per_cohort``: quantile calibrated only on other participants in the same cohort.
    """
    n_participants = len(participant_predictions)
    if n_participants < 2:
        raise ValueError("Need at least 2 participants for subject-disjoint conformal evaluation")

    cohort_names = sorted({p["cohort"] for p in participant_predictions})
    cohort_counts = {
        c: sum(1 for p in participant_predictions if p["cohort"] == c) for c in cohort_names
    }
    for cohort, count in cohort_counts.items():
        if count < 2:
            raise ValueError(
                f"Cohort '{cohort}' needs at least 2 participants for leave-one-out calibration"
            )

    abs_res_list = [
        np.asarray(p["abs_residuals"], dtype=np.float64) for p in participant_predictions
    ]

    results_by_alpha: dict[str, dict[str, Any]] = {}
    for alpha in alphas:
        target_coverage = float(1.0 - alpha)
        pooled_records: list[dict[str, Any]] = []
        per_cohort_records: list[dict[str, Any]] = []

        for idx, p in enumerate(participant_predictions):
            cohort = p["cohort"]
            target_res = abs_res_list[idx]

            # Strict subject-disjoint calibration pools (exclude participant idx)
            pooled_cal = np.concatenate(
                [abs_res_list[j] for j in range(n_participants) if j != idx]
            )
            q_pooled = finite_sample_conformal_quantile(pooled_cal, alpha=alpha)
            pooled_records.append(
                {
                    "participant_id": p["participant_id"],
                    "cohort": cohort,
                    "covered": (target_res <= q_pooled).astype(np.float64),
                    "widths": np.full(target_res.shape, 2.0 * q_pooled, dtype=np.float64),
                }
            )

            cohort_cal = np.concatenate(
                [
                    abs_res_list[j]
                    for j in range(n_participants)
                    if j != idx and participant_predictions[j]["cohort"] == cohort
                ]
            )
            q_cohort = finite_sample_conformal_quantile(cohort_cal, alpha=alpha)
            per_cohort_records.append(
                {
                    "participant_id": p["participant_id"],
                    "cohort": cohort,
                    "covered": (target_res <= q_cohort).astype(np.float64),
                    "widths": np.full(target_res.shape, 2.0 * q_cohort, dtype=np.float64),
                }
            )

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
        "protocol": "subject-disjoint LOPO split-conformal, finite-sample quantile",
        "subject_disjoint": True,
        "cohorts": cohort_names,
        "alphas": [float(a) for a in alphas],
        "results": results_by_alpha,
    }
