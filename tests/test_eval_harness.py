"""Comprehensive unit and integration tests for glycotwin-eval."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from glycotwin_eval.conformal import evaluate_conformal_fairness, finite_sample_conformal_quantile
from glycotwin_eval.lopo_benchmark import run_lopo_benchmark
from glycotwin_eval.retrieval_metrics import compare_rankings, mrr_at_k, ndcg_at_k, recall_at_k
from glycotwin_eval.synthetic_cgm import (
    CALIBRATION_HOURS,
    PREFIX_STAT_NAMES,
    compute_prefix_stats,
    generate_synthetic_cohort,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prefix_stats_and_temporal_ordering() -> None:
    cohort = generate_synthetic_cohort(n_participants=36, seed=42)
    assert cohort["metadata"]["n_participants"] == 36
    assert cohort["metadata"]["total_meal_windows"] == 36 * 16

    for p in cohort["participants"]:
        cal_ts = np.asarray(p["calibration_timestamps_h"])
        eval_ts = np.asarray([w["timestamp_h"] for w in p["meal_windows"]])
        assert np.all(cal_ts < CALIBRATION_HOURS)
        assert np.all(eval_ts >= CALIBRATION_HOURS)
        assert float(np.max(cal_ts)) < float(np.min(eval_ts))

        stats = compute_prefix_stats(np.asarray(p["calibration_readings"]))
        assert set(stats.keys()) == set(PREFIX_STAT_NAMES)
        assert all(math.isfinite(v) for v in stats.values())
        assert stats["min"] <= stats["p10"] <= stats["median"] <= stats["p90"] <= stats["max"]
        assert stats["range"] == pytest.approx(stats["max"] - stats["min"])


def test_lopo_leakage_checks_and_personalization_gain() -> None:
    cohort = generate_synthetic_cohort(n_participants=36, seed=42)
    result = run_lopo_benchmark(cohort, n_bootstrap=500, seed=42)

    assert result["leakage_checks"]["participant_disjoint"] is True
    assert result["leakage_checks"]["calibration_strictly_precedes_eval"] is True

    models = result["models"]
    pers_mae = models["personalized_gbdt"]["mean_mae_mg_dl"]
    global_mae = models["global_gbdt"]["mean_mae_mg_dl"]
    ridge_mae = models["ridge"]["mean_mae_mg_dl"]
    training_mean_mae = models["training_mean"]["mean_mae_mg_dl"]

    assert pers_mae < training_mean_mae
    assert pers_mae < ridge_mae
    assert pers_mae < global_mae

    contrasts = {c["contrast"]: c for c in result["contrasts"]}
    assert contrasts["personalized_gbdt - ridge"]["mean_diff_mg_dl"] < 0.0
    assert contrasts["personalized_gbdt - training_mean"]["mean_diff_mg_dl"] < 0.0
    assert contrasts["personalized_gbdt - global_gbdt"]["mean_diff_mg_dl"] < 0.0


def test_lopo_detects_temporal_leakage() -> None:
    cohort = generate_synthetic_cohort(n_participants=6, seed=7, meals_per_participant=4)
    # Inject a leaky meal timestamp inside the 48h calibration prefix
    cohort["participants"][0]["meal_windows"][0]["timestamp_h"] = 12.0
    with pytest.raises(ValueError, match="Temporal leakage detected"):
        run_lopo_benchmark(cohort, n_bootstrap=100, seed=7)


def test_conformal_fairness_pooled_vs_per_cohort() -> None:
    cohort = generate_synthetic_cohort(n_participants=120, seed=42)
    result = evaluate_conformal_fairness(cohort)
    split = result["split"]
    ids = [pid for group in split.values() for pid in group]
    assert len(ids) == len(set(ids)) == 120
    assert set(ids) == {p["participant_id"] for p in cohort["participants"]}
    assert list(map(len, split.values())) == [60, 30, 30]
    # Changing test outcomes cannot change the calibration widths.
    for p in cohort["participants"]:
        if p["participant_id"] in split["test"]:
            for window in p["meal_windows"]:
                window["peak_rise_mg_dl"] += 10000
    changed = evaluate_conformal_fairness(cohort)
    for key, report in result["results"].items():
        for strategy in ("pooled", "per_cohort"):
            before = report[strategy]
            after = changed["results"][key][strategy]
            assert before["overall_coverage"] > after["overall_coverage"] == 0
            for name, group in before["cohorts"].items():
                assert group["n_windows"] == group["n_participants"] == 10
                assert group["mean_width_mg_dl"] == after["cohorts"][name]["mean_width_mg_dl"]


def test_invalid_scores_and_rankings():
    with pytest.raises(ValueError, match="Too few"):
        finite_sample_conformal_quantile(np.array([1.0, 2.0]), alpha=0.1)
    with pytest.raises(ValueError, match="finite nonnegative"):
        finite_sample_conformal_quantile(np.array([np.nan, 2.0]), alpha=0.5)
    for metric in (recall_at_k, ndcg_at_k, mrr_at_k):
        with pytest.raises(ValueError, match="Duplicate"):
            metric(["x", "x"], {"x": 1}, k=2)


def test_finite_sample_conformal_quantile_exact() -> None:
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # ceil((5 + 1) * 0.8) = ceil(4.8) = 5 -> 5.0
    assert finite_sample_conformal_quantile(scores, alpha=0.20) == pytest.approx(5.0)
    # ceil((5 + 1) * 0.5) = 3 -> 3.0
    assert finite_sample_conformal_quantile(scores, alpha=0.50) == pytest.approx(3.0)


def test_retrieval_metrics_exact_and_compare_rankings() -> None:
    ranked = ["d2", "d1", "d4", "d5", "d3"]
    assert recall_at_k(ranked, {"d1", "d3", "d9"}, k=3) == pytest.approx(1.0 / 3.0)
    assert recall_at_k(ranked, {"d1", "d3", "d9"}, k=5) == pytest.approx(2.0 / 3.0)
    assert mrr_at_k(ranked, {"d1", "d3"}, k=5) == pytest.approx(0.5)
    assert mrr_at_k(ranked, {"d99"}, k=5) == pytest.approx(0.0)

    grade_map = {"d1": 2.0, "d2": 1.0}
    expected_dcg = (2.0**1.0 - 1.0) / math.log2(2.0) + (2.0**2.0 - 1.0) / math.log2(3.0)
    expected_idcg = (2.0**2.0 - 1.0) / math.log2(2.0) + (2.0**1.0 - 1.0) / math.log2(3.0)
    assert ndcg_at_k(ranked, grade_map, k=5) == pytest.approx(expected_dcg / expected_idcg)

    comp = compare_rankings(
        baseline_scores=[0.4, 0.5, 0.6, 0.8, 0.2, 0.5],
        candidate_scores=[0.7, 0.5, 0.4, 0.9, 0.6, 0.5],
        languages=["en", "en", "ur", "ur", "ru", "ru"],
        n_bootstrap=500,
        seed=42,
    )
    pooled = comp["pooled"]
    assert pooled["n_queries"] == 6
    assert pooled["improved"] == 3
    assert pooled["same"] == 2
    assert pooled["regressed"] == 1
    assert pooled["ci_95"][0] <= pooled["mean_delta"] <= pooled["ci_95"][1]
    assert set(comp["per_language"].keys()) == {"en", "ru", "ur"}
    assert comp["per_language"]["ur"]["regressed"] == 1


def test_run_synthetic_demo_cli(tmp_path: Path) -> None:
    out_file = tmp_path / "demo_output.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_synthetic_demo.py"),
            "--output",
            str(out_file),
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "100% synthetic reproducible demo" in proc.stdout
    assert out_file.is_file()

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["mode"] == "100% synthetic reproducible demo (no patient data)"
    assert payload["lopo_benchmark"]["leakage_checks"]["participant_disjoint"] is True
    assert payload["conformal_fairness"]["subject_disjoint"] is True
    assert payload["multilingual_retrieval"]["n_queries"] == 12
    assert 0 < payload["runtime_seconds"] < 15.0
