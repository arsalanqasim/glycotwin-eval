"""End-to-end synthetic reproducible demo CLI for glycotwin-eval."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Avoid thread-pool overhead on tiny synthetic training folds.
if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

# Allow running directly as `python scripts/run_synthetic_demo.py` without editable install.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from glycotwin_eval.conformal import evaluate_conformal_fairness  # noqa: E402
from glycotwin_eval.lopo_benchmark import run_lopo_benchmark  # noqa: E402
from glycotwin_eval.retrieval_metrics import (  # noqa: E402
    compare_rankings,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from glycotwin_eval.synthetic_cgm import generate_synthetic_cohort  # noqa: E402


def _run_synthetic_retrieval_demo(seed: int) -> dict[str, Any]:
    """Run a compact 12-query multilingual (en/ur/ru) retrieval comparison demo."""
    queries: list[dict[str, Any]] = [
        # English (4 queries: 3 improved, 1 same)
        {
            "id": "q-en-01",
            "lang": "en",
            "grades": {"d1": 2.0, "d2": 1.0},
            "base": ["d9", "d8", "d1", "d7", "d2"],
            "cand": ["d1", "d2", "d9", "d8", "d7"],
        },
        {
            "id": "q-en-02",
            "lang": "en",
            "grades": {"d3": 2.0},
            "base": ["d5", "d3", "d6", "d7", "d8"],
            "cand": ["d3", "d5", "d6", "d7", "d8"],
        },
        {
            "id": "q-en-03",
            "lang": "en",
            "grades": {"d4": 2.0, "d10": 1.0},
            "base": ["d4", "d6", "d7", "d8", "d10"],
            "cand": ["d4", "d6", "d7", "d8", "d10"],
        },
        {
            "id": "q-en-04",
            "lang": "en",
            "grades": {"d11": 2.0},
            "base": ["d12", "d13", "d14", "d11", "d15"],
            "cand": ["d12", "d11", "d13", "d14", "d15"],
        },
        # Urdu (4 queries: 2 improved, 1 same, 1 regressed)
        {
            "id": "q-ur-01",
            "lang": "ur",
            "grades": {"u1": 2.0, "u2": 1.0},
            "base": ["u9", "u8", "u7", "u1", "u6"],
            "cand": ["u1", "u9", "u2", "u8", "u7"],
        },
        {
            "id": "q-ur-02",
            "lang": "ur",
            "grades": {"u3": 2.0},
            "base": ["u4", "u5", "u3", "u6", "u7"],
            "cand": ["u3", "u4", "u5", "u6", "u7"],
        },
        {
            "id": "q-ur-03",
            "lang": "ur",
            "grades": {"u10": 2.0},
            "base": ["u10", "u11", "u12", "u13", "u14"],
            "cand": ["u10", "u11", "u12", "u13", "u14"],
        },
        {
            "id": "q-ur-04",
            "lang": "ur",
            "grades": {"u15": 2.0},
            "base": ["u15", "u16", "u17", "u18", "u19"],
            "cand": ["u16", "u15", "u17", "u18", "u19"],
        },
        # Russian (4 queries: 2 improved, 1 same, 1 regressed)
        {
            "id": "q-ru-01",
            "lang": "ru",
            "grades": {"r1": 2.0, "r2": 1.0},
            "base": ["r5", "r6", "r7", "r8", "r1"],
            "cand": ["r1", "r5", "r2", "r6", "r7"],
        },
        {
            "id": "q-ru-02",
            "lang": "ru",
            "grades": {"r3": 2.0},
            "base": ["r9", "r10", "r11", "r12", "r13"],
            "cand": ["r9", "r3", "r10", "r11", "r12"],
        },
        {
            "id": "q-ru-03",
            "lang": "ru",
            "grades": {"r14": 2.0},
            "base": ["r14", "r15", "r16", "r17", "r18"],
            "cand": ["r14", "r15", "r16", "r17", "r18"],
        },
        {
            "id": "q-ru-04",
            "lang": "ru",
            "grades": {"r19": 2.0},
            "base": ["r20", "r19", "r21", "r22", "r23"],
            "cand": ["r20", "r21", "r19", "r22", "r23"],
        },
    ]

    languages = [q["lang"] for q in queries]
    base_ndcg = [ndcg_at_k(q["base"], q["grades"], k=5) for q in queries]
    cand_ndcg = [ndcg_at_k(q["cand"], q["grades"], k=5) for q in queries]
    base_recall = [recall_at_k(q["base"], list(q["grades"].keys()), k=5) for q in queries]
    cand_recall = [recall_at_k(q["cand"], list(q["grades"].keys()), k=5) for q in queries]
    base_mrr = [mrr_at_k(q["base"], list(q["grades"].keys()), k=5) for q in queries]
    cand_mrr = [mrr_at_k(q["cand"], list(q["grades"].keys()), k=5) for q in queries]

    return {
        "n_queries": len(queries),
        "languages": sorted(set(languages)),
        "k": 5,
        "ndcg_at_5": compare_rankings(base_ndcg, cand_ndcg, languages, seed=seed),
        "recall_at_5": compare_rankings(base_recall, cand_recall, languages, seed=seed),
        "mrr_at_5": compare_rankings(base_mrr, cand_mrr, languages, seed=seed),
    }


def run_demo(seed: int = 42, n_participants: int = 36, n_bootstrap: int = 2000) -> dict[str, Any]:
    """Execute the full synthetic evaluation pipeline and return a JSON-serializable report."""
    t0 = time.perf_counter()

    cohort = generate_synthetic_cohort(n_participants=n_participants, seed=seed)
    lopo_full = run_lopo_benchmark(cohort, n_bootstrap=n_bootstrap, seed=seed)
    conformal = evaluate_conformal_fairness(
        generate_synthetic_cohort(n_participants=240, seed=seed + 1), seed=seed,
        alphas=(0.20, 0.10),
    )
    conformal["generation_seed"] = seed + 1
    retrieval = _run_synthetic_retrieval_demo(seed=seed)

    # Strip raw per-window arrays from the compact summary JSON while keeping metrics & CIs
    lopo_summary = {k: v for k, v in lopo_full.items() if k != "participant_predictions"}
    elapsed_s = round(time.perf_counter() - t0, 3)

    return {
        "mode": "100% synthetic reproducible demo (no patient data)",
        "seed": int(seed),
        "runtime_seconds": elapsed_s,
        "cohort_metadata": cohort["metadata"],
        "lopo_benchmark": lopo_summary,
        "conformal_fairness": conformal,
        "multilingual_retrieval": retrieval,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 100% synthetic reproducible glycotwin-eval demo pipeline."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON report.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = run_demo(seed=args.seed)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    models = report["lopo_benchmark"]["models"]
    c80 = report["conformal_fairness"]["results"]["alpha_0.20"]
    ndcg_pooled = report["multilingual_retrieval"]["ndcg_at_5"]["pooled"]

    print(f"Mode: {report['mode']}")
    print(f"Runtime: {report['runtime_seconds']:.3f}s | Seed: {report['seed']}")
    print(
        f"Leakage checks: disjoint={report['lopo_benchmark']['leakage_checks']['participant_disjoint']}, "
        f"cal<eval={report['lopo_benchmark']['leakage_checks']['calibration_strictly_precedes_eval']}"
    )
    print("LOPO Peak-Rise MAE (mg/dL, equal-weight per participant):")
    for m_name in ("training_mean", "ridge", "global_gbdt", "personalized_gbdt"):
        m = models[m_name]
        print(
            f"  {m_name:18s}: {m['mean_mae_mg_dl']:.2f} "
            f"(95% CI [{m['ci_95'][0]:.2f}, {m['ci_95'][1]:.2f}])"
        )
    print(
        "Conformal 80% coverage (pooled -> per_cohort): "
        f"overall {c80['pooled']['overall_coverage']:.3f} -> {c80['per_cohort']['overall_coverage']:.3f} | "
        f"T2D {c80['pooled']['cohorts']['t2d']['coverage']:.3f} -> "
        f"{c80['per_cohort']['cohorts']['t2d']['coverage']:.3f} | "
        f"healthy {c80['pooled']['cohorts']['healthy']['coverage']:.3f} -> "
        f"{c80['per_cohort']['cohorts']['healthy']['coverage']:.3f} | "
        f"max |dev| {c80['pooled']['max_abs_deviation']:.3f} -> "
        f"{c80['per_cohort']['max_abs_deviation']:.3f}"
    )
    print(
        "Retrieval nDCG@5 (12 synthetic queries, en/ur/ru): "
        f"{ndcg_pooled['baseline_mean']:.3f} -> {ndcg_pooled['candidate_mean']:.3f} "
        f"(W/T/L={ndcg_pooled['improved']}/{ndcg_pooled['same']}/{ndcg_pooled['regressed']})"
    )
    if args.output is not None:
        print(f"Wrote report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
