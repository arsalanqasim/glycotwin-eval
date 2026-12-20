"""Pure-NumPy information retrieval metrics and paired ranking comparison."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str],
    k: int = 5,
) -> float:
    """Compute Recall@k for a single query ranking."""
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Duplicate document ID in ranking")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    hits = len(rel.intersection(ranked_ids[:k]))
    return float(hits / len(rel))


def ndcg_at_k(
    ranked_ids: Sequence[str],
    grade_map: Mapping[str, float],
    k: int = 5,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (nDCG@k) with exponential gains."""
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Duplicate document ID in ranking")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not grade_map:
        return 0.0

    def _dcg(gains: np.ndarray) -> float:
        if gains.size == 0:
            return 0.0
        discounts = np.log2(np.arange(2, gains.size + 2, dtype=np.float64))
        return float(np.sum((np.power(2.0, gains) - 1.0) / discounts))

    actual_gains = np.array([float(grade_map.get(doc_id, 0.0)) for doc_id in ranked_ids[:k]])
    ideal_gains = np.sort(np.array([max(0.0, float(v)) for v in grade_map.values()]))[::-1][:k]
    ideal_dcg = _dcg(ideal_gains)
    if ideal_dcg <= 0.0:
        return 0.0
    return float(_dcg(actual_gains) / ideal_dcg)


def mrr_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str],
    k: int = 5,
) -> float:
    """Compute Mean Reciprocal Rank (MRR@k) for a single query ranking."""
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("Duplicate document ID in ranking")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    for rank_idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in rel:
            return float(1.0 / rank_idx)
    return 0.0


def _summarize_slice(
    base: np.ndarray,
    cand: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
    tol: float = 1e-12,
) -> dict[str, Any]:
    diffs = cand - base
    n = diffs.size
    boot_idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(diffs[boot_idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    improved = int(np.sum(diffs > tol))
    regressed = int(np.sum(diffs < -tol))
    same = int(n - improved - regressed)
    return {
        "n_queries": int(n),
        "baseline_mean": float(np.mean(base)),
        "candidate_mean": float(np.mean(cand)),
        "mean_delta": float(np.mean(diffs)),
        "ci_95": [float(ci_low), float(ci_high)],
        "improved": improved,
        "same": same,
        "regressed": regressed,
    }


def compare_rankings(
    baseline_scores: Sequence[float] | np.ndarray,
    candidate_scores: Sequence[float] | np.ndarray,
    languages: Sequence[str],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare paired query scores with pooled/per-language bootstrap CIs and win/tie/loss."""
    base = np.asarray(baseline_scores, dtype=np.float64)
    cand = np.asarray(candidate_scores, dtype=np.float64)
    langs = list(languages)

    if base.ndim != 1 or cand.ndim != 1:
        raise ValueError("baseline_scores and candidate_scores must be 1D arrays")
    if not (base.size == cand.size == len(langs)) or base.size == 0:
        raise ValueError(
            "baseline_scores, candidate_scores, and languages must have equal non-zero length"
        )

    rng = np.random.default_rng(seed)
    pooled = _summarize_slice(base, cand, n_bootstrap=n_bootstrap, rng=rng)

    per_language: dict[str, dict[str, Any]] = {}
    for lang in sorted(set(langs)):
        mask = np.array([entry == lang for entry in langs], dtype=bool)
        per_language[lang] = _summarize_slice(
            base[mask], cand[mask], n_bootstrap=n_bootstrap, rng=rng
        )

    return {
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "pooled": pooled,
        "per_language": per_language,
    }
