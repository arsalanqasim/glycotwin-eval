"""GlycoTwin Eval: reproducible evaluation harness for longitudinal and retrieval tasks."""

from glycotwin_eval.conformal import evaluate_conformal_fairness, finite_sample_conformal_quantile
from glycotwin_eval.lopo_benchmark import run_lopo_benchmark
from glycotwin_eval.retrieval_metrics import compare_rankings, mrr_at_k, ndcg_at_k, recall_at_k
from glycotwin_eval.synthetic_cgm import (
    COHORTS,
    PREFIX_STAT_NAMES,
    compute_prefix_stats,
    generate_synthetic_cohort,
)

__all__ = [
    "COHORTS",
    "PREFIX_STAT_NAMES",
    "compare_rankings",
    "compute_prefix_stats",
    "evaluate_conformal_fairness",
    "finite_sample_conformal_quantile",
    "generate_synthetic_cohort",
    "mrr_at_k",
    "ndcg_at_k",
    "recall_at_k",
    "run_lopo_benchmark",
]

__version__ = "1.0.0"
