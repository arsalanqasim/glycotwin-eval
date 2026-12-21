"""Recompute the aggregate paired peak-rise error difference from a private EXP-001 CSV."""
import csv
import sys
import numpy as np


def paired_interval(rows):
    pairs = {}
    for row in rows:
        key = row["model"]
        if key not in ("gbdt_p0", "gbdt_p1_stats") or row["dataset"] != "cgmacros":
            continue
        pair = pairs.setdefault(row["pid"], {})
        if key in pair:
            raise ValueError("Duplicate participant and model")
        pair[key] = float(row["rise_err"])
    if len(pairs) < 2 or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Expected complete participant pairs")
    diff = np.array([p["gbdt_p0"] - p["gbdt_p1_stats"] for p in pairs.values()])
    if not np.isfinite(diff).all():
        raise ValueError("Non-finite error")
    rng = np.random.default_rng(20261030)
    draws = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
    return len(diff), float(diff.mean()), np.percentile(draws, [2.5, 97.5]).tolist()


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as source:
        print(paired_interval(csv.DictReader(source)))
