# glycotwin-eval

[![CI](https://github.com/arsalanqasim/glycotwin-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/arsalanqasim/glycotwin-eval/actions/workflows/ci.yml)

**Live Interactive Showcase:** [https://arsalanqasim.github.io/glycotwin-eval/](https://arsalanqasim.github.io/glycotwin-eval/)

Public, reproducible evaluation repository and static benchmark showcase for **GlycoTwin** — covering verified aggregate metrics across post-meal glucose forecasting, time-series foundation models (TSFMs), AI-READI scale & conformal fairness, multilingual EN/UR/RU RAG reranking, Pakistani dish vision, and structured failure analyses.

---

## Project Boundary: Deployed FYP App vs. Offline Research Lab

This repository explicitly separates what shipped in the capstone demo from the offline research lab:

| Scope | Ownership | What's Inside | Deployment Status |
| --- | --- | --- | --- |
| **Deployed FYP App** | Two-person capstone at COMSATS University Islamabad | FastAPI backend services for meal logging, glucose forecasting (optional LightGBM path), hybrid EN/UR/RU RAG coach (MiniLM + BM25 + TF-IDF) with pre/post-generation safety checks, Dockerized Azure demo with PostgreSQL & Redis | Deployed capstone demo |
| **Offline Research Lab (47 numbered studies)** | Solely owned by **Arsalan Qasim** | Controlled LOPO evaluations, 10 TSFM families benchmarked, AI-READI scale & split-conformal fairness audit, multilingual reranking & CPU latency studies, Pakistani dish vision benchmarks, and failure analyses | **Offline only** (not deployed unless explicitly noted) |

**Arsalan Qasim's ownership:** Backend services & Azure deployment, ML forecasting pipelines, multilingual retrieval & safety evaluation, and the complete 47-study offline research lab.

---

[Browse all 47 research questions](docs/EXPERIMENTS.md), including studies stopped before training. Selected lab results are published as aggregates. The synthetic harness demonstrates the methods independently.

## Verified Headline Benchmarks

> **Metric Separation Notice:** Post-meal **rise MAE** (Track A: CGMacros / Shanghai T2D) and **ambient glucose MAE** (Track A/Scale: AI-READI, no meal logs) measure different prediction targets under different protocols. They are intentionally reported in separate sections and must never be pooled or compared directly.

### 1. Post-Meal Rise Forecasting (LOPO, post-48h windows)

| Cohort | Best Model | Rise MAE (mg/dL) | 95% CI | Best TSFM (Chronos-2 FT+carb) | Paired Δ (TSFM − P1) |
| --- | --- | --- | --- | --- | --- |
| **CGMacros** (45 subj, 1,132 windows, known carbs, 5-min CGM) | Personalized LightGBM (`gbdt_p1_stats`) | **30.17** | [26.67, 34.41] | 31.95 [28.25, 35.92] | +1.78 [−1.00, +4.57] (tie) |
| **Shanghai T2D** (102 subj, 2,324 windows, est. carbs, 15-min CGM) | Personalized LightGBM (`gbdt_p1_stats`) | **30.92** | [28.67, 33.34] | 33.75 [31.15, 36.45] | +2.82 [+1.23, +4.47] (P1 better) |

- 10 TSFM families benchmarked (`EXP-010/019/020/029/031/033/044/045`). Known-future carb covariates drove 8/8 significant gains in `EXP-020` (CGMacros FT+cov `−12.53 mg/dL` vs FT), yet local LightGBM remained champion on both cohorts.
- **Paired personalization check (CGMacros).** Comparing baseline and personalized LightGBM on the same 45 participants gave a mean peak-rise MAE reduction of 2.49 mg/dL (95% paired bootstrap interval −0.47 to 5.71). The interval includes zero. This is a separate comparison from the TSFM column above. After installation, run `python -m glycotwin_eval.paired_rise path/to/metrics_by_patient_cgmacros.csv` on the authorized EXP-001 export (`dataset,pid,model,rise_err`). The script resamples participant differences 10,000 times with seed 20261030. Participant rows remain private.
- CGMacros P1 secondary metrics: `iAUC120 1898.8 [1702.2, 2123.8]`, peak-time `40.0 [37.2, 43.1] min`. Shanghai T2D P1: `iAUC120 1995.7 [1851.8, 2145.5]`, peak-time `47.6 [45.2, 49.9] min`.

### 2. AI-READI Ambient Glucose Scale & Conformal Fairness (`EXP-046`, `EXP-047`)

- **Cohort:** `3,925` subjects / `708,058` anchors (T2D `1,737`, Prediabetes `1,036`, Healthy `1,152`), ambient forecasting without meal logs (`≈$0.10` Azure VM session).
- **Personalization (`A1 − A0`):** All **9/9** cohort × horizon cells statistically significant. Largest gain: T2D `+120 min` `24.37 → 22.99 mg/dL` (`−1.387 [−1.507, −1.266]`, persistence `27.18`).
- **Horizon rule (`EXP-047`):** GBDT beat Ridge at every horizon including `+30 min` (`11.03` vs `11.50`, `Δ +0.474 [0.448, 0.500]`).
- **Conformal fairness failure:** Pooled split-conformal coverage appeared near-nominal (`80%`: `80.0–80.4%`; `90%`: `89.9–90.2%`), **yet 6/24 cells fell outside ±5 pts**:
  - `+60 min` @ 80% target: T2D **`74.3%`** vs Healthy **`85.9%`** (width `47.2 mg/dL`)
  - `+120 min` @ 80% target: T2D **`72.3%`** vs Healthy **`88.7%`** (width `57.9 mg/dL`)
  - `+120 min` @ 90% target: T2D **`84.7%`** vs Healthy **`95.7%`** (width `83.7 mg/dL`)

### 3. Multilingual RAG Reranking & Latency (`EXP-040`, 180 Qs, 105-entry corpus)

| Model | Pooled R@5 ≥ 1 | EN | UR | RU | Δ vs Shipped | Status |
| --- | --- | --- | --- | --- | --- | --- |
| **Shipped hybrid** (MiniLM + BM25 + TF-IDF) | **54.62%** | 60.92% | 52.11% | 50.83% | — | Shipped |
| **Nemotron-3.5-Rerank-1B (top-20)** | **60.39%** | 66.30% | 58.99% | 55.88% | **+5.8 pts [+3.3, +8.3]** | Lab-only (`~19s/query` CPU) |
| Nemotron-3.5-Rerank-1B (top-10) | 59.32% | 65.98% | 57.61% | 54.37% | +4.7 pts | Lab-only (`~10s/query` CPU) |
| Qwen3-0.6B untrained (top-20) | 49.64% | 59.99% | 46.74% | 42.20% | −5.0 pts [−8.7, −1.3] | Rejected |
| Mavkif mT5 reranker (top-20) | 46.03% | 51.33% | 42.02% | 44.74% | −8.6 pts [−13.3, −4.1] | Rejected |

- Question-level top-20 vs shipped: **49 improved / 115 unchanged / 16 regressed** (EN `20/32/8`, UR `15/41/4`, RU `14/42/4`).
- Roman Urdu gain on the smaller lab-only-graded subset was inconclusive (`+1.5 pts [−5.7, +8.9]`).

### 4. Pakistani Dish Vision (`EXP-004`, `EXP-021`, `EXP-022`)

| Split | Top Model | Top-1 | Top-3 | Top-5 | Notable Finding |
| --- | --- | --- | --- | --- | --- |
| **Pool T SMF test** (1,466 imgs, 54 classes) | Linear head on frozen CLIP | **70.8%** | **89.4%** | **93.8%** | Paired top-5 gain `+13.6 pts [11.7, 15.8]` vs ViT-B/32 ZS (`80.2%`) |
| **Common 15-class** (n=414) | Trained CLIP head | **73.2%** | — | **92.0%** | Open-weights `GlycoCare+` hit `45.4%` top-1 (`43.4%` on 2,699 SMF imgs), refuting its claimed `87.5%` |

---

## Key Failure Analyses & Engineering Decisions

1. **16 Multilingual Retrieval Regressions (`EXP-040`)** — Even the winning reranker regressed 16/180 queries (8 EN, 4 UR, 4 RU); held unshipped pending independent human judgments.
2. **CPU Latency Bottleneck (`EXP-040`)** — `1.046 s/pair × 18.13 avg pairs ≈ 19s/query` on CPU; kept out of production chat.
3. **T2D Conformal Undercoverage (`EXP-047`)** — Aggregate 80% coverage hid `72.3%` T2D vs `88.7%` healthy at `+120 min`; per-cohort calibration required.
4. **60-min Pre-Meal Gap Cliff (`EXP-008`)** — Contiguous 60-min CGM dropout ending at meal start caused 100% window attrition (binary cliff failure).
5. **Monocular Depth Portion Failure (`EXP-016`)** — 3 depth families × 2 formulations failed ≤20% MAPE (palao `59.4–73.7%`); closed on evidence.

---

## Quick Start (Reproducible Synthetic Demo)

Run the zero-data LOPO forecasting, split-conformal fairness, and multilingual retrieval demo locally in 3 commands:

```bash
python -m pip install -e ".[dev]"
python scripts/run_synthetic_demo.py --output data/synthetic_demo_output.json
python scripts/build_showcase.py
```

The 36-person LOPO comparison uses the training-fold mean peak rise as its constant baseline. The interval audit uses a separate 240-person synthetic sample. Within each cohort, 40 participants train a fresh model, 20 calibrate its intervals and 20 test them. One first post-prefix meal per calibration or test participant avoids treating correlated meals as independent observations. The reported coverage is empirical and can vary substantially with only 20 test participants per cohort. Calibration rejects ranks above the available sample size.

Retrieval metrics reject duplicate document IDs. Regenerating synthetic outputs does not change any research aggregates.

The final command regenerates [`docs/index.html`](docs/index.html) from [`data/verified_results.json`](data/verified_results.json) and embeds `data/synthetic_demo_output.json` when present.

---

## Privacy & License Notice

- **Zero private or clinical data:** This repository contains no raw patient records, no CGM traces, no private question text, and no API credentials.
- **License governance:** SMF-trained vision weights are intentionally excluded because the dataset license prohibits redistribution. Scraped web food images also do not represent real household smartphone photography.
- **Aggregate evidence only:** All research numbers in [`data/verified_results.json`](data/verified_results.json) are verified aggregate summaries from controlled offline experiments.
