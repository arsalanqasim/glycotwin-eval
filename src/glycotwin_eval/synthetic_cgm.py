"""Deterministic synthetic CGM cohort generator with 48h calibration prefixes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

COHORTS: tuple[str, ...] = ("healthy", "prediabetes", "t2d")

PREFIX_STAT_NAMES: tuple[str, ...] = (
    "mean",
    "std",
    "cv",
    "median",
    "p10",
    "p90",
    "iqr",
    "min",
    "max",
    "tar_180",
    "tbr_70",
    "range",
)

CALIBRATION_HOURS: float = 48.0
SAMPLE_INTERVAL_HOURS: float = 0.25  # 15-minute CGM sampling

_COHORT_PRIORS: dict[str, dict[str, float]] = {
    "healthy": {
        "baseline_mean": 95.0,
        "baseline_sd": 6.0,
        "carb_sens_mean": 0.65,
        "carb_sens_sd": 0.14,
        "carb_sens_min": 0.35,
        "variability_mean": 8.0,
        "variability_sd": 1.8,
        "variability_min": 4.0,
        "meal_noise_mean": 5.0,
        "meal_noise_sd": 0.9,
        "meal_noise_min": 3.0,
        "circadian_amp": 5.0,
    },
    "prediabetes": {
        "baseline_mean": 115.0,
        "baseline_sd": 8.0,
        "carb_sens_mean": 1.05,
        "carb_sens_sd": 0.20,
        "carb_sens_min": 0.65,
        "variability_mean": 14.0,
        "variability_sd": 2.8,
        "variability_min": 8.0,
        "meal_noise_mean": 11.5,
        "meal_noise_sd": 1.8,
        "meal_noise_min": 7.0,
        "circadian_amp": 8.5,
    },
    "t2d": {
        "baseline_mean": 145.0,
        "baseline_sd": 12.0,
        "carb_sens_mean": 1.60,
        "carb_sens_sd": 0.30,
        "carb_sens_min": 1.0,
        "variability_mean": 24.0,
        "variability_sd": 4.5,
        "variability_min": 14.0,
        "meal_noise_mean": 21.5,
        "meal_noise_sd": 3.0,
        "meal_noise_min": 14.0,
        "circadian_amp": 12.5,
    },
}


def compute_prefix_stats(readings: np.ndarray) -> dict[str, float]:
    """Compute 12 glucose summary statistics strictly from a 48h calibration prefix.

    Parameters
    ----------
    readings:
        1D array of CGM glucose readings (mg/dL) from the calibration prefix only.
    """
    arr = np.asarray(readings, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("readings must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("readings must contain only finite values")

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=0))
    cv = float(std / mean) if mean > 0.0 else 0.0
    p10, p25, median, p75, p90 = (
        float(v) for v in np.percentile(arr, [10.0, 25.0, 50.0, 75.0, 90.0])
    )
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    tar_180 = float(np.mean(arr > 180.0) * 100.0)
    tbr_70 = float(np.mean(arr < 70.0) * 100.0)

    return {
        "mean": mean,
        "std": std,
        "cv": cv,
        "median": median,
        "p10": p10,
        "p90": p90,
        "iqr": float(p75 - p25),
        "min": min_val,
        "max": max_val,
        "tar_180": tar_180,
        "tbr_70": tbr_70,
        "range": float(max_val - min_val),
    }


def _simulate_calibration_trace(
    rng: np.random.Generator,
    timestamps_h: np.ndarray,
    baseline: float,
    carb_sensitivity: float,
    variability: float,
    circadian_amp: float,
    circadian_phase: float,
) -> np.ndarray:
    """Generate a realistic 48h CGM prefix reflecting participant physiology."""
    n_steps = timestamps_h.size
    circadian = circadian_amp * np.sin(2.0 * math.pi * (timestamps_h - circadian_phase) / 24.0)

    # AR(1) glycemic drift
    rho = 0.86
    innovation_sd = variability * math.sqrt(1.0 - rho**2) * 0.55
    drift = np.zeros(n_steps, dtype=np.float64)
    for t in range(1, n_steps):
        drift[t] = rho * drift[t - 1] + rng.normal(0.0, innovation_sd)

    # Six calibration-period meal excursions across 48h (breakfast, lunch, dinner x 2 days)
    meal_times_h = np.array([8.0, 13.0, 19.0, 32.0, 37.0, 43.0]) + rng.uniform(-0.75, 0.75, size=6)
    excursion = np.zeros(n_steps, dtype=np.float64)
    for m_time in meal_times_h:
        carbs = float(rng.uniform(35.0, 85.0))
        peak = carb_sensitivity * (carbs**1.04) * float(rng.uniform(0.85, 1.15))
        dt = timestamps_h - m_time
        active = dt > 0.0
        # Gamma-like postprandial curve peaking near 1.0 hour post-meal
        tau = 0.85
        excursion[active] += peak * (dt[active] / tau) * np.exp(1.0 - dt[active] / tau)

    readings = baseline + circadian + drift + excursion + rng.normal(0.0, 2.2, size=n_steps)
    return np.clip(readings, 48.0, 360.0)


def _expected_peak_rise(
    carbs_g: float,
    pre_meal_glucose: float,
    time_of_day_h: float,
    trend_mg_dl_per_15m: float,
    baseline: float,
    carb_sensitivity: float,
) -> float:
    """Nonlinear postprandial peak glucose rise driven by meal + personal physiology."""
    # Morning insulin resistance factor peaks around 8:00 AM
    circadian_factor = 1.0 + 0.16 * math.cos(2.0 * math.pi * (time_of_day_h - 8.0) / 24.0)
    # Diminishing marginal return at very high carb loads
    carb_response = carb_sensitivity * (1.12 * carbs_g - 0.0022 * (carbs_g**2))
    # Modest personal baseline & pre-meal trend interaction
    trend_effect = 1.35 * trend_mg_dl_per_15m
    premeal_offset = -0.10 * (pre_meal_glucose - baseline)
    return max(2.0, carb_response * circadian_factor + trend_effect + premeal_offset)


def generate_synthetic_cohort(
    n_participants: int = 36,
    seed: int = 42,
    meals_per_participant: int = 16,
) -> dict[str, Any]:
    """Generate a deterministic synthetic CGM cohort across healthy, prediabetes, and t2d.

    Every participant has:
      - A 48-hour calibration prefix strictly preceding evaluation (t < 48h).
      - Post-calibration meal windows strictly after calibration (t >= 48h).
      - Heteroscedastic meal-response noise: healthy < prediabetes < t2d.
    """
    if n_participants < 3 or n_participants % len(COHORTS) != 0:
        raise ValueError(
            f"n_participants must be a positive multiple of {len(COHORTS)}, got {n_participants}"
        )
    if meals_per_participant < 1:
        raise ValueError("meals_per_participant must be >= 1")

    rng = np.random.default_rng(seed)
    per_cohort = n_participants // len(COHORTS)
    cal_timestamps = np.arange(0.0, CALIBRATION_HOURS, SAMPLE_INTERVAL_HOURS, dtype=np.float64)

    participants: list[dict[str, Any]] = []
    idx = 0
    for cohort in COHORTS:
        prior = _COHORT_PRIORS[cohort]
        for _ in range(per_cohort):
            idx += 1
            pid = f"SYN-{cohort[:3].upper()}-{idx:03d}"

            baseline = float(
                np.clip(rng.normal(prior["baseline_mean"], prior["baseline_sd"]), 76.0, 200.0)
            )
            carb_sensitivity = float(
                max(
                    prior["carb_sens_min"],
                    rng.normal(prior["carb_sens_mean"], prior["carb_sens_sd"]),
                )
            )
            variability = float(
                max(
                    prior["variability_min"],
                    rng.normal(prior["variability_mean"], prior["variability_sd"]),
                )
            )
            meal_noise_std = float(
                max(
                    prior["meal_noise_min"],
                    rng.normal(prior["meal_noise_mean"], prior["meal_noise_sd"]),
                )
            )
            circadian_phase = float(rng.uniform(2.0, 6.0))

            cal_readings = _simulate_calibration_trace(
                rng=rng,
                timestamps_h=cal_timestamps,
                baseline=baseline,
                carb_sensitivity=carb_sensitivity,
                variability=variability,
                circadian_amp=prior["circadian_amp"],
                circadian_phase=circadian_phase,
            )
            prefix_stats = compute_prefix_stats(cal_readings)

            # Generate post-calibration meal windows strictly at t >= 48.0h
            meal_windows: list[dict[str, float]] = []
            slot_hours = (7.5, 12.5, 18.5)
            for m_idx in range(meals_per_participant):
                day_offset = 2 + (m_idx // len(slot_hours))
                base_tod = slot_hours[m_idx % len(slot_hours)]
                jitter = float(rng.uniform(-0.75, 0.75))
                timestamp_h = float(day_offset * 24.0 + base_tod + jitter)
                if timestamp_h < CALIBRATION_HOURS:
                    timestamp_h = CALIBRATION_HOURS + 0.5
                tod_h = float(timestamp_h % 24.0)
                angle = 2.0 * math.pi * tod_h / 24.0

                carbs_g = float(np.clip(rng.normal(58.0, 22.0), 15.0, 125.0))
                circadian_val = prior["circadian_amp"] * math.sin(
                    2.0 * math.pi * (timestamp_h - circadian_phase) / 24.0
                )
                pre_meal_glucose = float(
                    np.clip(
                        baseline + circadian_val + rng.normal(0.0, variability * 0.55),
                        55.0,
                        280.0,
                    )
                )
                trend = float(np.clip(rng.normal(0.0, 2.5 + 0.08 * variability), -12.0, 12.0))

                expected = _expected_peak_rise(
                    carbs_g=carbs_g,
                    pre_meal_glucose=pre_meal_glucose,
                    time_of_day_h=tod_h,
                    trend_mg_dl_per_15m=trend,
                    baseline=baseline,
                    carb_sensitivity=carb_sensitivity,
                )
                noise = float(rng.normal(0.0, meal_noise_std))
                peak_rise = float(max(0.0, expected + noise))

                meal_windows.append(
                    {
                        "timestamp_h": timestamp_h,
                        "pre_meal_glucose": pre_meal_glucose,
                        "carbs_g": carbs_g,
                        "time_of_day_h": tod_h,
                        "tod_sin": float(math.sin(angle)),
                        "tod_cos": float(math.cos(angle)),
                        "trend_mg_dl_per_15m": trend,
                        "peak_rise_mg_dl": peak_rise,
                    }
                )

            participants.append(
                {
                    "participant_id": pid,
                    "cohort": cohort,
                    "latent_params": {
                        "baseline_mg_dl": baseline,
                        "carb_sensitivity": carb_sensitivity,
                        "variability_mg_dl": variability,
                        "meal_noise_std_mg_dl": meal_noise_std,
                    },
                    "calibration_timestamps_h": cal_timestamps.tolist(),
                    "calibration_readings": cal_readings.tolist(),
                    "prefix_stats": prefix_stats,
                    "meal_windows": meal_windows,
                }
            )

    return {
        "metadata": {
            "mode": "100% synthetic reproducible demo (no patient data)",
            "seed": int(seed),
            "n_participants": int(n_participants),
            "meals_per_participant": int(meals_per_participant),
            "total_meal_windows": int(n_participants * meals_per_participant),
            "calibration_hours": CALIBRATION_HOURS,
            "cohorts": {c: per_cohort for c in COHORTS},
            "prefix_stat_names": list(PREFIX_STAT_NAMES),
        },
        "participants": participants,
    }
