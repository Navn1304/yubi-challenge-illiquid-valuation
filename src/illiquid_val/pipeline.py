"""End-to-end CLI pipeline for training, conformal calibration, evaluation, and benchmarking."""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict

import numpy as np

from .calibration import ConformalCalibrator, evaluate_predictions
from .model import IlliquidSpreadModel
from .simulator import generate_issuer_universe, simulate_market_observations


def run_pipeline(
    n_train: int = 1500,
    n_cal: int = 600,
    n_test: int = 800,
    seed: int = 42,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    shared_issuers = generate_issuer_universe(rng, n_issuers=70, prefix="CORP")

    train_obs = simulate_market_observations(n_train, seed=seed + 1, issuer_universe=shared_issuers)
    cal_obs = simulate_market_observations(n_cal, seed=seed + 2, issuer_universe=shared_issuers)
    test_obs = simulate_market_observations(n_test, seed=seed + 3, issuer_universe=shared_issuers)
    unseen_stress_obs = simulate_market_observations(
        n_test // 2,
        seed=seed + 4,
        stress_regime=True,
        unseen_issuers=True,
    )

    t0 = time.perf_counter()
    model = IlliquidSpreadModel(ridge_alpha=5.0, sigma_ridge_alpha=10.0)
    model.fit(train_obs)
    t_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    calibrator = ConformalCalibrator(model, confidence_levels=(0.50, 0.80, 0.95, 0.99))
    quantiles = calibrator.calibrate(cal_obs)
    t_cal = time.perf_counter() - t1

    # Measure per-bond inference latency on out-of-sample test set
    latencies_ms = []
    test_results = []
    t_batch_start = time.perf_counter()
    for obs in test_obs:
        ts = time.perf_counter()
        test_results.append(calibrator.predict(obs))
        latencies_ms.append((time.perf_counter() - ts) * 1000.0)
    t_batch = time.perf_counter() - t_batch_start

    stress_results = [calibrator.predict(obs) for obs in unseen_stress_obs]

    oos_metrics = evaluate_predictions(test_obs, test_results)
    stress_metrics = evaluate_predictions(unseen_stress_obs, stress_results)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    perf_metrics = {
        "fit_seconds": round(t_fit, 4),
        "calibrate_seconds": round(t_cal, 4),
        "inference_throughput_bonds_per_sec": round(len(test_obs) / max(t_batch, 1e-6), 1),
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
    }

    summary = {
        "config": {"n_train": n_train, "n_cal": n_cal, "n_test": n_test, "seed": seed},
        "conformal_quantiles": {str(k): round(v, 4) for k, v in quantiles.items()},
        "performance": perf_metrics,
        "out_of_sample_metrics": {k: round(v, 4) for k, v in oos_metrics.items()},
        "stress_unseen_issuer_metrics": {k: round(v, 4) for k, v in stress_metrics.items()},
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi Illiquid Asset Valuation & Uncertainty Calibration")
    parser.add_argument("--n-train", type=int, default=1500)
    parser.add_argument("--n-cal", type=int, default=600)
    parser.add_argument("--n-test", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = run_pipeline(n_train=args.n_train, n_cal=args.n_cal, n_test=args.n_test, seed=args.seed)
    print("=== Yubi Illiquid Asset Valuation & Uncertainty Calibration ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
