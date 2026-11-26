"""Measure warm local inference latency, including local SHAP explanations."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from app.predictor import ChurnPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/churnguard_latest.joblib")
    parser.add_argument("--sample", default="examples/sample_customer.json")
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()

    predictor = ChurnPredictor(args.model)
    customer = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    predictor.predict(customer)  # warm-up; excluded from measurements
    timings = []
    for _ in range(args.runs):
        start = time.perf_counter()
        predictor.predict(customer)
        timings.append((time.perf_counter() - start) * 1000)
    print(f"Warm inference + SHAP, n={args.runs}")
    print(f"Median: {statistics.median(timings):.2f} ms")
    print(f"P95: {np.percentile(timings, 95):.2f} ms")
    print(f"Max: {max(timings):.2f} ms")


if __name__ == "__main__":
    main()
