"""Evaluate per-modality calibration on a disjoint judged query file."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
from sklearn.isotonic import IsotonicRegression

from offline.stages.judgments import evaluate


def calibrate(dev, test):
    report = {}
    for mode, rows in test.items():
        if not dev.get(mode):
            raise ValueError(f"Missing calibration data for {mode}")
        x, y = np.asarray(dev[mode]).T
        scores, hits = np.asarray(rows).T
        if len(set(y)) < 2 or len(set(x)) < 2:
            raise ValueError("Calibration needs variation in scores and judgments")
        model = IsotonicRegression(out_of_bounds="clip").fit(x, y)
        probs = model.predict(scores)
        report[mode] = {
            "fit_count": len(y),
            "test_count": len(hits),
            "raw_brier": float(np.mean((scores - hits) ** 2)),
            "calibrated_brier": float(np.mean((probs - hits) ** 2)),
            "scores": model.X_thresholds_.tolist(),
            "probabilities": model.y_thresholds_.tolist(),
        }
    if not report:
        raise ValueError("No ranked results to calibrate")
    return report


def run(fit, holdout, client):
    observations = []
    seen = set()
    for path in (fit, holdout):
        cases = [
            json.loads(line)
            for line in path.read_text(encoding="utf8").splitlines()
            if line.strip()
        ]
        keys = {
            (key, str(value).casefold().strip())
            for case in cases
            for key, value in [
                ("id", case["id"]),
                ("query", case["request"].get("query")),
                (
                    "image",
                    case.get("image_file")
                    or case["request"].get("image_url")
                    or case["request"].get("image"),
                ),
            ]
            if value is not None
        }
        if seen & keys:
            raise ValueError("Overlapping calibration and test queries")
        seen.update(keys)
        group = defaultdict(list)
        evaluate(cases, client, path.parent, observations=group)
        observations.append(group)
    return calibrate(*observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dev", type=Path)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=60, trust_env=False) as client:
        print(json.dumps(run(args.dev, args.test, client), indent=2))
