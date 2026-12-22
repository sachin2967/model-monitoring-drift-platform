"""Replay controlled fraud monitoring windows with staggered synthetic labels."""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.drift.fraud import FEATURE_NAMES, FraudReference, FraudWindow, PredictionEvent

SEED = 42
ROWS = 100
MINIMUM_AGE = timedelta(hours=4)
CHECKPOINTS = (0.5, 2, 12, 48)
EPOCH = datetime(2020, 1, 1, tzinfo=UTC)
MODEL_VERSION = hashlib.sha256(b"delayed-label-monitoring-synthetic-v1").hexdigest()


def replay_fixture():
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(ROWS, len(FEATURE_NAMES)))
    features[:, -1] = rng.lognormal(mean=3, sigma=1, size=ROWS)
    scores = rng.uniform(0.02, 0.98, size=ROWS)
    labels = rng.binomial(1, scores)
    arrivals = np.zeros(ROWS, dtype=int)
    order = rng.permutation(ROWS)
    arrivals[order[:20]] = 1
    arrivals[order[20:50]] = 6
    arrivals[order[50:90]] = 36

    snapshot = {
        "schema_version": "fraud-reference-v1",
        "feature_version": "ulb-pca-v1",
        "source": "controlled synthetic reference; no fitted fraud model or live records",
        "model_version": MODEL_VERSION,
        "threshold": 0.5,
        "feature_names": FEATURE_NAMES,
        "records": features.tolist(),
        "scores": scores.tolist(),
    }
    shifted_inputs = features.copy()
    shifted_inputs[:, 0] += 4.5
    scenarios = (
        ("stable", features, scores, labels),
        ("input_shift", shifted_inputs, scores, labels),
        ("score_shift", features, 0.65 + 0.35 * scores, labels),
        ("concept_shift", features, scores, 1 - labels),
    )
    windows = {}
    for group, (name, inputs, predictions, outcomes) in enumerate(scenarios):
        starts_at = EPOCH + timedelta(days=3 * group)
        events = []
        for index, (row, score, label, delay) in enumerate(
            zip(inputs, predictions, outcomes, arrivals, strict=True)
        ):
            created_at = starts_at + timedelta(seconds=index)
            event_id = f"{name}-{index}"
            events.append(
                PredictionEvent(
                    cursor=group * ROWS + index + 1,
                    prediction_id=event_id,
                    transaction_id=f"txn-{event_id}",
                    created_at=created_at,
                    model_version=MODEL_VERSION,
                    feature_version="ulb-pca-v1",
                    threshold=0.5,
                    score=score,
                    features=row.tolist(),
                    label=int(label) if delay else None,
                    label_available_at=created_at + timedelta(hours=int(delay))
                    if delay
                    else None,
                    label_source="synthetic_fixture" if delay else None,
                )
            )
        windows[name] = events
    return snapshot, windows


def at_checkpoint(events, hours):
    return FraudWindow(
        schema_version="fraud-events-v1",
        as_of=events[-1].created_at + timedelta(hours=hours),
        minimum_label_age_seconds=int(MINIMUM_AGE.total_seconds()),
        events=events,
    )


def drift_summary(report):
    diagnostics = report["distribution_diagnostics"]
    score = next(
        row for row in diagnostics["reports"] if row["feature_name"] == "model_score"
    )
    return {
        "overall_status": diagnostics["overall_status"],
        "flagged_inputs": [
            row["feature_name"]
            for row in diagnostics["reports"]
            if row["feature_name"] != "model_score" and row["drift_detected"]
        ],
        "score_drift": {"flagged": score["drift_detected"], "psi": score["psi_score"]},
    }


def run_replay(directory):
    snapshot, windows = replay_fixture()
    path = directory / "reference.json"
    path.write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
    reference = FraudReference(path)
    results = {}
    for name, events in windows.items():
        observations = [
            reference.evaluate(at_checkpoint(events, hours)) for hours in CHECKPOINTS
        ]
        distributions = [drift_summary(observation) for observation in observations]
        if any(drift != distributions[0] for drift in distributions[1:]):
            raise RuntimeError(f"Label timing changed the drift summary in {name}.")
        results[name] = {
            "rows": len(events),
            "predictions_start_at": events[0].created_at.isoformat(),
            "predictions_end_at": events[-1].created_at.isoformat(),
            "distribution_diagnostics": distributions[0],
            "checkpoints": [
                {
                    "hours_after_window": hours,
                    "as_of": observation["as_of"],
                    **observation["label_performance"],
                }
                for hours, observation in zip(CHECKPOINTS, observations, strict=True)
            ],
        }

    # Use a valid reference file declaring a different model identity.
    mismatch_path = directory / "mismatched_reference.json"
    mismatch_path.write_text(
        json.dumps({**snapshot, "model_version": "0" * 64}, allow_nan=False),
        encoding="utf-8",
    )
    try:
        FraudReference(mismatch_path).evaluate(
            at_checkpoint(windows["stable"], CHECKPOINTS[0])
        )
    except ValueError as exc:
        rejection = str(exc)
    else:
        raise RuntimeError("A mismatched reference unexpectedly accepted the cohort.")
    return {
        "scope": "deterministic synthetic replay; no live fraud records or production alert-rate estimate",
        "seed": SEED,
        "model_version": MODEL_VERSION,
        "reference_version": reference.version,
        "minimum_prediction_age_hours": MINIMUM_AGE.total_seconds() / 3600,
        "arrival_schedule": {"1h": 20, "6h": 30, "36h": 40, "unobserved": 10},
        "windows": results,
        "mismatched_reference": {"rejected": True, "reason": rejection},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports" / "delayed_label_replay_report.json"
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="monitoring-replay-") as temporary:
        result = run_replay(Path(temporary))
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
