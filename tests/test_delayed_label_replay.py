"""Delayed-label replay invariants and the HTTP reporting contract."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from api.app import app
from scripts.replay_delayed_labels import at_checkpoint, replay_fixture, run_replay


def test_replay_separates_drift_and_delayed_label_performance(tmp_path):
    report = run_replay(tmp_path)
    assert report == run_replay(tmp_path)
    windows = report["windows"]
    stable, inputs, scores, concept = (
        windows[name]
        for name in ("stable", "input_shift", "score_shift", "concept_shift")
    )

    for window in windows.values():
        checkpoints = window["checkpoints"]
        assert [row["received_label_rows"] for row in checkpoints] == [0, 20, 50, 90]
        assert [row["labels_pending_minimum_age"] for row in checkpoints] == [
            0,
            20,
            0,
            0,
        ]
        assert [row["labeled_rows"] for row in checkpoints] == [0, 0, 50, 90]
        assert [row["coverage"] for row in checkpoints] == [0.0, 0.0, 0.5, 0.9]
        assert "average_precision" not in checkpoints[1]

    drift = "distribution_diagnostics"
    assert stable[drift] == concept[drift]
    assert stable[drift]["overall_status"] == "HEALTHY"
    assert inputs[drift]["flagged_inputs"] == ["V1"]
    assert not inputs[drift]["score_drift"]["flagged"]
    assert scores[drift]["flagged_inputs"] == []
    assert scores[drift]["score_drift"]["flagged"]
    stable_late, concept_late = [
        window["checkpoints"][-1] for window in (stable, concept)
    ]
    assert stable_late["roc_auc"] > 0.7
    assert concept_late["roc_auc"] < 0.3
    assert scores["checkpoints"][-1]["roc_auc"] == pytest.approx(stable_late["roc_auc"])
    assert report["mismatched_reference"]["rejected"]


def test_api_persists_coverage_and_rejects_valid_mismatched_reference(
    tmp_path, monkeypatch
):
    reference, windows = replay_fixture()
    reference_path = tmp_path / "reference.json"
    monkeypatch.setenv("FRAUD_REFERENCE_PATH", str(reference_path))
    monkeypatch.setenv("APP_ENV", "production")
    key = "test-pilot-key-" * 3
    monkeypatch.setenv("DRIFT_API_KEY", key)
    monkeypatch.setenv("DRIFT_STATE_PATH", str(tmp_path / "reports.sqlite3"))

    def configure(document):
        content = json.dumps(document).encode()
        reference_path.write_bytes(content)
        monkeypatch.setenv(
            "FRAUD_REFERENCE_SHA256", hashlib.sha256(content).hexdigest()
        )

    configure(reference)
    body = at_checkpoint(windows["stable"], 2).model_dump(mode="json")
    with TestClient(app, headers={"X-API-Key": key}) as client:
        response = client.post("/api/monitor/fraud-window", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        labels = report["label_performance"]
        assert (
            labels["received_label_rows"],
            labels["labels_pending_minimum_age"],
        ) == (20, 20)
        assert labels["labeled_rows"] == 0
        assert client.get(f"/api/reports/{report['report_id']}").json() == report

        configure({**reference, "model_version": "0" * 64})
        rejected = client.post("/api/monitor/fraud-window", json=body)
        assert rejected.status_code == 422, rejected.text
        assert "do not match the reference" in rejected.json()["detail"]
