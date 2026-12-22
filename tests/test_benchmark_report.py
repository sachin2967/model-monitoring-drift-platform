"""The committed synthetic benchmark report must be reproducible from the script."""

import json
from pathlib import Path

from scripts.run_drift_experiments import run_experiments

ROOT = Path(__file__).resolve().parent.parent


def test_benchmark_script_reproduces_committed_report(tmp_path, capsys):
    report = run_experiments(tmp_path / "report.json")
    committed = json.loads((ROOT / "reports" / "drift_benchmark_report.json").read_text("utf-8"))
    assert report == committed
    concept = next(
        w for w in report["simulated_windows"] if w["scenario"] == "concept_drift"
    )
    # Concept drift leaves inputs unchanged: no drift alert despite lower F1.
    assert concept["drift_status"] == "HEALTHY"
