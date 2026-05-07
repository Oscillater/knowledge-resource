import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_eval_dummy(tmp_path):
    out = tmp_path / "metrics.json"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_eval.py"),
            "--scorer",
            "prf",
            "--predictions",
            str(ROOT / "tests" / "fixtures" / "dummy_predictions.jsonl"),
            "--gold",
            str(ROOT / "tests" / "fixtures" / "dummy_gold.jsonl"),
            "--level",
            "atom",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert res.returncode == 0, res.stderr
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert "citation" in metrics and "trust_classification" in metrics
    assert 0.0 <= metrics["citation"]["f1"] <= 1.0
    # error file produced
    err = out.with_name("metrics_errors.jsonl")
    assert err.exists()
