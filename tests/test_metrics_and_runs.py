"""Tests for shared data loaders, metrics, run helpers, and evaluate.py CLI."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from utils.data import load_pairs
from utils.metrics import compute_metrics
from utils.runs import create_run_dir, save_config, save_metrics, save_predictions


ROOT = Path(__file__).resolve().parent.parent


def test_load_pairs_canonical_and_legacy(tmp_path):
    tsv = tmp_path / "pairs.tsv"
    tsv.write_text(
        "protein_a\tprotein_b\tlabel\nP1\tP2\t1\nP3\tP4\t0\n",
        encoding="utf-8",
    )
    pairs = load_pairs(tsv)
    assert pairs == [("P1", "P2", 1), ("P3", "P4", 0)]


def test_compute_metrics_and_runs_helpers(tmp_path):
    y_true = [1, 1, 0, 0, 0]
    y_score = [0.95, 0.85, 0.20, 0.10, 0.05]
    m = compute_metrics(y_true, y_score)
    assert m["AUPRC"] == 1.0
    assert m["AUROC"] == 1.0
    assert m["F1_Score"] == 1.0
    assert m["Total_Samples"] == 5

    run_dir = create_run_dir("unit_test_run", base_dir=tmp_path)
    save_config(run_dir, {"model": {"name": "example_mlp"}})
    pairs = [("A", "B", 1), ("C", "D", 1), ("E", "F", 0), ("G", "H", 0), ("I", "J", 0)]
    csv_path = save_predictions(run_dir, "c2_test", pairs, y_score)
    save_metrics(run_dir, {"c2_test": m})

    assert (run_dir / "config.yaml").exists()
    assert csv_path.exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "benchmark_summary.csv").exists()

    loaded = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert loaded["c2_test"]["AUPRC"] == 1.0


def test_evaluate_cli_smoke(tmp_path):
    pred_csv = tmp_path / "preds.csv"
    with open(pred_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "pred_score", "true_label"])
        writer.writerow(["P1-P2", 0.9, 1])
        writer.writerow(["P3-P4", 0.8, 1])
        writer.writerow(["P5-P6", 0.2, 0])
        writer.writerow(["P7-P8", 0.1, 0])

    out_dir = tmp_path / "eval_out"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "evaluate.py"),
            "--suite",
            "DeepAraPPI",
            "--c2",
            str(pred_csv),
            "--output_dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AUPRC" in res.stdout
    assert (out_dir / "task2_metrics.txt").exists()
