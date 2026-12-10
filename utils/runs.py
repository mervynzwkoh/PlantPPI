"""Lightweight local experiment run directory helpers."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple, Union

import pandas as pd
import yaml


def create_run_dir(exp_name: str, base_dir: Union[str, Path] = "runs") -> Path:
    """Create and return `runs/<exp_name>/`."""
    run_dir = Path(base_dir) / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_config(run_dir: Union[str, Path], config: Dict[str, Any]) -> Path:
    """Persist resolved experiment configuration as YAML."""
    out_path = Path(run_dir) / "config.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return out_path


def save_predictions(
    run_dir: Union[str, Path],
    split_name: str,
    pairs: Sequence[Tuple[str, str, int]],
    scores: Sequence[float],
) -> Path:
    """Write standardized `pair_id,pred_score,true_label` predictions CSV."""
    out_path = Path(run_dir) / f"{split_name}_scores.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "pred_score", "true_label"])
        for (p1, p2, lbl), score in zip(pairs, scores):
            writer.writerow([f"{p1}-{p2}", f"{float(score):.6f}", int(lbl)])
    return out_path


def save_metrics(
    run_dir: Union[str, Path],
    metrics_by_split: Dict[str, Dict[str, Any]],
) -> Tuple[Path, Path]:
    """Save per-split metrics to `metrics.json` and `benchmark_summary.csv`."""
    run_path = Path(run_dir)
    json_path = run_path / "metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_by_split, f, indent=2)

    rows = [{"Split": split, **vals} for split, vals in metrics_by_split.items()]
    csv_path = run_path / "benchmark_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return json_path, csv_path
