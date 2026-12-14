#!/usr/bin/env python3
"""
Leakage-Free Multi-Model Ensemble Evaluator for PlantPPI Runs.

Combines already-calibrated per-split `*_scores.csv` predictions across two or more
trained run directories (default: uniform equal weights, zero test-set tuning) and
saves standardized run artifacts (`config.yaml`, `*_scores.csv`, `metrics.json`,
`benchmark_summary.csv`) so `scripts/compare_runs.py` ranks the ensemble automatically.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.data import load_dataset_suite  # noqa: E402
from utils.metrics import compute_metrics  # noqa: E402
from utils.runs import (  # noqa: E402
    create_run_dir,
    save_config,
    save_metrics,
    save_predictions,
)
from utils.splits import (  # noqa: E402
    compute_degree_shortcut_spearman,
    compute_training_degree_stats,
)


SPLIT_ORDER = ("c1_train", "c2_test", "c3_test", "rice_test")


def _blend_scores(
    member_scores: List[np.ndarray],
    weights: np.ndarray,
    mode: str = "prob",
) -> np.ndarray:
    if mode == "prob":
        out = np.zeros_like(member_scores[0], dtype=np.float64)
        for s, w in zip(member_scores, weights):
            out += float(w) * s.astype(np.float64)
        return out.astype(np.float32)

    if mode == "logit":
        out_logit = np.zeros_like(member_scores[0], dtype=np.float64)
        for s, w in zip(member_scores, weights):
            p = np.clip(s.astype(np.float64), 1e-6, 1.0 - 1e-6)
            out_logit += float(w) * np.log(p / (1.0 - p))
        return (1.0 / (1.0 + np.exp(-np.clip(out_logit, -50.0, 50.0)))).astype(np.float32)

    if mode == "rank":
        out_rank = np.zeros_like(member_scores[0], dtype=np.float64)
        for s, w in zip(member_scores, weights):
            order = np.argsort(np.argsort(s))
            r = order / max(1.0, float(len(s) - 1))
            out_rank += float(w) * r
        return out_rank.astype(np.float32)

    raise ValueError(f"Unsupported blend_mode '{mode}'. Choose from: prob, logit, rank")


def ensemble_runs(
    run_dirs: List[Path],
    output_root: Path,
    exp_name: str,
    weights: Optional[List[float]] = None,
    blend_mode: str = "prob",
    dataset_override: Optional[str] = None,
) -> Path:
    if len(run_dirs) < 2:
        raise ValueError("Provide at least 2 run directories to ensemble.")
    for rd in run_dirs:
        if not rd.exists():
            raise FileNotFoundError(f"Run directory not found: {rd}")

    if weights is None:
        w_arr = np.full(len(run_dirs), 1.0 / len(run_dirs), dtype=np.float64)
    else:
        if len(weights) != len(run_dirs):
            raise ValueError("Number of weights must match number of --run_dirs.")
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)

    dataset_cfg = dataset_override
    member_models = []
    for rd in run_dirs:
        cfg_path = rd / "config.yaml"
        if cfg_path.exists():
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if dataset_cfg is None:
                dataset_cfg = cfg.get("dataset")
            member_models.append(cfg.get("model", {}).get("name", rd.name))
        else:
            member_models.append(rd.name)

    c1_degree_stats = None
    if dataset_cfg and os.path.exists(str(dataset_cfg)):
        try:
            splits = load_dataset_suite(dataset_cfg)
            if "c1_train" in splits:
                c1_degree_stats = compute_training_degree_stats(splits["c1_train"])
        except Exception:
            c1_degree_stats = None

    run_dir = create_run_dir(exp_name, base_dir=output_root)
    save_config(
        run_dir,
        {
            "exp_name": exp_name,
            "dataset": dataset_cfg or "unknown",
            "model": {"name": f"ensemble({blend_mode})", "members": member_models},
            "ensemble": {
                "run_dirs": [str(rd) for rd in run_dirs],
                "weights": [float(x) for x in w_arr],
                "blend_mode": blend_mode,
            },
        },
    )

    metrics_by_split: Dict[str, Dict[str, float]] = {}
    for split_name in SPLIT_ORDER:
        csv_paths = [rd / f"{split_name}_scores.csv" for rd in run_dirs]
        if not all(p.exists() for p in csv_paths):
            continue

        dfs = [pd.read_csv(p) for p in csv_paths]
        base_df = dfs[0]
        base_ids = base_df["pair_id"].astype(str).tolist()
        y_true = base_df["true_label"].to_numpy(dtype=int)

        member_scores = [base_df["pred_score"].to_numpy(dtype=np.float32)]
        for df in dfs[1:]:
            if df["pair_id"].astype(str).tolist() != base_ids:
                df = df.set_index("pair_id").loc[base_ids].reset_index()
            member_scores.append(df["pred_score"].to_numpy(dtype=np.float32))

        blended = _blend_scores(member_scores, w_arr, mode=blend_mode)
        pairs = []
        for pid, lbl in zip(base_ids, y_true):
            parts = pid.split("-", 1)
            p1, p2 = (parts[0], parts[1]) if len(parts) == 2 else (pid, "")
            pairs.append((p1, p2, int(lbl)))

        save_predictions(run_dir, split_name, pairs, blended)
        m = compute_metrics(y_true, blended)

        if c1_degree_stats is not None and split_name in ("c1_train", "c2_test"):
            m.update(compute_degree_shortcut_spearman(pairs, blended, c1_degree_stats))

        metrics_by_split[split_name] = m
        print(
            f"  {split_name:<10} | AUPRC: {m['AUPRC']:.4f} | AUROC: {m['AUROC']:.4f} "
            f"| F1: {m['F1_Score']:.4f}"
        )

    save_metrics(run_dir, metrics_by_split)
    print(f"Saved ensemble artifacts to: {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-free ensemble of PlantPPI runs")
    parser.add_argument("--run_dirs", required=True, nargs="+", help="Member run directories")
    parser.add_argument("--weights", default=None, nargs="+", type=float, help="Optional weights")
    parser.add_argument(
        "--blend_mode",
        default="prob",
        choices=["prob", "logit", "rank"],
        help="Blending space (default: prob)",
    )
    parser.add_argument("--dataset", default=None, help="Optional dataset YAML override")
    parser.add_argument("--output_root", default="runs/phase2_5", help="Output base directory")
    parser.add_argument("--exp_name", required=True, help="Ensemble experiment name")
    args = parser.parse_args()

    print(f"=== PlantPPI Ensemble: {args.exp_name} ({args.blend_mode}) ===")
    ensemble_runs(
        run_dirs=[Path(p) for p in args.run_dirs],
        output_root=Path(args.output_root),
        exp_name=args.exp_name,
        weights=args.weights,
        blend_mode=args.blend_mode,
        dataset_override=args.dataset,
    )


if __name__ == "__main__":
    main()
