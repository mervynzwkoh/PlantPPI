#!/usr/bin/env python3
"""
Evaluate PlantPPI Predictions on DeepAraPPI & ESMAraPPI Benchmarks.

Computes ranking, threshold-dependent, and Top-K metrics via `utils.metrics`
and supports summarizing 6 PPLM pooling combinations.
"""

import argparse
import os
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.metrics import (  # noqa: E402
    DEEPARAPPI_BASELINES,
    ESMARAPPI_BASELINES,
    compute_metrics,
)

POOLING_COMBOS = [
    "mean",
    "max",
    "min",
    "combine_mean_max",
    "combine_mean_max_min",
    "combine_mean_min",
]


def print_task_evaluation(task_name, metrics, baseline_dict=None):
    """Print formatted evaluation report."""
    print("=" * 70)
    print(f"EVALUATION REPORT: {task_name.upper()}")
    if baseline_dict and task_name in baseline_dict:
        print(f"Description: {baseline_dict[task_name].get('Description', '')}")
    print("=" * 70)

    print(
        f"Dataset Size:     {metrics['Total_Samples']:,} pairs "
        f"({metrics['Positive_Samples']:,} positive, {metrics['Negative_Samples']:,} negative | "
        f"Ratio 1:{metrics['Negative_Samples'] / max(1, metrics['Positive_Samples']):.1f})"
    )
    print("-" * 70)
    print(f"  [*] AUPRC (Avg Precision):  {metrics['AUPRC']:.4f}")
    print(f"  [*] AUC_PR (PR-Curve AUC):  {metrics['AUC_PR_Trapz']:.4f}")
    print(f"  [*] AUROC:                  {metrics['AUROC']:.4f}")
    print(f"  F1 Score (thresh=0.5):      {metrics['F1_Score']:.4f}")
    print(f"  Precision:                  {metrics['Precision']:.4f}")
    print(f"  Sensitivity (Recall):       {metrics['Sensitivity_Recall']:.4f}")
    print(f"  Specificity:                {metrics['Specificity']:.4f}")
    print(f"  MCC:                        {metrics['MCC']:.4f}")
    print(f"  Accuracy:                   {metrics['Accuracy']:.4f}")
    print(
        f"  Top-10 / Top-20 / Top-50:   "
        f"{metrics['Top10']:.4f} / {metrics['Top20']:.4f} / {metrics['Top50']:.4f}"
    )
    print(
        f"  Optimal F1:                 {metrics['Best_F1']:.4f} "
        f"(at threshold {metrics['Best_Threshold']:.4f})"
    )

    if baseline_dict and task_name in baseline_dict:
        b = baseline_dict[task_name]
        model_entries = [(k, v) for k, v in b.items() if k != "Description"]
        if model_entries:
            print("-" * 70)
            suite_label = "ESMARAPPI" if "ESM" in task_name else "DEEPARAPPI"
            print(f"REFERENCE {suite_label} BASELINES (AUPRC):")
            print(f"  Model:                      {metrics['AUPRC']:.4f}")
            for model_k, val in model_entries:
                print(f"  {model_k:<27} {val:.4f}")

            primary_comp = "ESMAraPPI" if "ESMAraPPI" in b else "DeepAraPPI"
            if primary_comp in b:
                delta = metrics["AUPRC"] - b[primary_comp]
                sign = "+" if delta >= 0 else ""
                print(f"  Delta vs {primary_comp}:       {sign}{delta:.4f}")
    print("=" * 70 + "\n")


def load_predictions_csv(csv_path):
    """Load prediction CSV supporting `(pred_score, true_label)` and `(prediction, label)`."""
    df = pd.read_csv(csv_path)
    if "pred_score" in df.columns and "true_label" in df.columns:
        return df["true_label"].values, df["pred_score"].values
    if "prediction" in df.columns and "label" in df.columns:
        return df["label"].values, df["prediction"].values
    raise ValueError(
        f"CSV {csv_path} must contain ('pred_score', 'true_label') or ('prediction', 'label') columns."
    )


def evaluate_file(csv_path, task_name="Task", output_dir=None, summary_filename=None):
    """Load predictions CSV, compute metrics, and optionally save a summary report."""
    if not os.path.exists(csv_path):
        print(f"[!] Error: File not found: {csv_path}")
        return None

    y_true, y_score = load_predictions_csv(csv_path)
    metrics = compute_metrics(y_true, y_score)
    baselines = {**DEEPARAPPI_BASELINES, **ESMARAPPI_BASELINES}
    print_task_evaluation(task_name, metrics, baselines)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_name = summary_filename or f"{task_name.lower()}_metrics.txt"
        out_summary_path = os.path.join(output_dir, out_name)
        with open(out_summary_path, "w", encoding="utf-8") as f:
            f.write(f"Task: {task_name}\n")
            for k, v in metrics.items():
                f.write(f"{k}: {v}\n")
        print(f"Saved metrics summary to: {out_summary_path}")

    return metrics


def run_pooling_ablation_summary(ablation_dir, suite, output_dir):
    """Discover and summarize all 6 PPLM pooling combinations across tasks."""
    if suite == "DeepAraPPI":
        task_specs = [
            ("c2", "Task2", "deepara"),
            ("c3", "Task3", "deepara"),
            ("rice", "Task4_Rice", "deepara"),
        ]
    else:
        task_specs = [
            ("c2", "ESM_C2", "esmarappi"),
            ("c3", "ESM_C3", "esmarappi"),
        ]

    ablation_rows = []
    for pooling in POOLING_COMBOS:
        for split_tag, task_key, prefix in task_specs:
            csv_path = os.path.join(ablation_dir, f"{prefix}_{split_tag}_{pooling}_scores.csv")
            if not os.path.exists(csv_path):
                continue
            y_true, y_score = load_predictions_csv(csv_path)
            m = compute_metrics(y_true, y_score)
            ablation_rows.append({"Pooling": pooling, "Task": task_key, **m})

    if not ablation_rows:
        print(f"[!] No pooling ablation CSVs found in {ablation_dir}")
        return

    df_ablation = pd.DataFrame(ablation_rows)
    os.makedirs(output_dir, exist_ok=True)
    ablation_csv = os.path.join(output_dir, "pooling_ablation_summary.csv")
    df_ablation.to_csv(ablation_csv, index=False)

    print("\n" + "=" * 80)
    print(f"MULTI-POOLING ABLATION SUMMARY ({suite})")
    print("=" * 80)
    cols = ["Pooling", "Task", "AUPRC", "AUC_PR_Trapz", "AUROC", "F1_Score", "MCC"]
    print(df_ablation[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n[INFO] Pooling ablation summary saved to: {ablation_csv}")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate PlantPPI predictions on DeepAraPPI & ESMAraPPI benchmarks"
    )
    parser.add_argument("--input", help="Single prediction CSV file")
    parser.add_argument(
        "--task",
        default="Custom",
        choices=["Task1", "Task2", "Task3", "Task4_Rice", "ESM_C2", "ESM_C3", "Custom"],
        help="Task name for baseline comparison lookup",
    )

    parser.add_argument("--c1", help="Path to C1 prediction CSV")
    parser.add_argument("--c2", help="Path to DeepAraPPI C2 test prediction CSV")
    parser.add_argument("--c3", help="Path to DeepAraPPI C3 test prediction CSV")
    parser.add_argument("--rice", help="Path to DeepAraPPI Rice test prediction CSV")

    parser.add_argument("--esm_c2", help="Path to ESMAraPPI C2 prediction CSV")
    parser.add_argument("--esm_c3", help="Path to ESMAraPPI C3 prediction CSV")

    parser.add_argument(
        "--pooling_ablation_dir",
        default=None,
        help="Directory containing {prefix}_{split}_{pooling}_scores.csv files",
    )
    parser.add_argument(
        "--suite",
        default="DeepAraPPI",
        choices=["DeepAraPPI", "ESMAraPPI"],
        help="Benchmark suite for --pooling_ablation_dir and summary output",
    )
    parser.add_argument(
        "--output_dir",
        default="runs/eval",
        help="Directory to save metric summary reports",
    )
    args = parser.parse_args()

    results_table = []

    if args.input:
        m = evaluate_file(args.input, task_name=args.task, output_dir=args.output_dir)
        if m:
            results_table.append({"Task": args.task, **m})

    if args.c1:
        m = evaluate_file(args.c1, task_name="Task1", output_dir=args.output_dir)
        if m:
            results_table.append({"Task": "Task1 (C1)", **m})

    if args.c2:
        m = evaluate_file(args.c2, task_name="Task2", output_dir=args.output_dir)
        if m:
            results_table.append({"Task": "Task2 (C2)", **m})

    if args.c3:
        m = evaluate_file(args.c3, task_name="Task3", output_dir=args.output_dir)
        if m:
            results_table.append({"Task": "Task3 (C3)", **m})

    if args.rice:
        m = evaluate_file(args.rice, task_name="Task4_Rice", output_dir=args.output_dir)
        if m:
            results_table.append({"Task": "Task4 (Rice)", **m})

    if args.esm_c2:
        m = evaluate_file(args.esm_c2, task_name="ESM_C2", output_dir=args.output_dir)
        if m:
            results_table.append({"Task": "ESMAraPPI C2 (One Unseen)", **m})

    if args.esm_c3:
        m = evaluate_file(args.esm_c3, task_name="ESM_C3", output_dir=args.output_dir)
        if m:
            results_table.append({"Task": "ESMAraPPI C3 (Both Unseen)", **m})

    if len(results_table) > 1:
        df_summary = pd.DataFrame(results_table)
        summary_csv = os.path.join(args.output_dir, "benchmark_summary.csv")
        df_summary.to_csv(summary_csv, index=False)
        print(f"[INFO] Consolidated Benchmark Summary saved to: {summary_csv}")

    if args.pooling_ablation_dir:
        run_pooling_ablation_summary(
            args.pooling_ablation_dir, suite=args.suite, output_dir=args.output_dir
        )


if __name__ == "__main__":
    main()
