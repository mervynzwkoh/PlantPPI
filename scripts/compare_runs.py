#!/usr/bin/env python3
"""
Consolidate & Compare PlantPPI Runs Against Published & PPLM Benchmarks.

Scans `runs/*/metrics.json` (and `config.yaml`) and prints a unified Pareto
leaderboard showing DeepAraPPI (C2/C3/Rice + Rice/C3 retention + C2 hub-degree
correlation) and ESMAraPPI (C2/C3) AUPRC side-by-side.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import pandas as pd
import yaml


REFERENCE_ROWS = [
    {
        "Experiment": "[Ref] DeepAraPPI (Integrated LR)",
        "Suite": "DeepAraPPI",
        "Model": "RCNN+Domain2vec+GO2vec",
        "C2_AUPRC": 0.8970,
        "C3_AUPRC": 0.8250,
        "Rice_AUPRC": 0.3050,
        "Rice_C3_Ratio": 0.3050 / 0.8250,
        "C2_DegRho_Pos": float("nan"),
    },
    {
        "Experiment": "[Ref] ESMAraPPI (Zhou 2023)",
        "Suite": "DeepAraPPI",
        "Model": "ESM-1b MLP",
        "C2_AUPRC": float("nan"),
        "C3_AUPRC": float("nan"),
        "Rice_AUPRC": 0.2938,
        "Rice_C3_Ratio": float("nan"),
        "C2_DegRho_Pos": float("nan"),
    },
    {
        "Experiment": "[Ref] ARACoFusion (Sarkar 2026)",
        "Suite": "DeepAraPPI",
        "Model": "ESM-1b CrossAttn",
        "C2_AUPRC": float("nan"),
        "C3_AUPRC": float("nan"),
        "Rice_AUPRC": 0.3519,
        "Rice_C3_Ratio": float("nan"),
        "C2_DegRho_Pos": float("nan"),
    },
    {
        "Experiment": "[Ref] PPLM Zero-Shot (mean+max)",
        "Suite": "DeepAraPPI",
        "Model": "PPLM-650M Zero-Shot",
        "C2_AUPRC": 0.5738,
        "C3_AUPRC": 0.5525,
        "Rice_AUPRC": 0.4297,
        "Rice_C3_Ratio": 0.4297 / 0.5525,
        "C2_DegRho_Pos": float("nan"),
    },
    {
        "Experiment": "[Ref] PPLM C1-Trained (combine_mean_max)",
        "Suite": "DeepAraPPI",
        "Model": "PPLM-650M C1-Head",
        "C2_AUPRC": 0.8664,
        "C3_AUPRC": 0.8034,
        "Rice_AUPRC": 0.3477,
        "Rice_C3_Ratio": 0.3477 / 0.8034,
        "C2_DegRho_Pos": float("nan"),
    },
    {
        "Experiment": "[Ref] ESMAraPPI (Zhou 2023)",
        "Suite": "ESMAraPPI",
        "Model": "ESM-1b MLP",
        "C2_AUPRC": 0.8340,
        "C3_AUPRC": 0.8100,
        "Rice_AUPRC": float("nan"),
        "Rice_C3_Ratio": float("nan"),
        "C2_DegRho_Pos": float("nan"),
    },
    {
        "Experiment": "[Ref] ARACoFusion (Sarkar 2026)",
        "Suite": "ESMAraPPI",
        "Model": "ESM-1b CrossAttn",
        "C2_AUPRC": 0.8546,
        "C3_AUPRC": 0.8066,
        "Rice_AUPRC": float("nan"),
        "Rice_C3_Ratio": float("nan"),
        "C2_DegRho_Pos": float("nan"),
    },
    {
        "Experiment": "[Ref] PPLM C1-Trained (combine_mean_max)",
        "Suite": "ESMAraPPI",
        "Model": "PPLM-650M C1-Head",
        "C2_AUPRC": 0.8404,
        "C3_AUPRC": 0.8092,
        "Rice_AUPRC": float("nan"),
        "Rice_C3_Ratio": float("nan"),
        "C2_DegRho_Pos": float("nan"),
    },
]


def _infer_suite(cfg: Dict[str, Any], metrics: Dict[str, Any]) -> str:
    ds = str(cfg.get("dataset", "")).lower()
    if "esmarappi" in ds:
        return "ESMAraPPI"
    if "deeparappi" in ds or "rice_test" in metrics:
        return "DeepAraPPI"
    return "Custom"


def collect_runs(
    runs_dirs: Union[Path, Sequence[Path]], include_refs: bool = True
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = list(REFERENCE_ROWS) if include_refs else []
    dir_list = [runs_dirs] if isinstance(runs_dirs, Path) else list(runs_dirs)

    for runs_dir in dir_list:
        if not runs_dir.exists():
            continue
        for run_path in sorted(runs_dir.iterdir()):
            if not run_path.is_dir():
                continue
            metrics_path = run_path / "metrics.json"
            if not metrics_path.exists():
                continue
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)

            cfg: Dict[str, Any] = {}
            cfg_path = run_path / "config.yaml"
            if cfg_path.exists():
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}

            c2 = metrics.get("c2_test", {}).get("AUPRC", float("nan"))
            c3 = metrics.get("c3_test", {}).get("AUPRC", float("nan"))
            rice = metrics.get("rice_test", {}).get("AUPRC", float("nan"))
            ratio = (
                rice / c3
                if (isinstance(rice, (int, float)) and isinstance(c3, (int, float)) and c3 > 0)
                else float("nan")
            )
            deg_rho = metrics.get("c2_test", {}).get("degree_spearman_pos", float("nan"))

            rows.append(
                {
                    "Experiment": run_path.name,
                    "Suite": _infer_suite(cfg, metrics),
                    "Model": cfg.get("model", {}).get("name", "unknown"),
                    "C2_AUPRC": c2,
                    "C3_AUPRC": c3,
                    "Rice_AUPRC": rice,
                    "Rice_C3_Ratio": ratio,
                    "C2_DegRho_Pos": deg_rho,
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["Suite", "Rice_AUPRC", "C3_AUPRC", "C2_AUPRC"],
            ascending=[True, False, False, False],
            na_position="last",
        ).reset_index(drop=True)
    return df


def format_markdown_table(df: pd.DataFrame) -> str:
    cols = [
        "Experiment",
        "Suite",
        "Model",
        "C2_AUPRC",
        "C3_AUPRC",
        "Rice_AUPRC",
        "Rice_C3_Ratio",
        "C2_DegRho_Pos",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append("—" if pd.isna(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare PlantPPI benchmark runs")
    parser.add_argument(
        "--runs_dir",
        nargs="+",
        default=["runs"],
        help="One or more directories containing run folders",
    )
    parser.add_argument("--no_refs", action="store_true", help="Exclude reference baselines")
    parser.add_argument("--output_csv", default=None, help="Optional path to save CSV summary")
    parser.add_argument("--output_md", default=None, help="Optional path to save Markdown table")
    args = parser.parse_args()

    df = collect_runs([Path(d) for d in args.runs_dir], include_refs=not args.no_refs)
    if df.empty:
        print(f"No runs found in {args.runs_dir}")
        return

    md = format_markdown_table(df)
    print(md)

    if args.output_csv:
        Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output_csv, index=False)
        print(f"\nSaved CSV summary to {args.output_csv}")
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(md + "\n", encoding="utf-8")
        print(f"Saved Markdown summary to {args.output_md}")


if __name__ == "__main__":
    main()
