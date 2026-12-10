#!/usr/bin/env python3
"""
Generic Training & Benchmark Runner for New PlantPPI Architectures.

Trains any model registered in `models/` (`@register_model`) on DeepAraPPI or
ESMAraPPI using a YAML dataset config and YAML model config, saving all
artifacts cleanly to `runs/<exp_name>/`.

Example:
    python scripts/train.py \
        --dataset configs/datasets/deeparappi.yaml \
        --model configs/models/example_mlp.yaml \
        --embeddings features/baselines/esm1b_t33_650M_UR50S_ara.pkl \
        --exp_name example_mlp_deeparappi
"""

import argparse
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models import build_model, list_models  # noqa: E402
from utils.data import PairEmbeddingDataset, load_dataset_suite  # noqa: E402
from utils.metrics import compute_metrics  # noqa: E402
from utils.runs import (  # noqa: E402
    create_run_dir,
    save_config,
    save_metrics,
    save_predictions,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_embedding_dict(pkl_path: str) -> Dict[str, torch.Tensor]:
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)
    return {
        k: (
            v.detach().cpu().float()
            if torch.is_tensor(v)
            else torch.as_tensor(v, dtype=torch.float32)
        )
        for k, v in raw.items()
    }


def filter_covered_pairs(
    pairs: List[Tuple[str, str, int]],
    embedding_dict: Dict[str, torch.Tensor],
    split_name: str,
) -> List[Tuple[str, str, int]]:
    kept = [
        (p1, p2, lbl)
        for p1, p2, lbl in pairs
        if p1 in embedding_dict and p2 in embedding_dict
    ]
    dropped = len(pairs) - len(kept)
    if dropped > 0:
        print(f"  WARNING: Dropped {dropped} pairs missing embeddings in {split_name}")
    return kept


@torch.no_grad()
def predict_pairs(
    model: nn.Module,
    pairs: List[Tuple[str, str, int]],
    embedding_dict: Dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 1024,
    symmetric: bool = True,
) -> np.ndarray:
    model.eval()
    ds = PairEmbeddingDataset(pairs, embedding_dict, random_swap=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    scores = []
    for x_a, x_b, _ in loader:
        x_a = x_a.to(device)
        x_b = x_b.to(device)
        p_ab = model.predict_proba(x_a, x_b)
        if symmetric:
            p_ba = model.predict_proba(x_b, x_a)
            prob = 0.5 * (p_ab + p_ba)
        else:
            prob = p_ab
        scores.append(prob.detach().cpu().numpy().reshape(-1))
    return np.concatenate(scores, axis=0) if scores else np.array([], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Train a PlantPPI model (available: {list_models()})"
    )
    parser.add_argument("--dataset", required=True, help="Dataset YAML config or suite name")
    parser.add_argument("--model", required=True, help="Model YAML config path")
    parser.add_argument("--embeddings", required=True, help="Path to protein embeddings .pkl")
    parser.add_argument(
        "--rice_embeddings",
        default=None,
        help="Optional Rice embeddings .pkl merged for rice_test evaluation",
    )
    parser.add_argument("--exp_name", required=True, help="Experiment name under runs/")
    parser.add_argument("--output_root", default="runs", help="Base directory for runs")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override config batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override config lr")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument("--gpu_id", type=int, default=0, help="CUDA device ID")
    args = parser.parse_args()

    with open(args.model, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    train_cfg = dict(model_cfg.get("training", {}))
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        train_cfg["lr"] = args.lr
    if args.seed is not None:
        train_cfg["seed"] = args.seed

    epochs = int(train_cfg.get("epochs", 40))
    batch_size = int(train_cfg.get("batch_size", 256))
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    val_fraction = float(train_cfg.get("val_fraction", 0.10))
    patience = int(train_cfg.get("patience", 10))
    seed = int(train_cfg.get("seed", 42))
    symmetric_eval = bool(train_cfg.get("symmetric_eval", True))

    seed_everything(seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    run_dir = create_run_dir(args.exp_name, base_dir=args.output_root)
    resolved_cfg = {
        "exp_name": args.exp_name,
        "dataset": args.dataset,
        "embeddings": args.embeddings,
        "rice_embeddings": args.rice_embeddings,
        "model": model_cfg["model"],
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "val_fraction": val_fraction,
            "patience": patience,
            "seed": seed,
            "symmetric_eval": symmetric_eval,
        },
    }
    save_config(run_dir, resolved_cfg)

    print(f"=== PlantPPI Training: {args.exp_name} (device={device}) ===")
    emb_dict = load_embedding_dict(args.embeddings)
    if args.rice_embeddings and os.path.exists(args.rice_embeddings):
        emb_dict.update(load_embedding_dict(args.rice_embeddings))
    print(f"Loaded {len(emb_dict):,} protein embeddings")

    splits = load_dataset_suite(args.dataset)
    c1_all = filter_covered_pairs(splits["c1_train"], emb_dict, "c1_train")

    c1_labels = np.array([lbl for _, _, lbl in c1_all])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(sss.split(np.zeros(len(c1_labels)), c1_labels))
    train_pairs = [c1_all[i] for i in train_idx]
    val_pairs = [c1_all[i] for i in val_idx]
    print(f"Split c1_train -> {len(train_pairs):,} train / {len(val_pairs):,} val")

    train_loader = DataLoader(
        PairEmbeddingDataset(train_pairs, emb_dict, random_swap=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    model_name = model_cfg["model"]["name"]
    model_kwargs = model_cfg["model"].get("kwargs", {})
    model = build_model(model_name, **model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auprc = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x_a, x_b, y in train_loader:
            x_a = x_a.to(device)
            x_b = x_b.to(device)
            y = y.to(device).float()

            logits = model(x_a, x_b).reshape(-1)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y)

        val_scores = predict_pairs(
            model, val_pairs, emb_dict, device, symmetric=symmetric_eval
        )
        val_y = np.array([lbl for _, _, lbl in val_pairs])
        val_auprc = float(average_precision_score(val_y, val_scores))

        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | Loss: {running_loss / max(1, len(train_pairs)):.5f} "
            f"| Val AUPRC: {val_auprc:.4f} (Best: {best_val_auprc:.4f})"
        )
        if patience > 0 and no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (patience={patience})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = Path(run_dir) / "best_model.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved best checkpoint to {ckpt_path}")

    metrics_by_split = {}
    for split_name, raw_pairs in splits.items():
        covered = filter_covered_pairs(raw_pairs, emb_dict, split_name)
        if not covered:
            print(f"[SKIP] {split_name}: no covered pairs available")
            continue
        scores = predict_pairs(
            model, covered, emb_dict, device, symmetric=symmetric_eval
        )
        y_true = np.array([lbl for _, _, lbl in covered])
        save_predictions(run_dir, split_name, covered, scores)
        m = compute_metrics(y_true, scores)
        metrics_by_split[split_name] = m
        print(
            f"  {split_name:<10} | AUPRC: {m['AUPRC']:.4f} | AUROC: {m['AUROC']:.4f} | F1: {m['F1_Score']:.4f}"
        )

    save_metrics(run_dir, metrics_by_split)
    print(f"Run artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
