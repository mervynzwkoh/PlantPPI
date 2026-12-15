#!/usr/bin/env python3
"""
End-to-End LoRA Fine-Tuning of PPLM with Zero-Shot Warm-Start & L2-SP Anchor.

Adapts top-K layers of `external/PPLM/weights/pplm_t33_650M.pt` + warm-started
`ppi_models.pkl` heads strictly on `c1_train` (protein-disjoint internal validation),
saving lightweight LoRA checkpoints (~15 MB) and standard benchmark artifacts under
`runs/phase3/<exp_name>/`.
"""

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PPLM_DIR = os.path.join(PROJECT_ROOT, "external", "PPLM")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if PPLM_DIR not in sys.path:
    sys.path.insert(0, PPLM_DIR)

from models.pplm_lora import PPLMLoRAModel  # noqa: E402
from scripts.extract_pplm_prior import load_pplm_backbone  # noqa: E402
from scripts.train import fit_platt_calibration, logits_to_proba  # noqa: E402
from utils.data import load_dataset_suite, load_sequence_db, resolve_sequence  # noqa: E402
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
    make_protein_disjoint_split,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prepare_pair_inputs(
    batch_converter,
    seq_a: str,
    seq_b: str,
    device: torch.device,
    max_pair_len: int = 1020,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    total_len = len(seq_a) + len(seq_b)
    if total_len > max_pair_len:
        ratio_a = len(seq_a) / total_len
        budget_a = max(50, int(max_pair_len * ratio_a))
        budget_b = max_pair_len - budget_a
        seq_a = seq_a[:budget_a]
        seq_b = seq_b[:budget_b]

    _, _, tok_a = batch_converter([("seqA", seq_a)])
    _, _, tok_b = batch_converter([("seqB", seq_b)])
    tokens = torch.cat([tok_a, tok_b], dim=-1).to(device)
    la, lb = len(seq_a), len(seq_b)
    tot = la + 2 + lb + 2
    inter_mask = torch.ones((tot, tot), device=device)
    inter_mask[: la + 2, : la + 2] = 0
    inter_mask[la + 2 :, la + 2 :] = 0
    return tokens, inter_mask, la, lb


def _average_head_weights(ppi_weights_path: str, modes: Tuple[str, ...]) -> Dict[str, Dict[str, torch.Tensor]]:
    """Average the 5 zero-shot fold state dicts per pooling mode as warm-start init."""
    if not ppi_weights_path or not os.path.exists(ppi_weights_path):
        return {}
    raw = torch.load(ppi_weights_path, map_location="cpu", weights_only=False)
    averaged: Dict[str, Dict[str, torch.Tensor]] = {}
    for mode in modes:
        states = raw.get(mode, [])
        if not states:
            continue
        # Warm-start from fold 0 (preserving exact nonlinear feature geometry; weight averaging
        # across independently permuted MLPs degrades hidden units).
        averaged[mode] = states[0]
    return averaged


@torch.no_grad()
def evaluate_pairs_pplm_lora(
    model: PPLMLoRAModel,
    batch_converter,
    pairs: List[Tuple[str, str, int]],
    seq_db: Dict[str, str],
    device: torch.device,
    max_pair_len: int = 1020,
    amp_dtype: Optional[torch.dtype] = None,
) -> Tuple[List[Tuple[str, str, int]], np.ndarray]:
    model.eval()
    covered = []
    logits_list = []
    use_amp = device.type == "cuda" and amp_dtype is not None

    for p1, p2, lbl in pairs:
        s1 = resolve_sequence(p1, seq_db)
        s2 = resolve_sequence(p2, seq_db)
        if not s1 or not s2:
            continue
        tokens, inter_mask, la, lb = _prepare_pair_inputs(
            batch_converter, s1, s2, device, max_pair_len=max_pair_len
        )
        if use_amp and amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logit = model.forward_pair(tokens, inter_mask, la, lb)
        else:
            logit = model.forward_pair(tokens, inter_mask, la, lb)
        covered.append((p1, p2, lbl))
        logits_list.append(float(logit.detach().cpu().float().item()))

    return covered, np.asarray(logits_list, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPLM-LoRA with L2-SP anchoring")
    parser.add_argument("--dataset", required=True, help="Dataset YAML config or suite name")
    parser.add_argument("--config", default="configs/models/pplm_lora.yaml")
    parser.add_argument("--seq_db", default="data/sequences/uniprot_arabidopsis_final.pkl")
    parser.add_argument("--rice_seq_db", default="data/sequences/uniprot_rice_final.pkl")
    parser.add_argument(
        "--pplm_backbone", default=os.path.join(PPLM_DIR, "weights", "pplm_t33_650M.pt")
    )
    parser.add_argument(
        "--ppi_weights", default=os.path.join(PPLM_DIR, "weights", "ppi_models.pkl")
    )
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--output_root", default="runs/phase3")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_train_pairs", type=int, default=None)
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mcfg = dict(cfg.get("model", {}).get("kwargs", {}))
    tcfg = dict(cfg.get("training", {}))
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs

    epochs = int(tcfg.get("epochs", 4))
    grad_accum = int(tcfg.get("grad_accum_steps", 32))
    lr_lora = float(tcfg.get("lr_lora", 1e-4))
    lr_head = float(tcfg.get("lr_head", 2e-5))
    weight_decay = float(tcfg.get("weight_decay", 1e-3))
    val_fraction = float(tcfg.get("val_fraction", 0.15))
    max_pair_len = int(tcfg.get("max_pair_len", 1020))
    seed = int(tcfg.get("seed", 42))
    amp_dtype_str = str(tcfg.get("amp_dtype", "fp32")).lower()
    if amp_dtype_str != "fp32":
        print(
            f"WARNING: amp_dtype={amp_dtype_str} can corrupt PPLM RotaryEmbedding einsum; "
            "recommended setting is amp_dtype: fp32."
        )

    seed_everything(seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if amp_dtype_str == "bf16"
        else (torch.float16 if amp_dtype_str == "fp16" else None)
    )
    use_amp = device.type == "cuda" and amp_dtype is not None

    seq_db = load_sequence_db(args.seq_db)
    if args.rice_seq_db and os.path.exists(args.rice_seq_db):
        seq_db.update(load_sequence_db(args.rice_seq_db))

    splits = load_dataset_suite(args.dataset)
    c1_all = splits["c1_train"]
    c1_degree_stats = compute_training_degree_stats(c1_all)

    split_dict = make_protein_disjoint_split(c1_all, val_protein_fraction=val_fraction, seed=seed)
    train_pairs = split_dict["train_pairs"]
    val_pairs = split_dict["val_c2_pairs"] + split_dict["val_c3_pairs"]
    if args.max_train_pairs is not None and len(train_pairs) > args.max_train_pairs:
        train_pairs = train_pairs[: args.max_train_pairs]

    print(
        f"=== PlantPPI PPLM-LoRA: {args.exp_name} (device={device}) ===\n"
        f"train={len(train_pairs):,} | val_c2={len(split_dict['val_c2_pairs']):,} "
        f"| val_c3={len(split_dict['val_c3_pairs']):,}"
    )

    backbone, batch_converter = load_pplm_backbone(args.pplm_backbone, device)
    pooling_modes = tuple(mcfg.get("pooling_modes", ["max", "mean"]))
    zs_states = _average_head_weights(args.ppi_weights, pooling_modes)

    model = PPLMLoRAModel(
        pplm_backbone=backbone,
        pooling_modes=pooling_modes,
        top_k_layers=int(mcfg.get("top_k_layers", 8)),
        lora_r=int(mcfg.get("lora_r", 8)),
        lora_alpha=float(mcfg.get("lora_alpha", 16.0)),
        lora_dropout=float(mcfg.get("lora_dropout", 0.1)),
        tune_inter_attn_weight=bool(mcfg.get("tune_inter_attn_weight", True)),
        l2_sp_weight=float(mcfg.get("l2_sp_weight", 1e-3)),
        use_grad_checkpoint=bool(mcfg.get("use_grad_checkpoint", True)),
        zero_shot_head_states=zs_states,
    ).to(device)
    print(f"LoRA summary: {model.lora_info}")

    run_dir = create_run_dir(args.exp_name, base_dir=args.output_root)
    save_config(
        run_dir,
        {
            "exp_name": args.exp_name,
            "dataset": args.dataset,
            "model": {"name": "pplm_lora", "kwargs": mcfg},
            "training": tcfg,
        },
    )

    lora_params = [
        p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("heads.")
    ]
    head_params = [
        p for n, p in model.named_parameters() if p.requires_grad and n.startswith("heads.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.0},
        ]
    )

    best_val_auprc = -1.0
    best_trainable = None

    # Epoch-0 zero-shot sanity check before LoRA updates
    val_eval_pairs = val_pairs[:4000] if len(val_pairs) > 4000 else val_pairs
    init_cov, init_logits = evaluate_pairs_pplm_lora(
        model, batch_converter, val_eval_pairs, seq_db, device, max_pair_len, amp_dtype
    )
    init_y = np.array([lbl for _, _, lbl in init_cov], dtype=int)
    if len(init_y) > 0 and len(set(init_y.tolist())) == 2:
        init_auprc = float(average_precision_score(init_y, logits_to_proba(init_logits)))
        print(f"Epoch 00 (Zero-Shot Init) | Val AUPRC: {init_auprc:.4f}")

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_pairs)
        optimizer.zero_grad()
        running_loss = 0.0
        n_seen = 0
        t0 = time.time()

        for step_idx, (p1, p2, lbl) in enumerate(train_pairs, 1):
            if random.random() < 0.5:
                p1, p2 = p2, p1
            s1 = resolve_sequence(p1, seq_db)
            s2 = resolve_sequence(p2, seq_db)
            if not s1 or not s2:
                continue

            tokens, inter_mask, la, lb = _prepare_pair_inputs(
                batch_converter, s1, s2, device, max_pair_len=max_pair_len
            )
            target = torch.tensor(float(lbl), device=device)

            if use_amp and amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logit = model.forward_pair(tokens, inter_mask, la, lb)
                    bce = F.binary_cross_entropy_with_logits(logit.float(), target)
                    loss = (bce + model.compute_l2_sp_loss()) / float(grad_accum)
            else:
                logit = model.forward_pair(tokens, inter_mask, la, lb)
                bce = F.binary_cross_entropy_with_logits(logit.float(), target)
                loss = (bce + model.compute_l2_sp_loss()) / float(grad_accum)

            loss.backward()
            running_loss += float(bce.item())
            n_seen += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_pairs):
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad()

            if step_idx % 2000 == 0:
                rate = step_idx / max(0.1, time.time() - t0)
                print(
                    f"  Epoch {epoch:02d} | Step {step_idx:,}/{len(train_pairs):,} "
                    f"| Loss: {running_loss / max(1, n_seen):.4f} ({rate:.1f} pairs/s)"
                )

        # Evaluate on C1 internal protein-disjoint validation subset (capped at 4000 for speed)
        val_eval_pairs = val_pairs[:4000] if len(val_pairs) > 4000 else val_pairs
        val_cov, val_logits = evaluate_pairs_pplm_lora(
            model, batch_converter, val_eval_pairs, seq_db, device, max_pair_len, amp_dtype
        )
        val_y = np.array([lbl for _, _, lbl in val_cov], dtype=int)
        val_auprc = float(average_precision_score(val_y, logits_to_proba(val_logits)))
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | Mean BCE: {running_loss / max(1, n_seen):.4f} "
            f"| Val AUPRC: {val_auprc:.4f}"
        )
        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_trainable = model.trainable_state_dict()

    if best_trainable is not None:
        model.load_state_dict(best_trainable, strict=False)
        torch.save(best_trainable, Path(run_dir) / "best_pplm_lora.pt")
        print(f"Saved lightweight PPLM-LoRA weights to {Path(run_dir) / 'best_pplm_lora.pt'}")

    val_cov, val_logits = evaluate_pairs_pplm_lora(
        model,
        batch_converter,
        val_pairs[:4000],
        seq_db,
        device,
        max_pair_len,
        amp_dtype,
    )
    val_y = np.array([lbl for _, _, lbl in val_cov], dtype=int)
    temp, cal_bias = fit_platt_calibration(val_logits, val_y)
    print(f"Calibrated Platt scaling on C1 val: T = {temp:.4f}, b = {cal_bias:+.4f}")

    metrics_by_split: Dict[str, Dict[str, float]] = {}
    for split_name in ("c2_test", "c3_test", "rice_test"):
        if split_name not in splits:
            continue
        cov, logits = evaluate_pairs_pplm_lora(
            model, batch_converter, splits[split_name], seq_db, device, max_pair_len, amp_dtype
        )
        if not cov:
            continue
        scores = logits_to_proba(logits, temperature=temp, bias=cal_bias)
        y_true = np.array([lbl for _, _, lbl in cov], dtype=int)
        save_predictions(run_dir, split_name, cov, scores)
        m = compute_metrics(y_true, scores)
        if split_name == "c2_test":
            m.update(compute_degree_shortcut_spearman(cov, scores, c1_degree_stats))
        metrics_by_split[split_name] = m
        print(
            f"  {split_name:<10} | AUPRC: {m['AUPRC']:.4f} | AUROC: {m['AUROC']:.4f} "
            f"| F1: {m['F1_Score']:.4f}"
        )

    save_metrics(run_dir, metrics_by_split)
    print(f"Run artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
