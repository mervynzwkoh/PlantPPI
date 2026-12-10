#!/usr/bin/env python3
"""
Train and Evaluate ARACoFusion (Sarkar & Sarkar, bioRxiv 2026) on DeepAraPPI or ESMAraPPI.

Implements the full architecture and Optuna-tuned training regime from:
  "ARACoFusion: Uncertainty-aware calibrated deep learning for protein-protein
   interaction network prediction in Arabidopsis thaliana"
"""

import argparse
import csv
import math
import os
import pickle
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset


DEFAULT_EMB_PKL = "features/baselines/esm1b_t33_650M_UR50S_ara.pkl"


class SubVectorMultiHeadCrossAttention(nn.Module):
    """Multi-Head Cross-Attention over 1280-d vectors partitioned into H sub-vector tokens."""

    def __init__(self, embed_dim=1280, num_heads=8, dropout=0.118479):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.w_q = nn.Linear(self.head_dim, self.head_dim)
        self.w_k = nn.Linear(self.head_dim, self.head_dim)
        self.w_v = nn.Linear(self.head_dim, self.head_dim)
        self.w_o = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, q_vec, k_vec, v_vec):
        bsz = q_vec.size(0)
        q = self.w_q(q_vec.view(bsz, self.num_heads, self.head_dim))
        k = self.w_k(k_vec.view(bsz, self.num_heads, self.head_dim))
        v = self.w_v(v_vec.view(bsz, self.num_heads, self.head_dim))

        scores = torch.bmm(q, k.transpose(1, 2)) / self.scale
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        context = torch.bmm(attn, v).reshape(bsz, self.embed_dim)
        return self.w_o(context)


class ARACoFusion(nn.Module):
    """Full ARACoFusion architecture (Section 2.3, Equations 2-14 & Figure 2)."""

    def __init__(
        self,
        embed_dim=1280,
        num_heads=8,
        latent_hidden_dim=1024,
        latent_out_dim=512,
        clf_h1_dim=1024,
        clf_h2_dim=256,
        dropout=0.118479,
    ):
        super().__init__()
        self.w_q1 = nn.Linear(embed_dim, embed_dim)
        self.w_kv1 = nn.Linear(embed_dim, 2 * embed_dim)
        self.w_q2 = nn.Linear(embed_dim, embed_dim)
        self.w_kv2 = nn.Linear(embed_dim, 2 * embed_dim)

        self.cross_attn_1to2 = SubVectorMultiHeadCrossAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
        )
        self.cross_attn_2to1 = SubVectorMultiHeadCrossAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
        )

        self.latent_proj = nn.Sequential(
            nn.Linear(embed_dim, latent_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_hidden_dim, latent_out_dim),
        )

        fusion_dim = 6 * embed_dim + 2 * latent_out_dim
        self.bn = nn.BatchNorm1d(fusion_dim)
        self.fc1 = nn.Linear(fusion_dim, clf_h1_dim)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(clf_h1_dim, clf_h2_dim)
        self.drop2 = nn.Dropout(dropout)
        self.out = nn.Linear(clf_h2_dim, 1)

    def forward_logits(self, p1, p2):
        q1 = self.w_q1(p1)
        k1, v1 = torch.chunk(self.w_kv1(p1), 2, dim=-1)

        q2 = self.w_q2(p2)
        k2, v2 = torch.chunk(self.w_kv2(p2), 2, dim=-1)

        c1 = self.cross_attn_1to2(q1, k2, v2)
        c2 = self.cross_attn_2to1(q2, k1, v1)

        p_prod = p1 * p2
        p_diff = torch.abs(p1 - p2)

        a1 = self.latent_proj(p1)
        a2 = self.latent_proj(p2)

        z = torch.cat([p1, p2, c1, c2, p_prod, p_diff, a1, a2], dim=-1)
        h1 = self.drop1(F.gelu(self.fc1(self.bn(z))))
        h2 = self.drop2(F.gelu(self.fc2(h1)))
        return self.out(h2).view(-1)

    def forward(self, p1, p2, temperature=1.0):
        return torch.sigmoid(self.forward_logits(p1, p2) / temperature)


class FocalLossWithLabelSmoothing(nn.Module):
    """Focal Loss with Label Smoothing (Section 2.4.1, Table 2)."""

    def __init__(self, gamma=3.892573, smoothing=0.0514500, eps=1e-7):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.eps = eps

    def forward(self, probs, targets):
        y_smooth = targets * (1.0 - self.smoothing) + 0.5 * self.smoothing
        p = torch.clamp(probs, self.eps, 1.0 - self.eps)
        loss_pos = -y_smooth * torch.pow(1.0 - p, self.gamma) * torch.log(p)
        loss_neg = -(1.0 - y_smooth) * torch.pow(p, self.gamma) * torch.log(1.0 - p)
        return torch.mean(loss_pos + loss_neg)


class ARACoFusionDataset(Dataset):
    """Dataset supporting 50% random A<->B pair swapping during training."""

    def __init__(self, pairs, embedding_dict, random_swap=False):
        self.pairs = pairs
        self.embedding_dict = embedding_dict
        self.random_swap = random_swap

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p1, p2, label = self.pairs[idx]
        if self.random_swap and random.random() >= 0.5:
            p1, p2 = p2, p1
        return self.embedding_dict[p1], self.embedding_dict[p2], float(label)


def load_pairs_from_tsv(tsv_path, embedding_dict):
    pairs = []
    skipped = 0
    with open(tsv_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            if i == 0 and (
                parts[0] in ("protein_a", "Protein1", "participant_a_id", "protein1")
                or parts[2].lower() == "label"
            ):
                continue
            p1, p2, lbl = parts[0], parts[1], int(parts[2])
            if p1 in embedding_dict and p2 in embedding_dict:
                pairs.append((p1, p2, lbl))
            else:
                skipped += 1
    if skipped > 0:
        print(f"  WARNING: Skipped {skipped} pairs missing from embeddingDict in {tsv_path}")
    return pairs


@torch.no_grad()
def predict_pairs(
    model, pairs, embedding_dict, device, temperature=0.58, batch_size=1024, symmetric=True
):
    model.eval()
    dataset = ARACoFusionDataset(pairs, embedding_dict, random_swap=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    preds = []
    labels = []
    for e1, e2, y in loader:
        e1 = e1.to(device)
        e2 = e2.to(device)
        p_ab = model(e1, e2, temperature=temperature)
        if symmetric:
            p_ba = model(e2, e1, temperature=temperature)
            p = 0.5 * (p_ab + p_ba)
        else:
            p = p_ab
        preds.extend(p.detach().cpu().numpy().tolist())
        labels.extend(y.numpy().astype(int).tolist())
    return np.asarray(preds, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def save_and_score_split(
    model, pairs, embedding_dict, device, output_csv, temperature=0.58
):
    preds, labels = predict_pairs(
        model, pairs, embedding_dict, device, temperature=temperature, symmetric=True
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "pred_score", "true_label"])
        for (p1, p2, _), score, lbl in zip(pairs, preds, labels):
            writer.writerow([f"{p1}-{p2}", f"{float(score):.6f}", int(lbl)])

    return average_precision_score(labels, preds), roc_auc_score(labels, preds)


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate ARACoFusion on DeepAraPPI or ESMAraPPI"
    )
    parser.add_argument(
        "--suite",
        default="DeepAraPPI",
        choices=["DeepAraPPI", "ESMAraPPI"],
        help="Target benchmark suite",
    )
    parser.add_argument("--c1", default=None)
    parser.add_argument("--c2", default=None)
    parser.add_argument("--c3", default=None)
    parser.add_argument("--rice", default=None)
    parser.add_argument("--embeddings", default=DEFAULT_EMB_PKL)
    parser.add_argument("--rice_embeddings", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--model_out", default=None)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.000681383)
    parser.add_argument("--gamma", type=float, default=3.892573)
    parser.add_argument("--dropout", type=float, default=0.118479)
    parser.add_argument("--smoothing", type=float, default=0.0514500)
    parser.add_argument("--uncertainty_weight", type=float, default=0.579057)
    parser.add_argument("--mc_passes", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.58)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()

    if args.suite == "DeepAraPPI":
        c1_path = args.c1 or "data/deeparappi/c1_train.tsv"
        c2_path = args.c2 or "data/deeparappi/c2_test.tsv"
        c3_path = args.c3 or "data/deeparappi/c3_test.tsv"
        rice_path = args.rice if args.rice is not None else "data/deeparappi/rice_test.tsv"
        output_dir = args.output_dir or "runs/baselines/deeparappi/ARACoFusion"
    else:
        c1_path = args.c1 or "data/esmarappi/c1_train.tsv"
        c2_path = args.c2 or "data/esmarappi/c2_test.tsv"
        c3_path = args.c3 or "data/esmarappi/c3_test.tsv"
        rice_path = args.rice
        output_dir = args.output_dir or "runs/baselines/esmarappi/ARACoFusion"

    model_out = args.model_out or os.path.join(output_dir, "aracofusion_best.pt")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"=== ARACoFusion Training & Evaluation ({args.suite}, Device: {device}) ===")

    with open(args.embeddings, "rb") as f:
        raw_dict = pickle.load(f)
    if args.rice_embeddings and os.path.exists(args.rice_embeddings):
        with open(args.rice_embeddings, "rb") as f:
            raw_dict.update(pickle.load(f))

    embedding_dict = {
        k: (
            v.detach().cpu().float()
            if torch.is_tensor(v)
            else torch.as_tensor(v, dtype=torch.float32)
        )
        for k, v in raw_dict.items()
    }
    print(f"Loaded {len(embedding_dict):,} ESM-1b protein embeddings")

    c1_pairs = load_pairs_from_tsv(c1_path, embedding_dict)
    c2_pairs = load_pairs_from_tsv(c2_path, embedding_dict)
    c3_pairs = load_pairs_from_tsv(c3_path, embedding_dict)
    rice_pairs = (
        load_pairs_from_tsv(rice_path, embedding_dict)
        if (rice_path and os.path.exists(rice_path))
        else []
    )

    c1_labels = np.array([lbl for _, _, lbl in c1_pairs])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=args.seed)
    train_idx, val_idx = next(sss.split(np.zeros(len(c1_labels)), c1_labels))
    train_sub = [c1_pairs[i] for i in train_idx]
    val_sub = [c1_pairs[i] for i in val_idx]
    print(
        f"C1 Split: {len(train_sub):,} train / {len(val_sub):,} val | "
        f"Test Splits: C2={len(c2_pairs):,}, C3={len(c3_pairs):,}"
        + (f", Rice={len(rice_pairs):,}" if rice_pairs else "")
    )

    train_loader = DataLoader(
        ARACoFusionDataset(train_sub, embedding_dict, random_swap=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=len(train_sub) > args.batch_size,
    )

    model = ARACoFusion(
        embed_dim=1280,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    focal_ls = FocalLossWithLabelSmoothing(
        gamma=args.gamma, smoothing=args.smoothing
    ).to(device)

    best_val_auprc = -1.0
    best_state = None
    no_improve = 0
    start_total = time.time()

    for epoch in range(args.epochs):
        model.train()
        start_ep = time.time()
        running_loss = 0.0

        for e1, e2, batch_y in train_loader:
            e1 = e1.to(device)
            e2 = e2.to(device)
            batch_y = batch_y.to(device).float()

            mc_preds = []
            focal_sum = 0.0
            for _ in range(args.mc_passes):
                y_hat = model(e1, e2, temperature=1.0)
                mc_preds.append(y_hat)
                focal_sum = focal_sum + focal_ls(y_hat, batch_y)

            focal_term = focal_sum / args.mc_passes
            stacked_preds = torch.stack(mc_preds, dim=0)
            var_term = torch.mean(torch.var(stacked_preds, dim=0, unbiased=False))
            loss = focal_term + args.uncertainty_weight * var_term

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(batch_y)

        ep_loss = running_loss / max(1, len(train_sub))
        val_preds, val_labels = predict_pairs(
            model,
            val_sub,
            embedding_dict,
            device,
            temperature=args.temperature,
            symmetric=True,
        )
        val_auprc = average_precision_score(val_labels, val_preds)
        val_auroc = roc_auc_score(val_labels, val_preds)

        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"  Epoch {epoch + 1:02d}/{args.epochs:02d} | Loss: {ep_loss:.5f} | "
            f"Val AUPRC: {val_auprc:.4f} (Best: {best_val_auprc:.4f}) | "
            f"Val AUROC: {val_auroc:.4f} | Time: {time.time() - start_ep:.1f}s"
        )

        if no_improve >= args.patience:
            print(
                f"Early stopping at epoch {epoch + 1} (no Val AUPRC improvement for {args.patience} epochs)"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    if model_out:
        os.makedirs(os.path.dirname(os.path.abspath(model_out)), exist_ok=True)
        torch.save(model.state_dict(), model_out)
        print(f"Saved best ARACoFusion checkpoint to: {model_out}")

    os.makedirs(output_dir, exist_ok=True)
    c1_csv = os.path.join(output_dir, "aracofusion_c1_scores.csv")
    c2_csv = os.path.join(output_dir, "aracofusion_c2_scores.csv")
    c3_csv = os.path.join(output_dir, "aracofusion_c3_scores.csv")
    rice_csv = os.path.join(output_dir, "aracofusion_rice_scores.csv") if rice_pairs else None

    eval_items = [
        ("C1 (Train)", c1_pairs, c1_csv),
        ("C2 (Test)", c2_pairs, c2_csv),
        ("C3 (Test)", c3_pairs, c3_csv),
    ]
    if rice_pairs:
        eval_items.append(("Rice (Test)", rice_pairs, rice_csv))

    print(
        f"\nEvaluating best ARACoFusion checkpoint (Temperature T={args.temperature}, "
        f"Total time: {time.time() - start_total:.0f}s):"
    )
    for tag, split_pairs, out_csv in eval_items:
        pr, roc = save_and_score_split(
            model, split_pairs, embedding_dict, device, out_csv, temperature=args.temperature
        )
        print(f"  {tag:<12} | AUPRC: {pr:.4f} | AUROC: {roc:.4f} -> {out_csv}")

    eval_script = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "scripts",
        "evaluate.py",
    )
    cmd = [sys.executable, eval_script, "--suite", args.suite, "--c1", c1_csv, "--output_dir", output_dir]
    if args.suite == "DeepAraPPI":
        cmd.extend(["--c2", c2_csv, "--c3", c3_csv])
        if rice_csv:
            cmd.extend(["--rice", rice_csv])
    else:
        cmd.extend(["--esm_c2", c2_csv, "--esm_c3", c3_csv])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
