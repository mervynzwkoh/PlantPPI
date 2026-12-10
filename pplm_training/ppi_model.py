#!/usr/bin/env python3
"""
PPI Classifier Model Definition for Plant-PPLM Training.

Architecture: PPI_inter_intra_attn_embed_single_pooling
  - 3 linear projection heads (inter-attn, intra-attn, embedding) -> 660 dims each
  - 5-way concatenation -> 3300 dims
  - 5-layer MLP: 3300->1024->512->256->128->1 (LayerNorm + ReLU, Sigmoid output)

Reference: Liu, Chen & Zhang, Nat. Commun. 2026
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn


class PPI_inter_intra_attn_embed_single_pooling(nn.Module):
    """PPLM-PPI classifier MLP head."""

    def __init__(self, input_dim=660, embedding_dim=1280):
        super().__init__()
        prev_dim = input_dim
        self.linear_intra = nn.Linear(prev_dim, prev_dim)
        self.linear_inter = nn.Linear(prev_dim, prev_dim)
        self.linear_embed = nn.Linear(embedding_dim, prev_dim)

        layers = [
            nn.Linear(prev_dim * 5, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        ]
        self.mlp = nn.Sequential(*layers)

    def forward(self, inter_attn, intra_attn_A, intra_attn_B, embed_A, embed_B):
        inter_attn = self.linear_inter(inter_attn)
        intra_attn_A = self.linear_intra(intra_attn_A)
        intra_attn_B = self.linear_intra(intra_attn_B)
        embed_A = self.linear_embed(embed_A)
        embed_B = self.linear_embed(embed_B)

        features = torch.cat(
            [inter_attn, intra_attn_A, intra_attn_B, embed_A, embed_B], dim=-1
        )
        return self.mlp(features)


def evaluate(GT, Pre, thresh=0.5):
    """Compute evaluation metrics matching PPLM-PPI's original evaluation signature."""
    GT = np.array(GT)
    Pre = np.array(Pre)

    idx_list = np.argsort(-Pre)
    GT_sorted = [GT[idx] for idx in idx_list]
    Top10 = np.sum(GT_sorted[:10]) / 10
    Top20 = np.sum(GT_sorted[:20]) / 20
    Top50 = np.sum(GT_sorted[:50]) / 50

    try:
        AUC_ROC = roc_auc_score(GT, Pre)
    except ValueError:
        AUC_ROC = 0.0
    precision_list, recall_list, _ = precision_recall_curve(GT, Pre)
    AUC_PR = auc(recall_list, precision_list)

    Pre_binary = [1 if item > thresh else 0 for item in Pre]
    accuracy = accuracy_score(GT, Pre_binary)
    recall = recall_score(GT, Pre_binary, zero_division=0)
    precision = precision_score(GT, Pre_binary, zero_division=0)
    F1_score = f1_score(GT, Pre_binary, average="binary", zero_division=0)

    return precision, recall, accuracy, F1_score, Top10, Top20, Top50, AUC_ROC, AUC_PR


def evaluate_extended(GT, Pre, thresh=0.5):
    """Compute comprehensive evaluation metrics including specificity and MCC."""
    GT_arr = np.array(GT)
    Pre_arr = np.array(Pre)

    precision, recall, accuracy, F1_score, Top10, Top20, Top50, AUC_ROC, AUC_PR = evaluate(
        GT_arr, Pre_arr, thresh=thresh
    )

    Pre_binary = [1 if item > thresh else 0 for item in Pre_arr]
    MCC = matthews_corrcoef(GT_arr, Pre_binary)
    tn, fp, fn, tp = confusion_matrix(GT_arr, Pre_binary, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return (
        precision,
        recall,
        accuracy,
        F1_score,
        specificity,
        MCC,
        Top10,
        Top20,
        Top50,
        AUC_ROC,
        AUC_PR,
    )
