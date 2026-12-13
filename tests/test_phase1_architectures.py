"""Unit, property, and CLI smoke tests for Phase 1 PlantPPI infrastructure & models."""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_pairs(n_prots: int = 30, n_pairs: int = 180, seed: int = 123):
    rng = np.random.RandomState(seed)
    prots = [f"P{i}" for i in range(n_prots)]
    pairs = []
    seen = set()
    for _ in range(n_pairs * 3):
        if len(pairs) >= n_pairs:
            break
        a, b = rng.choice(prots, size=2, replace=False)
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        lbl = 1 if rng.rand() < 0.25 else 0
        pairs.append((a, b, lbl))
    return prots, pairs


def test_protein_disjoint_split_and_folds_zero_leakage():
    from utils.splits import (
        compute_degree_shortcut_spearman,
        compute_training_degree_stats,
        make_protein_disjoint_folds,
        make_protein_disjoint_split,
    )

    _, pairs = _make_synthetic_pairs(n_prots=40, n_pairs=240)
    split = make_protein_disjoint_split(pairs, val_protein_fraction=0.25, seed=7)

    train_prots = split["train_prots"]
    val_prots = split["val_prots"]
    assert train_prots.isdisjoint(val_prots)

    for a, b, _ in split["train_pairs"]:
        assert a in train_prots and b in train_prots
    for a, b, _ in split["val_c2_pairs"]:
        assert (a in val_prots) ^ (b in val_prots)
    for a, b, _ in split["val_c3_pairs"]:
        assert a in val_prots and b in val_prots

    assert (
        len(split["train_pairs"]) + len(split["val_c2_pairs"]) + len(split["val_c3_pairs"])
        == len(pairs)
    )

    folds = make_protein_disjoint_folds(pairs, n_folds=4, seed=7)
    assert len(folds) == 4
    all_val_prots = set()
    for fold in folds:
        assert fold["train_prots"].isdisjoint(fold["val_prots"])
        all_val_prots |= fold["val_prots"]
    assert len(all_val_prots) == len(train_prots | val_prots)

    deg_stats = compute_training_degree_stats(split["train_pairs"])
    c2_pairs = split["val_c2_pairs"]
    fake_scores = np.linspace(0.0, 1.0, len(c2_pairs))
    diag = compute_degree_shortcut_spearman(c2_pairs, fake_scores, deg_stats)
    assert "degree_spearman_pos" in diag and "degree_spearman_total" in diag


@pytest.mark.parametrize("model_name", ["multi_plm_spectral_bilinear", "degree_debiased_ppi"])
def test_phase1_models_strict_symmetry_and_multimodality(model_name):
    from models import build_model, list_models

    assert model_name in list_models()
    model = build_model(
        model_name,
        embed_dim=28,
        modality_dims=[16, 12],
        hidden_dim=32,
        bilinear_rank=16,
        clf_hidden_dim=16,
        dropout=0.0,
    )
    model.eval()
    x_a = torch.randn(6, 28)
    x_b = torch.randn(6, 28)
    out_ab = model(x_a, x_b)
    out_ba = model(x_b, x_a)
    assert out_ab.shape == (6,)
    assert torch.allclose(out_ab, out_ba, atol=1e-5)


def test_degree_debiased_node_branch_drop_at_eval():
    from models import build_model

    model = build_model(
        "degree_debiased_ppi",
        embed_dim=20,
        hidden_dim=32,
        pair_dim=16,
        node_dim=8,
        bilinear_rank=8,
        clf_hidden_dim=16,
        dropout=0.0,
        train_node_weight=1.0,
        eval_node_weight=0.0,
    )
    x_a = torch.randn(8, 20)
    x_b = torch.randn(8, 20)

    model.train()
    aux_train = model.forward_with_aux(x_a, x_b)
    expected_train = aux_train["pair_logits"] + aux_train["node_sum"]
    assert torch.allclose(aux_train["logits"], expected_train, atol=1e-5)
    assert aux_train["z_pair"].shape == (16, 16)
    assert aux_train["z_node"].shape == (16, 8)

    model.eval()
    aux_eval = model.forward_with_aux(x_a, x_b)
    assert torch.allclose(aux_eval["logits"], aux_eval["pair_logits"], atol=1e-6)


@pytest.mark.parametrize(
    "loss_cfg",
    [
        "bce",
        {"name": "focal", "gamma": 2.0, "alpha": 0.75, "label_smoothing": 0.02},
        {"name": "asymmetric_focal", "gamma_pos": 0.0, "gamma_neg": 2.0, "clip_neg": 0.05},
        {"name": "bce_ranking", "lambda_rank": 0.5, "margin": 1.0},
        {
            "name": "degree_debiased",
            "beta_pair": 0.5,
            "beta_decorr": 0.25,
            "beta_ortho": 0.05,
        },
    ],
)
def test_pluggable_losses_finite_and_differentiable(loss_cfg):
    from models import build_model
    from utils.losses import build_loss

    model = build_model(
        "degree_debiased_ppi",
        embed_dim=16,
        hidden_dim=24,
        pair_dim=12,
        node_dim=8,
        bilinear_rank=8,
        clf_hidden_dim=12,
        dropout=0.0,
    )
    model.train()
    criterion = build_loss(loss_cfg)
    x_a = torch.randn(12, 16)
    x_b = torch.randn(12, 16)
    y = torch.tensor([1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0], dtype=torch.float32)

    out = model.forward_with_aux(x_a, x_b)
    loss = criterion(out, y)
    assert torch.isfinite(loss)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(torch.norm(g).item() > 0.0 for g in grads)


def test_multistat_embeddings_and_residue_hdf5_roundtrip(tmp_path):
    from scripts.extract_plm_features import pool_residue_tensor
    from utils.data import (
        MultiFeaturePairDataset,
        ResidueHDF5PairDataset,
        collate_residue_pairs,
        merge_multi_embeddings,
    )

    emb1 = {
        f"P{i}": {
            "mean": torch.randn(8),
            "max": torch.randn(8),
            "std": torch.randn(8),
        }
        for i in range(6)
    }
    emb2 = {f"P{i}": torch.randn(6) for i in range(6)}
    p1 = tmp_path / "b1.pkl"
    p2 = tmp_path / "b2.pkl"
    with open(p1, "wb") as f:
        pickle.dump(emb1, f)
    with open(p2, "wb") as f:
        pickle.dump(emb2, f)

    merged, mod_dims = merge_multi_embeddings([p1, p2], stats=["mean", "max"])
    assert mod_dims == [16, 6]
    assert merged["P0"].shape == (22,)

    pairs = [("P0", "P1", 1), ("P2", "P3", 0), ("P4", "P5", 1)]
    ds = MultiFeaturePairDataset(
        pairs, merged, modality_dims=mod_dims, random_swap=True, modality_dropout=0.5
    )
    xa, xb, y = ds[0]
    assert xa.shape == (22,) and xb.shape == (22,) and y in (0.0, 1.0)
    assert torch.norm(xa).item() > 0.0

    # Residue HDF5 roundtrip with variable sequence lengths (when h5py is installed)
    h5py = pytest.importorskip("h5py")
    h5_path = tmp_path / "res.h5"
    with h5py.File(h5_path, "w") as hf:
        grp = hf.create_group("embeddings")
        for idx, length in enumerate([10, 25, 80, 14, 40, 12]):
            reps = torch.randn(length, 12)
            stats, seg_fp16 = pool_residue_tensor(reps, pool_tokens=32)
            assert stats["mean"].shape == (12,)
            assert seg_fp16.shape == (min(length, 32), 12)
            grp.create_dataset(f"P{idx}", data=seg_fp16, compression="lzf")

    h5_ds = ResidueHDF5PairDataset(pairs, h5_path, preload_ram=False)
    batch = [h5_ds[i] for i in range(len(pairs))]
    xa_pad, mask_a, xb_pad, mask_b, labels = collate_residue_pairs(batch)
    h5_ds.close()

    assert xa_pad.shape == (3, 32, 12)
    assert mask_a.shape == (3, 32)
    assert mask_a[0].sum().item() == 10
    assert mask_a[1].sum().item() == 32
    assert mask_b[0].sum().item() == 25
    assert labels.shape == (3,)


def test_phase1_cli_and_compare_runs_smoke(tmp_path):
    prots, c1_pairs = _make_synthetic_pairs(n_prots=24, n_pairs=120, seed=99)
    rice_prots = [f"R{i}" for i in range(8)]

    def _write_tsv(path: Path, pairs):
        lines = ["protein_a\tprotein_b\tlabel\n"]
        lines.extend(f"{a}\t{b}\t{lbl}\n" for a, b, lbl in pairs)
        path.write_text("".join(lines), encoding="utf-8")

    c1_tsv = tmp_path / "c1.tsv"
    c2_tsv = tmp_path / "c2.tsv"
    c3_tsv = tmp_path / "c3.tsv"
    rice_tsv = tmp_path / "rice.tsv"

    _write_tsv(c1_tsv, c1_pairs)
    _write_tsv(
        c2_tsv,
        [(prots[i], f"U{i}", i % 2) for i in range(10)],
    )
    _write_tsv(
        c3_tsv,
        [(f"U{i}", f"U{(i + 1) % 10}", i % 2) for i in range(10)],
    )
    _write_tsv(
        rice_tsv,
        [(rice_prots[i % 8], rice_prots[(i + 1) % 8], i % 2) for i in range(10)],
    )

    all_ara = prots + [f"U{i}" for i in range(10)]
    b1_ara = {p: {"mean": torch.randn(8), "max": torch.randn(8)} for p in all_ara}
    b2_ara = {p: {"mean": torch.randn(6), "max": torch.randn(6)} for p in all_ara}
    b1_rice = {p: {"mean": torch.randn(8), "max": torch.randn(8)} for p in rice_prots}
    b2_rice = {p: {"mean": torch.randn(6), "max": torch.randn(6)} for p in rice_prots}

    for name, obj in [
        ("b1_ara.pkl", b1_ara),
        ("b2_ara.pkl", b2_ara),
        ("b1_rice.pkl", b1_rice),
        ("b2_rice.pkl", b2_rice),
    ]:
        with open(tmp_path / name, "wb") as f:
            pickle.dump(obj, f)

    ds_cfg = tmp_path / "ds.yaml"
    ds_cfg.write_text(
        yaml.safe_dump(
            {
                "suite": "DeepAraPPI",
                "splits": {
                    "c1_train": str(c1_tsv),
                    "c2_test": str(c2_tsv),
                    "c3_test": str(c3_tsv),
                    "rice_test": str(rice_tsv),
                },
            }
        ),
        encoding="utf-8",
    )

    runs_root = tmp_path / "runs"
    for cfg_name, exp_name in [
        ("multi_plm_spectral_bilinear.yaml", "smoke_spectral"),
        ("degree_debiased_ppi.yaml", "smoke_debiased"),
    ]:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--dataset",
                str(ds_cfg),
                "--model",
                str(ROOT / "configs" / "models" / cfg_name),
                "--embeddings",
                str(tmp_path / "b1_ara.pkl"),
                str(tmp_path / "b2_ara.pkl"),
                "--rice_embeddings",
                str(tmp_path / "b1_rice.pkl"),
                str(tmp_path / "b2_rice.pkl"),
                "--exp_name",
                exp_name,
                "--output_root",
                str(runs_root),
                "--epochs",
                "2",
                "--batch_size",
                "16",
            ],
            check=True,
        )
        run_dir = runs_root / exp_name
        assert (run_dir / "config.yaml").exists()
        assert (run_dir / "best_model.pt").exists()
        assert (run_dir / "c2_test_scores.csv").exists()
        assert (run_dir / "c3_test_scores.csv").exists()
        assert (run_dir / "rice_test_scores.csv").exists()
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert "AUPRC" in metrics["rice_test"]
        assert "degree_spearman_pos" in metrics["c2_test"]

    out_csv = tmp_path / "summary.csv"
    out_md = tmp_path / "summary.md"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "compare_runs.py"),
            "--runs_dir",
            str(runs_root),
            "--output_csv",
            str(out_csv),
            "--output_md",
            str(out_md),
        ],
        check=True,
    )
    assert out_csv.exists() and out_md.exists()
    md_text = out_md.read_text(encoding="utf-8")
    assert "smoke_spectral" in md_text and "smoke_debiased" in md_text


def test_platt_calibration_and_multifold_cli(tmp_path):
    from scripts.train import fit_platt_calibration, logits_to_proba

    # Shifted logits (+3 bias) should be re-centered by Platt calibration
    rng = np.random.RandomState(42)
    y = np.array([1] * 20 + [0] * 180)
    raw_logits = np.where(y == 1, 5.0, 2.0) + rng.normal(0.0, 0.5, size=200)
    temp, bias = fit_platt_calibration(raw_logits, y)
    assert 0.05 <= temp <= 10.0
    assert bias < 0.0
    probs = logits_to_proba(raw_logits, temperature=temp, bias=bias)
    assert probs[y == 1].mean() > 0.5 and probs[y == 0].mean() < 0.5

    # Verify 2-fold protein_disjoint & random_pair CLI checkpoints
    prots, c1_pairs = _make_synthetic_pairs(n_prots=24, n_pairs=120, seed=55)
    c1_tsv = tmp_path / "c1.tsv"
    c2_tsv = tmp_path / "c2.tsv"
    c1_tsv.write_text(
        "protein_a\tprotein_b\tlabel\n"
        + "".join(f"{a}\t{b}\t{lbl}\n" for a, b, lbl in c1_pairs),
        encoding="utf-8",
    )
    c2_tsv.write_text(
        "protein_a\tprotein_b\tlabel\n"
        + "".join(f"{prots[i]}\tU{i}\t{i % 2}\n" for i in range(10)),
        encoding="utf-8",
    )
    emb = {p: torch.randn(16) for p in prots + [f"U{i}" for i in range(10)]}
    emb_path = tmp_path / "emb.pkl"
    with open(emb_path, "wb") as f:
        pickle.dump(emb, f)

    ds_cfg = tmp_path / "ds.yaml"
    ds_cfg.write_text(
        yaml.safe_dump({"suite": "ESMAraPPI", "splits": {"c1_train": str(c1_tsv), "c2_test": str(c2_tsv)}}),
        encoding="utf-8",
    )
    runs_root = tmp_path / "runs_2f"
    for mode, name in [("protein_disjoint", "kf_pd"), ("random_pair", "kf_rp")]:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--dataset",
                str(ds_cfg),
                "--model",
                str(ROOT / "configs" / "models" / "multi_plm_spectral_bilinear.yaml"),
                "--embeddings",
                str(emb_path),
                "--val_split_mode",
                mode,
                "--n_folds",
                "2",
                "--epochs",
                "1",
                "--batch_size",
                "16",
                "--output_root",
                str(runs_root),
                "--exp_name",
                name,
            ],
            check=True,
        )
        rdir = runs_root / name
        assert (rdir / "best_model_fold0.pt").exists()
        assert (rdir / "best_model_fold1.pt").exists()
        metrics = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        assert "calibration_bias_mean" in metrics["c1_train"]
