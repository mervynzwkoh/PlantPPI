"""Unit, symmetry, padding-invariance, SNGP, and CLI tests for Phase 2 models."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent.parent


def _make_padded_pair_batch(
    bsz: int = 4,
    max_la: int = 12,
    max_lb: int = 16,
    dim: int = 28,
    seed: int = 17,
):
    gen = torch.Generator().manual_seed(seed)
    x_a = torch.randn((bsz, max_la, dim), generator=gen)
    x_b = torch.randn((bsz, max_lb, dim), generator=gen)
    lens_a = [max_la, max(3, max_la - 4), max(2, max_la - 6), max(4, max_la - 2)][:bsz]
    lens_b = [max_lb, max(4, max_lb - 7), max(3, max_lb - 5), max(5, max_lb - 3)][:bsz]
    mask_a = torch.zeros((bsz, max_la), dtype=torch.bool)
    mask_b = torch.zeros((bsz, max_lb), dtype=torch.bool)
    for i, (la, lb) in enumerate(zip(lens_a, lens_b)):
        mask_a[i, :la] = True
        mask_b[i, :lb] = True
    # Zero padding initially
    x_a = x_a * mask_a.unsqueeze(-1).float()
    x_b = x_b * mask_b.unsqueeze(-1).float()
    return x_a, mask_a, x_b, mask_b


@pytest.mark.parametrize(
    "model_name",
    ["residue_ban_contact", "tuna_sngp", "multiscale_motif_cnn", "ban_motif_hybrid"],
)
def test_phase2_models_strict_symmetry_and_padding_invariance(model_name):
    from models import build_model, list_models

    assert model_name in list_models()
    extra = (
        {"num_inducing": 32, "gp_input_dim": 24, "d_model": 32, "num_heads": 4}
        if model_name == "tuna_sngp"
        else {"d_model": 32}
    )
    if model_name == "residue_ban_contact":
        extra.update({"num_heads": 4, "head_dim": 8, "clf_hidden_dim": 16})
    elif model_name == "multiscale_motif_cnn":
        extra.update({"kernels": (3, 5, 7), "num_blocks": 1, "bilinear_rank": 16, "clf_hidden_dim": 16})
    elif model_name == "ban_motif_hybrid":
        extra.update(
            {
                "kernels": (3, 5, 7),
                "num_motif_blocks": 1,
                "num_heads": 4,
                "head_dim": 8,
                "bilinear_rank": 16,
                "clf_hidden_dim": 16,
            }
        )

    model = build_model(
        model_name,
        embed_dim=28,
        modality_dims=[16, 12],
        dropout=0.0,
        **extra,
    )
    assert model.input_type == "residue"
    model.eval()

    x_a, mask_a, x_b, mask_b = _make_padded_pair_batch(bsz=4, max_la=12, max_lb=16, dim=28)

    out_ab = model(x_a, x_b, mask_a=mask_a, mask_b=mask_b)
    out_ba = model(x_b, x_a, mask_a=mask_b, mask_b=mask_a)
    assert out_ab.shape == (4,)
    assert torch.isfinite(out_ab).all()
    assert torch.allclose(out_ab, out_ba, atol=1e-4)

    # Padding invariance: corrupting padded entries must not affect logits
    x_a_noisy = x_a.clone()
    x_b_noisy = x_b.clone()
    x_a_noisy[~mask_a] = 999.0
    x_b_noisy[~mask_b] = -999.0
    out_noisy = model(x_a_noisy, x_b_noisy, mask_a=mask_a, mask_b=mask_b)
    assert torch.allclose(out_ab, out_noisy, atol=1e-4)


def test_residue_ban_contact_sparsity_aux_loss_and_grads():
    from models import build_model
    from utils.losses import build_loss

    model = build_model(
        "residue_ban_contact",
        embed_dim=16,
        d_model=24,
        num_heads=4,
        head_dim=8,
        clf_hidden_dim=16,
        dropout=0.0,
        sparsity_weight=0.05,
    )
    model.train()
    x_a, mask_a, x_b, mask_b = _make_padded_pair_batch(bsz=4, max_la=10, max_lb=14, dim=16)
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])

    out = model.forward_with_aux(x_a, x_b, mask_a=mask_a, mask_b=mask_b)
    assert out["aux_loss"] is not None and out["aux_loss"].item() > 0.0
    assert out["contact_map"].shape == (4, 10, 14)

    criterion = build_loss({"name": "bce_ranking", "lambda_rank": 0.5, "margin": 1.0})
    loss = criterion(out, y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and any(torch.norm(g).item() > 0.0 for g in grads)


def test_tuna_sngp_covariance_fitting_and_mean_field_scaling():
    from models import build_model
    from utils.data import ResidueRAMPairDataset, collate_residue_pairs

    model = build_model(
        "tuna_sngp",
        embed_dim=16,
        d_model=24,
        num_heads=4,
        gp_input_dim=16,
        num_inducing=32,
        dropout=0.0,
    )
    res_dict = {f"P{i}": torch.randn(6 + (i % 5), 16, dtype=torch.float16) for i in range(12)}
    pairs = [(f"P{i % 12}", f"P{(i + 1) % 12}", i % 2) for i in range(20)]
    ds = ResidueRAMPairDataset(pairs, res_dict, random_swap=False)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_residue_pairs)

    assert not bool(model.gp_head.cov_fitted.item())
    model.fit_gp_covariance(loader, torch.device("cpu"))
    assert bool(model.gp_head.cov_fitted.item())

    model.eval()
    x_a, mask_a, x_b, mask_b, _ = next(iter(loader))
    out = model.forward_with_aux(x_a, x_b, mask_a=mask_a, mask_b=mask_b)
    assert (out["gp_variance"] > 0.0).all()
    assert (out["logits"].abs() <= out["raw_logits"].abs() + 1e-5).all()


@pytest.mark.parametrize(
    "model_name,model_kwargs,loss_cfg",
    [
        (
            "residue_ban_contact",
            {"embed_dim": 20, "modality_dims": [12, 8], "d_model": 24, "num_heads": 4, "head_dim": 8, "clf_hidden_dim": 16, "dropout": 0.0},
            {"name": "bce_ranking", "lambda_rank": 0.5, "margin": 1.0},
        ),
        (
            "tuna_sngp",
            {"embed_dim": 20, "modality_dims": [12, 8], "d_model": 24, "num_heads": 4, "gp_input_dim": 16, "num_inducing": 32, "dropout": 0.0},
            {"name": "bce", "label_smoothing": 0.02},
        ),
        (
            "multiscale_motif_cnn",
            {"embed_dim": 20, "modality_dims": [12, 8], "d_model": 24, "kernels": [3, 5, 7], "num_blocks": 1, "bilinear_rank": 16, "clf_hidden_dim": 16, "dropout": 0.0},
            {"name": "bce_ranking", "lambda_rank": 0.5, "margin": 1.0},
        ),
    ],
)
def test_phase2_train_single_fold_end_to_end(model_name, model_kwargs, loss_cfg):
    from scripts.train import predict_logits, train_single_fold
    from utils.splits import make_protein_disjoint_split

    rng = np.random.RandomState(42)
    prots = [f"P{i}" for i in range(20)]
    pairs = []
    seen = set()
    for _ in range(300):
        if len(pairs) >= 100:
            break
        a, b = rng.choice(prots, size=2, replace=False)
        k = tuple(sorted((a, b)))
        if k in seen:
            continue
        seen.add(k)
        pairs.append((a, b, 1 if rng.rand() < 0.3 else 0))

    res_dict = {
        p: torch.randn(5 + (idx % 7), 20, dtype=torch.float16)
        for idx, p in enumerate(prots)
    }
    fold = make_protein_disjoint_split(pairs, val_protein_fraction=0.25, seed=7)
    train_cfg = {
        "epochs": 2,
        "batch_size": 16,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 0,
        "warmup_epochs": 1,
        "grad_clip": 1.0,
        "symmetric_eval": False,
        "modality_dropout": 0.2,
        "calibrate_temperature": True,
        "amp_dtype": "fp32",
        "loss": loss_cfg,
    }
    model, temp, bias, diag, _ = train_single_fold(
        fold_idx=0,
        fold=fold,
        feature_dict=res_dict,
        modality_dims=[12, 8],
        input_mode="residue",
        model_name=model_name,
        model_kwargs=model_kwargs,
        train_cfg=train_cfg,
        device=torch.device("cpu"),
    )
    assert 0.05 <= temp <= 10.0
    assert -5.0 <= bias <= 5.0
    assert "val_selection_auprc" in diag

    logits, gp_var = predict_logits(
        model, fold["val_c2_pairs"], res_dict, torch.device("cpu"), input_mode="residue", symmetric=False
    )
    assert len(logits) == len(fold["val_c2_pairs"])
    if model_name == "tuna_sngp":
        assert gp_var is not None and gp_var > 0.0


def test_phase2_residue_h5_cli_smoke(tmp_path):
    h5py = pytest.importorskip("h5py")

    prots = [f"P{i}" for i in range(18)]
    rice_prots = [f"R{i}" for i in range(6)]
    rng = np.random.RandomState(7)

    def _write_h5(path: Path, plist, dim: int):
        with h5py.File(path, "w") as hf:
            grp = hf.create_group("embeddings")
            for idx, p in enumerate(plist):
                grp.create_dataset(
                    p, data=rng.randn(6 + (idx % 6), dim).astype(np.float16), compression="lzf"
                )

    ara_h5 = tmp_path / "ara.h5"
    rice_h5 = tmp_path / "rice.h5"
    _write_h5(ara_h5, prots, 16)
    _write_h5(rice_h5, rice_prots, 16)

    c1_pairs = [(prots[i % 12], prots[(i + 1) % 12], i % 2) for i in range(36)]
    c2_pairs = [(prots[i % 12], prots[12 + (i % 6)], i % 2) for i in range(12)]
    rice_pairs = [(rice_prots[i % 6], rice_prots[(i + 1) % 6], i % 2) for i in range(8)]

    for fname, plist in [("c1.tsv", c1_pairs), ("c2.tsv", c2_pairs), ("rice.tsv", rice_pairs)]:
        (tmp_path / fname).write_text(
            "protein_a\tprotein_b\tlabel\n"
            + "".join(f"{a}\t{b}\t{lbl}\n" for a, b, lbl in plist),
            encoding="utf-8",
        )

    ds_cfg = tmp_path / "ds.yaml"
    ds_cfg.write_text(
        yaml.safe_dump(
            {
                "suite": "DeepAraPPI",
                "splits": {
                    "c1_train": str(tmp_path / "c1.tsv"),
                    "c2_test": str(tmp_path / "c2.tsv"),
                    "rice_test": str(tmp_path / "rice.tsv"),
                },
            }
        ),
        encoding="utf-8",
    )

    runs_root = tmp_path / "runs_p2"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            "--dataset",
            str(ds_cfg),
            "--model",
            str(ROOT / "configs" / "models" / "tuna_sngp.yaml"),
            "--residue_h5",
            str(ara_h5),
            "--rice_residue_h5",
            str(rice_h5),
            "--n_folds",
            "2",
            "--epochs",
            "1",
            "--batch_size",
            "8",
            "--output_root",
            str(runs_root),
            "--exp_name",
            "p2_tuna_smoke",
        ],
        check=True,
    )
    rdir = runs_root / "p2_tuna_smoke"
    assert (rdir / "best_model_fold0.pt").exists()
    assert (rdir / "best_model_fold1.pt").exists()
    metrics = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
    assert "gp_variance_mean" in metrics["rice_test"]


def test_ensemble_runs_cli_smoke(tmp_path):
    r1 = tmp_path / "m1"
    r2 = tmp_path / "m2"
    r1.mkdir()
    r2.mkdir()
    for rd, scores_c2, scores_rice in [
        (r1, [0.9, 0.2, 0.8, 0.1], [0.7, 0.3, 0.6, 0.2]),
        (r2, [0.8, 0.3, 0.9, 0.2], [0.8, 0.2, 0.7, 0.1]),
    ]:
        (rd / "config.yaml").write_text(
            yaml.safe_dump({"dataset": "configs/datasets/deeparappi.yaml", "model": {"name": rd.name}}),
            encoding="utf-8",
        )
        (rd / "c2_test_scores.csv").write_text(
            "pair_id,pred_score,true_label\n"
            + "\n".join(
                f"A{i}-B{i},{s},{1 if i % 2 == 0 else 0}"
                for i, s in enumerate(scores_c2)
            )
            + "\n",
            encoding="utf-8",
        )
        (rd / "rice_test_scores.csv").write_text(
            "pair_id,pred_score,true_label\n"
            + "\n".join(
                f"RA{i}-RB{i},{s},{1 if i % 2 == 0 else 0}"
                for i, s in enumerate(scores_rice)
            )
            + "\n",
            encoding="utf-8",
        )

    out_root = tmp_path / "ens_runs"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ensemble_runs.py"),
            "--run_dirs",
            str(r1),
            str(r2),
            "--blend_mode",
            "prob",
            "--output_root",
            str(out_root),
            "--exp_name",
            "ens_smoke",
        ],
        check=True,
    )
    edir = out_root / "ens_smoke"
    assert (edir / "metrics.json").exists()
    assert (edir / "c2_test_scores.csv").exists()
    assert (edir / "rice_test_scores.csv").exists()
    metrics = json.loads((edir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["c2_test"]["AUPRC"] == pytest.approx(1.0)
    assert metrics["rice_test"]["AUPRC"] == pytest.approx(1.0)
