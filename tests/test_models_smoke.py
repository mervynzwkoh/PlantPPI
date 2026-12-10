"""CPU smoke tests for model registry, baselines, PPLM head, train.py, and setup_sequences.py."""

import pickle
import subprocess
import sys
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parent.parent


def test_model_registry_and_example_mlp_forward():
    from models import build_model, list_models

    assert "example_mlp" in list_models()
    model = build_model("example_mlp", embed_dim=16, hidden_dims=(8,), dropout=0.0)
    x_a = torch.randn(4, 16)
    x_b = torch.randn(4, 16)
    logits = model(x_a, x_b)
    probs = model.predict_proba(x_a, x_b)
    assert logits.shape == (4,)
    assert probs.shape == (4,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_baseline_and_pplm_forward_smoke():
    from baselines.train_aracofusion import ARACoFusion
    from baselines.train_deeparappi import DeepAraPPI_SiameseRCNN, DeepAraPPI_VectorMLP
    from baselines.train_esmarappi import ESMAraPPI_MLP
    from pplm_training.ppi_model import PPI_inter_intra_attn_embed_single_pooling

    e1 = torch.randn(4, 1280)
    e2 = torch.randn(4, 1280)

    esm_mlp = ESMAraPPI_MLP()
    assert esm_mlp(e1, e2).shape == (4, 1)

    araco = ARACoFusion(embed_dim=1280, num_heads=8)
    araco.eval()
    assert araco(e1, e2).shape == (4,)

    vec_mlp = DeepAraPPI_VectorMLP(in_dim=128)
    assert vec_mlp(torch.randn(4, 128), torch.randn(4, 128)).shape == (4, 2)

    rcnn = DeepAraPPI_SiameseRCNN(dim=32, hidden_dim=50)
    assert rcnn(torch.randn(2, 32, 2000), torch.randn(2, 32, 2000)).shape == (2, 2)

    pplm_head = PPI_inter_intra_attn_embed_single_pooling()
    out = pplm_head(
        torch.randn(4, 660),
        torch.randn(4, 660),
        torch.randn(4, 660),
        e1,
        e2,
    )
    assert out.shape == (4, 1)


def test_train_cli_smoke(tmp_path):
    prots = [f"P{i}" for i in range(12)]
    emb = {p: torch.randn(16) for p in prots}
    emb_path = tmp_path / "emb.pkl"
    with open(emb_path, "wb") as f:
        pickle.dump(emb, f)

    c1_tsv = tmp_path / "c1.tsv"
    c2_tsv = tmp_path / "c2.tsv"
    c1_lines = ["protein_a\tprotein_b\tlabel\n"]
    for i in range(10):
        lbl = 1 if i % 2 == 0 else 0
        c1_lines.append(f"P{i % 6}\tP{(i + 1) % 6}\t{lbl}\n")
    c1_tsv.write_text("".join(c1_lines), encoding="utf-8")

    c2_lines = [
        "protein_a\tprotein_b\tlabel\n",
        "P6\tP7\t1\n",
        "P8\tP9\t0\n",
        "P10\tP11\t1\n",
        "P6\tP11\t0\n",
    ]
    c2_tsv.write_text("".join(c2_lines), encoding="utf-8")

    ds_cfg = tmp_path / "ds.yaml"
    ds_cfg.write_text(
        yaml.safe_dump({"suite": "ESMAraPPI", "splits": {"c1_train": str(c1_tsv), "c2_test": str(c2_tsv)}}),
        encoding="utf-8",
    )
    model_cfg = tmp_path / "model.yaml"
    model_cfg.write_text(
        yaml.safe_dump(
            {
                "model": {"name": "example_mlp", "kwargs": {"embed_dim": 16, "hidden_dims": [8], "dropout": 0.0}},
                "training": {"epochs": 1, "batch_size": 4, "lr": 0.001, "val_fraction": 0.3, "patience": 0, "seed": 7},
            }
        ),
        encoding="utf-8",
    )

    runs_root = tmp_path / "runs"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            "--dataset",
            str(ds_cfg),
            "--model",
            str(model_cfg),
            "--embeddings",
            str(emb_path),
            "--exp_name",
            "smoke",
            "--output_root",
            str(runs_root),
        ],
        check=True,
    )

    run_dir = runs_root / "smoke"
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "best_model.pt").exists()
    assert (run_dir / "c2_test_scores.csv").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "benchmark_summary.csv").exists()


def test_setup_sequences_cli_smoke(tmp_path):
    fasta = tmp_path / "ara.fasta"
    fasta.write_text(">sp|P1|PROT1_ARATH\nMKTLL\n>sp|P2|PROT2_ARATH\nACDEF\n", encoding="utf-8")
    tsv = tmp_path / "pairs.tsv"
    tsv.write_text("protein_a\tprotein_b\tlabel\nP1\tP2\t1\n", encoding="utf-8")
    out_pkl = tmp_path / "ara.pkl"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "setup_sequences.py"),
            "build-arabidopsis",
            "--input",
            str(fasta),
            "--uniparc_fasta",
            str(tmp_path / "none.fasta"),
            "--uniparc_mapping",
            str(tmp_path / "none.json"),
            "--esmarappi_fasta",
            str(tmp_path / "none2.fasta"),
            "--output",
            str(out_pkl),
            "--verify",
            str(tsv),
        ],
        check=True,
    )
    assert out_pkl.exists()

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "setup_sequences.py"),
            "verify",
            "--seq_db",
            str(out_pkl),
            "--datasets",
            str(tsv),
            "--strict",
        ],
        check=True,
    )
