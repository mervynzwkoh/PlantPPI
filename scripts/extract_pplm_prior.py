#!/usr/bin/env python3
"""
Compact Per-Split PPLM Paired Inter-Chain Attention & Zero-Shot Prior Extractor.

Creates one inode-friendly `.h5` file per benchmark split containing:
  - `pair_ids`        : `[N]` UTF-8 strings (`"{protein_a}-{protein_b}"`)
  - `max_inter_attn`  : `[N, 660]` float16 (`lzf` compressed)
  - `mean_inter_attn` : `[N, 660]` float16 (`lzf` compressed)
  - `zs_prob_mean`    : `[N]` float32 (zero-shot `mean` 5-model symmetric probability)
  - `zs_prob_max`     : `[N]` float32 (zero-shot `max` 5-model symmetric probability)
  - `zs_prob`         : `[N]` float32 (`0.5 * (zs_prob_mean + zs_prob_max)`)
  - `zs_logit`        : `[N]` float32 (`logit(clip(zs_prob, 1e-6, 1 - 1e-6))`)

Supports TWO modes:
  1. `--from_pkl_dir <dir>` (FAST): Converts an existing `pplm_training/extract_features.py`
     `.pkl` directory by scoring with frozen `external/PPLM/weights/ppi_models.pkl` in batches.
  2. `--from_sequences`: Runs frozen `external/PPLM/weights/pplm_t33_650M.pt` + `ppi_models.pkl`
     directly from sequence DBs with proportional cropping (`LA + LB <= 1020`), exact FP32
     precision (required for PPLM's custom `RotaryEmbedding` `einsum`), and `--resume` support.
"""

import argparse
import os
import pickle
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PPLM_DIR = os.path.join(PROJECT_ROOT, "external", "PPLM")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if PPLM_DIR not in sys.path:
    sys.path.insert(0, PPLM_DIR)

from pplm_training.ppi_model import PPI_inter_intra_attn_embed_single_pooling  # noqa: E402
from utils.data import load_pairs, load_sequence_db, resolve_sequence  # noqa: E402
from utils.metrics import compute_metrics  # noqa: E402


def load_zero_shot_heads(
    weights_path: str, device: torch.device
) -> Dict[str, List[torch.nn.Module]]:
    """Load frozen zero-shot PPLM-PPI `mean` and `max` ensemble heads."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Zero-shot PPLM-PPI weights not found at {weights_path}. "
            "Run `bash hpc/setup_hpc_cache.sh` on login node."
        )
    raw = torch.load(weights_path, map_location="cpu", weights_only=False)
    heads: Dict[str, List[torch.nn.Module]] = {"mean": [], "max": []}
    for mode in ("mean", "max"):
        for sd in raw.get(mode, []):
            m = PPI_inter_intra_attn_embed_single_pooling()
            m.load_state_dict(sd)
            m.to(device)
            m.eval()
            heads[mode].append(m)
    print(
        f"Loaded frozen zero-shot PPLM heads: "
        f"{len(heads['mean'])} mean + {len(heads['max'])} max"
    )
    return heads


def load_pplm_backbone(backbone_path: str, device: torch.device):
    """Load frozen paired PPLM 650M Transformer backbone."""
    from pplm import Alphabet, PPLM

    if not os.path.exists(backbone_path):
        raise FileNotFoundError(
            f"PPLM backbone weights not found at {backbone_path}. "
            "Run `bash hpc/setup_hpc_cache.sh` on login node."
        )
    alphabet = Alphabet.from_architecture()
    batch_converter = alphabet.get_batch_converter()
    model_data = torch.load(backbone_path, map_location="cpu", weights_only=False)
    param = model_data["param"]
    state = model_data["model"]
    model = PPLM(
        num_layers=param["encoder_layers"],
        embed_dim=param["encoder_embed_dim"],
        attention_heads=param["encoder_attention_heads"],
        token_dropout=False,
        alphabet=alphabet,
    )
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model, batch_converter


@torch.no_grad()
def score_zero_shot_batch(
    heads: Dict[str, List[torch.nn.Module]],
    feats_list: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute symmetric zero-shot probabilities for a batch of PPLM feature dicts."""
    probs_by_mode = {}
    for mode in ("mean", "max"):
        inter = torch.stack([f[f"{mode}_inter_attn"].float() for f in feats_list]).to(device)
        aa = torch.stack([f[f"{mode}_attn_AA"].float() for f in feats_list]).to(device)
        bb = torch.stack([f[f"{mode}_attn_BB"].float() for f in feats_list]).to(device)
        ea = torch.stack([f[f"{mode}_embed_A"].float() for f in feats_list]).to(device)
        eb = torch.stack([f[f"{mode}_embed_B"].float() for f in feats_list]).to(device)

        preds = []
        for head in heads[mode]:
            p_ab = head(inter, aa, bb, ea, eb).reshape(-1)
            p_ba = head(inter, bb, aa, eb, ea).reshape(-1)
            preds.append(0.5 * (p_ab + p_ba))
        probs_by_mode[mode] = torch.stack(preds, dim=0).mean(dim=0).cpu().numpy()

    return probs_by_mode["mean"].astype(np.float32), probs_by_mode["max"].astype(np.float32)


@torch.no_grad()
def extract_single_pair_pplm(
    backbone,
    batch_converter,
    seq_a: str,
    seq_b: str,
    device: torch.device,
    max_pair_len: int = 1020,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    """Run one forward pass of frozen PPLM on `(seq_a, seq_b)` and return pooled features."""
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
    tot_tok = la + 2 + lb + 2
    inter_mask = torch.ones((tot_tok, tot_tok), device=device)
    inter_mask[: la + 2, : la + 2] = 0
    inter_mask[la + 2 :, la + 2 :] = 0

    if device.type == "cuda" and amp_dtype is not None:
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            out = backbone(
                tokens,
                inter_mask,
                repr_layers=[33],
                need_head_weights=True,
                return_contacts=False,
            )
    else:
        out = backbone(
            tokens,
            inter_mask,
            repr_layers=[33],
            need_head_weights=True,
            return_contacts=False,
        )

    embed_a = out["representations"][33][0, 1 : la + 1, :].float()
    embed_b = out["representations"][33][0, -(lb + 1) : -1, :].float()

    attns = out["attentions"].squeeze(0).float()  # [33, 20, T, T]
    n_heads = attns.shape[0] * attns.shape[1]
    attn_aa = attns[:, :, 1 : la + 1, 1 : la + 1].reshape(n_heads, la, la)
    attn_ab = attns[:, :, 1 : la + 1, -(lb + 1) : -1].reshape(n_heads, la, lb)
    attn_ba = attns[:, :, -(lb + 1) : -1, 1 : la + 1].reshape(n_heads, lb, la)
    attn_bb = attns[:, :, -(lb + 1) : -1, -(lb + 1) : -1].reshape(n_heads, lb, lb)
    inter_attn = 0.5 * (attn_ab + attn_ba.transpose(1, 2))

    return {
        "mean_inter_attn": inter_attn.mean(dim=(1, 2)).cpu(),
        "mean_attn_AA": attn_aa.mean(dim=(1, 2)).cpu(),
        "mean_attn_BB": attn_bb.mean(dim=(1, 2)).cpu(),
        "mean_embed_A": embed_a.mean(dim=0).cpu(),
        "mean_embed_B": embed_b.mean(dim=0).cpu(),
        "max_inter_attn": inter_attn.amax(dim=(1, 2)).cpu(),
        "max_attn_AA": attn_aa.amax(dim=(1, 2)).cpu(),
        "max_attn_BB": attn_bb.amax(dim=(1, 2)).cpu(),
        "max_embed_A": embed_a.amax(dim=0).cpu(),
        "max_embed_B": embed_b.amax(dim=0).cpu(),
    }


def save_prior_h5(
    output_path: str,
    pair_ids: List[str],
    max_inter: np.ndarray,
    mean_inter: np.ndarray,
    zs_prob_mean: np.ndarray,
    zs_prob_max: np.ndarray,
    amp_dtype_name: str = "fp32",
) -> None:
    import h5py

    zs_prob = 0.5 * (zs_prob_mean + zs_prob_max)
    p_clip = np.clip(zs_prob.astype(np.float64), 1e-6, 1.0 - 1e-6)
    zs_logit = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = output_path + ".tmp"
    dt_str = h5py.string_dtype(encoding="utf-8")
    with h5py.File(tmp_path, "w") as hf:
        hf.attrs["amp_dtype"] = str(amp_dtype_name)
        hf.attrs["extractor_version"] = 2
        hf.create_dataset("pair_ids", data=np.array(pair_ids, dtype=object), dtype=dt_str)
        hf.create_dataset(
            "max_inter_attn", data=max_inter.astype(np.float16), compression="lzf"
        )
        hf.create_dataset(
            "mean_inter_attn", data=mean_inter.astype(np.float16), compression="lzf"
        )
        hf.create_dataset("zs_prob_mean", data=zs_prob_mean.astype(np.float32))
        hf.create_dataset("zs_prob_max", data=zs_prob_max.astype(np.float32))
        hf.create_dataset("zs_prob", data=zs_prob.astype(np.float32))
        hf.create_dataset("zs_logit", data=zs_logit)
    os.replace(tmp_path, output_path)


def load_existing_prior_h5(
    path: str, expected_amp_dtype: Optional[str] = None
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float, float]]:
    import h5py

    cached: Dict[str, Tuple[np.ndarray, np.ndarray, float, float]] = {}
    if not os.path.exists(path):
        return cached
    with h5py.File(path, "r") as hf:
        stored_amp = hf.attrs.get("amp_dtype", None)
        if isinstance(stored_amp, (bytes, bytearray)):
            stored_amp = stored_amp.decode("utf-8")
        if expected_amp_dtype is not None and stored_amp != expected_amp_dtype:
            print(
                f"WARNING: Ignoring stale cache {path} (stored amp_dtype={stored_amp!r}, "
                f"expected {expected_amp_dtype!r}); re-extracting cleanly."
            )
            return {}
        pids = hf["pair_ids"][:]
        mx = hf["max_inter_attn"][:]
        mn = hf["mean_inter_attn"][:]
        pm = hf["zs_prob_mean"][:]
        px = hf["zs_prob_max"][:]
        for i, raw in enumerate(pids):
            pid = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            cached[pid] = (mx[i], mn[i], float(pm[i]), float(px[i]))
    return cached


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build compact per-split PPLM inter-chain & zero-shot prior .h5"
    )
    parser.add_argument("--input", required=True, help="Input benchmark split TSV")
    parser.add_argument("--output", required=True, help="Output compact .h5 path")
    parser.add_argument(
        "--from_pkl_dir",
        default=None,
        help="Optional existing directory of per-pair PPLM .pkl files for fast conversion",
    )
    parser.add_argument(
        "--seq_db",
        default="data/sequences/uniprot_arabidopsis_final.pkl",
        help="Pickled sequence DB (required if extracting from sequences)",
    )
    parser.add_argument(
        "--pplm_backbone",
        default=os.path.join(PPLM_DIR, "weights", "pplm_t33_650M.pt"),
        help="Path to pplm_t33_650M.pt",
    )
    parser.add_argument(
        "--ppi_weights",
        default=os.path.join(PPLM_DIR, "weights", "ppi_models.pkl"),
        help="Path to zero-shot ppi_models.pkl",
    )
    parser.add_argument("--max_pair_len", type=int, default=1020)
    parser.add_argument("--head_batch_size", type=int, default=256)
    parser.add_argument("--save_every", type=int, default=2000)
    parser.add_argument(
        "--amp_dtype",
        default="fp32",
        choices=["fp32", "bf16", "fp16"],
        help="Precision for PPLM forward pass (MUST be fp32; bf16/fp16 corrupts PPLM RotaryEmbedding einsum)",
    )
    parser.add_argument(
        "--min_sanity_auprc",
        type=float,
        default=0.0,
        help="Optional minimum zero-shot sanity AUPRC; raises RuntimeError if below threshold",
    )
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()

    if args.amp_dtype != "fp32":
        print(
            f"WARNING: --amp_dtype={args.amp_dtype} is NOT recommended for PPLM! "
            "PyTorch AMP casts RotaryEmbedding's `einsum(t, inv_freq)` to low precision, "
            "corrupting rotary phases past residue ~256 and degrading zero-shot AUPRC."
        )

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if args.amp_dtype == "bf16"
        else (torch.float16 if args.amp_dtype == "fp16" else None)
    )

    pairs = load_pairs(args.input)
    print(
        f"=== Extracting PPLM Prior: {args.input} ({len(pairs):,} pairs, "
        f"device={device}, amp_dtype={args.amp_dtype}) ==="
    )

    cached = (
        load_existing_prior_h5(args.output, expected_amp_dtype=args.amp_dtype)
        if args.resume
        else {}
    )
    if cached:
        print(f"Resumed {len(cached):,} existing pairs from {args.output}")

    heads = load_zero_shot_heads(args.ppi_weights, device)

    def _flush() -> None:
        pids, mx_l, mn_l, pm_l, px_l = [], [], [], [], []
        for p1, p2, _ in pairs:
            pid = f"{p1}-{p2}"
            hit = cached.get(pid) or cached.get(f"{p2}-{p1}")
            if hit is None:
                continue
            pids.append(pid)
            mx_l.append(hit[0])
            mn_l.append(hit[1])
            pm_l.append(hit[2])
            px_l.append(hit[3])
        if pids:
            save_prior_h5(
                args.output,
                pids,
                np.stack(mx_l, axis=0),
                np.stack(mn_l, axis=0),
                np.asarray(pm_l, dtype=np.float32),
                np.asarray(px_l, dtype=np.float32),
                amp_dtype_name=args.amp_dtype,
            )

    todo = [
        (p1, p2, lbl)
        for p1, p2, lbl in pairs
        if (f"{p1}-{p2}" not in cached) and (f"{p2}-{p1}" not in cached)
    ]
    print(f"Pairs remaining: {len(todo):,}")

    t0 = time.time()
    if todo and args.from_pkl_dir and os.path.isdir(args.from_pkl_dir):
        print(f"Fast conversion mode from existing .pkl dir: {args.from_pkl_dir}")
        batch_pids: List[str] = []
        batch_feats: List[Dict[str, torch.Tensor]] = []
        missing_pkl = 0

        for idx, (p1, p2, _) in enumerate(todo, 1):
            pid = f"{p1}-{p2}"
            fp = os.path.join(args.from_pkl_dir, f"{p1}-{p2}.pkl")
            if not os.path.exists(fp):
                fp_rev = os.path.join(args.from_pkl_dir, f"{p2}-{p1}.pkl")
                fp = fp_rev if os.path.exists(fp_rev) else fp
            if not os.path.exists(fp):
                missing_pkl += 1
                continue
            with open(fp, "rb") as f:
                feat = pickle.load(f)
            batch_pids.append(pid)
            batch_feats.append(feat)

            if len(batch_feats) >= args.head_batch_size or idx == len(todo):
                pm, px = score_zero_shot_batch(heads, batch_feats, device)
                for b_i, b_pid in enumerate(batch_pids):
                    cached[b_pid] = (
                        batch_feats[b_i]["max_inter_attn"].detach().cpu().float().numpy().astype(np.float16),
                        batch_feats[b_i]["mean_inter_attn"].detach().cpu().float().numpy().astype(np.float16),
                        float(pm[b_i]),
                        float(px[b_i]),
                    )
                batch_pids.clear()
                batch_feats.clear()

            if idx % 2000 == 0 or idx == len(todo):
                rate = idx / max(0.1, time.time() - t0)
                print(f"  Converted {idx:,}/{len(todo):,} ({rate:.1f} pairs/sec, missing={missing_pkl})")
        _flush()
    elif todo:
        print(f"Sequence extraction mode using seq_db={args.seq_db}")
        seq_db = load_sequence_db(args.seq_db)
        backbone, batch_converter = load_pplm_backbone(args.pplm_backbone, device)

        batch_pids = []
        batch_feats = []
        skipped = 0
        for idx, (p1, p2, _) in enumerate(todo, 1):
            s1 = resolve_sequence(p1, seq_db)
            s2 = resolve_sequence(p2, seq_db)
            if not s1 or not s2:
                skipped += 1
                continue
            feat = extract_single_pair_pplm(
                backbone,
                batch_converter,
                s1,
                s2,
                device,
                max_pair_len=args.max_pair_len,
                amp_dtype=amp_dtype,
            )
            batch_pids.append(f"{p1}-{p2}")
            batch_feats.append(feat)

            if len(batch_feats) >= 32 or idx == len(todo):
                pm, px = score_zero_shot_batch(heads, batch_feats, device)
                for b_i, b_pid in enumerate(batch_pids):
                    cached[b_pid] = (
                        batch_feats[b_i]["max_inter_attn"].numpy().astype(np.float16),
                        batch_feats[b_i]["mean_inter_attn"].numpy().astype(np.float16),
                        float(pm[b_i]),
                        float(px[b_i]),
                    )
                batch_pids.clear()
                batch_feats.clear()

            if idx % 500 == 0 or idx == len(todo):
                rate = idx / max(0.1, time.time() - t0)
                print(f"  Extracted {idx:,}/{len(todo):,} ({rate:.1f} pairs/sec, skipped={skipped})")
            if args.save_every > 0 and idx % args.save_every == 0:
                _flush()
        _flush()
    else:
        _flush()

    # Zero-shot sanity check on labels
    y_true, y_score = [], []
    for p1, p2, lbl in pairs:
        hit = cached.get(f"{p1}-{p2}") or cached.get(f"{p2}-{p1}")
        if hit is not None:
            y_true.append(int(lbl))
            y_score.append(0.5 * (hit[2] + hit[3]))
    if len(y_true) > 0 and len(set(y_true)) == 2:
        m = compute_metrics(np.asarray(y_true), np.asarray(y_score))
        size_mb = os.path.getsize(args.output) / (1024 * 1024)
        print(
            f"Saved {len(y_true):,}/{len(pairs):,} pairs to {args.output} ({size_mb:.2f} MB) | "
            f"Zero-Shot Sanity -> AUPRC: {m['AUPRC']:.4f} | AUROC: {m['AUROC']:.4f} | F1: {m['F1_Score']:.4f}"
        )
        if args.min_sanity_auprc > 0.0 and m["AUPRC"] < args.min_sanity_auprc:
            raise RuntimeError(
                f"Zero-shot sanity check FAILED on {args.input}: "
                f"AUPRC={m['AUPRC']:.4f} < min_sanity_auprc={args.min_sanity_auprc:.4f}. "
                "Aborting before extracting remaining splits!"
            )


if __name__ == "__main__":
    main()
