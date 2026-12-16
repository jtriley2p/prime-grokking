"""Interactive attention head convergence widget payload builder."""

from __future__ import annotations

from typing import Any

import numpy as np

from grokking.attention import compute_head_fourier_selectivity


def build_attention_heads_payload(
    attn_data: dict[str, Any],
    history: list[dict[str, Any]],
    *,
    run_name: str,
    p: int,
    mem_epoch: int | None = None,
    grok_epoch: int | None = None,
    max_examples: int = 4,
) -> dict[str, Any]:
    """Build compact JSON payload for the interactive attention head convergence widget."""
    epochs = attn_data["epochs"].astype(np.int64)
    mean_pat = attn_data["mean_pattern"].astype(np.float64)       # (S, H, T, T)
    std_pat = attn_data["std_pattern"].astype(np.float64)         # (S, H, T, T)
    ex_pats = attn_data["example_patterns"][:, :max_examples].astype(np.float64)
    score_sweep = attn_data["score_a_sweep"].astype(np.float64)   # (S, H, P)
    pos_labels = [str(x) for x in attn_data["pos_labels"].tolist()]
    example_labels = [str(x) for x in attn_data["example_labels"].tolist()][:max_examples]

    n_snaps, n_heads, seq_len, _ = mean_pat.shape

    # Per-snapshot top Fourier frequency & concentration for each head
    top_freq_by_snap: list[list[list[float | int]]] = []
    for s in range(n_snaps):
        sel = compute_head_fourier_selectivity(score_sweep[s])
        top_freq_by_snap.append(
            [[int(k), round(float(frac) * 100.0, 1)] for k, frac in sel["top_freqs"]]
        )

    # Align train/val accuracy at each snapshot epoch
    hist_epochs = np.array([int(r["epoch"]) for r in history], dtype=np.int64)
    snap_train_acc: list[float] = []
    snap_val_acc: list[float] = []
    for ep in epochs:
        idx = int(np.argmin(np.abs(hist_epochs - ep)))
        snap_train_acc.append(round(float(history[idx]["train_acc"]) * 100.0, 1))
        snap_val_acc.append(round(float(history[idx]["val_acc"]) * 100.0, 1))

    payload: dict[str, Any] = {
        "run_name": run_name,
        "p": int(p),
        "n_heads": int(n_heads),
        "seq_len": int(seq_len),
        "pos_labels": pos_labels,
        "example_labels": example_labels,
        "epochs": epochs.tolist(),
        "mem_epoch": mem_epoch,
        "grok_epoch": grok_epoch,
        "train_acc": snap_train_acc,
        "val_acc": snap_val_acc,
        "mean_pattern": np.round(mean_pat, 3).tolist(),
        "std_pattern": np.round(std_pat, 3).tolist(),
        "example_patterns": np.round(ex_pats, 3).tolist(),
        "head_top_freq": top_freq_by_snap,
    }
    if "op_mean_pattern" in attn_data and "op_labels" in attn_data:
        payload["op_labels"] = [str(x) for x in attn_data["op_labels"].tolist()]
        payload["op_mean_pattern"] = np.round(
            attn_data["op_mean_pattern"].astype(np.float64), 3
        ).tolist()
        payload["op_std_pattern"] = np.round(
            attn_data["op_std_pattern"].astype(np.float64), 3
        ).tolist()
    return payload
