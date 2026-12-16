"""Interactive 2D fixed-projection embedding convergence widget payload builder."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np


def _select_frame_indices(
    epochs: np.ndarray,
    *,
    max_frames: int = 100,
    mem_epoch: int | None = None,
    grok_epoch: int | None = None,
) -> np.ndarray:
    n = len(epochs)
    if n <= max_frames:
        return np.arange(n, dtype=np.int64)
    idx = np.linspace(0, n - 1, max_frames).round().astype(np.int64)
    picks = set(idx.tolist())
    picks.add(0)
    picks.add(n - 1)
    for ep in (mem_epoch, grok_epoch):
        if ep is not None:
            picks.add(int(np.argmin(np.abs(epochs - ep))))
    arr = np.array(sorted(picks), dtype=np.int64)
    if len(arr) > max_frames:
        keep = np.linspace(0, len(arr) - 1, max_frames).round().astype(np.int64)
        keep[-1] = len(arr) - 1
        arr = arr[np.unique(keep)]
    return arr


def _quantize_i16(arr: np.ndarray) -> tuple[bytes, float]:
    max_abs = float(np.max(np.abs(arr)))
    scale = (max_abs / 32767.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -32767.0, 32767.0).astype("<i2")
    return q.tobytes(), scale


def build_embedding_convergence_2d_payload(
    snapshots_field: np.ndarray,
    snapshot_epochs: np.ndarray,
    history: list[dict[str, Any]],
    *,
    run_name: str,
    mem_epoch: int | None = None,
    grok_epoch: int | None = None,
    n_fourier_planes: int = 4,
    max_frames: int = 100,
) -> dict[str, Any]:
    """Project all snapshots onto fixed final Top-2 PCA and top-N Fourier 2D planes."""
    from grokking.analysis import (
        compute_fourier_plane_projection,
        compute_fourier_spectrum,
        compute_pca_projection,
        project_snapshots,
        ring_order_indices,
    )

    epochs_all = snapshot_epochs.astype(np.int64)
    sel = _select_frame_indices(
        epochs_all,
        max_frames=max_frames,
        mem_epoch=mem_epoch,
        grok_epoch=grok_epoch,
    )
    epochs = epochs_all[sel]
    snaps = snapshots_field[sel].astype(np.float64)  # (F, P, D)
    n_frames, p, _ = snaps.shape
    final_field = snapshots_field[-1].astype(np.float64)

    # Final Fourier spectrum & top frequencies
    final_spec = compute_fourier_spectrum(final_field)
    ranked_freqs = (np.argsort(final_spec["frac_power"][1:])[::-1] + 1).tolist()
    top_ks = [int(k) for k in ranked_freqs[: min(n_fourier_planes, len(ranked_freqs))]]

    # Fixed final Top-2 PCA trajectory
    pca_info = compute_pca_projection(final_field, n_components=2)
    pca_traj = project_snapshots(snaps, pca_info["mean"], pca_info["basis"])  # (F, P, 2)
    pca_lim = float(max(np.max(np.abs(pca_traj)) * 1.15, 1e-3))

    # Fixed final Fourier plane trajectories + per-frame Fourier energy fraction
    buf = bytearray()
    pca_bytes, pca_scale = _quantize_i16(pca_traj)
    pca_off = len(buf)
    buf.extend(pca_bytes)

    fourier_planes_meta: list[dict[str, Any]] = []
    for k in top_ks:
        f_info = compute_fourier_plane_projection(final_field, k)
        f_traj = project_snapshots(snaps, f_info["mean"], f_info["basis"])  # (F, P, 2)
        f_lim = float(max(np.max(np.abs(f_traj)) * 1.15, 1e-3))
        f_bytes, f_scale = _quantize_i16(f_traj)
        f_off = len(buf)
        buf.extend(f_bytes)

        inv_k = pow(int(k), p - 2, p)
        fourier_planes_meta.append(
            {
                "k": int(k),
                "inv_k": int(inv_k),
                "energy_pct": round(float(f_info["frac_power"]) * 100.0, 1),
                "off": f_off,
                "scale": round(f_scale, 8),
                "lim": round(f_lim, 5),
                "order": ring_order_indices(p, k)[:-1].tolist(),
                "phase": [round(((a * k) % p) / float(p), 4) for a in range(p)],
            }
        )

    # Track per-frame Fourier energy fraction for the top frequencies + residual
    freq_energy_series: dict[str, list[float]] = {str(k): [] for k in top_ks}
    residual_series: list[float] = []
    top_set = set(top_ks)
    for i in range(n_frames):
        sp = compute_fourier_spectrum(snaps[i])["frac_power"]
        used = 0.0
        for k in top_ks:
            val = float(sp[k]) * 100.0
            freq_energy_series[str(k)].append(round(val, 1))
            used += val
        residual_series.append(round(max(0.0, 100.0 - used), 1))

    # Align train/val accuracy to frames
    hist_epochs = np.array([int(r["epoch"]) for r in history], dtype=np.int64)
    tr_acc = [
        round(float(history[int(np.argmin(np.abs(hist_epochs - ep)))]["train_acc"]) * 100.0, 1)
        for ep in epochs
    ]
    va_acc = [
        round(float(history[int(np.argmin(np.abs(hist_epochs - ep)))]["val_acc"]) * 100.0, 1)
        for ep in epochs
    ]

    return {
        "run_name": run_name,
        "p": int(p),
        "n_frames": int(n_frames),
        "epochs": epochs.tolist(),
        "mem_epoch": mem_epoch,
        "grok_epoch": grok_epoch,
        "train_acc": tr_acc,
        "val_acc": va_acc,
        "pca": {
            "ev": [round(float(x) * 100.0, 1) for x in pca_info["explained_variance_ratio"]],
            "off": pca_off,
            "scale": round(pca_scale, 8),
            "lim": round(pca_lim, 5),
        },
        "fourier_planes": fourier_planes_meta,
        "freq_energy_series": freq_energy_series,
        "residual_energy": residual_series,
        "bin_b64": base64.b64encode(bytes(buf)).decode("ascii"),
    }
