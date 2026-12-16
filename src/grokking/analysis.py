"""Fourier analysis, fixed-projection geometry, plots, and epoch animations of W_E."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from grokking.attention import (
    _draw_separated_head_heatmap,
    compute_head_fourier_selectivity,
    create_attention_gif,
    plot_attention_convergence,
)
from grokking.config import ExperimentConfig
from grokking.mlp import (
    create_mlp_gif,
    plot_mlp_convergence,
    reconstruct_neuron_grid,
    sort_neurons_by_final_frequency,
)
from grokking.widgets import build_all_widgets


def compute_fourier_spectrum(W_E_field: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the 1D DFT power spectrum of W_E[:P] along the token axis (axis=0).

    Args:
        W_E_field: Real array of shape (P, d_model) for field elements 0..P-1.

    Returns:
        Dictionary with:
          - freqs: (K,) int array 0 .. P//2
          - coeffs: (K, d_model) complex128 unitary rfft coefficients
          - power: (K,) float64 Frobenius energy per frequency (conjugate pairs combined)
          - frac_power: (K,) float64 fraction of non-DC variance at each frequency
    """
    p = W_E_field.shape[0]
    W = W_E_field.astype(np.float64)
    coeffs = np.fft.rfft(W, axis=0) / np.sqrt(p)  # (P//2 + 1, d_model)
    freqs = np.arange(coeffs.shape[0], dtype=np.int64)

    # Parseval energy per real frequency k (double non-DC, non-Nyquist modes for conjugate pair)
    raw_energy = np.sum(np.abs(coeffs) ** 2, axis=1)
    power = raw_energy.copy()
    if p % 2 == 1:
        power[1:] *= 2.0
    else:
        power[1:-1] *= 2.0

    non_dc_total = float(np.sum(power[1:]))
    frac_power = np.zeros_like(power)
    if non_dc_total > 0.0:
        frac_power[1:] = power[1:] / non_dc_total

    return {
        "freqs": freqs,
        "coeffs": coeffs,
        "power": power,
        "frac_power": frac_power,
    }


def compute_pca_projection(W_E_final: np.ndarray, n_components: int = 2) -> dict[str, Any]:
    """Compute fixed top-n PCA projection basis from final W_E[:P]."""
    W = W_E_final.astype(np.float64)
    mean = W.mean(axis=0)
    centered = W - mean
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    var = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    basis = vt[:n_components].T  # (d_model, n_components)
    return {
        "mean": mean,
        "basis": basis,
        "explained_variance_ratio": var[:n_components],
        "singular_values": s,
    }


def compute_fourier_plane_projection(
    W_E_final: np.ndarray,
    freq: int,
) -> dict[str, Any]:
    """Build an orthonormal 2D basis spanning the cos/sin subspace of frequency `freq`.

    In the DFT of W_E[:P], frequency k contributes:
        2/sqrt(P) * (Re(c_k) * cos(2*pi*k*a/P) - Im(c_k) * sin(2*pi*k*a/P)).
    Gram-Schmidt on [Re(c_k), -Im(c_k)] yields an orthonormal 2D plane in R^{d_model}
    aligned with the cosine and sine axes of that ring.
    """
    spec = compute_fourier_spectrum(W_E_final)
    coeff = spec["coeffs"][freq]  # (d_model,) complex128
    u_cos = np.real(coeff)
    u_sin = -np.imag(coeff)

    n1 = float(np.linalg.norm(u_cos))
    if n1 < 1e-12:
        raise ValueError(f"Degenerate cosine vector for frequency {freq}")
    e1 = u_cos / n1

    u_sin_orth = u_sin - float(np.dot(u_sin, e1)) * e1
    n2 = float(np.linalg.norm(u_sin_orth))
    if n2 < 1e-12:
        # Fallback to arbitrary orthogonal direction if rank-1
        cand = np.zeros_like(e1)
        cand[int(np.argmin(np.abs(e1)))] = 1.0
        u_sin_orth = cand - float(np.dot(cand, e1)) * e1
        n2 = float(np.linalg.norm(u_sin_orth))
    e2 = u_sin_orth / n2

    basis = np.stack([e1, e2], axis=1)  # (d_model, 2)
    mean = W_E_final.astype(np.float64).mean(axis=0)
    return {
        "freq": int(freq),
        "mean": mean,
        "basis": basis,
        "frac_power": float(spec["frac_power"][freq]),
        "cos_norm": n1,
        "sin_norm": float(np.linalg.norm(u_sin)),
    }


def project_snapshots(
    snapshots_field: np.ndarray,
    mean: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    """Project (S, P, d_model) snapshots onto fixed (d_model, 2) basis -> (S, P, 2)."""
    centered = snapshots_field.astype(np.float64) - mean[None, None, :]
    return np.einsum("spd,dk->spk", centered, basis)


def ring_order_indices(p: int, freq: int) -> np.ndarray:
    """Return token indices ordered consecutively around the frequency-`freq` circle.

    Token a_j = (j * freq^{-1}) mod p satisfies (freq * a_j) mod p = j,
    so plotting a_0 -> a_1 -> ... -> a_{p-1} -> a_0 traces the ring perimeter cleanly.
    """
    inv_k = pow(int(freq), p - 2, p)
    order = np.array([(j * inv_k) % p for j in range(p)], dtype=np.int64)
    return np.append(order, order[0])


def phase_colors(p: int, freq: int) -> np.ndarray:
    """Normalized angular phase in [0, 1) for each token a = 0..p-1 at frequency `freq`."""
    a = np.arange(p, dtype=np.int64)
    return ((a * int(freq)) % p) / float(p)


def find_milestone_epoch(history: list[dict[str, Any]], key: str, threshold: float) -> int | None:
    for row in history:
        if float(row[key]) >= threshold:
            return int(row["epoch"])
    return None


def _style_dark_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#0f172a")
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    ax.grid(True, color="#1e293b", linewidth=0.7, alpha=0.8)


def plot_training_curves(
    history: list[dict[str, Any]],
    mem_epoch: int | None,
    grok_epoch: int | None,
    out_path: Path,
) -> None:
    epochs = np.array([r["epoch"] for r in history])
    tr_loss = np.array([r["train_loss"] for r in history])
    va_loss = np.array([r["val_loss"] for r in history])
    tr_acc = np.array([r["train_acc"] for r in history])
    va_acc = np.array([r["val_acc"] for r in history])
    w_norm = np.array([r["weight_norm"] for r in history])
    e_norm = np.array([r["embed_norm"] for r in history])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), facecolor="#0b1120")
    for ax in axes:
        _style_dark_axes(ax)

    # Loss (log scale)
    axes[0].semilogy(epochs, np.maximum(tr_loss, 1e-10), label="Train loss", color="#38bdf8", lw=2)
    axes[0].semilogy(epochs, np.maximum(va_loss, 1e-10), label="Val loss", color="#f97316", lw=2)
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (log scale)")
    axes[0].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    # Accuracy
    axes[1].plot(epochs, tr_acc, label="Train acc", color="#38bdf8", lw=2)
    axes[1].plot(epochs, va_acc, label="Val acc", color="#f97316", lw=2)
    if history and isinstance(history[0].get("op_metrics"), dict):
        op_palette = ["#22c55e", "#e879f9", "#facc15", "#f43f5e"]
        for idx, op in enumerate(history[0]["op_metrics"].keys()):
            op_va = np.array([r["op_metrics"][op]["val_acc"] for r in history])
            axes[1].plot(
                epochs,
                op_va,
                label=f"Val ({op})",
                color=op_palette[idx % len(op_palette)],
                ls="--",
                lw=1.35,
                alpha=0.85,
            )
    axes[1].set_ylim(-0.03, 1.05)
    axes[1].set_title("Accuracy (Memorization -> Grokking)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    # Norms
    axes[2].plot(epochs, w_norm, label="Total ||W||_2", color="#a78bfa", lw=2)
    axes[2].plot(epochs, e_norm, label="Embed ||W_E[:P]||_2", color="#34d399", lw=2)
    axes[2].set_title("Weight & Embedding L2 Norms")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("L2 Norm")
    axes[2].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    for ax in axes:
        if mem_epoch is not None:
            ax.axvline(mem_epoch, color="#38bdf8", ls="--", lw=1, alpha=0.6)
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="#22c55e", ls="--", lw=1.2, alpha=0.8)

    fig.suptitle(
        f"Training Dynamics  |  Memorization ep={mem_epoch}  |  Grokking (>=95% val) ep={grok_epoch}",
        color="#f8fafc",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_fourier_spectrum(
    final_spec: dict[str, np.ndarray],
    snapshot_epochs: np.ndarray,
    snapshots_field: np.ndarray,
    top_freqs: list[int],
    out_path: Path,
) -> None:
    freqs = final_spec["freqs"][1:]
    frac = final_spec["frac_power"][1:]

    # Track per-frequency power across all snapshots
    S = snapshots_field.shape[0]
    K = len(final_spec["freqs"])
    frac_over_time = np.zeros((S, K), dtype=np.float64)
    for i in range(S):
        frac_over_time[i] = compute_fourier_spectrum(snapshots_field[i])["frac_power"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), facecolor="#0b1120")
    for ax in axes:
        _style_dark_axes(ax)

    # Left: final bar spectrum
    top_set = set(top_freqs[:5])
    colors = ["#f97316" if int(k) in top_set else "#38bdf8" for k in freqs]
    axes[0].bar(freqs, frac * 100.0, color=colors, width=0.8, alpha=0.9)
    # Sort annotated peaks by k so close neighbors can be staggered horizontally/vertically
    annot_peaks = sorted(top_freqs[:5])
    last_k = -100
    stagger_idx = 0
    for k in annot_peaks:
        val = float(final_spec["frac_power"][k]) * 100.0
        if k - last_k < 7:
            stagger_idx += 1
        else:
            stagger_idx = 0
        dx = 0 if stagger_idx == 0 else (14 if stagger_idx % 2 == 1 else -14)
        dy = 5 + (18 if stagger_idx % 2 == 1 else 0)
        axes[0].annotate(
            f"k={k}\n({val:.1f}%)",
            xy=(k, val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#fde68a",
            fontweight="bold",
            arrowprops=(
                {"arrowstyle": "-", "color": "#fde68a", "lw": 0.7, "alpha": 0.7}
                if stagger_idx > 0
                else None
            ),
        )
        last_k = k
    axes[0].set_title("Final Embedding Space W_E[:P] Fourier Power Spectrum")
    axes[0].set_xlabel("Frequency k (1 .. (P-1)/2)")
    axes[0].set_ylabel("Share of Non-DC Embedding Energy (%)")
    axes[0].set_ylim(0, max(float(frac.max()) * 130.0, 10.0))

    # Right: evolution of top key frequencies vs residual non-key energy
    palette = ["#f97316", "#22c55e", "#38bdf8", "#e879f9", "#facc15"]
    top_show = top_freqs[:5]
    for idx, k in enumerate(top_show):
        axes[1].plot(
            snapshot_epochs,
            frac_over_time[:, k] * 100.0,
            label=f"k={k} (final {final_spec['frac_power'][k]*100:.1f}%)",
            color=palette[idx % len(palette)],
            lw=2.0,
        )
    non_key_mask = np.ones(K, dtype=bool)
    non_key_mask[0] = False
    for k in top_show:
        non_key_mask[k] = False
    residual = frac_over_time[:, non_key_mask].sum(axis=1) * 100.0
    axes[1].plot(
        snapshot_epochs,
        residual,
        label=f"All other {int(non_key_mask.sum())} freqs",
        color="#94a3b8",
        ls="--",
        lw=1.6,
    )
    axes[1].set_title("Fourier Sparsification of W_E[:P] Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Share of Non-DC Energy (%)")
    axes[1].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def _draw_ring_panel(
    ax: plt.Axes,
    coords: np.ndarray,
    p: int,
    color_vals: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    ring_order: np.ndarray | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    label_tokens: tuple[int, ...] = (0, 1),
) -> Any:
    _style_dark_axes(ax)
    if ring_order is not None:
        ax.plot(
            coords[ring_order, 0],
            coords[ring_order, 1],
            color="#94a3b8",
            lw=0.8,
            alpha=0.35,
            zorder=1,
        )
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=color_vals,
        cmap="hsv",
        vmin=0.0,
        vmax=1.0,
        s=28,
        edgecolors="#0b1120",
        linewidths=0.35,
        zorder=3,
    )
    for tok in label_tokens:
        if 0 <= tok < p:
            ax.annotate(
                str(tok),
                xy=(coords[tok, 0], coords[tok, 1]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.5,
                color="#f8fafc",
                fontweight="bold",
                zorder=4,
            )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_aspect("equal", adjustable="box")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    return sc


def plot_final_embedding_rings(
    final_pca: np.ndarray,
    pca_info: dict[str, Any],
    fourier_planes: list[tuple[dict[str, Any], np.ndarray]],
    p: int,
    out_path: Path,
) -> None:
    """Plot 2x2 gallery: Top-2 PCA + top 3 dominant Fourier frequency rings."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.5), facecolor="#0b1120")
    axes_flat = axes.ravel()

    top_k = fourier_planes[0][0]["freq"]
    ev = pca_info["explained_variance_ratio"]
    _draw_ring_panel(
        axes_flat[0],
        final_pca,
        p=p,
        color_vals=phase_colors(p, top_k),
        title=f"Final W_E[:{p}] — Top-2 PCA ({ev[0]*100:.1f}% + {ev[1]*100:.1f}% var)",
        xlabel="PC 1",
        ylabel="PC 2",
        ring_order=ring_order_indices(p, top_k),
        label_tokens=(0, 1, pow(top_k, p - 2, p)),
    )

    for idx in range(3):
        ax = axes_flat[idx + 1]
        if idx < len(fourier_planes):
            f_info, coords = fourier_planes[idx]
            k = f_info["freq"]
            inv_k = pow(k, p - 2, p)
            _draw_ring_panel(
                ax,
                coords,
                p=p,
                color_vals=phase_colors(p, k),
                title=(
                    f"Final W_E[:{p}] — Fourier Plane k={k} "
                    f"({f_info['frac_power']*100:.1f}% energy)"
                ),
                xlabel=f"cos(2*pi*{k}*a/{p}) axis",
                ylabel=f"sin(2*pi*{k}*a/{p}) axis",
                ring_order=ring_order_indices(p, k),
                label_tokens=(0, 1, inv_k),
            )
        else:
            ax.axis("off")

    fig.suptitle(
        f"Final Embedding Space Ring Geometry (P={p}) — Colored by Phase (k*a mod {p})",
        color="#f8fafc",
        fontsize=12.5,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_snapshot_storyboard(
    snapshot_epochs: np.ndarray,
    pca_traj: np.ndarray,
    fourier_traj: np.ndarray,
    top_k: int,
    p: int,
    history_by_epoch: dict[int, dict[str, Any]],
    out_path: Path,
    mem_epoch: int | None = None,
    grok_epoch: int | None = None,
) -> None:
    """Create a 2x6 storyboard showing convergence from epoch 0 through grokking to final."""
    S = len(snapshot_epochs)
    if mem_epoch is not None and grok_epoch is not None and grok_epoch > mem_epoch:
        target_epochs = [
            int(snapshot_epochs[0]),
            int(round(mem_epoch * 0.7)),
            mem_epoch,
            int(round(0.5 * (mem_epoch + grok_epoch))),
            grok_epoch,
            int(snapshot_epochs[-1]),
        ]
        pick = np.unique(
            [int(np.argmin(np.abs(snapshot_epochs - te))) for te in target_epochs]
        )
        if len(pick) < 6:
            pick = np.unique(np.linspace(0, S - 1, 6).round().astype(int))
    else:
        pick = np.unique(np.linspace(0, S - 1, 6).round().astype(int))
    n_cols = len(pick)

    pca_lim = _compute_square_limits(pca_traj)
    f_lim = _compute_square_limits(fourier_traj)
    order = ring_order_indices(p, top_k)
    colors = phase_colors(p, top_k)

    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 7.0), facecolor="#0b1120")
    for col, s_idx in enumerate(pick):
        ep = int(snapshot_epochs[s_idx])
        m = history_by_epoch.get(ep)
        acc_str = f"va={m['val_acc']*100:.0f}%" if m is not None else ""
        _draw_ring_panel(
            axes[0, col],
            pca_traj[s_idx],
            p=p,
            color_vals=colors,
            title=f"PCA | ep {ep} ({acc_str})",
            xlabel="",
            ylabel="PC 2" if col == 0 else "",
            ring_order=order,
            xlim=pca_lim,
            ylim=pca_lim,
            label_tokens=(0,),
        )
        _draw_ring_panel(
            axes[1, col],
            fourier_traj[s_idx],
            p=p,
            color_vals=colors,
            title=f"k={top_k} | ep {ep} ({acc_str})",
            xlabel="cos axis" if col == 0 else "",
            ylabel="sin axis" if col == 0 else "",
            ring_order=order,
            xlim=f_lim,
            ylim=f_lim,
            label_tokens=(0,),
        )

    fig.suptitle(
        f"Embedding Convergence on Fixed Final Projections (Top: PCA, Bottom: Fourier k={top_k})",
        color="#f8fafc",
        fontsize=12,
        y=0.985,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.90, bottom=0.08, wspace=0.22, hspace=0.30)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _compute_square_limits(traj: np.ndarray, pad: float = 1.15) -> tuple[float, float]:
    max_abs = float(np.max(np.abs(traj)))
    bound = max(max_abs * pad, 1e-3)
    return (-bound, bound)


def _select_animation_frames(n_snapshots: int, max_frames: int) -> np.ndarray:
    if n_snapshots <= max_frames:
        return np.arange(n_snapshots, dtype=np.int64)
    idx = np.linspace(0, n_snapshots - 1, max_frames).round().astype(np.int64)
    idx[-1] = n_snapshots - 1
    return np.unique(idx)


def _nearest_metric(
    epoch: int,
    hist_epochs: np.ndarray,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    i = int(np.argmin(np.abs(hist_epochs - epoch)))
    return history[i]


def create_single_ring_gif(
    traj: np.ndarray,
    snapshot_epochs: np.ndarray,
    history: list[dict[str, Any]],
    p: int,
    top_k: int,
    title_prefix: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    max_frames: int = 120,
    fps: int = 12,
) -> None:
    """Animate token embeddings moving in a fixed 2D projection of the final space."""
    frame_indices = _select_animation_frames(len(snapshot_epochs), max_frames)
    # Pause a few frames on the final converged ring so viewers can study it
    frame_indices = np.concatenate([frame_indices, np.repeat(frame_indices[-1], fps)])

    hist_epochs = np.array([r["epoch"] for r in history], dtype=np.int64)
    lim = _compute_square_limits(traj)
    order = ring_order_indices(p, top_k)
    colors = phase_colors(p, top_k)

    fig, ax = plt.subplots(figsize=(6.2, 6.2), facecolor="#0b1120")
    _style_dark_axes(ax)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Ghost reference of final ring so convergence target is visible
    final_xy = traj[-1]
    ax.plot(
        final_xy[order, 0],
        final_xy[order, 1],
        color="#475569",
        ls=":",
        lw=1.0,
        alpha=0.45,
        zorder=1,
        label="Final ring",
    )

    init_xy = traj[frame_indices[0]]
    (ring_line,) = ax.plot(
        init_xy[order, 0],
        init_xy[order, 1],
        color="#94a3b8",
        lw=0.9,
        alpha=0.4,
        zorder=2,
    )
    scat = ax.scatter(
        init_xy[:, 0],
        init_xy[:, 1],
        c=colors,
        cmap="hsv",
        vmin=0.0,
        vmax=1.0,
        s=32,
        edgecolors="#0b1120",
        linewidths=0.35,
        zorder=3,
    )
    title_text = ax.set_title("", fontsize=10.5, pad=10)

    def update(frame_pos: int) -> tuple[Any, ...]:
        s_idx = int(frame_indices[frame_pos])
        ep = int(snapshot_epochs[s_idx])
        xy = traj[s_idx]
        m = _nearest_metric(ep, hist_epochs, history)
        scat.set_offsets(xy)
        ring_line.set_data(xy[order, 0], xy[order, 1])
        title_text.set_text(
            f"{title_prefix}\n"
            f"Epoch {ep:4d}  |  Train acc: {m['train_acc']*100:5.1f}%  |  Val acc: {m['val_acc']*100:5.1f}%"
        )
        return scat, ring_line, title_text

    anim = FuncAnimation(fig, update, frames=len(frame_indices), blit=False)
    fig.tight_layout()
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)


def create_combined_ring_gif(
    pca_traj: np.ndarray,
    fourier_traj: np.ndarray,
    pca_info: dict[str, Any],
    fourier_info: dict[str, Any],
    snapshot_epochs: np.ndarray,
    history: list[dict[str, Any]],
    p: int,
    out_path: Path,
    max_frames: int = 120,
    fps: int = 12,
) -> None:
    """Side-by-side animation: Top-2 PCA + Top Fourier plane + live accuracy curve."""
    frame_indices = _select_animation_frames(len(snapshot_epochs), max_frames)
    frame_indices = np.concatenate([frame_indices, np.repeat(frame_indices[-1], fps)])

    top_k = fourier_info["freq"]
    hist_epochs = np.array([r["epoch"] for r in history], dtype=np.int64)
    tr_accs = np.array([r["train_acc"] for r in history], dtype=np.float64)
    va_accs = np.array([r["val_acc"] for r in history], dtype=np.float64)

    pca_lim = _compute_square_limits(pca_traj)
    f_lim = _compute_square_limits(fourier_traj)
    order = ring_order_indices(p, top_k)
    colors = phase_colors(p, top_k)

    fig = plt.figure(figsize=(11.5, 6.8), facecolor="#0b1120")
    gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.15], hspace=0.28, wspace=0.18)
    ax_pca = fig.add_subplot(gs[0, 0])
    ax_fourier = fig.add_subplot(gs[0, 1])
    ax_acc = fig.add_subplot(gs[1, :])

    for ax in (ax_pca, ax_fourier, ax_acc):
        _style_dark_axes(ax)

    ev = pca_info["explained_variance_ratio"]
    ax_pca.set_xlim(pca_lim)
    ax_pca.set_ylim(pca_lim)
    ax_pca.set_aspect("equal", adjustable="box")
    ax_pca.set_title(f"Fixed Top-2 PCA ({ev[0]*100:.1f}% + {ev[1]*100:.1f}% var)", fontsize=10.5)
    ax_pca.set_xlabel("PC 1")
    ax_pca.set_ylabel("PC 2")
    ax_pca.plot(
        pca_traj[-1][order, 0],
        pca_traj[-1][order, 1],
        color="#475569",
        ls=":",
        lw=1.0,
        alpha=0.45,
    )

    ax_fourier.set_xlim(f_lim)
    ax_fourier.set_ylim(f_lim)
    ax_fourier.set_aspect("equal", adjustable="box")
    ax_fourier.set_title(
        f"Fixed Top Fourier Plane k={top_k} ({fourier_info['frac_power']*100:.1f}% energy)",
        fontsize=10.5,
    )
    ax_fourier.set_xlabel(f"cos(2*pi*{top_k}*a/{p}) axis")
    ax_fourier.set_ylabel(f"sin(2*pi*{top_k}*a/{p}) axis")
    ax_fourier.plot(
        fourier_traj[-1][order, 0],
        fourier_traj[-1][order, 1],
        color="#475569",
        ls=":",
        lw=1.0,
        alpha=0.45,
    )

    i0 = int(frame_indices[0])
    (pca_line,) = ax_pca.plot(
        pca_traj[i0][order, 0], pca_traj[i0][order, 1], color="#94a3b8", lw=0.85, alpha=0.4
    )
    pca_scat = ax_pca.scatter(
        pca_traj[i0][:, 0],
        pca_traj[i0][:, 1],
        c=colors,
        cmap="hsv",
        vmin=0.0,
        vmax=1.0,
        s=28,
        edgecolors="#0b1120",
        linewidths=0.3,
        zorder=3,
    )

    (f_line,) = ax_fourier.plot(
        fourier_traj[i0][order, 0],
        fourier_traj[i0][order, 1],
        color="#94a3b8",
        lw=0.85,
        alpha=0.4,
    )
    f_scat = ax_fourier.scatter(
        fourier_traj[i0][:, 0],
        fourier_traj[i0][:, 1],
        c=colors,
        cmap="hsv",
        vmin=0.0,
        vmax=1.0,
        s=28,
        edgecolors="#0b1120",
        linewidths=0.3,
        zorder=3,
    )

    # Bottom accuracy progress strip
    ax_acc.plot(hist_epochs, tr_accs * 100.0, color="#38bdf8", lw=1.8, label="Train acc (%)")
    ax_acc.plot(hist_epochs, va_accs * 100.0, color="#f97316", lw=1.8, label="Val acc (%)")
    ax_acc.set_xlim(int(hist_epochs[0]), int(hist_epochs[-1]))
    ax_acc.set_ylim(-5, 108)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Acc (%)")
    ax_acc.legend(
        loc="center right",
        facecolor="#1e293b",
        edgecolor="#334155",
        labelcolor="#f8fafc",
        fontsize=8,
    )
    cursor_line = ax_acc.axvline(int(snapshot_epochs[i0]), color="#22c55e", lw=2.0)

    suptitle = fig.suptitle("", color="#f8fafc", fontsize=12, y=0.975)

    def update(frame_pos: int) -> tuple[Any, ...]:
        s_idx = int(frame_indices[frame_pos])
        ep = int(snapshot_epochs[s_idx])
        m = _nearest_metric(ep, hist_epochs, history)

        p_xy = pca_traj[s_idx]
        f_xy = fourier_traj[s_idx]

        pca_scat.set_offsets(p_xy)
        pca_line.set_data(p_xy[order, 0], p_xy[order, 1])

        f_scat.set_offsets(f_xy)
        f_line.set_data(f_xy[order, 0], f_xy[order, 1])

        cursor_line.set_xdata([ep, ep])
        suptitle.set_text(
            f"Prime Field P={p} Embedding Convergence  |  Epoch {ep:4d}  |  "
            f"Train: {m['train_acc']*100:5.1f}%  |  Val: {m['val_acc']*100:5.1f}%"
        )
        return pca_scat, pca_line, f_scat, f_line, cursor_line, suptitle

    anim = FuncAnimation(fig, update, frames=len(frame_indices), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=105)
    plt.close(fig)


def plot_op_comparison(
    ops: list[str],
    history: list[dict[str, Any]],
    attn_data: dict[str, Any] | None,
    mlp_data: dict[str, Any] | None,
    p: int,
    out_path: Path,
) -> None:
    """Plot a multi-operation comparison: per-op curves, per-op attention, and MLP grids."""
    from matplotlib.gridspec import GridSpec

    n_ops = len(ops)
    fig = plt.figure(figsize=(16.5, 9.5), facecolor="#0b1120")
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.1, 1.15], hspace=0.34)

    # Top row: per-op accuracy curves + per-op final separated-head attention heatmaps
    top_cols = 1 + (n_ops if attn_data is not None and "op_mean_pattern" in attn_data else 0)
    top_gs = outer[0].subgridspec(1, top_cols, wspace=0.26)

    ax_acc = fig.add_subplot(top_gs[0, 0])
    _style_dark_axes(ax_acc)
    epochs = np.array([r["epoch"] for r in history], dtype=np.int64)
    op_colors = ["#38bdf8", "#f97316", "#22c55e", "#e879f9"]
    if history and isinstance(history[0].get("op_metrics"), dict):
        for idx, op in enumerate(ops):
            c = op_colors[idx % len(op_colors)]
            tr = np.array([r["op_metrics"][op]["train_acc"] for r in history]) * 100.0
            va = np.array([r["op_metrics"][op]["val_acc"] for r in history]) * 100.0
            ax_acc.plot(epochs, tr, color=c, ls=":", lw=1.6, alpha=0.8, label=f"Train ({op})")
            ax_acc.plot(epochs, va, color=c, lw=2.2, label=f"Val ({op})")
    else:
        ax_acc.plot(epochs, np.array([r["val_acc"] for r in history]) * 100.0, color="#f97316", lw=2.0)
    ax_acc.set_title("Per-Operation Train & Val Accuracy", fontsize=10.5)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(-3, 105)
    ax_acc.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    if attn_data is not None and "op_mean_pattern" in attn_data:
        final_sel = compute_head_fourier_selectivity(attn_data["score_a_sweep"][-1])
        head_tags = [f"(k={k})" for k, _ in final_sel["top_freqs"]]
        for o_idx, op in enumerate(ops):
            eq_m = attn_data["op_mean_pattern"][-1, o_idx, :, -1, :]
            eq_s = attn_data["op_std_pattern"][-1, o_idx, :, -1, :]
            _draw_separated_head_heatmap(
                fig,
                top_gs[0, 1 + o_idx],
                eq_m,
                ["a", op, "b", "="],
                stds_ht=eq_s,
                head_tags=head_tags if o_idx == 0 else None,
                title=f"Final Attention: op = '{op}'",
                show_head_labels=(o_idx == 0),
                head_hspace=0.52,
                font_size=8.2,
            )

    # Bottom row: side-by-side 2D (a, b) activation grids of featured neurons across op 0 vs op 1
    if mlp_data is not None and "s_op_by_op" in mlp_data and n_ops >= 2:
        n_snaps = len(mlp_data["epochs"])
        mean_by_op = mlp_data["mean_act_by_op"][-1].astype(np.float64)  # (O, N)
        pur_by_op = mlp_data["purity_by_op"][-1].astype(np.float64)     # (O, N)
        dom_by_op = mlp_data["dom_freq_by_op"][-1].astype(np.int64)     # (O, N)
        # Pick 3 informative neurons: op0-specialist, op1-specialist, and balanced/shared
        diff = mean_by_op[0] - mean_by_op[1]
        active_mask = np.maximum(mean_by_op[0], mean_by_op[1]) > 0.05
        # Op0 specialist
        score0 = np.where(active_mask, pur_by_op[0] * np.maximum(diff, 0.0), -1.0)
        j_op0 = int(np.argmax(score0))
        # Op1 specialist
        score1 = np.where(active_mask, pur_by_op[1] * np.maximum(-diff, 0.0), -1.0)
        j_op1 = int(np.argmax(score1))
        # Shared neuron (high purity & activation on both ops)
        shared_score = np.minimum(pur_by_op[0], pur_by_op[1]) * np.minimum(mean_by_op[0], mean_by_op[1])
        if j_op0 < len(shared_score):
            shared_score[j_op0] = -1.0
        if j_op1 < len(shared_score):
            shared_score[j_op1] = -1.0
        j_shared = int(np.argmax(shared_score))

        picks = [
            (j_op0, f"'{ops[0]}'-dominant"),
            (j_op1, f"'{ops[1]}'-dominant"),
            (j_shared, "Shared"),
        ]
        bot_gs = outer[1].subgridspec(1, 6, wspace=0.20)
        for p_idx, (j, role_lbl) in enumerate(picks):
            g0 = reconstruct_neuron_grid(mlp_data, n_snaps - 1, j, op_idx=0)
            g1 = reconstruct_neuron_grid(mlp_data, n_snaps - 1, j, op_idx=1)
            vmax = max(float(g0.max()), float(g1.max()), 1e-3)
            for o_idx, g in enumerate((g0, g1)):
                ax = fig.add_subplot(bot_gs[0, p_idx * 2 + o_idx])
                ax.set_facecolor("#0f172a")
                ax.imshow(
                    g,
                    cmap="inferno",
                    origin="lower",
                    aspect="equal",
                    vmin=0.0,
                    vmax=vmax,
                    interpolation="nearest",
                )
                k_o = int(dom_by_op[o_idx, j])
                pu_o = float(pur_by_op[o_idx, j]) * 100.0
                ax.set_title(
                    f"#{j} ({role_lbl}) | op='{ops[o_idx]}'\nk={k_o}, pur={pu_o:.0f}%, max={g.max():.2f}",
                    color="#f8fafc",
                    fontsize=8.5,
                    fontweight="bold",
                )
                ax.set_xlabel(f"b (0..{p-1})", color="#cbd5e1", fontsize=7.5)
                if p_idx == 0 and o_idx == 0:
                    ax.set_ylabel(f"a (0..{p-1})", color="#cbd5e1", fontsize=7.5)
                ax.tick_params(colors="#94a3b8", labelsize=7)
                for spine in ax.spines.values():
                    spine.set_color("#334155")

    fig.suptitle(
        f"Multi-Operation Comparison ({', '.join(ops)}) on F_{p}: Curves, Attention & MLP Specialization",
        color="#f8fafc",
        fontsize=13,
        y=0.975,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.90, bottom=0.08)
    fig.savefig(out_path, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)


def analyze_run(
    run_dir: Path,
    *,
    max_frames: int = 120,
    fps: int = 12,
    skip_gifs: bool = False,
    skip_widgets: bool = False,
    widgets_only: bool = False,
    mlp_metric: str = "purity",
    mlp_order: str = "freq",
) -> Path:
    """Run full Fourier & fixed-projection embedding analysis on a completed training run."""
    run_dir = Path(run_dir)
    config = ExperimentConfig.load(run_dir / "config.json")
    p = config.data.p

    out_dir = run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    if widgets_only:
        widget_manifest = build_all_widgets(run_dir, out_dir=out_dir, config=config)
        summary_path = out_dir / "summary.json"
        if summary_path.exists():
            with summary_path.open("r", encoding="utf-8") as f:
                summary_existing = json.load(f)
            summary_existing["widgets"] = widget_manifest
            with summary_path.open("w", encoding="utf-8") as f:
                json.dump(summary_existing, f, indent=2)
        print(f"Widgets built ({len(widget_manifest)}) -> {out_dir / 'widgets'}")
        return out_dir

    with (run_dir / "metrics.json").open("r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    history: list[dict[str, Any]] = metrics_data["history"]
    history_by_epoch = {int(r["epoch"]): r for r in history}

    snap = np.load(run_dir / "embedding_snapshots.npz")
    snapshot_epochs = snap["epochs"].astype(np.int64)
    W_E_all = snap["W_E"]  # (S, vocab_size, d_model)
    snapshots_field = W_E_all[:, :p, :]  # (S, P, d_model)
    final_field = snapshots_field[-1]

    # 1. Fourier transform of final W_E[:P]
    final_spec = compute_fourier_spectrum(final_field)
    ranked_freqs = (np.argsort(final_spec["frac_power"][1:])[::-1] + 1).tolist()
    top_k = int(ranked_freqs[0])

    # 2. Fixed PCA projection from final W_E[:P]
    pca_info = compute_pca_projection(final_field, n_components=2)
    pca_traj = project_snapshots(snapshots_field, pca_info["mean"], pca_info["basis"])

    # 3. Fixed Fourier 2D plane projections for top 3 frequencies
    fourier_planes: list[tuple[dict[str, Any], np.ndarray]] = []
    top1_fourier_traj: np.ndarray | None = None
    for idx, k in enumerate(ranked_freqs[:3]):
        f_info = compute_fourier_plane_projection(final_field, k)
        traj_k = project_snapshots(snapshots_field, f_info["mean"], f_info["basis"])
        fourier_planes.append((f_info, traj_k[-1]))
        if idx == 0:
            top1_fourier_traj = traj_k

    assert top1_fourier_traj is not None

    mem_epoch = find_milestone_epoch(history, "train_acc", 0.99)
    grok_epoch = find_milestone_epoch(history, "val_acc", 0.95)

    # Save numerical Fourier spectrum & summary JSON
    np.savez_compressed(
        out_dir / "fourier_spectrum.npz",
        freqs=final_spec["freqs"],
        coeffs=final_spec["coeffs"],
        power=final_spec["power"],
        frac_power=final_spec["frac_power"],
        pca_basis=pca_info["basis"],
        pca_mean=pca_info["mean"],
        top_fourier_freq=np.int64(top_k),
        top_fourier_basis=fourier_planes[0][0]["basis"],
        pca_trajectory=pca_traj.astype(np.float32),
        top_fourier_trajectory=top1_fourier_traj.astype(np.float32),
        snapshot_epochs=snapshot_epochs,
    )

    widget_manifest: list[dict[str, str]] = []
    if not skip_widgets:
        widget_manifest = build_all_widgets(
            run_dir,
            out_dir=out_dir,
            config=config,
            final_field=final_field,
            final_epoch=int(snapshot_epochs[-1]),
            history=history,
            mem_epoch=mem_epoch,
            grok_epoch=grok_epoch,
        )

    attn_path = run_dir / "attention_snapshots.npz"
    attn_data: dict[str, Any] | None = None
    attn_summary: dict[str, Any] | None = None
    if attn_path.exists():
        with np.load(attn_path, allow_pickle=True) as attn_npz:
            attn_data = {k: attn_npz[k] for k in attn_npz.files}
        final_sel = compute_head_fourier_selectivity(attn_data["score_a_sweep"][-1])
        final_eq_mean = attn_data["mean_pattern"][-1, :, -1, :]
        final_eq_std = attn_data["std_pattern"][-1, :, -1, :]
        pos_labels = [str(x) for x in attn_data["pos_labels"].tolist()]
        attn_summary = {
            "num_snapshots": int(len(attn_data["epochs"])),
            "pos_labels": pos_labels,
            "final_heads": [
                {
                    "head": h,
                    "mean_eq_weights": [round(float(x), 4) for x in final_eq_mean[h]],
                    "std_eq_weights": [round(float(x), 4) for x in final_eq_std[h]],
                    "top_score_freq": int(final_sel["top_freqs"][h][0]),
                    "top_score_freq_frac": round(float(final_sel["top_freqs"][h][1]), 4),
                }
                for h in range(final_eq_mean.shape[0])
            ],
        }

        if "op_mean_pattern" in attn_data and "op_labels" in attn_data:
            op_lbls = [str(x) for x in attn_data["op_labels"].tolist()]
            attn_summary["final_heads_by_op"] = {
                op: [
                    {
                        "head": h,
                        "mean_eq_weights": [
                            round(float(x), 4)
                            for x in attn_data["op_mean_pattern"][-1, o_idx, h, -1, :]
                        ],
                    }
                    for h in range(final_eq_mean.shape[0])
                ]
                for o_idx, op in enumerate(op_lbls)
            }

    mlp_path = run_dir / "mlp_snapshots.npz"
    mlp_data: dict[str, Any] | None = None
    mlp_summary: dict[str, Any] | None = None
    if mlp_path.exists():
        with np.load(mlp_path, allow_pickle=True) as mlp_npz:
            mlp_data = {k: mlp_npz[k] for k in mlp_npz.files}
        final_purity = mlp_data["purity"][-1].astype(np.float64)
        final_dom_k = mlp_data["dom_freq"][-1].astype(np.int64)
        _, top_counts = sort_neurons_by_final_frequency(final_dom_k, final_purity)
        mlp_summary = {
            "num_snapshots": int(len(mlp_data["epochs"])),
            "n_neurons": int(len(final_purity)),
            "median_final_fourier_purity": round(float(np.median(final_purity)), 4),
            "neurons_above_50pct_purity": int(np.sum(final_purity >= 0.5)),
            "top_frequency_clusters": [
                {"k": int(k), "neuron_count": int(cnt)} for k, cnt in top_counts
            ],
        }
        if "purity_by_op" in mlp_data and "ops" in mlp_data:
            op_lbls = [str(x) for x in mlp_data["ops"].tolist()]
            pu_by_op = mlp_data["purity_by_op"][-1].astype(np.float64)
            mn_by_op = mlp_data["mean_act_by_op"][-1].astype(np.float64)
            mlp_summary["by_op"] = {
                op: {
                    "median_final_fourier_purity": round(float(np.median(pu_by_op[o_idx])), 4),
                    "neurons_above_50pct_purity": int(np.sum(pu_by_op[o_idx] >= 0.5)),
                    "mean_activation": round(float(np.mean(mn_by_op[o_idx])), 4),
                }
                for o_idx, op in enumerate(op_lbls)
            }

    per_op_summary: dict[str, Any] | None = None
    if len(config.data.ops) > 1 and history and isinstance(history[-1].get("op_metrics"), dict):
        per_op_summary = {}
        for op in config.data.ops:
            op_mem = next(
                (int(r["epoch"]) for r in history if r["op_metrics"][op]["train_acc"] >= 0.99),
                None,
            )
            op_grok = next(
                (int(r["epoch"]) for r in history if r["op_metrics"][op]["val_acc"] >= 0.95),
                None,
            )
            last_m = history[-1]["op_metrics"][op]
            per_op_summary[op] = {
                "final_train_acc": float(last_m["train_acc"]),
                "final_val_acc": float(last_m["val_acc"]),
                "final_train_loss": float(last_m["train_loss"]),
                "final_val_loss": float(last_m["val_loss"]),
                "memorization_epoch_99pct": op_mem,
                "grokking_epoch_95pct": op_grok,
            }

    summary = {
        "run_name": config.run_name,
        "p": p,
        "ops": list(config.data.ops),
        "num_snapshots": int(len(snapshot_epochs)),
        "final_epoch": int(snapshot_epochs[-1]),
        "final_train_acc": float(history[-1]["train_acc"]),
        "final_val_acc": float(history[-1]["val_acc"]),
        "final_train_loss": float(history[-1]["train_loss"]),
        "final_val_loss": float(history[-1]["val_loss"]),
        "memorization_epoch_99pct": mem_epoch,
        "grokking_epoch_95pct": grok_epoch,
        "per_op": per_op_summary,
        "pca_top2_explained_variance_ratio": [
            float(x) for x in pca_info["explained_variance_ratio"]
        ],
        "top_10_fourier_frequencies": [
            {
                "k": int(k),
                "frac_energy": float(final_spec["frac_power"][k]),
                "power": float(final_spec["power"][k]),
            }
            for k in ranked_freqs[:10]
        ],
        "top_5_cumulative_fourier_energy": float(
            sum(final_spec["frac_power"][k] for k in ranked_freqs[:5])
        ),
        "attention": attn_summary,
        "mlp": mlp_summary,
        "widgets": widget_manifest,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Static figures
    plot_training_curves(history, mem_epoch, grok_epoch, out_dir / "training_curves.png")
    plot_fourier_spectrum(
        final_spec,
        snapshot_epochs,
        snapshots_field,
        ranked_freqs,
        out_dir / "fourier_spectrum.png",
    )
    plot_final_embedding_rings(
        pca_traj[-1],
        pca_info,
        fourier_planes,
        p=p,
        out_path=out_dir / "final_embedding_rings.png",
    )
    plot_snapshot_storyboard(
        snapshot_epochs,
        pca_traj,
        top1_fourier_traj,
        top_k=top_k,
        p=p,
        history_by_epoch=history_by_epoch,
        out_path=out_dir / "snapshot_storyboard.png",
        mem_epoch=mem_epoch,
        grok_epoch=grok_epoch,
    )
    if attn_data is not None:
        plot_attention_convergence(
            attn_data,
            history,
            mem_epoch,
            grok_epoch,
            out_dir / "attention_convergence.png",
        )
    if mlp_data is not None:
        plot_mlp_convergence(
            mlp_data,
            history,
            mem_epoch,
            grok_epoch,
            out_dir / "mlp_convergence.png",
        )
    if len(config.data.ops) > 1:
        plot_op_comparison(
            list(config.data.ops),
            history,
            attn_data,
            mlp_data,
            p=p,
            out_path=out_dir / "op_comparison.png",
        )

    # Epoch-by-epoch animations
    if not skip_gifs:
        if attn_data is not None:
            create_attention_gif(
                attn_data,
                history,
                out_dir / "attention_animation.gif",
                max_frames=max_frames,
                fps=fps,
            )
        if mlp_data is not None:
            create_mlp_gif(
                mlp_data,
                history,
                out_dir / "mlp_animation.gif",
                fps=max(4, min(8, fps)),
                metric=mlp_metric,
                order_mode=mlp_order,
            )
        create_single_ring_gif(
            pca_traj,
            snapshot_epochs,
            history,
            p=p,
            top_k=top_k,
            title_prefix=f"W_E[:{p}] on Fixed Final Top-2 PCA",
            xlabel="PC 1",
            ylabel="PC 2",
            out_path=out_dir / "ring_animation_pca.gif",
            max_frames=max_frames,
            fps=fps,
        )
        create_single_ring_gif(
            top1_fourier_traj,
            snapshot_epochs,
            history,
            p=p,
            top_k=top_k,
            title_prefix=f"W_E[:{p}] on Fixed Final Fourier Plane (k={top_k})",
            xlabel=f"cos(2*pi*{top_k}*a/{p}) axis",
            ylabel=f"sin(2*pi*{top_k}*a/{p}) axis",
            out_path=out_dir / "ring_animation_fourier.gif",
            max_frames=max_frames,
            fps=fps,
        )
        create_combined_ring_gif(
            pca_traj,
            top1_fourier_traj,
            pca_info,
            fourier_planes[0][0],
            snapshot_epochs,
            history,
            p=p,
            out_path=out_dir / "ring_animation_combined.gif",
            max_frames=max_frames,
            fps=fps,
        )

    print(f"Analysis complete -> {out_dir}")
    print(
        f"  Memorization (>=99% train): ep={mem_epoch} | "
        f"Grokking (>=95% val): ep={grok_epoch} | "
        f"Final val_acc={summary['final_val_acc']*100:.2f}%"
    )
    print(
        "  Top 5 Fourier frequencies: "
        + ", ".join(
            f"k={item['k']} ({item['frac_energy']*100:.1f}%)"
            for item in summary["top_10_fourier_frequencies"][:5]
        )
        + f" | cumulative={summary['top_5_cumulative_fourier_energy']*100:.1f}%"
    )
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze embedding Fourier spectrum and render ring convergence animations."
    )
    parser.add_argument("run_dir", type=Path, help="Path to a training run directory (e.g. runs/add_p137)")
    parser.add_argument("--max-frames", type=int, default=120, help="Max animation frames per GIF")
    parser.add_argument("--fps", type=int, default=12, help="Animation FPS")
    parser.add_argument("--skip-gifs", action="store_true", default=False)
    parser.add_argument("--skip-widgets", action="store_true", default=False)
    parser.add_argument(
        "--widgets-only",
        action="store_true",
        default=False,
        help="Only rebuild interactive HTML widgets under analysis/widgets/",
    )
    parser.add_argument(
        "--mlp-metric",
        choices=("purity", "mean", "std"),
        default="purity",
        help="Per-neuron metric for mlp_animation.gif heatmap",
    )
    parser.add_argument(
        "--mlp-order",
        choices=("freq", "index"),
        default="freq",
        help="Neuron tile ordering for mlp_animation.gif heatmap",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyze_run(
        args.run_dir,
        max_frames=args.max_frames,
        fps=args.fps,
        skip_gifs=args.skip_gifs,
        skip_widgets=args.skip_widgets,
        widgets_only=args.widgets_only,
        mlp_metric=args.mlp_metric,
        mlp_order=args.mlp_order,
    )


if __name__ == "__main__":
    main()
