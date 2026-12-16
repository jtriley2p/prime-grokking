"""Interactive 3D embedding ring orthogonality explorer widget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class IsometricSliceResult:
    """Angle-preserving 3D subspace spanning plane 1 (u1, u2) and closest axis v1 of plane 2."""

    theta1_deg: float
    theta2_deg: float
    cos1: float
    cos2: float
    frame: np.ndarray  # (d_model, 3) orthonormal columns [u1, u2, w3]
    v1_in_frame: tuple[float, float, float]
    points_3d: np.ndarray  # (P, 3)


def compute_isometric_pair_slice(
    W_centered: np.ndarray,
    basis1: np.ndarray,
    basis2: np.ndarray,
) -> IsometricSliceResult:
    """Compute principal angles between two 2D planes and the exact isometric 3D slice.

    Given orthonormal 2D bases B1, B2 in R^{d_model x 2}, SVD of B1^T B2 = U S V^T
    yields principal cosines S = [cos(theta1), cos(theta2)] and closest principal vectors
    u1 = B1 U[:, 0] and v1 = B2 V[:, 0], with u2 = B1 U[:, 1] automatically orthogonal to v1.
    """
    u_mat, s_vals, vt_mat = np.linalg.svd(basis1.T @ basis2)
    s_clipped = np.clip(s_vals, 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(s_clipped))

    u1 = basis1 @ u_mat[:, 0]
    u2 = basis1 @ u_mat[:, 1]
    v1 = basis2 @ vt_mat[0, :]

    w3 = v1 - float(u1 @ v1) * u1
    w3_norm = float(np.linalg.norm(w3))
    if w3_norm < 1e-12:
        # Degenerate case: v1 lies inside plane 1; pick any unit vector orthogonal to u1, u2
        d_model = W_centered.shape[1]
        cand = np.zeros(d_model, dtype=np.float64)
        proj_mag = np.abs(u1) + np.abs(u2)
        cand[int(np.argmin(proj_mag))] = 1.0
        w3 = cand - float(u1 @ cand) * u1 - float(u2 @ cand) * u2
        w3 /= max(float(np.linalg.norm(w3)), 1e-12)
    else:
        w3 /= w3_norm

    frame = np.stack([u1, u2, w3], axis=1)  # (d_model, 3)
    v1_coords = (
        float(u1 @ v1),
        float(u2 @ v1),
        float(w3 @ v1),
    )
    pts_3d = W_centered @ frame

    return IsometricSliceResult(
        theta1_deg=float(angles_deg[0]),
        theta2_deg=float(angles_deg[1]),
        cos1=float(s_clipped[0]),
        cos2=float(s_clipped[1]),
        frame=frame,
        v1_in_frame=v1_coords,
        points_3d=pts_3d,
    )


def build_embedding_rings_3d_payload(
    W_E_field: np.ndarray,
    *,
    epoch: int,
    top_n: int = 5,
) -> dict[str, Any]:
    """Build the JSON payload for the 3D embedding ring orthogonality explorer."""
    from grokking.analysis import (
        compute_fourier_plane_projection,
        compute_fourier_spectrum,
        compute_pca_projection,
        ring_order_indices,
    )

    W = W_E_field.astype(np.float64)
    p, d_model = W.shape
    W_centered = W - W.mean(axis=0, keepdims=True)

    spec = compute_fourier_spectrum(W)
    ranked_freqs = (np.argsort(spec["frac_power"][1:])[::-1] + 1).tolist()
    ks = [int(k) for k in ranked_freqs[: min(top_n, len(ranked_freqs))]]

    planes = {k: compute_fourier_plane_projection(W, k) for k in ks}
    pca = compute_pca_projection(W, n_components=min(3, d_model))
    pca3 = W_centered @ pca["basis"]
    pca_ev = [round(float(x) * 100.0, 2) for x in pca["explained_variance_ratio"]]
    while len(pca_ev) < 3:
        pca_ev.append(0.0)
    if pca3.shape[1] < 3:
        pad = np.zeros((p, 3 - pca3.shape[1]), dtype=np.float64)
        pca3 = np.concatenate([pca3, pad], axis=1)

    freq_meta: list[dict[str, Any]] = []
    for k in ks:
        coeff = spec["coeffs"][k]
        uc = np.real(coeff)
        us = -np.imag(coeff)
        n_c = float(np.linalg.norm(uc))
        n_s = float(np.linalg.norm(us))
        if n_c > 1e-12 and n_s > 1e-12:
            cos_ang = float(np.clip(np.dot(uc, us) / (n_c * n_s), -1.0, 1.0))
            cs_angle = float(np.degrees(np.arccos(cos_ang)))
        else:
            cs_angle = 90.0

        order = ring_order_indices(p, k)[:-1].tolist()
        phase = [round(((a * k) % p) / float(p), 4) for a in range(p)]
        freq_meta.append(
            {
                "k": k,
                "energy_pct": round(float(spec["frac_power"][k]) * 100.0, 2),
                "cos_norm": round(n_c, 3),
                "sin_norm": round(n_s, 3),
                "cs_angle": round(cs_angle, 2),
                "order": order,
                "phase": phase,
            }
        )

    pairs: dict[str, dict[str, Any]] = {}
    for k1 in ks:
        for k2 in ks:
            if k1 == k2:
                continue
            sl = compute_isometric_pair_slice(
                W_centered,
                planes[k1]["basis"],
                planes[k2]["basis"],
            )
            pairs[f"{k1}_{k2}"] = {
                "k1": k1,
                "k2": k2,
                "theta1": round(sl.theta1_deg, 2),
                "theta2": round(sl.theta2_deg, 2),
                "cos1": round(sl.cos1, 4),
                "cos2": round(sl.cos2, 4),
                "v1": [round(x, 5) for x in sl.v1_in_frame],
                "pts": np.round(sl.points_3d, 4).tolist(),
            }

    return {
        "p": p,
        "d_model": d_model,
        "epoch": int(epoch),
        "pca3": np.round(pca3, 4).tolist(),
        "pca_ev": pca_ev,
        "freqs": freq_meta,
        "pairs": pairs,
    }
