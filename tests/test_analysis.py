"""Unit tests for Fourier spectrum and fixed-projection ring analysis."""

from __future__ import annotations

import numpy as np

from grokking.analysis import (
    compute_fourier_plane_projection,
    compute_fourier_spectrum,
    compute_pca_projection,
    project_snapshots,
    ring_order_indices,
)


def test_fourier_parseval_and_synthetic_ring() -> None:
    p = 137
    d = 128
    k_true = 19

    # Random matrix Parseval check
    rng = np.random.default_rng(0)
    W_rand = rng.standard_normal((p, d))
    spec_rand = compute_fourier_spectrum(W_rand)
    assert np.isclose(spec_rand["power"].sum(), np.sum(W_rand ** 2), rtol=1e-10)
    assert np.isclose(spec_rand["frac_power"][1:].sum(), 1.0, rtol=1e-10)

    # Pure frequency-k ring embedded in random 2D subspace of R^128
    q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    a = np.arange(p, dtype=np.float64)
    angles = 2.0 * np.pi * k_true * a / p
    W_ring = np.outer(np.cos(angles), q[:, 0]) + np.outer(np.sin(angles), q[:, 1])

    spec = compute_fourier_spectrum(W_ring)
    top_k = int(np.argmax(spec["frac_power"][1:]) + 1)
    assert top_k == k_true
    assert spec["frac_power"][k_true] > 0.999999

    # Both PCA and Fourier plane projections must recover a unit circle
    pca = compute_pca_projection(W_ring, n_components=2)
    fplane = compute_fourier_plane_projection(W_ring, freq=k_true)

    snaps = np.stack([W_ring * 0.1, W_ring], axis=0)
    z_pca = project_snapshots(snaps, pca["mean"], pca["basis"])
    z_fp = project_snapshots(snaps, fplane["mean"], fplane["basis"])

    assert z_pca.shape == (2, p, 2)
    assert z_fp.shape == (2, p, 2)
    assert np.allclose(np.linalg.norm(z_pca[-1], axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(z_fp[-1], axis=1), 1.0, atol=1e-6)

    # Ring ordering visits all P elements consecutively around the circle
    order = ring_order_indices(p, k_true)
    assert len(order) == p + 1
    assert order[0] == order[-1]
    assert len(set(order[:-1].tolist())) == p
    # Adjacent points in ring order have equal chord length 2*sin(pi/p)
    diffs = np.diff(z_fp[-1][order], axis=0)
    chord_lens = np.linalg.norm(diffs, axis=1)
    expected_chord = 2.0 * np.sin(np.pi / p)
    assert np.allclose(chord_lens, expected_chord, atol=1e-6)
