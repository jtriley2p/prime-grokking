"""Unit tests for interactive HTML widgets and 3D isometric ring geometry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from grokking.analysis import analyze_run
from grokking.config import DataConfig, ExperimentConfig
from grokking.widgets import build_all_widgets
from grokking.widgets.embedding_rings_3d import (
    build_embedding_rings_3d_payload,
    compute_isometric_pair_slice,
)


def test_isometric_pair_slice_recovers_exact_principal_angles() -> None:
    d = 32
    p = 23
    rng = np.random.default_rng(42)

    # Build 4 orthonormal vectors in R^32
    q, _ = np.linalg.qr(rng.standard_normal((d, 4)))
    e1, e2, e3, e4 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # Plane 1 = span(e1, e2). Plane 2 = span(cos(70 deg)*e1 + sin(70 deg)*e3, e4)
    # Exact principal angles must be (70 deg, 90 deg).
    theta_true = np.radians(70.0)
    b1 = np.stack([e1, e2], axis=1)
    v1_true = np.cos(theta_true) * e1 + np.sin(theta_true) * e3
    b2 = np.stack([v1_true, e4], axis=1)

    W_centered = rng.standard_normal((p, d))
    W_centered -= W_centered.mean(axis=0, keepdims=True)

    sl = compute_isometric_pair_slice(W_centered, b1, b2)

    assert np.isclose(sl.theta1_deg, 70.0, atol=1e-6)
    assert np.isclose(sl.theta2_deg, 90.0, atol=1e-6)
    # Frame must be orthonormal (3x3 identity)
    assert np.allclose(sl.frame.T @ sl.frame, np.eye(3), atol=1e-10)
    # v1 in frame must have zero u2 component and exact cos/sin of 70 deg
    assert np.isclose(abs(sl.v1_in_frame[0]), np.cos(theta_true), atol=1e-6)
    assert np.isclose(sl.v1_in_frame[1], 0.0, atol=1e-10)
    assert np.isclose(sl.v1_in_frame[2], np.sin(theta_true), atol=1e-6)
    assert sl.points_3d.shape == (p, 3)


def test_build_widgets_and_widgets_only_cli(tmp_path: Path) -> None:
    p = 29
    d = 32
    rng = np.random.default_rng(7)

    # Synthesize 3 orthogonal rings (k=3, 7, 11) in R^32
    q, _ = np.linalg.qr(rng.standard_normal((d, 6)))
    a = np.arange(p, dtype=np.float64)
    W = np.zeros((p, d), dtype=np.float64)
    for idx, (k, amp) in enumerate([(3, 2.5), (7, 2.0), (11, 1.5)]):
        ang = 2.0 * np.pi * k * a / p
        W += amp * (np.outer(np.cos(ang), q[:, 2 * idx]) + np.outer(np.sin(ang), q[:, 2 * idx + 1]))

    payload = build_embedding_rings_3d_payload(W, epoch=100, top_n=3)
    assert payload["p"] == p
    assert payload["d_model"] == d
    assert [f["k"] for f in payload["freqs"]] == [3, 7, 11]
    assert np.isclose(payload["pairs"]["3_7"]["theta1"], 90.0, atol=1e-2)
    assert np.isclose(payload["pairs"]["3_7"]["theta2"], 90.0, atol=1e-2)

    # Create minimal run directory
    run_dir = tmp_path / "toy_run"
    run_dir.mkdir()
    cfg = ExperimentConfig(run_name="toy_run", data=DataConfig(p=p, ops=("+",)))
    cfg.save(run_dir / "config.json")

    vocab_size = p + 2
    W_full = np.zeros((2, vocab_size, d), dtype=np.float32)
    W_full[1, :p, :] = W.astype(np.float32)
    np.savez_compressed(
        run_dir / "embedding_snapshots.npz",
        epochs=np.array([0, 100], dtype=np.int64),
        W_E=W_full,
    )
    (run_dir / "analysis").mkdir()
    (run_dir / "analysis" / "summary.json").write_text(json.dumps({"run_name": "toy_run"}))

    # Build via analyze_run(widgets_only=True)
    out_dir = analyze_run(run_dir, widgets_only=True)
    widgets_dir = out_dir / "widgets"
    conv2d_html = (widgets_dir / "embedding_convergence_2d.html").read_text(encoding="utf-8")
    rings_html = (widgets_dir / "embedding_rings_3d.html").read_text(encoding="utf-8")
    index_html = (widgets_dir / "index.html").read_text(encoding="utf-8")

    for html_text in (conv2d_html, rings_html, index_html):
        assert "__DATA_JSON__" not in html_text
        assert "__BASE_CSS__" not in html_text
        assert "__TITLE__" not in html_text
        assert "--color-bg-canvas: #1c1917;" in html_text
        assert 'data-theme="dark"' in html_text
        assert "data:font/woff2;base64," in html_text
        assert "./fonts/" not in html_text

    updated_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    widget_ids = [w["id"] for w in updated_summary["widgets"]]
    assert widget_ids == ["embedding_convergence_2d", "embedding_rings_3d"]
    assert updated_summary["widgets"][0]["path"] == "widgets/embedding_convergence_2d.html"

    # Direct build_all_widgets check
    manifest = build_all_widgets(run_dir, out_dir=out_dir)
    assert [m["id"] for m in manifest] == ["embedding_convergence_2d", "embedding_rings_3d"]
