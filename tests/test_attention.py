"""Unit tests for attention snapshotting, Fourier head selectivity, plots, and widget."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from grokking.analysis import analyze_run
from grokking.attention import (
    build_attention_probe,
    capture_attention_snapshot,
    compute_head_fourier_selectivity,
    create_attention_gif,
    plot_attention_convergence,
    save_attention_snapshots,
)
from grokking.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from grokking.dataset import build_prime_field_dataset
from grokking.model import GrokkingTransformer
from grokking.train import train_experiment


def test_head_fourier_selectivity_synthetic() -> None:
    p = 29
    a = np.arange(p, dtype=np.float64)
    # Head 0 -> pure k=4, Head 1 -> pure k=11
    s0 = np.cos(2.0 * np.pi * 4 * a / p + 0.3)
    s1 = np.sin(2.0 * np.pi * 11 * a / p - 0.7)
    sel = compute_head_fourier_selectivity(np.stack([s0, s1], axis=0))
    assert sel["top_freqs"][0][0] == 4
    assert sel["top_freqs"][0][1] > 0.9999
    assert sel["top_freqs"][1][0] == 11
    assert sel["top_freqs"][1][1] > 0.9999


def test_attention_snapshot_train_analyze_and_widget(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        run_name="tiny_attn",
        output_dir=str(tmp_path),
        data=DataConfig(p=11, ops=("+",), train_frac=0.5, seed=3),
        model=ModelConfig(vocab_size=13, seq_len=4, d_model=16, n_heads=4, d_mlp=32, n_layers=1),
        train=TrainConfig(
            epochs=4,
            batch_size=32,
            eval_every=2,
            snapshot_every=2,
            checkpoint_every=0,
            seed=3,
        ),
    )
    run_dir = train_experiment(cfg)
    attn_path = run_dir / "attention_snapshots.npz"
    assert attn_path.exists()

    with np.load(attn_path, allow_pickle=True) as d:
        assert d["epochs"].tolist() == [0, 2, 4]
        assert d["mean_pattern"].shape == (3, 4, 4, 4)
        assert d["std_pattern"].shape == (3, 4, 4, 4)
        assert d["example_patterns"].shape[0] == 3
        assert d["score_a_sweep"].shape == (3, 4, 11)
        # Rows of causal attention sum to 1
        assert np.allclose(d["mean_pattern"].sum(axis=-1), 1.0, atol=1e-5)
        # Upper triangle strictly zero (causal)
        tri_u = np.triu(np.ones((4, 4), dtype=bool), k=1)
        assert np.allclose(d["mean_pattern"][:, :, tri_u], 0.0, atol=1e-7)

    out_dir = analyze_run(run_dir, max_frames=5, fps=4, skip_gifs=False)
    assert (out_dir / "attention_convergence.png").exists()
    assert (out_dir / "attention_animation.gif").exists()

    widget_html = (out_dir / "widgets" / "attention_heads.html").read_text(encoding="utf-8")
    assert "__DATA_JSON__" not in widget_html
    assert "__BASE_CSS__" not in widget_html
    assert "__TITLE__" not in widget_html

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["attention"]["num_snapshots"] == 3
    widget_ids = [w["id"] for w in summary["widgets"]]
    assert "embedding_rings_3d" in widget_ids
    assert "attention_heads" in widget_ids
