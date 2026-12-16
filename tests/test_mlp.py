"""Unit tests for MLP snapshotting, 1D-factored 2D grid reconstruction, plots, and widget."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from grokking.analysis import analyze_run
from grokking.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from grokking.dataset import build_prime_field_dataset
from grokking.mlp import (
    build_mlp_probe,
    capture_mlp_snapshot,
    reconstruct_neuron_grid,
    save_mlp_snapshots,
)
from grokking.model import GrokkingTransformer
from grokking.train import train_experiment


def test_mlp_1d_factorized_reconstruction_matches_exact_forward() -> None:
    p = 13
    d_model = 16
    cfg = ExperimentConfig(
        data=DataConfig(p=p, ops=("+",), train_frac=0.5, seed=11),
        model=ModelConfig(vocab_size=p + 2, seq_len=4, d_model=d_model, n_heads=4, d_mlp=32, n_layers=1),
    )
    split = build_prime_field_dataset(cfg.data)
    torch.manual_seed(11)
    model = GrokkingTransformer(cfg.model)
    model.eval()

    probe = build_mlp_probe(split, n_probe=p * p, seed=0)
    # Full rank == d_model must reconstruct exact PyTorch mlp.post to float32 precision
    snap = capture_mlp_snapshot(model, probe, rank=d_model, compute_purity=True)
    stacked = {k: np.expand_dims(v, axis=0) for k, v in snap.items()}

    aa, bb = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    grid_x = torch.stack(
        [
            aa.reshape(-1),
            torch.full((p * p,), probe.op_id, dtype=torch.long),
            bb.reshape(-1),
            torch.full((p * p,), probe.eq_id, dtype=torch.long),
        ],
        dim=1,
    )
    with torch.no_grad():
        _, cache = model.forward_with_cache(grid_x)
    gt = cache["blocks.0.mlp.post"][:, -1, :].numpy().reshape(p, p, 32)

    for j in (0, 7, 19, 31):
        rec = reconstruct_neuron_grid(stacked, 0, j, activation="relu")
        assert rec.shape == (p, p)
        assert np.allclose(rec, gt[:, :, j], atol=1e-4), f"Mismatch on neuron {j}"


def test_mlp_train_analyze_and_widget_end_to_end(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        run_name="tiny_mlp",
        output_dir=str(tmp_path),
        data=DataConfig(p=11, ops=("+",), train_frac=0.5, seed=5),
        model=ModelConfig(vocab_size=13, seq_len=4, d_model=16, n_heads=4, d_mlp=32, n_layers=1),
        train=TrainConfig(
            epochs=4,
            batch_size=32,
            eval_every=2,
            snapshot_every=2,
            checkpoint_every=0,
            seed=5,
        ),
    )
    run_dir = train_experiment(cfg)
    assert (run_dir / "mlp_snapshots.npz").exists()

    out_dir = analyze_run(run_dir, max_frames=5, fps=4, skip_gifs=False)
    assert (out_dir / "mlp_convergence.png").exists()
    assert (out_dir / "mlp_animation.gif").exists()

    widget_html = (out_dir / "widgets" / "mlp_neurons.html").read_text(encoding="utf-8")
    assert "__DATA_JSON__" not in widget_html
    assert "__BASE_CSS__" not in widget_html
    assert "__TITLE__" not in widget_html

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["mlp"]["n_neurons"] == 32
    assert summary["mlp"]["num_snapshots"] == 3
    widget_ids = [w["id"] for w in summary["widgets"]]
    assert "mlp_neurons" in widget_ids


def test_multi_op_add_sub_reconstruction_and_pipeline(tmp_path: Path) -> None:
    p = 11
    d_model = 16
    cfg = ExperimentConfig(
        run_name="tiny_add_sub",
        output_dir=str(tmp_path),
        data=DataConfig(p=p, ops=("+", "-"), train_frac=0.5, seed=7),
        model=ModelConfig(vocab_size=p + 3, seq_len=4, d_model=d_model, n_heads=4, d_mlp=32, n_layers=1),
        train=TrainConfig(
            epochs=4,
            batch_size=32,
            eval_every=2,
            snapshot_every=2,
            mlp_snapshot_every=4,
            checkpoint_every=0,
            seed=7,
        ),
    )
    split = build_prime_field_dataset(cfg.data)
    torch.manual_seed(7)
    model = GrokkingTransformer(cfg.model)
    model.eval()

    probe = build_mlp_probe(split, n_probe=2 * p * p, seed=0)
    snap = capture_mlp_snapshot(model, probe, rank=d_model, compute_purity=True)
    stacked = {k: np.expand_dims(v, axis=0) for k, v in snap.items()}

    # Verify exact per-op reconstruction for BOTH '+' (op_idx=0) and '-' (op_idx=1)
    aa, bb = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    for op_idx, op_id in enumerate(probe.op_ids):
        grid_x = torch.stack(
            [
                aa.reshape(-1),
                torch.full((p * p,), op_id, dtype=torch.long),
                bb.reshape(-1),
                torch.full((p * p,), probe.eq_id, dtype=torch.long),
            ],
            dim=1,
        )
        with torch.no_grad():
            _, cache = model.forward_with_cache(grid_x)
        gt = cache["blocks.0.mlp.post"][:, -1, :].numpy().reshape(p, p, 32)
        for j in (0, 15, 31):
            rec = reconstruct_neuron_grid(stacked, 0, j, activation="relu", op_idx=op_idx)
            assert np.allclose(rec, gt[:, :, j], atol=1e-4), f"Mismatch op_idx={op_idx} neuron={j}"

    # Full end-to-end multi-op train + analyze
    run_dir = train_experiment(cfg)
    out_dir = analyze_run(run_dir, max_frames=5, fps=4, skip_gifs=False)
    assert (out_dir / "op_comparison.png").exists()
    assert (out_dir / "mlp_convergence.png").exists()
    assert (out_dir / "attention_convergence.png").exists()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["ops"] == ["+", "-"]
    assert set(summary["per_op"].keys()) == {"+", "-"}
    assert set(summary["attention"]["final_heads_by_op"].keys()) == {"+", "-"}
    assert set(summary["mlp"]["by_op"].keys()) == {"+", "-"}
    assert summary["mlp"]["num_snapshots"] == 2  # ep 0 and ep 4

    mlp_html = (out_dir / "widgets" / "mlp_neurons.html").read_text(encoding="utf-8")
    attn_html = (out_dir / "widgets" / "attention_heads.html").read_text(encoding="utf-8")
    assert '"ops":["+","-"]' in mlp_html
    assert '"op_labels":["+","-"]' in attn_html
