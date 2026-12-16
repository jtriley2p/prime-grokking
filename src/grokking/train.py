"""Training script with AdamW and periodic embedding snapshotting for grokking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from grokking.attention import (
    build_attention_probe,
    capture_attention_snapshot,
    capture_per_op_attention_snapshot,
    save_attention_snapshots,
)
from grokking.mlp import (
    build_mlp_probe,
    capture_mlp_snapshot,
    save_mlp_snapshots,
)
from grokking.config import (
    SUPPORTED_OPS,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from grokking.dataset import PrimeFieldSplit, build_prime_field_dataset
from grokking.model import GrokkingTransformer


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def resolve_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "float32":
        return torch.float32
    if dtype_str == "float64":
        return torch.float64
    raise ValueError(f"Unsupported dtype: {dtype_str!r}")


@torch.no_grad()
def evaluate(
    model: GrokkingTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    eval_batch_size: int = 4096,
) -> tuple[float, float]:
    """Compute mean cross-entropy loss and accuracy over `(x, y)`."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    n = x.shape[0]
    for start in range(0, n, eval_batch_size):
        xb = x[start : start + eval_batch_size]
        yb = y[start : start + eval_batch_size]
        logits = model(xb, last_token_only=True)
        loss = F.cross_entropy(logits, yb, reduction="sum")
        total_loss += float(loss.item())
        preds = logits.argmax(dim=-1)
        total_correct += int((preds == yb).sum().item())
    model.train()
    return total_loss / n, total_correct / n


@torch.no_grad()
def compute_norms(model: GrokkingTransformer, p: int) -> tuple[float, float]:
    """Return total L2 weight norm and field embedding L2 norm."""
    total_sq = sum(float(param.detach().pow(2).sum().item()) for param in model.parameters())
    embed_norm = float(model.W_E.weight[:p].detach().norm().item())
    return float(np.sqrt(total_sq)), embed_norm


def train_experiment(config: ExperimentConfig) -> Path:
    """Train a GrokkingTransformer and persist checkpoints, metrics, and W_E snapshots."""
    if config.train.num_threads is not None:
        torch.set_num_threads(config.train.num_threads)

    device = resolve_device(config.train.device)
    dtype = resolve_dtype(config.train.dtype)

    torch.manual_seed(config.train.seed)
    np.random.seed(config.train.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.train.seed)

    split: PrimeFieldSplit = build_prime_field_dataset(config.data)
    config.model.vocab_size = split.tokenizer.vocab_size

    run_dir = Path(config.output_dir) / config.run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config.save(run_dir / "config.json")

    model = GrokkingTransformer(config.model).to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        betas=config.train.betas,
    )

    train_x = split.train_x.to(device)
    train_y = split.train_y.to(device)
    val_x = split.val_x.to(device)
    val_y = split.val_y.to(device)

    n_train = train_x.shape[0]
    batch_size = config.train.batch_size
    if batch_size is None or batch_size <= 0 or batch_size >= n_train:
        batch_size = n_train

    print(
        f"Run '{config.run_name}' | device={device} | dtype={config.train.dtype} | "
        f"P={config.data.p} ops={config.data.ops} | "
        f"train={split.num_train} val={split.num_val} | "
        f"batch_size={batch_size} | params={model.count_parameters():,}"
    )

    metrics: list[dict[str, float | int | dict[str, dict[str, float]]]] = []
    snapshot_epochs: list[int] = []
    snapshot_embeddings: list[np.ndarray] = []
    attn_mean_patterns: list[np.ndarray] = []
    attn_std_patterns: list[np.ndarray] = []
    attn_example_patterns: list[np.ndarray] = []
    attn_score_sweeps: list[np.ndarray] = []
    attn_op_mean_patterns: list[np.ndarray] = []
    attn_op_std_patterns: list[np.ndarray] = []
    attn_probe = build_attention_probe(split, device=device)

    multi_op = len(config.data.ops) > 1
    mlp_snapshot_every = (
        config.train.mlp_snapshot_every
        if config.train.mlp_snapshot_every is not None
        else config.train.snapshot_every
    )
    mlp_rank = 16 if multi_op else 12
    mlp_snapshot_epochs: list[int] = []
    mlp_snaps: list[dict[str, np.ndarray]] = []
    mlp_probe = build_mlp_probe(split, device=device)

    # Precompute per-op train/val index masks when training on multiple operations
    op_eval_slices: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    if multi_op:
        for op in config.data.ops:
            op_id = split.tokenizer.op_to_id[op]
            tr_mask = train_x[:, 1] == op_id
            va_mask = val_x[:, 1] == op_id
            op_eval_slices[op] = (
                train_x[tr_mask],
                train_y[tr_mask],
                val_x[va_mask],
                val_y[va_mask],
            )

    def record_snapshot(epoch: int, *, include_mlp: bool = True) -> None:
        snapshot_epochs.append(epoch)
        snapshot_embeddings.append(
            model.W_E.weight.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
        )
        mp, sp, epats, sa = capture_attention_snapshot(model, attn_probe)
        attn_mean_patterns.append(mp)
        attn_std_patterns.append(sp)
        attn_example_patterns.append(epats)
        attn_score_sweeps.append(sa)
        if multi_op:
            op_mp, op_sp = capture_per_op_attention_snapshot(model, attn_probe)
            attn_op_mean_patterns.append(op_mp)
            attn_op_std_patterns.append(op_sp)
        if include_mlp:
            mlp_snapshot_epochs.append(epoch)
            mlp_snaps.append(
                capture_mlp_snapshot(model, mlp_probe, rank=mlp_rank, compute_purity=True)
            )

    def record_eval(epoch: int, step: int) -> dict[str, float | int | dict[str, dict[str, float]]]:
        train_loss, train_acc = evaluate(model, train_x, train_y)
        val_loss, val_acc = evaluate(model, val_x, val_y)
        weight_norm, embed_norm = compute_norms(model, config.data.p)
        row: dict[str, float | int | dict[str, dict[str, float]]] = {
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "weight_norm": weight_norm,
            "embed_norm": embed_norm,
        }
        if multi_op:
            op_metrics: dict[str, dict[str, float]] = {}
            for op, (op_trx, op_try, op_vax, op_vay) in op_eval_slices.items():
                op_tr_loss, op_tr_acc = evaluate(model, op_trx, op_try)
                op_va_loss, op_va_acc = evaluate(model, op_vax, op_vay)
                op_metrics[op] = {
                    "train_loss": op_tr_loss,
                    "train_acc": op_tr_acc,
                    "val_loss": op_va_loss,
                    "val_acc": op_va_acc,
                }
            row["op_metrics"] = op_metrics
        metrics.append(row)
        return row

    def save_checkpoint(name: str, epoch: int, step: int) -> None:
        torch.save(
            {
                "epoch": epoch,
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
            ckpt_dir / name,
        )

    # Record epoch 0 (untrained random initialization)
    record_snapshot(0)
    row0 = record_eval(0, 0)
    save_checkpoint("epoch_00000.pt", 0, 0)

    t0 = time.perf_counter()
    step = 0
    gen = torch.Generator(device="cpu").manual_seed(config.train.seed + 1)

    pbar = tqdm(range(1, config.train.epochs + 1), desc=f"Train {config.run_name}", unit="ep")
    pbar.set_postfix(
        tr_acc=f"{row0['train_acc']:.3f}",
        va_acc=f"{row0['val_acc']:.3f}",
        va_loss=f"{row0['val_loss']:.2f}",
    )

    for epoch in pbar:
        model.train()
        if batch_size == n_train:
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x, last_token_only=True)
            loss = F.cross_entropy(logits, train_y)
            loss.backward()
            optimizer.step()
            step += 1
        else:
            perm = torch.randperm(n_train, generator=gen).to(device)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = model(train_x[idx], last_token_only=True)
                loss = F.cross_entropy(logits, train_y[idx])
                loss.backward()
                optimizer.step()
                step += 1

        is_last = epoch == config.train.epochs
        do_emb_snap = epoch % config.train.snapshot_every == 0 or is_last
        do_mlp_snap = epoch % mlp_snapshot_every == 0 or is_last

        if do_emb_snap:
            record_snapshot(epoch, include_mlp=do_mlp_snap)
        elif do_mlp_snap:
            mlp_snapshot_epochs.append(epoch)
            mlp_snaps.append(
                capture_mlp_snapshot(model, mlp_probe, rank=mlp_rank, compute_purity=True)
            )

        if epoch % config.train.eval_every == 0 or is_last:
            row = record_eval(epoch, step)
            pbar.set_postfix_str(
                f"tr={row['train_acc']:.3f} va={row['val_acc']:.3f} "
                f"vl={row['val_loss']:.2e}"
            )

        if config.train.checkpoint_every > 0 and (
            epoch % config.train.checkpoint_every == 0 or is_last
        ):
            save_checkpoint(f"epoch_{epoch:05d}.pt", epoch, step)

    elapsed = time.perf_counter() - t0
    save_checkpoint("final.pt", config.train.epochs, step)

    # Save embedding & attention snapshots as compressed float32 archives
    np.savez_compressed(
        run_dir / "embedding_snapshots.npz",
        epochs=np.asarray(snapshot_epochs, dtype=np.int64),
        W_E=np.stack(snapshot_embeddings, axis=0),  # (S, vocab_size, d_model)
        p=np.int64(config.data.p),
    )
    save_attention_snapshots(
        run_dir / "attention_snapshots.npz",
        epochs=snapshot_epochs,
        mean_patterns=attn_mean_patterns,
        std_patterns=attn_std_patterns,
        example_patterns=attn_example_patterns,
        score_a_sweeps=attn_score_sweeps,
        probe=attn_probe,
        op_mean_patterns=attn_op_mean_patterns if multi_op else None,
        op_std_patterns=attn_op_std_patterns if multi_op else None,
    )
    save_mlp_snapshots(
        run_dir / "mlp_snapshots.npz",
        epochs=mlp_snapshot_epochs,
        snaps=mlp_snaps,
        probe=mlp_probe,
    )

    # Save metrics JSON
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_seconds": elapsed,
                "total_steps": step,
                "history": metrics,
            },
            f,
            indent=2,
        )

    final_row = metrics[-1]
    print(
        f"Done in {elapsed:.1f}s ({step} steps) | "
        f"train_acc={final_row['train_acc']:.4f} val_acc={final_row['val_acc']:.4f} | "
        f"train_loss={final_row['train_loss']:.3e} val_loss={final_row['val_loss']:.3e} | "
        f"snapshots={len(snapshot_epochs)} saved to {run_dir}"
    )
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a 1-layer GPT-2 style transformer on prime field arithmetic."
    )
    parser.add_argument("--run-name", type=str, default="add_p137")
    parser.add_argument("--output-dir", type=str, default="runs")
    parser.add_argument("--p", type=int, default=137, help="Prime modulus P")
    parser.add_argument(
        "--ops",
        nargs="+",
        default=["+"],
        choices=list(SUPPORTED_OPS),
        help="Prime field operations to train on",
    )
    parser.add_argument("--train-frac", type=float, default=0.35)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-mlp", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=1)
    parser.add_argument("--use-layernorm", action="store_true", default=False)
    parser.add_argument("--activation", choices=["relu", "gelu"], default="relu")
    parser.add_argument("--tie-embeddings", action="store_true", default=False)
    parser.add_argument("--init-std", type=float, default=0.0884)
    parser.add_argument("--epochs", type=int, default=750)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Mini-batch size (0 for full-batch training)",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--snapshot-every", type=int, default=5)
    parser.add_argument(
        "--mlp-snapshot-every",
        type=int,
        default=None,
        help="Optional separate MLP snapshot cadence (defaults to --snapshot-every)",
    )
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--num-threads", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_cfg = DataConfig(
        p=args.p,
        ops=tuple(args.ops),
        train_frac=args.train_frac,
        seed=args.seed,
    )
    model_cfg = ModelConfig(
        vocab_size=args.p + len(args.ops) + 1,
        seq_len=4,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_mlp=args.d_mlp,
        n_layers=args.n_layers,
        use_layernorm=args.use_layernorm,
        activation=args.activation,
        tie_embeddings=args.tie_embeddings,
        init_std=args.init_std,
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=None if args.batch_size <= 0 else args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        eval_every=args.eval_every,
        snapshot_every=args.snapshot_every,
        mlp_snapshot_every=args.mlp_snapshot_every,
        checkpoint_every=args.checkpoint_every,
        num_threads=args.num_threads,
    )
    exp_cfg = ExperimentConfig(
        run_name=args.run_name,
        output_dir=args.output_dir,
        data=data_cfg,
        model=model_cfg,
        train=train_cfg,
    )
    train_experiment(exp_cfg)


if __name__ == "__main__":
    main()
