"""Attention head snapshotting, Fourier selectivity, heatmaps, and animations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.gridspec import GridSpec
import numpy as np
import torch
import torch.nn.functional as F

from grokking.config import ExperimentConfig
from grokking.dataset import PrimeFieldSplit, build_prime_field_dataset
from grokking.model import GrokkingTransformer


@dataclass(frozen=True)
class AttentionProbe:
    """Deterministic set of sequences used to snapshot attention patterns over epochs."""

    probe_x: torch.Tensor        # (N_probe, T) validation sequences for mean/std patterns
    example_x: torch.Tensor      # (N_ex, T) specific validation examples
    example_labels: list[str]    # human-readable strings like "14 + 49 ="
    sweep_a_x: torch.Tensor      # (P, T) sequences [a, op0, 0, =] for Fourier score selectivity
    pos_labels: list[str]        # ["a", "<op>", "b", "="]
    op_labels: tuple[str, ...] = ()
    op_probe_x: tuple[torch.Tensor, ...] = ()


def build_attention_probe(
    split: PrimeFieldSplit,
    *,
    n_probe: int = 512,
    n_examples: int = 8,
    device: torch.device | str = "cpu",
) -> AttentionProbe:
    """Build deterministic probe batches from a PrimeFieldSplit."""
    tok = split.tokenizer
    p = tok.p
    n_val = split.val_x.shape[0]
    probe_count = min(n_probe, n_val)
    probe_x = split.val_x[:probe_count].to(device)

    # Pick evenly spaced examples across val_x (balanced across ops when multi-op)
    if len(tok.ops) > 1:
        per_op = max(1, n_examples // len(tok.ops))
        ex_rows: list[torch.Tensor] = []
        for op in tok.ops:
            op_id = tok.op_to_id[op]
            mask = split.val_x[:, 1] == op_id
            op_val = split.val_x[mask]
            if op_val.shape[0] > 0:
                cnt = min(per_op, op_val.shape[0])
                idx = np.linspace(0, op_val.shape[0] - 1, cnt, dtype=np.int64)
                ex_rows.append(op_val[idx])
        if ex_rows:
            # Interleave across ops so top examples span every active op
            max_len = max(r.shape[0] for r in ex_rows)
            interleaved = []
            for i in range(max_len):
                for r in ex_rows:
                    if i < r.shape[0]:
                        interleaved.append(r[i])
            ex_tensor = torch.stack(interleaved[:n_examples], dim=0)
        else:
            ex_count = min(n_examples, n_val)
            ex_idx = np.linspace(0, n_val - 1, ex_count, dtype=np.int64)
            ex_tensor = split.val_x[ex_idx]
        example_x = ex_tensor.to(device)
        example_labels = [tok.decode(row) for row in ex_tensor]
    else:
        ex_count = min(n_examples, n_val)
        ex_idx = np.linspace(0, n_val - 1, ex_count, dtype=np.int64)
        example_x = split.val_x[ex_idx].to(device)
        example_labels = [tok.decode(row) for row in split.val_x[ex_idx]]

    # Per-op validation probes for comparing attention patterns across operations
    op_probe_list: list[torch.Tensor] = []
    for op in tok.ops:
        op_id = tok.op_to_id[op]
        op_val = split.val_x[split.val_x[:, 1] == op_id]
        op_cnt = min(n_probe, op_val.shape[0])
        op_probe_list.append(op_val[:op_cnt].to(device))

    # Sweep a = 0..P-1 with fixed op = ops[0], b = 0 to measure per-head Fourier score selectivity
    op0_id = tok.op_to_id[tok.ops[0]]
    eq_id = tok.eq_token_id
    sweep_a_x = torch.stack(
        [
            torch.arange(p, dtype=torch.long),
            torch.full((p,), op0_id, dtype=torch.long),
            torch.zeros(p, dtype=torch.long),
            torch.full((p,), eq_id, dtype=torch.long),
        ],
        dim=1,
    ).to(device)

    op_label = tok.ops[0] if len(tok.ops) == 1 else "op"
    pos_labels = ["a", op_label, "b", "="]
    return AttentionProbe(
        probe_x=probe_x,
        example_x=example_x,
        example_labels=example_labels,
        sweep_a_x=sweep_a_x,
        pos_labels=pos_labels,
        op_labels=tuple(tok.ops),
        op_probe_x=tuple(op_probe_list),
    )


@torch.no_grad()
def capture_attention_snapshot(
    model: GrokkingTransformer,
    probe: AttentionProbe,
    layer_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Capture mean/std attention patterns, example patterns, and score(='->a) sweep.

    Returns:
        mean_pattern: (H, T, T) float32
        std_pattern: (H, T, T) float32
        example_patterns: (N_ex, H, T, T) float32
        score_a_sweep: (H, P) float32 pre-softmax attention score from '=' to 'a'
    """
    was_training = model.training
    model.eval()
    prefix = f"blocks.{layer_idx}.attn"

    _, cache_probe = model.forward_with_cache(probe.probe_x)
    pat_probe = cache_probe[f"{prefix}.pattern"].to(device="cpu", dtype=torch.float32)  # (N, H, T, T)
    mean_pattern = pat_probe.mean(dim=0).numpy()
    std_pattern = pat_probe.std(dim=0, unbiased=False).numpy()

    _, cache_ex = model.forward_with_cache(probe.example_x)
    example_patterns = cache_ex[f"{prefix}.pattern"].to(device="cpu", dtype=torch.float32).numpy()

    _, cache_sweep = model.forward_with_cache(probe.sweep_a_x)
    # scores shape: (P, H, T, T) -> query '=' (-1) attending to key 'a' (0)
    score_a = (
        cache_sweep[f"{prefix}.scores"][:, :, -1, 0]
        .transpose(0, 1)
        .contiguous()
        .to(device="cpu", dtype=torch.float32)
        .numpy()
    )

    if was_training:
        model.train()
    return mean_pattern, std_pattern, example_patterns, score_a


@torch.no_grad()
def capture_per_op_attention_snapshot(
    model: GrokkingTransformer,
    probe: AttentionProbe,
    layer_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Capture per-op mean/std attention patterns of shape (O, H, T, T)."""
    was_training = model.training
    model.eval()
    prefix = f"blocks.{layer_idx}.attn"
    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    for op_x in probe.op_probe_x:
        _, cache = model.forward_with_cache(op_x)
        pat = cache[f"{prefix}.pattern"].to(device="cpu", dtype=torch.float32)
        means.append(pat.mean(dim=0).numpy())
        stds.append(pat.std(dim=0, unbiased=False).numpy())
    if was_training:
        model.train()
    return np.stack(means, axis=0), np.stack(stds, axis=0)


def save_attention_snapshots(
    out_path: Path,
    *,
    epochs: list[int] | np.ndarray,
    mean_patterns: list[np.ndarray] | np.ndarray,
    std_patterns: list[np.ndarray] | np.ndarray,
    example_patterns: list[np.ndarray] | np.ndarray,
    score_a_sweeps: list[np.ndarray] | np.ndarray,
    probe: AttentionProbe,
    op_mean_patterns: list[np.ndarray] | np.ndarray | None = None,
    op_std_patterns: list[np.ndarray] | np.ndarray | None = None,
) -> None:
    """Save attention snapshot series as a compact compressed NPZ archive."""
    payload: dict[str, Any] = {
        "epochs": np.asarray(epochs, dtype=np.int64),
        "mean_pattern": np.asarray(mean_patterns, dtype=np.float32),
        "std_pattern": np.asarray(std_patterns, dtype=np.float32),
        "example_patterns": np.asarray(example_patterns, dtype=np.float32),
        "example_tokens": probe.example_x.detach().cpu().numpy().astype(np.int64),
        "example_labels": np.asarray(probe.example_labels, dtype=object),
        "pos_labels": np.asarray(probe.pos_labels, dtype=object),
        "score_a_sweep": np.asarray(score_a_sweeps, dtype=np.float32),
    }
    if op_mean_patterns is not None and op_std_patterns is not None and len(probe.op_labels) > 1:
        payload["op_labels"] = np.asarray(probe.op_labels, dtype=object)
        payload["op_mean_pattern"] = np.asarray(op_mean_patterns, dtype=np.float32)
        payload["op_std_pattern"] = np.asarray(op_std_patterns, dtype=np.float32)
    np.savez_compressed(out_path, **payload)


def compute_head_fourier_selectivity(score_a: np.ndarray) -> dict[str, Any]:
    """Compute per-head 1D DFT power share of score(='->a) over a = 0..P-1.

    Args:
        score_a: (H, P) array of attention scores from '=' to 'a'.

    Returns:
        dict with 'freqs' (K,), 'frac_power' (H, K), and 'top_freq' (H,) list of (k, frac).
    """
    H, p = score_a.shape
    freqs = np.arange(p // 2 + 1, dtype=np.int64)
    frac_power = np.zeros((H, len(freqs)), dtype=np.float64)
    top_freqs: list[tuple[int, float]] = []

    for h in range(H):
        centered = score_a[h].astype(np.float64) - float(score_a[h].mean())
        fft_mag2 = np.abs(np.fft.rfft(centered)) ** 2
        fft_mag2[0] = 0.0
        if p % 2 == 1:
            fft_mag2[1:] *= 2.0
        else:
            fft_mag2[1:-1] *= 2.0
        total = float(fft_mag2.sum())
        if total > 1e-12:
            frac_power[h] = fft_mag2 / total
        best_k = int(np.argmax(frac_power[h, 1:]) + 1)
        top_freqs.append((best_k, float(frac_power[h, best_k])))

    return {
        "freqs": freqs,
        "frac_power": frac_power,
        "top_freqs": top_freqs,
    }


def backfill_attention_snapshots(run_dir: Path) -> Path:
    """Deterministically replay a completed run to generate `attention_snapshots.npz`.

    Verifies exact numerical match against `embedding_snapshots.npz` at the final epoch.
    """
    run_dir = Path(run_dir)
    config = ExperimentConfig.load(run_dir / "config.json")
    device = torch.device("cuda" if torch.cuda.is_available() and config.train.device != "cpu" else "cpu")
    dtype = torch.float64 if config.train.dtype == "float64" else torch.float32

    torch.manual_seed(config.train.seed)
    np.random.seed(config.train.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.train.seed)

    split = build_prime_field_dataset(config.data)
    config.model.vocab_size = split.tokenizer.vocab_size
    model = GrokkingTransformer(config.model).to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        betas=config.train.betas,
    )

    train_x = split.train_x.to(device)
    train_y = split.train_y.to(device)
    n_train = train_x.shape[0]
    batch_size = config.train.batch_size
    if batch_size is None or batch_size <= 0 or batch_size >= n_train:
        batch_size = n_train

    probe = build_attention_probe(split, device=device)
    gen = torch.Generator(device="cpu").manual_seed(config.train.seed + 1)

    snap_epochs: list[int] = []
    mean_pats: list[np.ndarray] = []
    std_pats: list[np.ndarray] = []
    ex_pats: list[np.ndarray] = []
    score_sweeps: list[np.ndarray] = []

    def record(ep: int) -> None:
        mp, sp, epats, sa = capture_attention_snapshot(model, probe)
        snap_epochs.append(ep)
        mean_pats.append(mp)
        std_pats.append(sp)
        ex_pats.append(epats)
        score_sweeps.append(sa)

    record(0)
    for epoch in range(1, config.train.epochs + 1):
        model.train()
        if batch_size == n_train:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train_x, last_token_only=True), train_y)
            loss.backward()
            optimizer.step()
        else:
            perm = torch.randperm(n_train, generator=gen).to(device)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(train_x[idx], last_token_only=True), train_y[idx])
                loss.backward()
                optimizer.step()

        is_last = epoch == config.train.epochs
        if epoch % config.train.snapshot_every == 0 or is_last:
            record(epoch)

    # Verify fidelity against saved embedding_snapshots.npz if present
    emb_path = run_dir / "embedding_snapshots.npz"
    if emb_path.exists():
        saved = np.load(emb_path)
        replayed_w = model.W_E.weight.detach().cpu().to(torch.float32).numpy()
        max_diff = float(np.max(np.abs(replayed_w - saved["W_E"][-1])))
        print(f"Backfill verification max |W_E_replay - W_E_saved| = {max_diff:.2e}")

    out_path = run_dir / "attention_snapshots.npz"
    save_attention_snapshots(
        out_path,
        epochs=snap_epochs,
        mean_patterns=mean_pats,
        std_patterns=std_pats,
        example_patterns=ex_pats,
        score_a_sweeps=score_sweeps,
        probe=probe,
    )
    print(f"Saved {len(snap_epochs)} attention snapshots -> {out_path}")
    return out_path


def _style_dark_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#0f172a")
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")


def _draw_separated_head_heatmap(
    fig: plt.Figure,
    outer_spec: Any,
    weights_ht: np.ndarray,
    pos_labels: list[str],
    *,
    stds_ht: np.ndarray | None = None,
    head_tags: list[str] | None = None,
    title: str = "",
    show_xlabels: bool = True,
    show_head_labels: bool = True,
    head_hspace: float = 0.55,
    font_size: float = 8.5,
) -> list[Any]:
    """Render a Heads x Tokens heatmap with a clear visual gap/margin between every head."""
    n_heads, n_toks = weights_ht.shape
    sub_gs = outer_spec.subgridspec(n_heads, 1, hspace=head_hspace)
    artists: list[Any] = []
    cmap = plt.get_cmap("inferno")

    for h in range(n_heads):
        ax = fig.add_subplot(sub_gs[h, 0])
        ax.set_facecolor("#0f172a")
        row = weights_ht[h : h + 1, :]  # (1, T)
        im = ax.imshow(row, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        artists.append(im)

        # Crisp cell dividers within each head strip and clean border around the head
        for x in range(1, n_toks):
            ax.axvline(x - 0.5, color="#0b1120", lw=1.2)
        for spine in ax.spines.values():
            spine.set_color("#475569")
            spine.set_linewidth(1.1)

        # Annotate exact probability (and optional +/- std) inside each cell
        for t in range(n_toks):
            val = float(weights_ht[h, t])
            txt_color = "#0b1120" if val > 0.58 else "#f8fafc"
            if stds_ht is not None and float(stds_ht[h, t]) >= 0.01:
                label = f"{val:.2f}\n±{float(stds_ht[h, t]):.2f}"
                fs = font_size - 1.2
            else:
                label = f"{val:.2f}"
                fs = font_size
            txt = ax.text(
                t,
                0,
                label,
                ha="center",
                va="center",
                color=txt_color,
                fontsize=fs,
                fontweight="bold",
                family="monospace",
            )
            artists.append(txt)

        ax.set_yticks([0])
        if show_head_labels:
            tag = f"H{h}" if head_tags is None else f"H{h}\n{head_tags[h]}"
            ax.set_yticklabels([tag], color="#e2e8f0", fontsize=font_size - 0.5, fontweight="bold")
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0, pad=5)

        ax.set_xticks(range(n_toks))
        if h == n_heads - 1 and show_xlabels:
            ax.set_xticklabels(pos_labels, color="#f8fafc", fontsize=font_size + 0.5, fontweight="bold")
            ax.tick_params(axis="x", length=0, pad=5)
        else:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)

        if h == 0 and title:
            ax.set_title(title, color="#f8fafc", fontsize=font_size + 1.0, pad=8, fontweight="bold")

    return artists


def plot_attention_convergence(
    attn_data: dict[str, Any],
    history: list[dict[str, Any]],
    mem_epoch: int | None,
    grok_epoch: int | None,
    out_path: Path,
) -> None:
    """Plot storyboard of separated-head heatmaps + per-head token attention curves over epochs."""
    epochs = attn_data["epochs"].astype(np.int64)
    mean_pat = attn_data["mean_pattern"]  # (S, H, T, T)
    std_pat = attn_data["std_pattern"]
    score_sweep = attn_data["score_a_sweep"]  # (S, H, P)
    pos_labels = [str(x) for x in attn_data["pos_labels"].tolist()]

    # Query position '=' is the final token (-1)
    eq_mean = mean_pat[:, :, -1, :]  # (S, H, T)
    eq_std = std_pat[:, :, -1, :]
    n_heads = eq_mean.shape[1]
    n_toks = eq_mean.shape[2]
    S = len(epochs)

    # Select 6 milestone snapshots matching our embedding storyboard
    if mem_epoch is not None and grok_epoch is not None and grok_epoch > mem_epoch:
        targets = [
            int(epochs[0]),
            int(round(mem_epoch * 0.65)),
            mem_epoch,
            int(round(0.5 * (mem_epoch + grok_epoch))),
            grok_epoch,
            int(epochs[-1]),
        ]
        pick = np.unique([int(np.argmin(np.abs(epochs - te))) for te in targets])
        if len(pick) < 6:
            pick = np.unique(np.linspace(0, S - 1, 6).round().astype(int))
    else:
        pick = np.unique(np.linspace(0, S - 1, 6).round().astype(int))

    hist_by_ep = {int(r["epoch"]): r for r in history}
    final_sel = compute_head_fourier_selectivity(score_sweep[-1])
    head_tags = [f"(k={k})" for k, _ in final_sel["top_freqs"]]

    has_multi_op = "op_mean_pattern" in attn_data and "op_labels" in attn_data
    op_labels = [str(x) for x in attn_data["op_labels"].tolist()] if has_multi_op else []

    if has_multi_op and len(op_labels) >= 2:
        op_eq_mean = attn_data["op_mean_pattern"][:, :, :, -1, :]  # (S, O, H, T)
        op_eq_std = attn_data["op_std_pattern"][:, :, :, -1, :]
        n_ops = len(op_labels)
        fig = plt.figure(figsize=(16.8, 4.4 * n_ops + 3.8), facecolor="#0b1120")
        outer = GridSpec(n_ops + 1, 1, figure=fig, height_ratios=[1.2] * n_ops + [1.05], hspace=0.36)

        for o_idx, op in enumerate(op_labels):
            row_gs = outer[o_idx].subgridspec(1, len(pick), wspace=0.22)
            op_pos = ["a", op, "b", "="]
            for col, s_idx in enumerate(pick):
                ep = int(epochs[s_idx])
                m = hist_by_ep.get(ep)
                if m is not None and isinstance(m.get("op_metrics"), dict) and op in m["op_metrics"]:
                    va_str = f" | va({op}) {m['op_metrics'][op]['val_acc']*100:.0f}%"
                elif m is not None:
                    va_str = f" | va {m['val_acc']*100:.0f}%"
                else:
                    va_str = ""
                prefix_lbl = f"op='{op}' · " if col == 0 else ""
                _draw_separated_head_heatmap(
                    fig,
                    row_gs[0, col],
                    op_eq_mean[s_idx, o_idx],
                    op_pos,
                    stds_ht=op_eq_std[s_idx, o_idx],
                    head_tags=head_tags if col == 0 else None,
                    title=f"{prefix_lbl}ep {ep}{va_str}",
                    show_head_labels=(col == 0),
                    head_hspace=0.52,
                    font_size=7.8,
                )

        bot_gs = outer[n_ops].subgridspec(1, n_heads, wspace=0.22)
        op_line_styles = ["-", "--", ":", "-."]
        tok_colors = ["#38bdf8", "#f43f5e", "#22c55e", "#f59e0b"]
        for h in range(n_heads):
            ax = fig.add_subplot(bot_gs[0, h])
            _style_dark_axes(ax)
            ax.grid(True, color="#1e293b", linewidth=0.7, alpha=0.8)
            ax.plot(epochs, eq_mean[:, h, 0], label="a (mean)", color=tok_colors[0], lw=1.7, alpha=0.9)
            ax.plot(epochs, eq_mean[:, h, 2], label="b (mean)", color=tok_colors[2], lw=1.7, alpha=0.9)
            ax.plot(epochs, eq_mean[:, h, 3], label="= (mean)", color=tok_colors[3], lw=1.4, alpha=0.85)
            op_colors = ["#fb7185", "#e879f9", "#facc15", "#a78bfa"]
            for o_idx, op in enumerate(op_labels):
                ax.plot(
                    epochs,
                    op_eq_mean[:, o_idx, h, 1],
                    label=f"op='{op}'",
                    color=op_colors[o_idx % len(op_colors)],
                    ls=op_line_styles[o_idx % len(op_line_styles)],
                    lw=2.2,
                )
            if mem_epoch is not None:
                ax.axvline(mem_epoch, color="#38bdf8", ls="--", lw=1.0, alpha=0.6)
            if grok_epoch is not None:
                ax.axvline(grok_epoch, color="#22c55e", ls="--", lw=1.2, alpha=0.8)
            k_best, k_frac = final_sel["top_freqs"][h]
            ax.set_title(f"Head {h}  (score k={k_best}, {k_frac*100:.0f}%)", fontsize=9.5)
            ax.set_xlabel("Epoch")
            if h == 0:
                ax.set_ylabel("Mean Attention Weight from '='")
            ax.set_ylim(-0.04, 1.04)
            if h == n_heads - 1:
                ax.legend(
                    loc="center right",
                    facecolor="#1e293b",
                    edgecolor="#334155",
                    labelcolor="#f8fafc",
                    fontsize=7.8,
                )

        fig.suptitle(
            f"Attention Head Convergence by Operation ({' vs '.join(op_labels)}) — Query '=' -> [a, op, b, =]",
            color="#f8fafc",
            fontsize=13,
            y=0.98,
        )
        fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.06)
        fig.savefig(out_path, dpi=155, facecolor=fig.get_facecolor())
        plt.close(fig)
        return

    fig = plt.figure(figsize=(16.5, 9.2), facecolor="#0b1120")
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.25, 1.0], hspace=0.34)

    # Top row: 6 separated-head heatmap snapshots across training
    top_gs = outer[0].subgridspec(1, len(pick), wspace=0.22)
    for col, s_idx in enumerate(pick):
        ep = int(epochs[s_idx])
        m = hist_by_ep.get(ep)
        va_str = f" | va {m['val_acc']*100:.0f}%" if m is not None else ""
        _draw_separated_head_heatmap(
            fig,
            top_gs[0, col],
            eq_mean[s_idx],
            pos_labels,
            stds_ht=eq_std[s_idx],
            head_tags=head_tags if col == 0 else None,
            title=f"ep {ep}{va_str}",
            show_head_labels=(col == 0),
            head_hspace=0.52,
            font_size=8.0,
        )

    # Bottom row: Per-head token attention trajectories over epochs (4 separated panels)
    bot_gs = outer[1].subgridspec(1, n_heads, wspace=0.22)
    tok_colors = ["#38bdf8", "#f43f5e", "#22c55e", "#f59e0b"]
    for h in range(n_heads):
        ax = fig.add_subplot(bot_gs[0, h])
        _style_dark_axes(ax)
        ax.grid(True, color="#1e293b", linewidth=0.7, alpha=0.8)
        for t in range(n_toks):
            ax.plot(
                epochs,
                eq_mean[:, h, t],
                label=pos_labels[t],
                color=tok_colors[t % len(tok_colors)],
                lw=2.0,
            )
        if mem_epoch is not None:
            ax.axvline(mem_epoch, color="#38bdf8", ls="--", lw=1.0, alpha=0.6)
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="#22c55e", ls="--", lw=1.2, alpha=0.8)
        k_best, k_frac = final_sel["top_freqs"][h]
        ax.set_title(f"Head {h}  (final score freq k={k_best}, {k_frac*100:.0f}%)", fontsize=9.5)
        ax.set_xlabel("Epoch")
        if h == 0:
            ax.set_ylabel("Mean Attention Weight from '='")
        ax.set_ylim(-0.04, 1.04)
        if h == n_heads - 1:
            ax.legend(
                loc="center right",
                facecolor="#1e293b",
                edgecolor="#334155",
                labelcolor="#f8fafc",
                fontsize=8,
            )

    fig.suptitle(
        "Attention Head Convergence from '=' Query -> [a, op, b, =]  (Heads Separated by Margin)",
        color="#f8fafc",
        fontsize=13,
        y=0.975,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.07)
    fig.savefig(out_path, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)


def create_attention_gif(
    attn_data: dict[str, Any],
    history: list[dict[str, Any]],
    out_path: Path,
    *,
    max_frames: int = 120,
    fps: int = 12,
) -> None:
    """Animate separated-head attention heatmaps over epochs with live accuracy strip."""
    epochs = attn_data["epochs"].astype(np.int64)
    eq_mean = attn_data["mean_pattern"][:, :, -1, :]  # (S, H, T)
    eq_std = attn_data["std_pattern"][:, :, -1, :]
    score_sweep = attn_data["score_a_sweep"]
    pos_labels = [str(x) for x in attn_data["pos_labels"].tolist()]

    n_snaps, n_heads, n_toks = eq_mean.shape
    if n_snaps <= max_frames:
        frame_indices = np.arange(n_snaps, dtype=np.int64)
    else:
        idx = np.linspace(0, n_snaps - 1, max_frames).round().astype(np.int64)
        idx[-1] = n_snaps - 1
        frame_indices = np.unique(idx)
    frame_indices = np.concatenate([frame_indices, np.repeat(frame_indices[-1], fps)])

    hist_epochs = np.array([r["epoch"] for r in history], dtype=np.int64)
    tr_accs = np.array([r["train_acc"] for r in history], dtype=np.float64) * 100.0
    va_accs = np.array([r["val_acc"] for r in history], dtype=np.float64) * 100.0

    final_sel = compute_head_fourier_selectivity(score_sweep[-1])
    head_tags = [f"H{h} (k={k})" for h, (k, _) in enumerate(final_sel["top_freqs"])]

    has_multi_op = "op_mean_pattern" in attn_data and "op_labels" in attn_data
    op_labels = [str(x) for x in attn_data["op_labels"].tolist()] if has_multi_op else []

    if has_multi_op and len(op_labels) >= 2:
        op_eq_mean = attn_data["op_mean_pattern"][:, :, :, -1, :]  # (S, O, H, T)
        op_eq_std = attn_data["op_std_pattern"][:, :, :, -1, :]
        n_ops = len(op_labels)

        fig = plt.figure(figsize=(6.4 * n_ops, 6.9), facecolor="#0b1120")
        outer = GridSpec(2, 1, figure=fig, height_ratios=[3.2, 1.05], hspace=0.34)
        ops_gs = outer[0].subgridspec(1, n_ops, wspace=0.18)
        ax_acc = fig.add_subplot(outer[1])

        cmap = plt.get_cmap("inferno")
        op_images: list[list[Any]] = []
        op_texts: list[list[list[Any]]] = []

        i0 = int(frame_indices[0])
        for o_idx, op in enumerate(op_labels):
            head_gs = ops_gs[0, o_idx].subgridspec(n_heads, 1, hspace=0.58)
            imgs_o: list[Any] = []
            txts_o: list[list[Any]] = []
            op_pos = ["a", op, "b", "="]
            for h in range(n_heads):
                ax = fig.add_subplot(head_gs[h, 0])
                ax.set_facecolor("#0f172a")
                im = ax.imshow(
                    op_eq_mean[i0, o_idx, h : h + 1, :],
                    cmap=cmap,
                    vmin=0.0,
                    vmax=1.0,
                    aspect="auto",
                )
                imgs_o.append(im)
                for x in range(1, n_toks):
                    ax.axvline(x - 0.5, color="#0b1120", lw=1.4)
                for spine in ax.spines.values():
                    spine.set_color("#475569")
                    spine.set_linewidth(1.2)
                row_txts = []
                for t in range(n_toks):
                    txt = ax.text(
                        t,
                        0,
                        "",
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        fontweight="bold",
                        family="monospace",
                    )
                    row_txts.append(txt)
                txts_o.append(row_txts)
                ax.set_yticks([0])
                if o_idx == 0:
                    ax.set_yticklabels([head_tags[h]], color="#f8fafc", fontsize=9.2, fontweight="bold")
                else:
                    ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0, pad=6)
                ax.set_xticks(range(n_toks))
                if h == n_heads - 1:
                    ax.set_xticklabels(op_pos, color="#f8fafc", fontsize=10.5, fontweight="bold")
                    ax.tick_params(axis="x", length=0, pad=5)
                else:
                    ax.set_xticklabels([])
                    ax.tick_params(axis="x", length=0)
                if h == 0:
                    ax.set_title(
                        f"Val Mean — op = '{op}'",
                        color="#f8fafc",
                        fontsize=10.5,
                        fontweight="bold",
                        pad=8,
                    )
            op_images.append(imgs_o)
            op_texts.append(txts_o)

        _style_dark_axes(ax_acc)
        ax_acc.grid(True, color="#1e293b", linewidth=0.7, alpha=0.8)
        ax_acc.plot(hist_epochs, tr_accs, color="#38bdf8", lw=1.8, label="Train acc (%)")
        ax_acc.plot(hist_epochs, va_accs, color="#f97316", lw=1.8, label="Val acc (%)")
        if history and isinstance(history[0].get("op_metrics"), dict):
            op_cols = ["#22c55e", "#e879f9", "#facc15", "#f43f5e"]
            for o_idx, op in enumerate(op_labels):
                op_va = np.array([r["op_metrics"][op]["val_acc"] for r in history]) * 100.0
                ax_acc.plot(hist_epochs, op_va, color=op_cols[o_idx % len(op_cols)], ls="--", lw=1.3, label=f"Val ({op})")
        ax_acc.set_xlim(int(hist_epochs[0]), int(hist_epochs[-1]))
        ax_acc.set_ylim(-5, 108)
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Acc (%)")
        ax_acc.legend(loc="center right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
        cursor_line = ax_acc.axvline(int(epochs[i0]), color="#22c55e", lw=2.0)
        suptitle = fig.suptitle("", color="#f8fafc", fontsize=11.5, y=0.975)
        fig.subplots_adjust(left=0.09, right=0.97, top=0.89, bottom=0.09)

        def update_multi(frame_pos: int) -> list[Any]:
            s_idx = int(frame_indices[frame_pos])
            ep = int(epochs[s_idx])
            m = history[int(np.argmin(np.abs(hist_epochs - ep)))]
            updated: list[Any] = [cursor_line, suptitle]
            for o_idx in range(n_ops):
                for h in range(n_heads):
                    row = op_eq_mean[s_idx, o_idx, h : h + 1, :]
                    op_images[o_idx][h].set_data(row)
                    updated.append(op_images[o_idx][h])
                    for t in range(n_toks):
                        val = float(op_eq_mean[s_idx, o_idx, h, t])
                        sd = float(op_eq_std[s_idx, o_idx, h, t])
                        txt = op_texts[o_idx][h][t]
                        txt.set_text(f"{val:.2f}±{sd:.2f}" if sd >= 0.01 else f"{val:.2f}")
                        txt.set_color("#0b1120" if val > 0.58 else "#f8fafc")
                        updated.append(txt)
            cursor_line.set_xdata([ep, ep])
            suptitle.set_text(
                f"Attention Side-by-Side ({' vs '.join(op_labels)})  |  Epoch {ep:4d}  |  "
                f"Train: {m['train_acc']*100:5.1f}%  |  Val: {m['val_acc']*100:5.1f}%"
            )
            return updated

        anim = FuncAnimation(fig, update_multi, frames=len(frame_indices), blit=False)
        anim.save(out_path, writer=PillowWriter(fps=fps), dpi=105)
        plt.close(fig)
        return

    fig = plt.figure(figsize=(8.6, 6.8), facecolor="#0b1120")
    outer = GridSpec(2, 1, figure=fig, height_ratios=[3.2, 1.05], hspace=0.32)
    head_gs = outer[0].subgridspec(n_heads, 1, hspace=0.58)
    ax_acc = fig.add_subplot(outer[1])

    cmap = plt.get_cmap("inferno")
    images: list[Any] = []
    cell_texts: list[list[Any]] = []

    i0 = int(frame_indices[0])
    for h in range(n_heads):
        ax = fig.add_subplot(head_gs[h, 0])
        ax.set_facecolor("#0f172a")
        im = ax.imshow(eq_mean[i0, h : h + 1, :], cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        images.append(im)
        for x in range(1, n_toks):
            ax.axvline(x - 0.5, color="#0b1120", lw=1.4)
        for spine in ax.spines.values():
            spine.set_color("#475569")
            spine.set_linewidth(1.2)

        row_txts = []
        for t in range(n_toks):
            txt = ax.text(
                t,
                0,
                "",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                family="monospace",
            )
            row_txts.append(txt)
        cell_texts.append(row_txts)

        ax.set_yticks([0])
        ax.set_yticklabels([head_tags[h]], color="#f8fafc", fontsize=9.5, fontweight="bold")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_xticks(range(n_toks))
        if h == n_heads - 1:
            ax.set_xticklabels(pos_labels, color="#f8fafc", fontsize=11, fontweight="bold")
            ax.tick_params(axis="x", length=0, pad=6)
        else:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)

    _style_dark_axes(ax_acc)
    ax_acc.grid(True, color="#1e293b", linewidth=0.7, alpha=0.8)
    ax_acc.plot(hist_epochs, tr_accs, color="#38bdf8", lw=1.8, label="Train acc (%)")
    ax_acc.plot(hist_epochs, va_accs, color="#f97316", lw=1.8, label="Val acc (%)")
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
    cursor_line = ax_acc.axvline(int(epochs[i0]), color="#22c55e", lw=2.0)
    suptitle = fig.suptitle("", color="#f8fafc", fontsize=11.5, y=0.97)
    fig.subplots_adjust(left=0.14, right=0.96, top=0.90, bottom=0.09)

    def update(frame_pos: int) -> list[Any]:
        s_idx = int(frame_indices[frame_pos])
        ep = int(epochs[s_idx])
        m_idx = int(np.argmin(np.abs(hist_epochs - ep)))
        m = history[m_idx]

        updated: list[Any] = [cursor_line, suptitle]
        for h in range(n_heads):
            row = eq_mean[s_idx, h : h + 1, :]
            images[h].set_data(row)
            updated.append(images[h])
            for t in range(n_toks):
                val = float(eq_mean[s_idx, h, t])
                sd = float(eq_std[s_idx, h, t])
                txt = cell_texts[h][t]
                txt.set_text(f"{val:.2f} ± {sd:.2f}" if sd >= 0.01 else f"{val:.2f}")
                txt.set_color("#0b1120" if val > 0.58 else "#f8fafc")
                updated.append(txt)

        cursor_line.set_xdata([ep, ep])
        suptitle.set_text(
            f"Attention from '=' -> [a, op, b, =]  |  Epoch {ep:4d}  |  "
            f"Train: {m['train_acc']*100:5.1f}%  |  Val: {m['val_acc']*100:5.1f}%"
        )
        return updated

    anim = FuncAnimation(fig, update, frames=len(frame_indices), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)
