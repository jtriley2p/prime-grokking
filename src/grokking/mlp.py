"""MLP neuron snapshotting, 1D-factored 2D grid reconstruction, plots, and animation."""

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
class MLPProbe:
    """Deterministic probe tensors for capturing MLP neuron stats and factorizations."""

    p: int
    op_id: int
    eq_id: int
    op_label: str
    probe_x: torch.Tensor  # (N_probe, 4) random (a, op, b, =) pairs for stats & SVD basis
    ops: tuple[str, ...] = ("+",)
    op_ids: tuple[int, ...] = ()


def build_mlp_probe(
    split: PrimeFieldSplit,
    *,
    n_probe: int = 2048,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> MLPProbe:
    """Build a deterministic probe batch over F_p x F_p (balanced across ops) for MLP snapshotting."""
    tok = split.tokenizer
    p = tok.p
    ops = tuple(tok.ops)
    op_ids = tuple(tok.op_to_id[op] for op in ops)
    op_label = ops[0]
    op_id = op_ids[0]
    eq_id = tok.eq_token_id

    total_pairs = p * p
    rng = np.random.default_rng(seed)
    n_ops = len(ops)
    per_op_count = min(max(1, n_probe // n_ops), total_pairs) if n_ops > 1 else min(n_probe, total_pairs)

    blocks = []
    for o_id in op_ids:
        flat_idx = (
            rng.choice(total_pairs, size=per_op_count, replace=False)
            if per_op_count < total_pairs
            else np.arange(total_pairs)
        )
        a_idx = flat_idx // p
        b_idx = flat_idx % p
        blocks.append(
            torch.stack(
                [
                    torch.from_numpy(a_idx.astype(np.int64)),
                    torch.full((len(flat_idx),), o_id, dtype=torch.long),
                    torch.from_numpy(b_idx.astype(np.int64)),
                    torch.full((len(flat_idx),), eq_id, dtype=torch.long),
                ],
                dim=1,
            )
        )
    probe_x = torch.cat(blocks, dim=0).to(device)

    return MLPProbe(
        p=p,
        op_id=op_id,
        eq_id=eq_id,
        op_label=op_label,
        probe_x=probe_x,
        ops=ops,
        op_ids=op_ids,
    )


def _quantize_int8(arr: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(arr)))
    scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -127.0, 127.0).astype(np.int8)
    return q, scale


def _full_grid_tokens(p: int, op_id: int, eq_id: int, device: torch.device) -> torch.Tensor:
    aa, bb = torch.meshgrid(
        torch.arange(p, dtype=torch.long),
        torch.arange(p, dtype=torch.long),
        indexing="ij",
    )
    return torch.stack(
        [
            aa.reshape(-1),
            torch.full((p * p,), op_id, dtype=torch.long),
            bb.reshape(-1),
            torch.full((p * p,), eq_id, dtype=torch.long),
        ],
        dim=1,
    ).to(device)


@torch.no_grad()
def compute_neuron_2d_fourier_selectivity(
    model: GrokkingTransformer,
    probe: MLPProbe,
    *,
    op_id: int | None = None,
    key_freqs: list[int] | None = None,
    layer_idx: int = 0,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute each MLP neuron's dominant 2D Fourier frequency k and energy purity on F_p x F_p.

    Returns:
        dom_freq: (d_mlp,) int64 dominant frequency k in 1..(P-1)//2
        purity: (d_mlp,) float32 fraction of non-DC 2D variance explained by harmonics of k
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    p = probe.p
    eff_op_id = probe.op_id if op_id is None else op_id
    grid_x = _full_grid_tokens(p, eff_op_id, probe.eq_id, device)

    chunks = []
    for start in range(0, p * p, batch_size):
        _, cache = model.forward_with_cache(grid_x[start : start + batch_size])
        chunks.append(cache[f"blocks.{layer_idx}.mlp.post"][:, -1, :].to("cpu", dtype=torch.float32))
    acts = torch.cat(chunks, dim=0).numpy().reshape(p, p, -1)  # (P, P, d_mlp)
    if was_training:
        model.train()

    centered = acts - acts.mean(axis=(0, 1), keepdims=True)
    # Real 2D FFT along axes (0, 1): axis 1 has length p//2 + 1 (uses conjugate symmetry)
    rfft2_mag2 = np.abs(np.fft.rfft2(centered, axes=(0, 1))) ** 2  # (P, P//2 + 1, d_mlp)
    rfft2_mag2[0, 0, :] = 0.0
    if p % 2 == 1:
        total = rfft2_mag2[:, 0, :].sum(axis=0) + 2.0 * rfft2_mag2[:, 1:, :].sum(axis=(0, 1))
    else:
        total = (
            rfft2_mag2[:, 0, :].sum(axis=0)
            + 2.0 * rfft2_mag2[:, 1:-1, :].sum(axis=(0, 1))
            + rfft2_mag2[:, -1, :].sum(axis=0)
        )

    candidate_ks = key_freqs if key_freqs is not None else list(range(1, p // 2 + 1))
    n_neurons = acts.shape[-1]
    scores = np.zeros((len(candidate_ks), n_neurons), dtype=np.float64)
    for idx, k in enumerate(candidate_ks):
        nk = (-k) % p
        # All 1D and 2D harmonic positions for frequency k: (+-k, +-k), (+-k, 0), (0, +-k)
        if k == nk:
            e = rfft2_mag2[k, k] + rfft2_mag2[k, 0] + rfft2_mag2[0, k]
        else:
            e = (
                2.0 * rfft2_mag2[k, k]
                + 2.0 * rfft2_mag2[nk, k]
                + rfft2_mag2[k, 0]
                + rfft2_mag2[nk, 0]
                + 2.0 * rfft2_mag2[0, k]
            )
        scores[idx] = np.where(total > 1e-12, e / np.maximum(total, 1e-12), 0.0)

    best_idx = np.argmax(scores, axis=0)
    dom_freq = np.array([candidate_ks[i] for i in best_idx], dtype=np.int64)
    purity = scores[best_idx, np.arange(n_neurons)].astype(np.float32)
    return dom_freq, purity


@torch.no_grad()
def capture_mlp_snapshot(
    model: GrokkingTransformer,
    probe: MLPProbe,
    *,
    rank: int = 12,
    layer_idx: int = 0,
    compute_purity: bool = True,
) -> dict[str, np.ndarray]:
    """Capture per-neuron summary stats + compact 1D-factored weights for full P x P reconstruction.

    The 1D-factored representation projects resid_mid into its top-`rank` SVD subspace so that
    any neuron's full P x P activation grid can be reconstructed in ~1.5 ms in Python or JS.
    For multi-op runs, per-op attention/value factors and 2D Fourier purities are also stored.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    p = probe.p
    block = model.blocks[layer_idx]
    attn = block.attn
    mlp = block.mlp
    n_heads, d_head, d_model = attn.n_heads, attn.d_head, attn.d_model
    eff_rank = min(rank, d_model)
    op_ids = probe.op_ids if probe.op_ids else (probe.op_id,)
    multi_op = len(op_ids) > 1

    # 1. Probe forward pass for per-neuron stats and resid_mid SVD basis
    probe_x_dev = probe.probe_x.to(device)
    _, cache = model.forward_with_cache(probe_x_dev)
    R = cache[f"blocks.{layer_idx}.resid_mid"][:, -1, :].to("cpu", dtype=torch.float64).numpy()
    post = cache[f"blocks.{layer_idx}.mlp.post"][:, -1, :].to("cpu", dtype=torch.float32).numpy()
    probe_op_col = probe.probe_x[:, 1].detach().cpu().numpy()

    mean_act = post.mean(axis=0).astype(np.float32)
    std_act = post.std(axis=0).astype(np.float32)
    max_act = post.max(axis=0).astype(np.float32)
    active_frac = (post > 0.0).mean(axis=0).astype(np.float32)

    Rc = R - R.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Rc, full_matrices=False)
    U = vt[:eff_rank].T  # (d_model, eff_rank)

    # 2. Extract exact 1D attention logits & projected value vectors at query pos '='
    W_E = model.W_E.weight
    W_pos = model.W_pos.weight
    x_a = W_E[:p] + W_pos[0]                  # (P, D)
    x_b = W_E[:p] + W_pos[2]                  # (P, D)
    x_eq = W_E[probe.eq_id] + W_pos[3]        # (D,)

    q = attn.W_Q(x_eq).view(n_heads, d_head) * attn.scale
    k_a = attn.W_K(x_a).view(p, n_heads, d_head)
    k_b = attn.W_K(x_b).view(p, n_heads, d_head)
    k_eq = attn.W_K(x_eq).view(n_heads, d_head)

    s_a = torch.einsum("hd,phd->hp", q, k_a).to("cpu", dtype=torch.float32).numpy()
    s_b = torch.einsum("hd,phd->hp", q, k_b).to("cpu", dtype=torch.float32).numpy()
    s_eq = torch.einsum("hd,hd->h", q, k_eq).to("cpu", dtype=torch.float32).numpy()

    W_O = attn.W_O.weight.view(d_model, n_heads, d_head)
    b_O = (
        attn.W_O.bias.to("cpu", dtype=torch.float64).numpy()
        if attn.W_O.bias is not None
        else np.zeros(d_model, dtype=np.float64)
    )
    v_a = attn.W_V(x_a).view(p, n_heads, d_head)
    v_b = attn.W_V(x_b).view(p, n_heads, d_head)
    v_eq = attn.W_V(x_eq).view(n_heads, d_head)

    VO_a = torch.einsum("dhe,phe->hpd", W_O, v_a).to("cpu", dtype=torch.float64).numpy()
    VO_b = torch.einsum("dhe,phe->hpd", W_O, v_b).to("cpu", dtype=torch.float64).numpy()
    VO_eq = torch.einsum("dhe,he->hd", W_O, v_eq).to("cpu", dtype=torch.float64).numpy()

    Va_p = (VO_a @ U).astype(np.float32)    # (H, P, eff_rank)
    Vb_p = (VO_b @ U).astype(np.float32)    # (H, P, eff_rank)
    Veq_p = (VO_eq @ U).astype(np.float32)  # (H, eff_rank)

    W_in = mlp.W_in.weight.to("cpu", dtype=torch.float64).numpy()  # (d_mlp, D)
    b_in = (
        mlp.W_in.bias.to("cpu", dtype=torch.float64).numpy()
        if mlp.W_in.bias is not None
        else np.zeros(W_in.shape[0], dtype=np.float64)
    )
    base_vec = x_eq.to("cpu", dtype=torch.float64).numpy() + b_O
    Win_p = (W_in @ U).astype(np.float32)  # (d_mlp, eff_rank)

    # 3. Per-op factors (s_op, Vop_p, c_base) and per-op stats/purity
    s_op_list: list[np.ndarray] = []
    Vop_p_list: list[np.ndarray] = []
    c_base_list: list[np.ndarray] = []
    mean_act_list: list[np.ndarray] = []
    std_act_list: list[np.ndarray] = []
    dom_freq_list: list[np.ndarray] = []
    purity_list: list[np.ndarray] = []

    for o_id in op_ids:
        x_op = W_E[o_id] + W_pos[1]
        k_op = attn.W_K(x_op).view(n_heads, d_head)
        v_op = attn.W_V(x_op).view(n_heads, d_head)
        s_op_o = torch.einsum("hd,hd->h", q, k_op).to("cpu", dtype=torch.float32).numpy()
        VO_op_o = torch.einsum("dhe,he->hd", W_O, v_op).to("cpu", dtype=torch.float64).numpy()
        Vop_p_o = (VO_op_o @ U).astype(np.float32)

        mask_o = probe_op_col == o_id
        R_o = R[mask_o] if np.any(mask_o) else R
        post_o = post[mask_o] if np.any(mask_o) else post
        attn_out_mean = R_o.mean(axis=0) - base_vec
        attn_out_perp_mean = attn_out_mean - (attn_out_mean @ U) @ U.T
        c_base_o = (b_in + W_in @ (base_vec + attn_out_perp_mean)).astype(np.float32)

        s_op_list.append(s_op_o)
        Vop_p_list.append(Vop_p_o)
        c_base_list.append(c_base_o)
        mean_act_list.append(post_o.mean(axis=0).astype(np.float32))
        std_act_list.append(post_o.std(axis=0).astype(np.float32))

        if compute_purity:
            df_o, pu_o = compute_neuron_2d_fourier_selectivity(
                model, probe, op_id=o_id, layer_idx=layer_idx
            )
        else:
            df_o = np.zeros(W_in.shape[0], dtype=np.int64)
            pu_o = np.zeros(W_in.shape[0], dtype=np.float32)
        dom_freq_list.append(df_o)
        purity_list.append(pu_o)

    if was_training:
        model.train()

    if not multi_op:
        return {
            "mean_act": mean_act,
            "std_act": std_act,
            "max_act": max_act,
            "active_frac": active_frac,
            "dom_freq": dom_freq_list[0],
            "purity": purity_list[0],
            "s_a": s_a,
            "s_b": s_b,
            "s_op": s_op_list[0],
            "s_eq": s_eq,
            "Va_p": Va_p,
            "Vb_p": Vb_p,
            "Vop_p": Vop_p_list[0],
            "Veq_p": Veq_p,
            "Win_p": Win_p,
            "c_base": c_base_list[0],
        }

    # For multi-op runs, aggregate top-level purity/dom_freq across ops (max purity per neuron)
    # while preserving exact per-op arrays so every op's 2D grid can be inspected separately.
    purity_by_op = np.stack(purity_list, axis=0)        # (O, d_mlp)
    dom_freq_by_op = np.stack(dom_freq_list, axis=0)    # (O, d_mlp)
    best_op = np.argmax(purity_by_op, axis=0)
    neuron_idx = np.arange(W_in.shape[0])
    purity_max = purity_by_op[best_op, neuron_idx]
    dom_freq_best = dom_freq_by_op[best_op, neuron_idx]

    return {
        "mean_act": mean_act,
        "std_act": std_act,
        "max_act": max_act,
        "active_frac": active_frac,
        "dom_freq": dom_freq_best,
        "purity": purity_max,
        "s_a": s_a,
        "s_b": s_b,
        "s_op": s_op_list[0],
        "s_eq": s_eq,
        "Va_p": Va_p,
        "Vb_p": Vb_p,
        "Vop_p": Vop_p_list[0],
        "Veq_p": Veq_p,
        "Win_p": Win_p,
        "c_base": c_base_list[0],
        "s_op_by_op": np.stack(s_op_list, axis=0),
        "Vop_p_by_op": np.stack(Vop_p_list, axis=0),
        "c_base_by_op": np.stack(c_base_list, axis=0),
        "mean_act_by_op": np.stack(mean_act_list, axis=0),
        "std_act_by_op": np.stack(std_act_list, axis=0),
        "dom_freq_by_op": dom_freq_by_op,
        "purity_by_op": purity_by_op,
    }


def reconstruct_neuron_grid(
    mlp_data: dict[str, Any],
    snap_idx: int,
    neuron_idx: int,
    activation: str = "relu",
    op_idx: int | None = None,
) -> np.ndarray:
    """Reconstruct a single neuron's full (P, P) activation grid from a factorized snapshot."""
    s_a = mlp_data["s_a"][snap_idx].astype(np.float64)       # (H, P)
    s_b = mlp_data["s_b"][snap_idx].astype(np.float64)       # (H, P)
    s_eq = mlp_data["s_eq"][snap_idx].astype(np.float64)     # (H,)
    Va_p = mlp_data["Va_p"][snap_idx].astype(np.float64)     # (H, P, R)
    Vb_p = mlp_data["Vb_p"][snap_idx].astype(np.float64)     # (H, P, R)
    Veq_p = mlp_data["Veq_p"][snap_idx].astype(np.float64)   # (H, R)
    w = mlp_data["Win_p"][snap_idx, neuron_idx].astype(np.float64)  # (R,)

    if op_idx is not None and "s_op_by_op" in mlp_data:
        s_op = mlp_data["s_op_by_op"][snap_idx, op_idx].astype(np.float64)       # (H,)
        Vop_p = mlp_data["Vop_p_by_op"][snap_idx, op_idx].astype(np.float64)     # (H, R)
        c = float(mlp_data["c_base_by_op"][snap_idx, op_idx, neuron_idx])
    else:
        s_op = mlp_data["s_op"][snap_idx].astype(np.float64)     # (H,)
        Vop_p = mlp_data["Vop_p"][snap_idx].astype(np.float64)   # (H, R)
        c = float(mlp_data["c_base"][snap_idx, neuron_idx])

    sa3 = s_a[:, :, None]
    sb3 = s_b[:, None, :]
    sop3 = s_op[:, None, None]
    seq3 = s_eq[:, None, None]
    mx = np.maximum(np.maximum(sa3, sb3), np.maximum(sop3, seq3))
    ea = np.exp(sa3 - mx)
    eb = np.exp(sb3 - mx)
    eop = np.exp(sop3 - mx)
    eeq = np.exp(seq3 - mx)
    denom = ea + eb + eop + eeq

    ua = np.einsum("r,hpr->hp", w, Va_p)
    ub = np.einsum("r,hpr->hp", w, Vb_p)
    uop = np.einsum("r,hr->h", w, Vop_p)
    ueq = np.einsum("r,hr->h", w, Veq_p)

    pre = c + np.sum(
        (ea * ua[:, :, None] + eb * ub[:, None, :] + eop * uop[:, None, None] + eeq * ueq[:, None, None])
        / denom,
        axis=0,
    )
    if activation == "gelu":
        return 0.5 * pre * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (pre + 0.044715 * pre ** 3)))
    return np.maximum(0.0, pre)


def save_mlp_snapshots(
    out_path: Path,
    *,
    epochs: list[int] | np.ndarray,
    snaps: list[dict[str, np.ndarray]],
    probe: MLPProbe,
) -> None:
    """Save stacked MLP snapshots as a compressed NPZ archive."""
    ops = probe.ops if probe.ops else (probe.op_label,)
    stacked: dict[str, Any] = {
        "epochs": np.asarray(epochs, dtype=np.int64),
        "p": np.int64(probe.p),
        "op_label": np.asarray(probe.op_label),
        "ops": np.asarray(ops, dtype=object),
    }
    for key in snaps[0]:
        arr = np.stack([s[key] for s in snaps], axis=0)
        # Store large 3D/4D factor arrays in float16 to keep archive tiny (~1-2 MB)
        if key in {"Va_p", "Vb_p", "Vop_p", "Vop_p_by_op", "Veq_p", "Win_p"}:
            arr = arr.astype(np.float16)
        stacked[key] = arr
    np.savez_compressed(out_path, **stacked)


def backfill_mlp_snapshots(
    run_dir: Path,
    *,
    rank: int = 12,
    replay_until_epoch: int = 350,
    step_epochs: int = 10,
) -> Path:
    """Deterministically replay a completed run to generate `mlp_snapshots.npz`.

    Replays epochs 0..`replay_until_epoch` (capturing dense snapshots through memorization and
    grokking), then loads any later saved checkpoints (e.g. ep 450, 600, 750) directly so the
    backfill runs in ~3 minutes while staying bit-for-bit identical to the original run.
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

    probe = build_mlp_probe(split, device=device)
    gen = torch.Generator(device="cpu").manual_seed(config.train.seed + 1)

    target_replay = min(replay_until_epoch, config.train.epochs)
    # Include milestone-aligned epochs (every step_epochs plus multiples of 5 near mem/grok)
    capture_set = set(range(0, target_replay + 1, step_epochs))
    capture_set.add(target_replay)
    for extra in (135, 255):
        if extra <= target_replay:
            capture_set.add(extra)

    snap_epochs: list[int] = []
    snaps: list[dict[str, np.ndarray]] = []

    def record(ep: int) -> None:
        snap_epochs.append(ep)
        snaps.append(capture_mlp_snapshot(model, probe, rank=rank, compute_purity=True))

    record(0)
    for epoch in range(1, target_replay + 1):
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

        if epoch in capture_set:
            record(epoch)

    # Verify exact match with saved embedding_snapshots at target_replay
    emb_path = run_dir / "embedding_snapshots.npz"
    if emb_path.exists():
        saved = np.load(emb_path)
        ep_matches = np.where(saved["epochs"] == target_replay)[0]
        if len(ep_matches) > 0:
            replayed_w = model.W_E.weight.detach().cpu().to(torch.float32).numpy()
            max_diff = float(np.max(np.abs(replayed_w - saved["W_E"][ep_matches[0]])))
            print(f"MLP backfill verification at ep {target_replay}: max |dW_E| = {max_diff:.2e}")

    # Append any later saved checkpoints (e.g., 450, 600, 750) directly without re-running them
    ckpt_dir = run_dir / "checkpoints"
    if ckpt_dir.exists() and target_replay < config.train.epochs:
        seen = set(snap_epochs)
        for ckpt_path in sorted(ckpt_dir.glob("epoch_*.pt")):
            ck = torch.load(ckpt_path, map_location=device, weights_only=True)
            ep = int(ck["epoch"])
            if ep > target_replay and ep not in seen:
                model.load_state_dict(ck["model_state_dict"])
                record(ep)
                seen.add(ep)

    out_path = run_dir / "mlp_snapshots.npz"
    save_mlp_snapshots(out_path, epochs=snap_epochs, snaps=snaps, probe=probe)
    print(f"Saved {len(snap_epochs)} MLP snapshots -> {out_path}")
    return out_path


def neuron_grid_shape(n_neurons: int) -> tuple[int, int]:
    """Return clean (rows, cols) grid shape for displaying all MLP neurons as tiles."""
    if n_neurons == 512:
        return (16, 32)
    if n_neurons == 1024:
        return (32, 32)
    cols = int(np.ceil(np.sqrt(n_neurons * 2)))
    rows = int(np.ceil(n_neurons / cols))
    return (rows, cols)


def sort_neurons_by_final_frequency(
    dom_freq_final: np.ndarray,
    purity_final: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Group neurons by their final dominant Fourier frequency (most common frequencies first)."""
    unique_ks, counts = np.unique(dom_freq_final, return_counts=True)
    # Sort frequencies by count descending
    freq_order = unique_ks[np.argsort(counts)[::-1]]
    rank_map = {int(k): i for i, k in enumerate(freq_order)}

    order = sorted(
        range(len(dom_freq_final)),
        key=lambda j: (
            0 if purity_final[j] >= 0.35 else 1,
            rank_map[int(dom_freq_final[j])],
            -float(purity_final[j]),
        ),
    )
    top_counts = [(int(k), int(c)) for k, c in zip(freq_order[:5], counts[np.argsort(counts)[::-1][:5]])]
    return np.array(order, dtype=np.int64), top_counts


def plot_mlp_convergence(
    mlp_data: dict[str, Any],
    history: list[dict[str, Any]],
    mem_epoch: int | None,
    grok_epoch: int | None,
    out_path: Path,
) -> None:
    """Plot 6-stage all-512-neuron heatmaps (color-only tiles) + 4 featured neuron 2D grids."""
    epochs = mlp_data["epochs"].astype(np.int64)
    purity = mlp_data["purity"].astype(np.float64)         # (S, N)
    dom_freq = mlp_data["dom_freq"].astype(np.int64)       # (S, N)
    n_snaps, n_neurons = purity.shape
    rows, cols = neuron_grid_shape(n_neurons)

    order, top_counts = sort_neurons_by_final_frequency(dom_freq[-1], purity[-1])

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
            pick = np.unique(np.linspace(0, n_snaps - 1, 6).round().astype(int))
    else:
        pick = np.unique(np.linspace(0, n_snaps - 1, 6).round().astype(int))

    hist_epochs = np.array([int(r["epoch"]) for r in history], dtype=np.int64)

    fig = plt.figure(figsize=(16.5, 8.8), facecolor="#0b1120")
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.35], hspace=0.34)

    # Top row: 6 snapshots of ALL 512 neurons (Fourier purity color-only tiles, sorted by final freq)
    top_gs = outer[0].subgridspec(1, len(pick), wspace=0.14)
    for col, s_idx in enumerate(pick):
        ax = fig.add_subplot(top_gs[0, col])
        ax.set_facecolor("#0f172a")
        vals = purity[s_idx][order]
        grid = np.zeros(rows * cols, dtype=np.float64)
        grid[:n_neurons] = vals
        grid = grid.reshape(rows, cols)
        ax.imshow(grid, cmap="inferno", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
        ep = int(epochs[s_idx])
        m = history[int(np.argmin(np.abs(hist_epochs - ep)))]
        ax.set_title(f"ep {ep} | va {m['val_acc']*100:.0f}%", color="#f8fafc", fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")
        if col == 0:
            ax.set_ylabel(f"{n_neurons} MLP neurons\n(Fourier purity)", color="#cbd5e1", fontsize=8.5)

    # Bottom row: 4 representative neurons (one from each of top 4 frequencies) showing 2D (a, b) grid
    featured: list[tuple[int, int, float]] = []
    for k_val, _ in top_counts[:4]:
        cand = np.where(dom_freq[-1] == k_val)[0]
        if len(cand) > 0:
            best_j = int(cand[np.argmax(purity[-1, cand])])
            featured.append((best_j, int(k_val), float(purity[-1, best_j])))

    p = int(mlp_data["p"])
    ops = [str(x) for x in mlp_data["ops"].tolist()] if "ops" in mlp_data else [str(mlp_data["op_label"].item())]
    has_multi_op = len(ops) >= 2 and "purity_by_op" in mlp_data and "s_op_by_op" in mlp_data

    if has_multi_op:
        # Show top 3 featured neurons, each with op='+' and op='-' side by side on a shared color scale
        n_feat_pairs = min(3, len(featured))
        bot_gs = outer[1].subgridspec(1, n_feat_pairs * 2, wspace=0.18)
        for p_idx, (j, k_val, _pur) in enumerate(featured[:n_feat_pairs]):
            g0 = reconstruct_neuron_grid(mlp_data, n_snaps - 1, j, op_idx=0)
            g1 = reconstruct_neuron_grid(mlp_data, n_snaps - 1, j, op_idx=1)
            vmax = max(float(g0.max()), float(g1.max()), 1e-3)
            for o_idx, g2d in enumerate((g0, g1)):
                ax = fig.add_subplot(bot_gs[0, p_idx * 2 + o_idx])
                ax.set_facecolor("#0f172a")
                ax.imshow(
                    g2d,
                    cmap="inferno",
                    origin="lower",
                    aspect="equal",
                    vmin=0.0,
                    vmax=vmax,
                    interpolation="nearest",
                )
                pur_o = float(mlp_data["purity_by_op"][-1, o_idx, j]) * 100.0
                ax.set_title(
                    f"#{j} (k={k_val}) | op='{ops[o_idx]}'\npur={pur_o:.0f}%, max={g2d.max():.1f}",
                    color="#f8fafc",
                    fontsize=8.8,
                    fontweight="bold",
                )
                ax.set_xlabel(f"b (0..{p-1})", color="#cbd5e1", fontsize=8)
                if p_idx == 0 and o_idx == 0:
                    ax.set_ylabel(f"a (0..{p-1})", color="#cbd5e1", fontsize=8)
                ax.tick_params(colors="#94a3b8", labelsize=7)
                for spine in ax.spines.values():
                    spine.set_color("#334155")
    else:
        n_feat = max(1, len(featured))
        bot_gs = outer[1].subgridspec(1, n_feat, wspace=0.22)
        for idx, (j, k_val, pur) in enumerate(featured):
            ax = fig.add_subplot(bot_gs[0, idx])
            ax.set_facecolor("#0f172a")
            g2d = reconstruct_neuron_grid(mlp_data, n_snaps - 1, j)
            ax.imshow(g2d, cmap="inferno", origin="lower", aspect="equal", interpolation="nearest")
            ax.set_title(
                f"Neuron #{j}  (k={k_val}, {pur*100:.1f}%)",
                color="#f8fafc",
                fontsize=10,
                fontweight="bold",
            )
            ax.set_xlabel(f"b (0..{p-1})", color="#cbd5e1", fontsize=8.5)
            if idx == 0:
                ax.set_ylabel(f"a (0..{p-1})", color="#cbd5e1", fontsize=8.5)
            ax.tick_params(colors="#94a3b8", labelsize=7.5)
            for spine in ax.spines.values():
                spine.set_color("#334155")

    fig.suptitle(
        f"MLP Neuron Convergence ({n_neurons} Neurons Color Heatmap -> 2D (a, b) Activation Grids)",
        color="#f8fafc",
        fontsize=13,
        y=0.975,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.90, bottom=0.08)
    fig.savefig(out_path, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)


def create_mlp_gif(
    mlp_data: dict[str, Any],
    history: list[dict[str, Any]],
    out_path: Path,
    *,
    fps: int = 6,
    metric: str = "purity",
    order_mode: str = "freq",
) -> None:
    """Animate all-512-neuron heatmap alongside a featured neuron's 2D (a, b) grid over epochs.

    Args:
        metric: Per-neuron heatmap metric: "purity" (Fourier purity), "mean" (mean activation),
            or "std" (activation std).
        order_mode: Neuron tile ordering: "freq" (grouped by final dominant frequency) or
            "index" (raw neuron index 0..N-1).
    """
    metric_specs = {
        "purity": ("purity", "Fourier Purity", True),
        "mean": ("mean_act", "Mean Activation", False),
        "std": ("std_act", "Std / Spread", False),
    }
    if metric not in metric_specs:
        raise ValueError(f"Unsupported metric {metric!r}; expected one of {tuple(metric_specs)}")
    if order_mode not in ("freq", "index"):
        raise ValueError(f"Unsupported order_mode {order_mode!r}; expected 'freq' or 'index'")

    metric_key, metric_label, fixed_unit_scale = metric_specs[metric]
    order_label = "Grouped by Freq" if order_mode == "freq" else "Index 0..N"

    epochs = mlp_data["epochs"].astype(np.int64)
    purity = mlp_data["purity"].astype(np.float64)
    dom_freq = mlp_data["dom_freq"].astype(np.int64)
    values = mlp_data[metric_key].astype(np.float64)
    n_snaps, n_neurons = values.shape
    rows, cols = neuron_grid_shape(n_neurons)
    freq_order, top_counts = sort_neurons_by_final_frequency(dom_freq[-1], purity[-1])
    order = freq_order if order_mode == "freq" else np.arange(n_neurons, dtype=np.int64)

    # Feature the highest-purity neuron from the most populated frequency
    top_k = top_counts[0][0]
    cand = np.where(dom_freq[-1] == top_k)[0]
    feat_j = int(cand[np.argmax(purity[-1, cand])]) if len(cand) > 0 else 0
    ops = [str(x) for x in mlp_data["ops"].tolist()] if "ops" in mlp_data else [str(mlp_data["op_label"].item())]
    has_multi_op = len(ops) >= 2 and "purity_by_op" in mlp_data and "s_op_by_op" in mlp_data

    frame_indices = np.concatenate([np.arange(n_snaps, dtype=np.int64), np.repeat(n_snaps - 1, fps)])
    hist_epochs = np.array([int(r["epoch"]) for r in history], dtype=np.int64)
    tr_accs = np.array([float(r["train_acc"]) for r in history]) * 100.0
    va_accs = np.array([float(r["val_acc"]) for r in history]) * 100.0
    p = int(mlp_data["p"])

    def _mlp_vmax(s_idx: int) -> float:
        return 1.0 if fixed_unit_scale else max(float(values[s_idx].max()), 0.1)

    def _mlp_title(vmax: float) -> str:
        if fixed_unit_scale:
            return f"All {n_neurons} MLP Neurons ({metric_label}, {order_label})"
        return f"All {n_neurons} MLP Neurons ({metric_label}, {order_label} | max={vmax:.2f})"

    if has_multi_op:
        fig = plt.figure(figsize=(14.0, 6.4), facecolor="#0b1120")
        gs = GridSpec(2, 3, figure=fig, height_ratios=[3.3, 1.05], width_ratios=[1.25, 1.0, 1.0], hspace=0.30, wspace=0.18)
        ax_mlp = fig.add_subplot(gs[0, 0])
        ax_op0 = fig.add_subplot(gs[0, 1])
        ax_op1 = fig.add_subplot(gs[0, 2])
        ax_acc = fig.add_subplot(gs[1, :])

        for ax in (ax_mlp, ax_op0, ax_op1, ax_acc):
            ax.set_facecolor("#0f172a")
            ax.tick_params(colors="#cbd5e1", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#334155")

        vmax0 = _mlp_vmax(0)
        grid0 = np.zeros(rows * cols, dtype=np.float64)
        grid0[:n_neurons] = values[0][order]
        im_mlp = ax_mlp.imshow(grid0.reshape(rows, cols), cmap="inferno", vmin=0.0, vmax=vmax0, aspect="auto", interpolation="nearest")
        mlp_title = ax_mlp.set_title(_mlp_title(vmax0), color="#f8fafc", fontsize=9.5)
        ax_mlp.set_xticks([])
        ax_mlp.set_yticks([])

        g0_init = reconstruct_neuron_grid(mlp_data, 0, feat_j, op_idx=0)
        g1_init = reconstruct_neuron_grid(mlp_data, 0, feat_j, op_idx=1)
        im_op0 = ax_op0.imshow(g0_init, cmap="inferno", origin="lower", aspect="equal", interpolation="nearest")
        im_op1 = ax_op1.imshow(g1_init, cmap="inferno", origin="lower", aspect="equal", interpolation="nearest")
        ax_op0.set_title(f"Neuron #{feat_j} (k={top_k}) — op = '{ops[0]}'", color="#f8fafc", fontsize=10)
        ax_op1.set_title(f"Neuron #{feat_j} (k={top_k}) — op = '{ops[1]}'", color="#f8fafc", fontsize=10)
        for ax in (ax_op0, ax_op1):
            ax.set_xlabel(f"b (0..{p-1})", color="#cbd5e1", fontsize=8.5)
        ax_op0.set_ylabel(f"a (0..{p-1})", color="#cbd5e1", fontsize=8.5)

        ax_acc.grid(True, color="#1e293b", linewidth=0.7, alpha=0.8)
        ax_acc.plot(hist_epochs, tr_accs, color="#38bdf8", lw=1.8, label="Train acc (%)")
        ax_acc.plot(hist_epochs, va_accs, color="#f97316", lw=1.8, label="Val acc (%)")
        ax_acc.set_xlim(int(hist_epochs[0]), int(hist_epochs[-1]))
        ax_acc.set_ylim(-5, 108)
        ax_acc.set_xlabel("Epoch", color="#e2e8f0")
        ax_acc.set_ylabel("Acc (%)", color="#e2e8f0")
        ax_acc.legend(loc="center right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
        cursor = ax_acc.axvline(int(epochs[0]), color="#22c55e", lw=2.0)
        suptitle = fig.suptitle("", color="#f8fafc", fontsize=11.5, y=0.97)
        fig.subplots_adjust(left=0.05, right=0.975, top=0.90, bottom=0.09)

        def update_multi(frame_pos: int) -> list[Any]:
            s_idx = int(frame_indices[frame_pos])
            ep = int(epochs[s_idx])
            m = history[int(np.argmin(np.abs(hist_epochs - ep)))]

            vmax_m = _mlp_vmax(s_idx)
            g = np.zeros(rows * cols, dtype=np.float64)
            g[:n_neurons] = values[s_idx][order]
            im_mlp.set_data(g.reshape(rows, cols))
            im_mlp.set_clim(0.0, vmax_m)
            mlp_title.set_text(_mlp_title(vmax_m))

            g0 = reconstruct_neuron_grid(mlp_data, s_idx, feat_j, op_idx=0)
            g1 = reconstruct_neuron_grid(mlp_data, s_idx, feat_j, op_idx=1)
            vmax = max(float(g0.max()), float(g1.max()), 0.1)
            im_op0.set_data(g0)
            im_op0.set_clim(0.0, vmax)
            im_op1.set_data(g1)
            im_op1.set_clim(0.0, vmax)

            cursor.set_xdata([ep, ep])
            suptitle.set_text(
                f"MLP Neurons & Side-by-Side ({ops[0]} vs {ops[1]})  |  Epoch {ep:4d}  |  "
                f"Train: {m['train_acc']*100:5.1f}%  |  Val: {m['val_acc']*100:5.1f}%"
            )
            return [im_mlp, mlp_title, im_op0, im_op1, cursor, suptitle]

        anim = FuncAnimation(fig, update_multi, frames=len(frame_indices), blit=False)
        anim.save(out_path, writer=PillowWriter(fps=fps), dpi=105)
        plt.close(fig)
        return

    fig = plt.figure(figsize=(11.2, 6.4), facecolor="#0b1120")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[3.3, 1.05], width_ratios=[1.35, 1.0], hspace=0.30, wspace=0.18)
    ax_mlp = fig.add_subplot(gs[0, 0])
    ax_2d = fig.add_subplot(gs[0, 1])
    ax_acc = fig.add_subplot(gs[1, :])

    for ax in (ax_mlp, ax_2d, ax_acc):
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    vmax0 = _mlp_vmax(0)
    grid0 = np.zeros(rows * cols, dtype=np.float64)
    grid0[:n_neurons] = values[0][order]
    im_mlp = ax_mlp.imshow(grid0.reshape(rows, cols), cmap="inferno", vmin=0.0, vmax=vmax0, aspect="auto", interpolation="nearest")
    mlp_title = ax_mlp.set_title(_mlp_title(vmax0), color="#f8fafc", fontsize=9.5)
    ax_mlp.set_xticks([])
    ax_mlp.set_yticks([])

    g2d_0 = reconstruct_neuron_grid(mlp_data, 0, feat_j)
    im_2d = ax_2d.imshow(g2d_0, cmap="inferno", origin="lower", aspect="equal", interpolation="nearest")
    ax_2d.set_title(f"Neuron #{feat_j} (final k={top_k}) — 2D (a, b) Grid", color="#f8fafc", fontsize=10)
    ax_2d.set_xlabel(f"b (0..{p-1})", color="#cbd5e1", fontsize=8.5)
    ax_2d.set_ylabel(f"a (0..{p-1})", color="#cbd5e1", fontsize=8.5)

    ax_acc.grid(True, color="#1e293b", linewidth=0.7, alpha=0.8)
    ax_acc.plot(hist_epochs, tr_accs, color="#38bdf8", lw=1.8, label="Train acc (%)")
    ax_acc.plot(hist_epochs, va_accs, color="#f97316", lw=1.8, label="Val acc (%)")
    ax_acc.set_xlim(int(hist_epochs[0]), int(hist_epochs[-1]))
    ax_acc.set_ylim(-5, 108)
    ax_acc.set_xlabel("Epoch", color="#e2e8f0")
    ax_acc.set_ylabel("Acc (%)", color="#e2e8f0")
    ax_acc.legend(loc="center right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
    cursor = ax_acc.axvline(int(epochs[0]), color="#22c55e", lw=2.0)
    suptitle = fig.suptitle("", color="#f8fafc", fontsize=11.5, y=0.97)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.09)

    def update(frame_pos: int) -> list[Any]:
        s_idx = int(frame_indices[frame_pos])
        ep = int(epochs[s_idx])
        m = history[int(np.argmin(np.abs(hist_epochs - ep)))]

        vmax_m = _mlp_vmax(s_idx)
        g = np.zeros(rows * cols, dtype=np.float64)
        g[:n_neurons] = values[s_idx][order]
        im_mlp.set_data(g.reshape(rows, cols))
        im_mlp.set_clim(0.0, vmax_m)
        mlp_title.set_text(_mlp_title(vmax_m))

        g2d = reconstruct_neuron_grid(mlp_data, s_idx, feat_j)
        vmax = max(float(g2d.max()), 0.1)
        im_2d.set_data(g2d)
        im_2d.set_clim(0.0, vmax)

        cursor.set_xdata([ep, ep])
        suptitle.set_text(
            f"MLP Neuron Self-Organization  |  Epoch {ep:4d}  |  "
            f"Train: {m['train_acc']*100:5.1f}%  |  Val: {m['val_acc']*100:5.1f}%"
        )
        return [im_mlp, mlp_title, im_2d, cursor, suptitle]

    anim = FuncAnimation(fig, update, frames=len(frame_indices), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=105)
    plt.close(fig)
