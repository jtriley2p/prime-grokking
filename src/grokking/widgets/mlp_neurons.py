"""Interactive MLP all-neurons heatmap + tap-to-inspect 2D (a, b) activation grid widget."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np

from grokking.mlp import neuron_grid_shape, sort_neurons_by_final_frequency


def _quantize_i8(arr: np.ndarray) -> tuple[bytes, float]:
    max_abs = float(np.max(np.abs(arr)))
    scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -127.0, 127.0).astype(np.int8)
    return q.tobytes(), scale


def _quantize_i16(arr: np.ndarray) -> tuple[bytes, float]:
    max_abs = float(np.max(np.abs(arr)))
    scale = (max_abs / 32767.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -32767.0, 32767.0).astype("<i2")
    return q.tobytes(), scale


def _quantize_u8(arr: np.ndarray, vmax: float | None = None) -> tuple[bytes, float]:
    hi = float(np.max(arr)) if vmax is None else float(vmax)
    scale = (hi / 255.0) if hi > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), 0.0, 255.0).astype(np.uint8)
    return q.tobytes(), scale


def _select_keyframe_indices(
    epochs: np.ndarray,
    *,
    max_keyframes: int = 13,
    mem_epoch: int | None = None,
    grok_epoch: int | None = None,
) -> np.ndarray:
    """Choose milestone-aware keyframes spanning training with extra density around grokking."""
    n = len(epochs)
    if n <= max_keyframes:
        return np.arange(n, dtype=np.int64)

    picks: set[int] = {0, n - 1}
    if mem_epoch is not None and grok_epoch is not None and grok_epoch > mem_epoch:
        # Target dense milestones through memorization and grokking
        targets = [
            0,
            int(round(mem_epoch * 0.45)),
            int(round(mem_epoch * 0.80)),
            mem_epoch,
            int(round(mem_epoch + 0.25 * (grok_epoch - mem_epoch))),
            int(round(mem_epoch + 0.50 * (grok_epoch - mem_epoch))),
            int(round(mem_epoch + 0.75 * (grok_epoch - mem_epoch))),
            grok_epoch,
            int(round(grok_epoch + 0.25 * (grok_epoch - mem_epoch))),
            int(round(grok_epoch + 0.65 * (grok_epoch - mem_epoch))),
            int(round(0.5 * (grok_epoch + int(epochs[-1])))),
            int(round(0.75 * (grok_epoch + int(epochs[-1])) * 0.5 + 0.5 * int(epochs[-1]))),
            int(epochs[-1]),
        ]
        for t in targets:
            picks.add(int(np.argmin(np.abs(epochs - t))))

    # Fill any remaining slots evenly across snapshot index space
    lin = np.linspace(0, n - 1, max_keyframes).round().astype(int).tolist()
    for idx in lin:
        if len(picks) >= max_keyframes:
            break
        picks.add(int(idx))

    arr = np.array(sorted(picks), dtype=np.int64)
    if len(arr) > max_keyframes:
        sub = np.linspace(0, len(arr) - 1, max_keyframes).round().astype(int)
        sub[-1] = len(arr) - 1
        arr = arr[np.unique(sub)]
    return arr


def build_mlp_neurons_payload(
    mlp_data: dict[str, Any],
    history: list[dict[str, Any]],
    *,
    run_name: str,
    p: int,
    activation: str = "relu",
    mem_epoch: int | None = None,
    grok_epoch: int | None = None,
    max_keyframes: int = 13,
) -> dict[str, Any]:
    """Build compact JSON+base64 payload for the interactive MLP neurons widget."""
    epochs_all = mlp_data["epochs"].astype(np.int64)
    kf_idx = _select_keyframe_indices(
        epochs_all,
        max_keyframes=max_keyframes,
        mem_epoch=mem_epoch,
        grok_epoch=grok_epoch,
    )
    epochs = epochs_all[kf_idx]

    mean_act = mlp_data["mean_act"][kf_idx].astype(np.float64)    # (K, N)
    std_act = mlp_data["std_act"][kf_idx].astype(np.float64)      # (K, N)
    purity = mlp_data["purity"][kf_idx].astype(np.float64)        # (K, N)
    dom_freq = mlp_data["dom_freq"][kf_idx].astype(np.int64)      # (K, N)

    s_a = mlp_data["s_a"][kf_idx].astype(np.float64)              # (K, H, P)
    s_b = mlp_data["s_b"][kf_idx].astype(np.float64)              # (K, H, P)
    s_op = mlp_data["s_op"][kf_idx].astype(np.float64)            # (K, H)
    s_eq = mlp_data["s_eq"][kf_idx].astype(np.float64)            # (K, H)
    Va_p = mlp_data["Va_p"][kf_idx].astype(np.float64)            # (K, H, P, R)
    Vb_p = mlp_data["Vb_p"][kf_idx].astype(np.float64)            # (K, H, P, R)
    Vop_p = mlp_data["Vop_p"][kf_idx].astype(np.float64)          # (K, H, R)
    Veq_p = mlp_data["Veq_p"][kf_idx].astype(np.float64)          # (K, H, R)
    Win_p = mlp_data["Win_p"][kf_idx].astype(np.float64)          # (K, N, R)
    c_base = mlp_data["c_base"][kf_idx].astype(np.float64)        # (K, N)

    op_label = str(mlp_data["op_label"].item()) if "op_label" in mlp_data else "+"
    ops = [str(x) for x in mlp_data["ops"].tolist()] if "ops" in mlp_data else [op_label]
    has_multi_op = len(ops) > 1 and "s_op_by_op" in mlp_data
    s_op_by_op = mlp_data["s_op_by_op"][kf_idx].astype(np.float64) if has_multi_op else None
    Vop_p_by_op = mlp_data["Vop_p_by_op"][kf_idx].astype(np.float64) if has_multi_op else None
    c_base_by_op = mlp_data["c_base_by_op"][kf_idx].astype(np.float64) if has_multi_op else None
    purity_by_op = mlp_data["purity_by_op"][kf_idx].astype(np.float64) if has_multi_op else None

    n_kf, n_heads, p_size, rank = Va_p.shape
    n_neurons = Win_p.shape[1]
    grid_rows, grid_cols = neuron_grid_shape(n_neurons)

    # Sort order grouped by final dominant frequency + top representative neurons
    freq_order, top_counts = sort_neurons_by_final_frequency(dom_freq[-1], purity[-1])
    top_reps: list[dict[str, Any]] = []
    for k_val, cnt in top_counts:
        cand = np.where(dom_freq[-1] == k_val)[0]
        if len(cand) > 0:
            best_j = int(cand[np.argmax(purity[-1, cand])])
            top_reps.append(
                {
                    "k": int(k_val),
                    "count": int(cnt),
                    "neuron": best_j,
                    "purity": round(float(purity[-1, best_j]) * 100.0, 1),
                }
            )

    # Align train/val accuracy to keyframes
    hist_epochs = np.array([int(r["epoch"]) for r in history], dtype=np.int64)
    tr_acc = [
        round(float(history[int(np.argmin(np.abs(hist_epochs - ep)))]["train_acc"]) * 100.0, 1)
        for ep in epochs
    ]
    va_acc = [
        round(float(history[int(np.argmin(np.abs(hist_epochs - ep)))]["val_acc"]) * 100.0, 1)
        for ep in epochs
    ]

    # Pack all binary arrays for all keyframes in a single deterministic byte buffer
    buf = bytearray()
    kf_meta: list[dict[str, Any]] = []
    for i in range(n_kf):
        b_sa, sc_sa = _quantize_i8(s_a[i])
        b_sb, sc_sb = _quantize_i8(s_b[i])
        b_va, sc_va = _quantize_i8(Va_p[i])
        b_vb, sc_vb = _quantize_i8(Vb_p[i])
        b_wi, sc_wi = _quantize_i8(Win_p[i])
        b_cb, sc_cb = _quantize_i16(c_base[i])
        b_mn, sc_mn = _quantize_u8(mean_act[i])
        b_sd, sc_sd = _quantize_u8(std_act[i])
        b_pu, sc_pu = _quantize_u8(purity[i], vmax=1.0)

        offset = len(buf)
        buf.extend(b_sa)
        buf.extend(b_sb)
        buf.extend(b_va)
        buf.extend(b_vb)
        buf.extend(b_wi)
        # Align int16 on 2-byte boundary
        if len(buf) % 2 == 1:
            buf.append(0)
        cb_offset = len(buf) - offset
        buf.extend(b_cb)
        buf.extend(b_mn)
        buf.extend(b_sd)
        buf.extend(b_pu)

        meta_i: dict[str, Any] = {
            "off": offset,
            "cb_off": cb_offset,
            "sc": [
                round(sc_sa, 7),
                round(sc_sb, 7),
                round(sc_va, 7),
                round(sc_vb, 7),
                round(sc_wi, 7),
                round(sc_cb, 7),
                round(sc_mn, 7),
                round(sc_sd, 7),
                round(sc_pu, 7),
            ],
            "s_op": [round(float(x), 4) for x in s_op[i]],
            "s_eq": [round(float(x), 4) for x in s_eq[i]],
            "vop": np.round(Vop_p[i], 4).tolist(),
            "veq": np.round(Veq_p[i], 4).tolist(),
        }
        if has_multi_op and s_op_by_op is not None and Vop_p_by_op is not None and c_base_by_op is not None and purity_by_op is not None:
            if len(buf) % 2 == 1:
                buf.append(0)
            cb_op_offs: list[int] = []
            cb_op_scs: list[float] = []
            pu_op_offs: list[int] = []
            for o_idx in range(len(ops)):
                b_cbo, sc_cbo = _quantize_i16(c_base_by_op[i, o_idx])
                cb_op_offs.append(len(buf))
                cb_op_scs.append(round(sc_cbo, 7))
                buf.extend(b_cbo)
            for o_idx in range(len(ops)):
                b_puo, _ = _quantize_u8(purity_by_op[i, o_idx], vmax=1.0)
                pu_op_offs.append(len(buf))
                buf.extend(b_puo)
            meta_i["s_op_by_op"] = np.round(s_op_by_op[i], 4).tolist()
            meta_i["vop_by_op"] = np.round(Vop_p_by_op[i], 4).tolist()
            meta_i["cb_op_offs"] = cb_op_offs
            meta_i["cb_op_scs"] = cb_op_scs
            meta_i["pu_op_offs"] = pu_op_offs
        kf_meta.append(meta_i)

    # Optional op-specialist quick-jump picks for multi-op runs
    op_reps: list[dict[str, Any]] = []
    if has_multi_op and purity_by_op is not None and "mean_act_by_op" in mlp_data:
        mean_by_op = mlp_data["mean_act_by_op"][kf_idx[-1]].astype(np.float64)  # (O, N)
        pur_f = purity_by_op[-1]  # (O, N)
        if len(ops) >= 2:
            active_mask = np.maximum(mean_by_op[0], mean_by_op[1]) > 0.05
            diff = mean_by_op[0] - mean_by_op[1]
            j0 = int(np.argmax(np.where(active_mask, pur_f[0] * np.maximum(diff, 0.0), -1.0)))
            j1 = int(np.argmax(np.where(active_mask, pur_f[1] * np.maximum(-diff, 0.0), -1.0)))
            sh = np.minimum(pur_f[0], pur_f[1]) * np.minimum(mean_by_op[0], mean_by_op[1])
            sh[j0] = -1.0
            sh[j1] = -1.0
            js = int(np.argmax(sh))
            op_reps = [
                {"label": f"'{ops[0]}'-dom", "neuron": j0, "k": int(dom_freq[-1, j0])},
                {"label": f"'{ops[1]}'-dom", "neuron": j1, "k": int(dom_freq[-1, j1])},
                {"label": "shared", "neuron": js, "k": int(dom_freq[-1, js])},
            ]

    return {
        "run_name": run_name,
        "p": int(p_size),
        "op": op_label,
        "ops": ops,
        "activation": activation,
        "n_heads": int(n_heads),
        "n_neurons": int(n_neurons),
        "rank": int(rank),
        "grid_rows": int(grid_rows),
        "grid_cols": int(grid_cols),
        "epochs": epochs.tolist(),
        "mem_epoch": mem_epoch,
        "grok_epoch": grok_epoch,
        "train_acc": tr_acc,
        "val_acc": va_acc,
        "final_dom_freq": dom_freq[-1].tolist(),
        "freq_order": freq_order.tolist(),
        "top_reps": top_reps,
        "op_reps": op_reps,
        "kf_meta": kf_meta,
        "bin_b64": base64.b64encode(bytes(buf)).decode("ascii"),
    }
