"""Self-contained interactive HTML widgets for mechanistic interpretability runs."""

from __future__ import annotations

import base64
from functools import lru_cache
from importlib import resources
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from grokking.config import ExperimentConfig
from grokking.widgets.attention_heads import build_attention_heads_payload
from grokking.widgets.embedding_convergence_2d import build_embedding_convergence_2d_payload
from grokking.widgets.embedding_rings_3d import build_embedding_rings_3d_payload
from grokking.widgets.mlp_neurons import build_mlp_neurons_payload

_FONT_SRC_RE = re.compile(
    r'src:\s*url\("\./fonts/([^"]+\.woff2)"\)\s*format\("woff2"\)'
    r'(?:,\s*url\("\./fonts/[^"]+\.ttf"\)\s*format\("truetype"\))?;'
)


def _load_template(name: str) -> str:
    return (resources.files("grokking.widgets") / "templates" / name).read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _load_flint_tokens_css() -> str:
    """Load Flint's tokens.css with bundled woff2 fonts inlined as data URIs."""
    flint_dir = resources.files("grokking.widgets") / "templates" / "flint"
    tokens_css = (flint_dir / "tokens.css").read_text(encoding="utf-8")

    def _inline_woff2(match: re.Match[str]) -> str:
        font_name = match.group(1)
        raw = (flint_dir / "fonts" / font_name).read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        return f'src: url("data:font/woff2;base64,{b64}") format("woff2");'

    return _FONT_SRC_RE.sub(_inline_woff2, tokens_css)


def render_widget_html(template_name: str, *, title: str, payload: dict[str, Any]) -> str:
    """Inject Flint tokens, shared base CSS, and JSON payload into an HTML widget template."""
    flint_css = _load_flint_tokens_css()
    base_css = _load_template("base.css")
    combined_css = f"{flint_css}\n{base_css}"
    template = _load_template(template_name)
    # Prevent closing </script> sequences inside inlined JSON
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return (
        template.replace("__TITLE__", title)
        .replace("__BASE_CSS__", combined_css)
        .replace("__DATA_JSON__", safe_json)
    )


def build_all_widgets(
    run_dir: Path,
    *,
    out_dir: Path | None = None,
    config: ExperimentConfig | None = None,
    final_field: np.ndarray | None = None,
    final_epoch: int | None = None,
    history: list[dict[str, Any]] | None = None,
    mem_epoch: int | None = None,
    grok_epoch: int | None = None,
    top_n: int = 5,
) -> list[dict[str, str]]:
    """Build all self-contained interactive HTML widgets into `<analysis>/widgets/`.

    Returns a manifest list describing every generated widget (suitable for `summary.json`).
    """
    run_dir = Path(run_dir)
    if config is None:
        config = ExperimentConfig.load(run_dir / "config.json")
    p = config.data.p

    if final_field is None or final_epoch is None:
        snap = np.load(run_dir / "embedding_snapshots.npz")
        epochs_emb = snap["epochs"].astype(np.int64)
        W_E_all = snap["W_E"]
        snapshots_field = W_E_all[:, :p, :]
        if final_field is None:
            final_field = snapshots_field[-1]
        if final_epoch is None:
            final_epoch = int(epochs_emb[-1])
    else:
        snap = np.load(run_dir / "embedding_snapshots.npz")
        epochs_emb = snap["epochs"].astype(np.int64)
        snapshots_field = snap["W_E"][:, :p, :]

    if history is None:
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as f:
                history = json.load(f).get("history", [])
        else:
            history = [{"epoch": int(ep), "train_acc": 0.0, "val_acc": 0.0} for ep in epochs_emb]
    if mem_epoch is None or grok_epoch is None:
        from grokking.analysis import find_milestone_epoch

        if mem_epoch is None:
            mem_epoch = find_milestone_epoch(history, "train_acc", 0.99)
        if grok_epoch is None:
            grok_epoch = find_milestone_epoch(history, "val_acc", 0.95)

    analysis_dir = out_dir if out_dir is not None else (run_dir / "analysis")
    widgets_dir = analysis_dir / "widgets"
    widgets_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, str]] = []

    # 1. 2D Animated Embedding Convergence (Fixed Final PCA + Top-4 Fourier Planes)
    conv2d_payload = build_embedding_convergence_2d_payload(
        snapshots_field,
        epochs_emb,
        history,
        run_name=config.run_name,
        mem_epoch=mem_epoch,
        grok_epoch=grok_epoch,
    )
    conv2d_html = render_widget_html(
        "embedding_convergence_2d.html",
        title=f"{config.run_name} — 2D Embedding Convergence (P={p})",
        payload=conv2d_payload,
    )
    conv2d_file = "embedding_convergence_2d.html"
    (widgets_dir / conv2d_file).write_text(conv2d_html, encoding="utf-8")
    manifest.append(
        {
            "id": "embedding_convergence_2d",
            "title": "2D Embedding Convergence (Animated)",
            "description": (
                f"Interactive epoch-by-epoch animation of W_E[:{p}] converging onto fixed final "
                f"Top-2 PCA and top-{len(conv2d_payload['fourier_planes'])} Fourier rings with trails & token hover."
            ),
            "file": conv2d_file,
            "path": f"widgets/{conv2d_file}",
        }
    )

    # 2. 3D Embedding Ring Orthogonality Explorer
    rings_payload = build_embedding_rings_3d_payload(
        final_field,
        epoch=final_epoch,
        top_n=top_n,
    )
    rings_html = render_widget_html(
        "embedding_rings_3d.html",
        title=f"{config.run_name} — 3D Embedding Ring Orthogonality (P={p})",
        payload=rings_payload,
    )
    rings_file = "embedding_rings_3d.html"
    (widgets_dir / rings_file).write_text(rings_html, encoding="utf-8")
    manifest.append(
        {
            "id": "embedding_rings_3d",
            "title": "3D Embedding Ring Orthogonality",
            "description": (
                f"Interactive isometric 3D slice (k1 plane + k2 principal axis), "
                f"Top-3 PCA, and pairwise principal-angle matrix for top {len(rings_payload['freqs'])} rings."
            ),
            "file": rings_file,
            "path": f"widgets/{rings_file}",
        }
    )

    # 2. Attention Head Convergence widget (when attention_snapshots.npz is available)
    attn_path = run_dir / "attention_snapshots.npz"
    if attn_path.exists():
        if history is None:
            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists():
                with metrics_path.open("r", encoding="utf-8") as f:
                    history = json.load(f).get("history", [])
            else:
                history = [{"epoch": 0, "train_acc": 0.0, "val_acc": 0.0}]
        if mem_epoch is None or grok_epoch is None:
            from grokking.analysis import find_milestone_epoch

            if mem_epoch is None:
                mem_epoch = find_milestone_epoch(history, "train_acc", 0.99)
            if grok_epoch is None:
                grok_epoch = find_milestone_epoch(history, "val_acc", 0.95)

        with np.load(attn_path, allow_pickle=True) as attn_npz:
            attn_data = {k: attn_npz[k] for k in attn_npz.files}
        attn_payload = build_attention_heads_payload(
            attn_data,
            history,
            run_name=config.run_name,
            p=p,
            mem_epoch=mem_epoch,
            grok_epoch=grok_epoch,
        )
        attn_html = render_widget_html(
            "attention_heads.html",
            title=f"{config.run_name} — Attention Head Convergence (P={p})",
            payload=attn_payload,
        )
        attn_file = "attention_heads.html"
        (widgets_dir / attn_file).write_text(attn_html, encoding="utf-8")
        manifest.append(
            {
                "id": "attention_heads",
                "title": "Attention Head Convergence",
                "description": (
                    "Interactive separated-head attention heatmap over epochs "
                    "(query '=' -> [a, op, b, =], full 4x4 causal view, per-head trajectories & Fourier selectivity)."
                ),
                "file": attn_file,
                "path": f"widgets/{attn_file}",
            }
        )

    # 3. MLP Neurons Heatmap + 2D (a, b) Activation Grid widget (when mlp_snapshots.npz exists)
    mlp_path = run_dir / "mlp_snapshots.npz"
    if mlp_path.exists():
        if history is None:
            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists():
                with metrics_path.open("r", encoding="utf-8") as f:
                    history = json.load(f).get("history", [])
            else:
                history = [{"epoch": 0, "train_acc": 0.0, "val_acc": 0.0}]
        if mem_epoch is None or grok_epoch is None:
            from grokking.analysis import find_milestone_epoch

            if mem_epoch is None:
                mem_epoch = find_milestone_epoch(history, "train_acc", 0.99)
            if grok_epoch is None:
                grok_epoch = find_milestone_epoch(history, "val_acc", 0.95)

        with np.load(mlp_path, allow_pickle=True) as mlp_npz:
            mlp_data = {k: mlp_npz[k] for k in mlp_npz.files}
        mlp_payload = build_mlp_neurons_payload(
            mlp_data,
            history,
            run_name=config.run_name,
            p=p,
            activation=config.model.activation,
            mem_epoch=mem_epoch,
            grok_epoch=grok_epoch,
        )
        mlp_html = render_widget_html(
            "mlp_neurons.html",
            title=f"{config.run_name} — MLP Neurons & 2D (a, b) Grids (P={p})",
            payload=mlp_payload,
        )
        mlp_file = "mlp_neurons.html"
        (widgets_dir / mlp_file).write_text(mlp_html, encoding="utf-8")
        manifest.append(
            {
                "id": "mlp_neurons",
                "title": "MLP Neurons & 2D (a, b) Explorer",
                "description": (
                    f"All {mlp_payload['n_neurons']} MLP neurons color heatmap over epochs; "
                    f"tap any neuron to inspect its live {p}x{p} (a, b) activation grid."
                ),
                "file": mlp_file,
                "path": f"widgets/{mlp_file}",
            }
        )

    # 4. Index dashboard linking all widgets for this run
    index_payload = {
        "run_name": config.run_name,
        "p": p,
        "ops": list(config.data.ops),
        "final_epoch": int(final_epoch),
        "widgets": manifest,
    }
    index_html = render_widget_html(
        "index.html",
        title=f"{config.run_name} — Interactive Widgets",
        payload=index_payload,
    )
    (widgets_dir / "index.html").write_text(index_html, encoding="utf-8")

    return manifest
