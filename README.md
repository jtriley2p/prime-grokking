<img src="assets/icon.svg" width="64" height="64" alt="">

# grokking-analysis

Mechanistic interpretability workbench for studying **grokking** on prime field arithmetic ($\mathbb{F}_P$, default $P=137$) with a 1-layer LayerNorm-free GPT-2 style Transformer in PyTorch (`uv`).

## Architecture (`GrokkingTransformer`)

- **Input**: 4-token sequence `[a, <op>, b, =]` with target `c = (a <op> b) mod P` predicted at the `=` position.
- **Embeddings**: Learned token embeddings `W_E` (`vocab_size × 128`) and learned positional embeddings `W_pos` (`4 × 128`).
- **Single block**: 4-head causal self-attention (`d_head = 32`, softmax attention, explicit `W_Q`, `W_K`, `W_V`, `W_O`) + 1-pass ReLU MLP (`128 → 512 → 128`), **LayerNorm removed** (Nanda et al. 2023 setup).
- **Unembedding**: Untied `W_U` (`128 → vocab_size`, no bias).
- **Caching**: `model.forward_with_cache(tokens)` returns all intermediate activations (`embed`, `pos_embed`, `resid_pre`, `attn.scores`, `attn.pattern`, `resid_mid`, `mlp.pre`, `mlp.post`, `resid_post`, `logits`).

## Setup

Default environment installs CPU PyTorch:

```bash
uv sync
```

On a CUDA machine, switch to the `cuda` dependency group:

```bash
uv sync --no-default-groups --group cuda --group dev
```

## Usage

### Train on $\mathbb{F}_{137}$ addition (with `W_E` snapshotting)

```bash
uv run grok-train --run-name add_p137 --p 137 --ops + --epochs 750 --snapshot-every 5
```

Future multi-operation experiments are supported directly via `--ops`:

```bash
uv run grok-train --run-name all_ops_p137 --p 137 --ops + - '*' / --epochs 1500
```

Set `--batch-size 0` for full-batch training or `--dtype float64` to eliminate float32 slingshot oscillations.

### Run Fourier analysis & fixed-projection ring animations

```bash
uv run grok-analyze runs/add_p137
```

Outputs under `runs/<run_name>/analysis/`:
- `summary.json` & `fourier_spectrum.npz`: DFT spectrum of final `W_E[:P]`, top key frequencies, fixed PCA & Fourier projection bases, and full projected trajectories.
- `training_curves.png`: Train/val loss, accuracy, and weight/embedding L2 norms.
- `fourier_spectrum.png`: Final power spectrum + sparsification of key frequencies over epochs.
- `final_embedding_rings.png`: Top-2 PCA and top-3 dominant Fourier frequency rings.
- `snapshot_storyboard.png`: 6-stage convergence storyboard from epoch 0 through memorization and grokking to final cleanup.
- `ring_animation_pca.gif`, `ring_animation_fourier.gif`, `ring_animation_combined.gif`: Epoch-by-epoch animations projecting every snapshot onto the fixed final embedding projections.
- `attention_convergence.png` & `attention_animation.gif`: Separated-head attention heatmaps (`=` query → `[a, op, b, =]`) and per-head token attention + Fourier selectivity trajectories across epochs.
- `mlp_convergence.png` & `mlp_animation.gif`: All-512-neuron color-only heatmaps over epochs paired with featured neurons' 2D `(a, b)` activation grids.
- `widgets/`: Self-contained interactive HTML widgets (`index.html`, `embedding_convergence_2d.html`, `embedding_rings_3d.html`, `attention_heads.html`, `mlp_neurons.html`) with inlined JSON data that open standalone offline or inline in T3 Code. Rebuild only widgets quickly with `uv run grok-analyze runs/add_p137 --widgets-only`.

## Tests

```bash
uv run pytest
```
