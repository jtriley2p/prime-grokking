"""Configuration dataclasses for prime field grokking experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


OpName = Literal["+", "-", "*", "/"]
SUPPORTED_OPS: tuple[OpName, ...] = ("+", "-", "*", "/")


@dataclass
class DataConfig:
    """Configuration for the prime field arithmetic dataset."""

    p: int = 137
    ops: tuple[str, ...] = ("+",)
    train_frac: float = 0.35
    seed: int = 42


@dataclass
class ModelConfig:
    """Configuration for the GPT-2 style 1-layer transformer (LayerNorm removed by default)."""

    vocab_size: int = 139  # P + len(ops) + 1 ('=')
    seq_len: int = 4  # [a, <op>, b, =]
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    n_layers: int = 1
    use_layernorm: bool = False
    activation: Literal["relu", "gelu"] = "relu"
    attn_bias: bool = False
    mlp_bias: bool = True
    unembed_bias: bool = False
    tie_embeddings: bool = False
    init_std: float = 0.0884  # ~1 / sqrt(128), classic Nanda et al. scale for clean grokking

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class TrainConfig:
    """Configuration for AdamW training and embedding snapshotting."""

    epochs: int = 750
    batch_size: int | None = 512  # None -> full batch
    lr: float = 1e-3
    weight_decay: float = 1.0
    betas: tuple[float, float] = (0.9, 0.98)
    seed: int = 42
    device: str = "auto"
    dtype: Literal["float32", "float64"] = "float32"
    eval_every: int = 5
    snapshot_every: int = 5
    mlp_snapshot_every: int | None = None
    checkpoint_every: int = 250
    num_threads: int | None = None


@dataclass
class ExperimentConfig:
    """Top-level experiment bundle saved alongside every run."""

    run_name: str = "add_p137"
    output_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        data_raw = dict(raw["data"])
        data_raw["ops"] = tuple(data_raw["ops"])
        train_raw = dict(raw["train"])
        train_raw["betas"] = tuple(train_raw["betas"])
        return cls(
            run_name=raw["run_name"],
            output_dir=raw["output_dir"],
            data=DataConfig(**data_raw),
            model=ModelConfig(**raw["model"]),
            train=TrainConfig(**train_raw),
        )
