"""GPT-2 style 1-layer Transformer designed for mechanistic interpretability on grokking."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from grokking.config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with explicit Q, K, V, O projections."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.W_Q = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.W_K = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.W_V = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.W_O = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)

        mask = torch.tril(torch.ones(config.seq_len, config.seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        B, T, D = x.shape

        q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, T, d_h)
        k = self.W_K(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.W_V(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, T, T)
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        pattern = F.softmax(scores, dim=-1)

        z = torch.matmul(pattern, v)  # (B, H, T, d_h)
        z_merged = z.transpose(1, 2).contiguous().view(B, T, D)
        out = self.W_O(z_merged)

        if cache is not None:
            prefix = f"blocks.{layer_idx}.attn"
            cache[f"{prefix}.q"] = q.detach()
            cache[f"{prefix}.k"] = k.detach()
            cache[f"{prefix}.v"] = v.detach()
            cache[f"{prefix}.scores"] = scores.detach()
            cache[f"{prefix}.pattern"] = pattern.detach()
            cache[f"{prefix}.z"] = z.detach()
            cache[f"{prefix}.out"] = out.detach()

        return out


class MLP(nn.Module):
    """Feed-forward block: d_model -> d_mlp -> activation -> d_model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.W_in = nn.Linear(config.d_model, config.d_mlp, bias=config.mlp_bias)
        self.W_out = nn.Linear(config.d_mlp, config.d_model, bias=config.mlp_bias)
        if config.activation == "relu":
            self.act = nn.ReLU()
        elif config.activation == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {config.activation!r}")

    def forward(
        self,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        pre = self.W_in(x)
        post = self.act(pre)
        out = self.W_out(post)

        if cache is not None:
            prefix = f"blocks.{layer_idx}.mlp"
            cache[f"{prefix}.pre"] = pre.detach()
            cache[f"{prefix}.post"] = post.detach()
            cache[f"{prefix}.out"] = out.detach()

        return out


class TransformerBlock(nn.Module):
    """Single GPT-2 style transformer block (LayerNorm removed when use_layernorm=False)."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ln1: nn.Module = (
            nn.LayerNorm(config.d_model) if config.use_layernorm else nn.Identity()
        )
        self.attn = CausalSelfAttention(config)
        self.ln2: nn.Module = (
            nn.LayerNorm(config.d_model) if config.use_layernorm else nn.Identity()
        )
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if cache is not None:
            cache[f"blocks.{self.layer_idx}.resid_pre"] = x.detach()

        attn_out = self.attn(self.ln1(x), cache=cache, layer_idx=self.layer_idx)
        x = x + attn_out

        if cache is not None:
            cache[f"blocks.{self.layer_idx}.resid_mid"] = x.detach()

        mlp_out = self.mlp(self.ln2(x), cache=cache, layer_idx=self.layer_idx)
        x = x + mlp_out

        if cache is not None:
            cache[f"blocks.{self.layer_idx}.resid_post"] = x.detach()

        return x


class GrokkingTransformer(nn.Module):
    """GPT-2 style Transformer for prime field arithmetic grokking studies.

    Default architecture:
      - Learned token embeddings W_E (vocab_size x 128)
      - Learned positional embeddings W_pos (4 x 128)
      - 1 layer: 4-head causal self-attention (d_head=32) + ReLU MLP (d_mlp=512)
      - No LayerNorm
      - Untied unembedding W_U (128 -> vocab_size, no bias)
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.W_E = nn.Embedding(config.vocab_size, config.d_model)
        self.W_pos = nn.Embedding(config.seq_len, config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.ln_f: nn.Module = (
            nn.LayerNorm(config.d_model) if config.use_layernorm else nn.Identity()
        )
        self.W_U = nn.Linear(config.d_model, config.vocab_size, bias=config.unembed_bias)

        self._init_weights(config.init_std)
        if config.tie_embeddings:
            self.W_U.weight = self.W_E.weight

    def _init_weights(self, std: float) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        last_token_only: bool = False,
        cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, T = tokens.shape
        if T > self.config.seq_len:
            raise ValueError(f"Sequence length {T} exceeds configured seq_len {self.config.seq_len}")

        positions = torch.arange(T, device=tokens.device)
        tok_emb = self.W_E(tokens)  # (B, T, D)
        pos_emb = self.W_pos(positions).unsqueeze(0)  # (1, T, D)
        x = tok_emb + pos_emb

        if cache is not None:
            cache["embed"] = tok_emb.detach()
            cache["pos_embed"] = pos_emb.detach()

        for block in self.blocks:
            x = block(x, cache=cache)

        x = self.ln_f(x)
        if last_token_only:
            logits = self.W_U(x[:, -1, :])  # (B, V)
        else:
            logits = self.W_U(x)  # (B, T, V)

        if cache is not None:
            cache["logits"] = logits.detach()
        return logits

    def forward_with_cache(
        self, tokens: torch.Tensor, *, last_token_only: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass returning both logits and a dict of all intermediate activations."""
        cache: dict[str, torch.Tensor] = {}
        logits = self.forward(tokens, last_token_only=last_token_only, cache=cache)
        return logits, cache

    def field_embeddings(self, p: int) -> torch.Tensor:
        """Return detached (P, d_model) embedding matrix for field elements 0..P-1."""
        return self.W_E.weight[:p].detach().clone()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
