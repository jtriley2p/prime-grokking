"""Unit tests for prime field dataset, tokenizer, and GrokkingTransformer."""

from __future__ import annotations

import torch
import torch.nn as nn

from grokking.config import DataConfig, ModelConfig
from grokking.dataset import PrimeFieldTokenizer, build_prime_field_dataset, eval_field_op, is_prime
from grokking.model import GrokkingTransformer


def test_prime_field_arithmetic() -> None:
    p = 137
    assert is_prime(p)
    assert not is_prime(135)

    for a in (0, 1, 17, 136):
        for b in (1, 2, 42, 136):
            assert eval_field_op(a, b, "+", p) == (a + b) % p
            assert eval_field_op(a, b, "-", p) == (a - b) % p
            assert eval_field_op(a, b, "*", p) == (a * b) % p
            q = eval_field_op(a, b, "/", p)
            assert (q * b) % p == a


def test_dataset_splits_and_multi_op() -> None:
    split_add = build_prime_field_dataset(DataConfig(p=137, ops=("+",), train_frac=0.35, seed=42))
    assert split_add.num_total == 137 * 137
    assert split_add.tokenizer.vocab_size == 139
    assert split_add.train_x.shape[1] == 4

    # Ensure zero overlap between train and val
    train_set = {tuple(row.tolist()) for row in split_add.train_x}
    val_set = {tuple(row.tolist()) for row in split_add.val_x}
    assert len(train_set & val_set) == 0

    # All four field operations work seamlessly
    split_all = build_prime_field_dataset(
        DataConfig(p=13, ops=("+", "-", "*", "/"), train_frac=0.5, seed=0)
    )
    assert split_all.num_total == 3 * (13 * 13) + 13 * 12
    assert split_all.tokenizer.vocab_size == 13 + 4 + 1


def test_model_architecture_and_cache() -> None:
    tok = PrimeFieldTokenizer(p=137, ops=("+",))
    cfg = ModelConfig(vocab_size=tok.vocab_size)
    model = GrokkingTransformer(cfg)

    assert len(model.blocks) == 1
    assert cfg.d_model == 128
    assert cfg.n_heads == 4
    assert cfg.d_mlp == 512
    assert isinstance(model.blocks[0].ln1, nn.Identity)
    assert isinstance(model.blocks[0].ln2, nn.Identity)
    assert isinstance(model.ln_f, nn.Identity)
    assert isinstance(model.blocks[0].mlp.act, nn.ReLU)

    x = torch.tensor([[5, tok.op_to_id["+"], 135, tok.eq_token_id]], dtype=torch.long)
    logits_full = model(x, last_token_only=False)
    logits_last, cache = model.forward_with_cache(x, last_token_only=True)

    assert logits_full.shape == (1, 4, 139)
    assert logits_last.shape == (1, 139)
    assert torch.allclose(logits_full[:, -1, :], logits_last, atol=1e-6)

    # Attention pattern is causal and rows sum to 1 (softmax active)
    pattern = cache["blocks.0.attn.pattern"]
    assert pattern.shape == (1, 4, 4, 4)
    assert torch.allclose(pattern.sum(dim=-1), torch.ones(1, 4, 4), atol=1e-6)
    upper_tri = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert torch.all(pattern[0, :, upper_tri] == 0)
