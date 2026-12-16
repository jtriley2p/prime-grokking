"""Prime field arithmetic dataset and tokenizer for F_p."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from grokking.config import SUPPORTED_OPS, DataConfig


def is_prime(n: int) -> bool:
    """Return True if n is a prime integer."""
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def eval_field_op(a: int, b: int, op: str, p: int) -> int:
    """Evaluate a <op> b in the prime field F_p."""
    if op == "+":
        return (a + b) % p
    if op == "-":
        return (a - b) % p
    if op == "*":
        return (a * b) % p
    if op == "/":
        if b == 0:
            raise ZeroDivisionError("Division by zero in F_p")
        return (a * pow(b, p - 2, p)) % p
    raise ValueError(f"Unsupported op {op!r}; expected one of {SUPPORTED_OPS}")


class PrimeFieldTokenizer:
    """Maps field elements 0..P-1, operator tokens, and '=' to contiguous token IDs.

    Token layout:
      0 .. P-1        : field elements 0 .. P-1
      P .. P+K-1      : active operator tokens in order of `ops`
      P+K             : '=' token
    """

    def __init__(self, p: int, ops: tuple[str, ...] = ("+",)) -> None:
        if not is_prime(p):
            raise ValueError(f"p={p} must be prime for prime field arithmetic F_p")
        if not ops:
            raise ValueError("At least one operation must be specified")
        for op in ops:
            if op not in SUPPORTED_OPS:
                raise ValueError(f"Unsupported op {op!r}; expected subset of {SUPPORTED_OPS}")
        if len(set(ops)) != len(ops):
            raise ValueError(f"Duplicate ops in {ops!r}")

        self.p = p
        self.ops = tuple(ops)
        self.op_to_id: dict[str, int] = {op: p + idx for idx, op in enumerate(self.ops)}
        self.eq_token_id: int = p + len(self.ops)
        self.vocab_size: int = p + len(self.ops) + 1

        self.id_to_token: dict[int, str] = {i: str(i) for i in range(p)}
        for op, tok_id in self.op_to_id.items():
            self.id_to_token[tok_id] = op
        self.id_to_token[self.eq_token_id] = "="

    def encode_example(self, a: int, op: str, b: int) -> list[int]:
        """Encode `a <op> b =` into 4 token IDs."""
        if not (0 <= a < self.p and 0 <= b < self.p):
            raise ValueError(f"Operands ({a}, {b}) must be in [0, {self.p})")
        return [a, self.op_to_id[op], b, self.eq_token_id]

    def decode(self, token_ids: list[int] | torch.Tensor) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        return " ".join(self.id_to_token[int(t)] for t in token_ids)


@dataclass
class PrimeFieldSplit:
    """Train/validation split tensors for prime field arithmetic."""

    tokenizer: PrimeFieldTokenizer
    train_x: torch.Tensor  # (N_train, 4) int64
    train_y: torch.Tensor  # (N_train,) int64
    val_x: torch.Tensor  # (N_val, 4) int64
    val_y: torch.Tensor  # (N_val,) int64

    @property
    def num_train(self) -> int:
        return int(self.train_x.shape[0])

    @property
    def num_val(self) -> int:
        return int(self.val_x.shape[0])

    @property
    def num_total(self) -> int:
        return self.num_train + self.num_val


def build_prime_field_dataset(config: DataConfig) -> PrimeFieldSplit:
    """Build deterministic train/validation splits of all valid `(a <op> b =, c)` pairs."""
    if not (0.0 < config.train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {config.train_frac}")

    tokenizer = PrimeFieldTokenizer(p=config.p, ops=config.ops)

    xs: list[list[int]] = []
    ys: list[int] = []
    p = config.p

    for op in config.ops:
        op_id = tokenizer.op_to_id[op]
        b_start = 1 if op == "/" else 0
        for a in range(p):
            for b in range(b_start, p):
                c = eval_field_op(a, b, op, p)
                xs.append([a, op_id, b, tokenizer.eq_token_id])
                ys.append(c)

    all_x = torch.tensor(xs, dtype=torch.long)
    all_y = torch.tensor(ys, dtype=torch.long)

    gen = torch.Generator().manual_seed(config.seed)
    perm = torch.randperm(all_x.shape[0], generator=gen)

    n_train = int(round(all_x.shape[0] * config.train_frac))
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    return PrimeFieldSplit(
        tokenizer=tokenizer,
        train_x=all_x[train_idx],
        train_y=all_y[train_idx],
        val_x=all_x[val_idx],
        val_y=all_y[val_idx],
    )
