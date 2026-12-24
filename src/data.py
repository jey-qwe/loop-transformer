"""Synthetic datasets for CPU smoke testing (no file I/O or downloads)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

MOD = 23       # Numbers use token IDs 0..22
EQ_TOKEN = 23  # '=' separator token ID


def gen_mini_mano(
    batch_size: int,
    seq_len: int,
    min_expr_len: int = 1,
    max_expr_len: int = 10,
    device: str | torch.device = "cpu",
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate modular arithmetic (mod 23) sequences packed to [batch, seq_len].

    Each expression has format: [a1, a2, ..., aL, '=', (sum mod 23)],
    with L sampled uniformly from [min_expr_len, max_expr_len].

    Returns:
        input_ids: [batch_size, seq_len]
        targets:   [batch_size, seq_len] (input_ids shifted left by 1)
    """
    needed = seq_len + 1
    rows = []
    for _ in range(batch_size):
        tokens = []
        while len(tokens) < needed:
            expr_len = int(
                torch.randint(min_expr_len, max_expr_len + 1, (1,), generator=generator).item()
            )
            nums = torch.randint(0, MOD, (expr_len,), generator=generator).tolist()
            total = sum(nums) % MOD
            tokens.extend(nums)
            tokens.append(EQ_TOKEN)
            tokens.append(total)
        rows.append(tokens[:needed])

    seq = torch.tensor(rows, dtype=torch.long, device=device)
    input_ids = seq[:, :-1].contiguous()
    targets = seq[:, 1:].contiguous()
    return input_ids, targets


def gen_random_ids(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 8000,
    device: str | torch.device = "cpu",
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """tiny_stories_stub: random token IDs from [0, vocab_size).

    Returns:
        input_ids: [batch_size, seq_len]
        targets:   [batch_size, seq_len] (input_ids shifted left by 1)
    """
    seq = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_len + 1),
        dtype=torch.long,
        generator=generator,
    ).to(device)
    input_ids = seq[:, :-1].contiguous()
    targets = seq[:, 1:].contiguous()
    return input_ids, targets
