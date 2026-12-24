"""Toy-scale reproduction of Ouro looped transformer with exit gate ablation."""

from .data import EQ_TOKEN, MOD, gen_mini_mano, gen_random_ids
from .model import LoopedGPT, LoopedGPTConfig

__all__ = [
    "EQ_TOKEN",
    "MOD",
    "LoopedGPT",
    "LoopedGPTConfig",
    "gen_mini_mano",
    "gen_random_ids",
]
