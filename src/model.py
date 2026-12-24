"""Decoder-only weight-shared looped transformer (Ouro-style, arXiv:2510.25741).

Debug hints:
- If loss is NaN after step 1: check causal mask is applied (not attending to future).
- If mean_exit_step is always 1.0: check gate receives h_t (not h_0) and that
  p_phi sums to 1 over t.
- If loss_t values are identical across t: deep supervision is broken — verify
  h_t actually evolves (block applied each loop).
- If loss explodes at T_max=4: try residual scaling:
    h_t = h_{t-1} + (1 / sqrt(T_max)) * blocks(h_{t-1})
  (configurable via LoopedGPTConfig.use_residual_scale).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoopedGPTConfig:
    vocab_size: int = 8000
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    t_max: int = 4
    max_seq_len: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    ffn_multiple_of: int = 32
    tie_weights: bool = True
    use_residual_scale: bool = False  # if True, scale each loop delta by 1/sqrt(T_max)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        norm = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * norm).to(x.dtype) * self.weight


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # [S, head_dim / 2]
    cos = torch.cos(angles).to(dtype)
    sin = torch.sin(angles).to(dtype)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to tensor x of shape [B, H, S, D]."""
    seq_len = x.size(2)
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # [1, 1, S, D/2]
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Strict causal masking prevents attending to future tokens.
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.wo(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        hidden = int(cfg.d_model * 8 / 3)
        mult = cfg.ffn_multiple_of
        hidden = ((hidden + mult - 1) // mult) * mult
        self.w_gate = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class DecoderBlock(nn.Module):
    """Transformer block with Sandwich RMSNorm.

    RMSNorm is applied before attention AND after attention residual add;
    RMSNorm is applied before FFN AND after FFN residual add.
    """

    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        self.attn_pre_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.attn_post_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        self.ffn_pre_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)
        self.ffn_post_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.attn_post_norm(x + self.attn(self.attn_pre_norm(x), cos, sin))
        x = self.ffn_post_norm(x + self.ffn(self.ffn_pre_norm(x)))
        return x


class ExitGate(nn.Module):
    """Per-token survival-based early-exit gate across loops t = 1..T_max."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, 1)

    def forward(self, hidden_states: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute lambda_t and exit distribution p_phi(t | x).

        Args:
            hidden_states: list of T_max tensors [h_1, ..., h_{T_max}],
                each of shape [B, S, D] (post-loop states, before lm_head).

        Returns:
            lambdas: [B, S, T_max], per-step raw exit probabilities sigmoid(Linear(h_t))
            p_phi:   [B, S, T_max], normalized exit probabilities summing to 1 over T_max
        """
        t_max = len(hidden_states)
        bsz, seq_len, _ = hidden_states[0].shape
        device = hidden_states[0].device
        dtype = hidden_states[0].dtype

        lambdas_list: List[torch.Tensor] = []
        p_list: List[torch.Tensor] = []
        survival = torch.ones((bsz, seq_len), device=device, dtype=dtype)  # S_0 = 1.0

        for idx, h_t in enumerate(hidden_states):
            lam_t = torch.sigmoid(self.proj(h_t).squeeze(-1))  # [B, S]
            lambdas_list.append(lam_t)
            if idx < t_max - 1:
                p_t = survival * lam_t
                survival = survival * (1.0 - lam_t)
            else:
                # Force exit on final loop step so sum_t p_phi(t | x) == 1.0
                p_t = survival
            p_list.append(p_t)

        lambdas = torch.stack(lambdas_list, dim=-1)  # [B, S, T_max]
        p_phi = torch.stack(p_list, dim=-1)          # [B, S, T_max]
        return lambdas, p_phi


class LoopedGPT(nn.Module):
    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.exit_gate = ExitGate(cfg.d_model)

        head_dim = cfg.d_model // cfg.n_heads
        cos, sin = build_rope_cache(cfg.max_seq_len, head_dim, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.rope_cos.size(0):
            head_dim = self.cfg.d_model // self.cfg.n_heads
            cos, sin = build_rope_cache(seq_len, head_dim, theta=self.cfg.rope_theta, device=device, dtype=dtype)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        return self.rope_cos[:seq_len].to(device=device, dtype=dtype), self.rope_sin[:seq_len].to(device=device, dtype=dtype)

    def _run_loop(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h_in = h
        for block in self.blocks:
            h = block(h, cos, sin)
        if self.cfg.use_residual_scale:
            scale = 1.0 / math.sqrt(self.cfg.t_max)
            h = h_in + scale * (h - h_in)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        return_hidden: bool = False,
        return_logits: bool = True,
    ) -> Dict[str, object]:
        """Run all T_max loops and return per-loop logits, lambdas, and p_phi."""
        _, seq_len = input_ids.shape
        h_0 = self.tok_emb(input_ids)  # [B, S, D]
        cos, sin = self._get_rope(seq_len, h_0.device, h_0.dtype)

        loop_hiddens: List[torch.Tensor] = []
        loop_logits: List[torch.Tensor] = []
        h = h_0
        for _ in range(self.cfg.t_max):
            h = self._run_loop(h, cos, sin)
            loop_hiddens.append(h)  # h_t (post-loop hidden state, before lm_head)
            if return_logits:
                loop_logits.append(self.lm_head(self.final_norm(h)))

        lambdas, p_phi = self.exit_gate(loop_hiddens)

        out: Dict[str, object] = {
            "lambdas": lambdas,  # [B, S, T_max]
            "p_phi": p_phi,      # [B, S, T_max]
        }
        if return_logits:
            out["logits"] = loop_logits  # list of T_max tensors [B, S, V]
        if return_hidden:
            out["hidden_states"] = [h_0] + loop_hiddens  # [h_0, h_1, ..., h_{T_max}]
        return out

    def forward_static(self, input_ids: torch.Tensor, num_loops: int) -> torch.Tensor:
        """Run a fixed number of loops (1..T_max) and return final logits [B, S, V]."""
        assert 1 <= num_loops <= self.cfg.t_max, f"num_loops must be in [1, {self.cfg.t_max}]"
        _, seq_len = input_ids.shape
        h = self.tok_emb(input_ids)
        cos, sin = self._get_rope(seq_len, h.device, h.dtype)
        for _ in range(num_loops):
            h = self._run_loop(h, cos, sin)
        return self.lm_head(self.final_norm(h))
