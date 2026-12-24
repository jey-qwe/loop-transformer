# Looped Transformer Toy (Ouro Reproduction + Prior Ablation)

Toy-scale reproduction of Ouro (arXiv:2510.25741) with switchable entropy regularization:
- `--prior_mode local`: per-token `KL(p_phi(., x_i) || uniform)` averaged over tokens (Ouro).
- `--prior_mode global`: `KL(mean_batch(mean_seq(p_phi)) || uniform)` (Qualcomm, arXiv:2610.09013).

> **Note on regularization sign:** Maximizing entropy `H(p) = log(T_max) - KL(p || uniform)` means minimizing `L = L_ce - beta * H(p) = L_ce + beta * KL(p || uniform) - beta * log(T_max)`. `src/train.py` uses `L = L_ce + beta * KL(p || uniform)` so the regularizer pulls the exit distribution toward uniform rather than away from it.

## Quickstart (CPU smoke test)

```bash
python src/train.py --smoke
python src/eval_early_exit.py --smoke
```

## Debug Hints

- **Loss is NaN after step 1:** check that the causal mask is applied (`is_causal=True`, not attending to future tokens).
- **`mean_exit_step` is always 1.0:** check that the exit gate receives `h_t` (not `h_0`), and check that `p_phi` sums to `1.0` over `t`.
- **`loss_t` values are identical across `t`:** deep supervision is broken — verify `h_t` actually evolves (the blocks are applied each loop).
- **Loss explodes at `T_max=4`:** try residual scaling: `h_t = h_{t-1} + (1 / sqrt(T_max)) * blocks(h_{t-1})` (`--use_residual_scale`).
- **Fixed `beta = 0.1` collapses training to exit=1 everywhere** (per Qualcomm Appendix B). Use cosine warmup (`--beta_start`, `--beta_end`, `--beta_warmup_steps`).
