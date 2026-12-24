# SMOKE_TEST.md

CPU smoke test results for LoopedGPT (Ouro-style Stage I reproduction with cosine beta warmup and switchable `prior_mode`).

## Environment
- Python: `3.14.2` (`C:\Users\guyla\AppData\Local\Python\bin\python.exe`)
- PyTorch: `2.10.0+cpu`
- Device: `cpu`

## Training Output (`python src/train.py --smoke`)

```text
LoopedGPT Stage I | device=cpu | params=1,627,905
config: d_model=128 n_layers=3 n_heads=4 T_max=4 vocab=8000 batch=4 seq_len=64 steps=50 lr=0.001 wd=0.0
reg: prior_mode=local beta=0.0->0.05 (cosine warmup 20 steps) | dataset=mixed
data shapes: tiny_mano=((4, 64), (4, 64)) tiny_stories_stub=((4, 64), (4, 64))
----------------------------------------------------------------------------------------------------
step   1/50 | loss=8.9738 (ce=8.9738 kl=0.1839 beta=0.0000) | loss_t=1:8.9733 loss_t=2:8.9739 loss_t=3:8.9745 loss_t=4:8.9752 | mean_lambda=[0.502, 0.504, 0.505, 0.506] | mean_exit_step=1.873 | 444.5ms
step  10/50 | loss=8.0358 (ce=8.0302 kl=0.2677 beta=0.0211) | loss_t=1:8.0289 loss_t=2:8.0294 loss_t=3:8.0315 loss_t=4:8.0327 | mean_lambda=[0.494, 0.494, 0.493, 0.491] | mean_exit_step=1.977 | 413.1ms
step  20/50 | loss=7.3450 (ce=7.3419 kl=0.0622 beta=0.0497) | loss_t=1:7.3392 loss_t=2:7.3429 loss_t=3:7.3440 loss_t=4:7.3441 | mean_lambda=[0.386, 0.368, 0.364, 0.363] | mean_exit_step=2.249 | 258.6ms
step  30/50 | loss=6.7109 (ce=6.7081 kl=0.0571 beta=0.0500) | loss_t=1:6.7079 loss_t=2:6.7078 loss_t=3:6.7081 loss_t=4:6.7082 | mean_lambda=[0.369, 0.361, 0.362, 0.363] | mean_exit_step=2.295 | 268.7ms
step  40/50 | loss=6.3885 (ce=6.3862 kl=0.0472 beta=0.0500) | loss_t=1:6.3878 loss_t=2:6.3855 loss_t=3:6.3853 loss_t=4:6.3851 | mean_lambda=[0.357, 0.353, 0.355, 0.355] | mean_exit_step=2.327 | 283.9ms
step  50/50 | loss=6.2654 (ce=6.2624 kl=0.0606 beta=0.0500) | loss_t=1:6.2656 loss_t=2:6.2610 loss_t=3:6.2600 loss_t=4:6.2598 | mean_lambda=[0.387, 0.391, 0.393, 0.393] | mean_exit_step=2.214 | 271.8ms
----------------------------------------------------------------------------------------------------
summary: start_loss=8.9738 end_loss=6.2654 decreased=True | avg_step_time=0.286s max_step_time=0.484s | nan_detected=False
saved checkpoint: checkpoints/smoke.pt
```

## Evaluation Output (`python src/eval_early_exit.py --smoke`)

```text
LoopedGPT early-exit eval | device=cpu | loaded checkpoint checkpoints/smoke.pt
eval batch: dataset=mixed input_ids=(4, 64) targets=(4, 64)
------------------------------------------------------------------------
static_T=1       | avg_exit_step=1.000 | val_loss=6.1737
static_T=2       | avg_exit_step=2.000 | val_loss=6.1698
static_T=3       | avg_exit_step=3.000 | val_loss=6.1693
static_T=4       | avg_exit_step=4.000 | val_loss=6.1692
random           | avg_exit_step=2.500 | note=stub
hidden_diff      | avg_exit_step=0.000 | note=stub
logit_entropy    | avg_exit_step=0.000 | note=stub
gate_q(q=0.5)    | avg_exit_step=2.000 | val_loss=6.1698
```

## Timing & Acceptance Checks
- **Time per step:** avg `0.286s`, max `0.484s` (target `< 1.0s` — PASS)
- **No NaN:** `nan_detected=False` — verified finite loss, gradients, `lambdas`, `p_phi`, and `sum_t p_phi == 1` within `1e-4` on all 50 steps (PASS)
- **Loss decrease:** `8.9738` -> `6.2654` (`decreased=True` — PASS)
- **Deep supervision:** `loss_t=1..4` logged separately and diverge across loop steps (by step 50: `6.2656 -> 6.2610 -> 6.2600 -> 6.2598`) (PASS)
- **Exit gate:** `mean_exit_step` evolves cleanly (`1.873 -> 2.327 -> 2.214`), does not collapse to `1.0` (PASS)
- **Note on regularization sign:** `src/train.py` minimizes `L = L_ce + beta * KL(p || uniform)` (mathematically equivalent to `L_ce - beta * H(p)` up to constant `beta * log(T_max)`), pulling the exit distribution toward uniform.
