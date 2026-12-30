# Looped Transformer — Toy Reproduction + Gate Heterogeneity

Small-scale study of looped (weight-shared) language models, inspired by
[Ouro (arXiv:2510.25741)](https://arxiv.org/abs/2510.25741) and the
critique in [Qualcomm (arXiv:2610.09013)](https://arxiv.org/abs/2610.09013).

**TL;DR:** on L=2 modular arithmetic (mod 23), a 1.6M-param looped
transformer learns the task perfectly **only with ≥2 loops**
(`on_eq` CE: 0.63 → 0.0009), while loop does **not** help on
unpredictable tokens (`off_eq` CE: 2.12 → 2.12). The learned exit gate
is **difficulty-aware** (`on_eq` exit 2.88 vs `off_eq` exit 2.52) but
**suboptimal**: it uses mean 2.67 loops where `static_T=2` achieves the
same loss with 2.0 — consistent with the uniform-entropy-regularization
critique from Qualcomm.

---

## Research question

> On toy scale (1–2M params), does looping help at all — and does the
> learned exit gate allocate more loops to harder tokens, or collapse
> to a homogeneous policy?

## What I built

- **Decoder-only transformer with shared-weight loop** (`src/model.py`):
  - RoPE, SwiGLU, Sandwich RMSNorm
  - `L` unique blocks applied `T_max` times
  - learned exit gate (`sigmoid(Linear(h_t))`, survivability-based `p_φ(t|x)`)
  - optional residual scaling `1/sqrt(T_max)` per loop
- **Training** (`src/train.py`): Stage I with deep supervision, entropy
  regularization toward uniform, cosine beta warmup
- **Eval** (`src/eval_early_exit.py`): 5 exit methods (static, random,
  hidden-diff, logit-entropy, gate_q) + per-position CE (`on_eq` / `off_eq`)
- **Datasets** (`src/data.py`): synthetic `mini-Mano` (mod-23 sums of
  fixed length) + random-token stub

## Results

### Setup
- Model: `d_model=128`, `n_layers=3`, `n_heads=4`, `T_max=4`, ~1.6M params
- Task: L=2 Mano (`[a1, a2, =, total]`), vocab 8000, seq_len 64
- Training: 20k steps, batch 4, AdamW lr=3e-4, grad clip 1.0,
  `init_std=0.1`, `use_residual_scale=True`, beta 0→0.05 (cosine warmup 20 steps)

### Per-loop loss (same checkpoint, L=2 eval)

| Regime | avg_exit_step | val_loss | on_eq CE | off_eq CE |
| --- | ---: | ---: | ---: | ---: |
| `static_T=1` | 1.0 | 1.7478 | 0.6346 | 2.1188 |
| `static_T=2` | 2.0 | 1.5869 | **0.0009** | 2.1156 |
| `static_T=3` | 3.0 | 1.5865 | 0.0008 | 2.1151 |
| `static_T=4` | 4.0 | 1.5864 | 0.0008 | 2.1149 |
| `gate_q(q=0.5)` | 2.668 | 1.5867 | 0.0008 | 2.1154 |

`on_eq` = positions where the model must predict `total` (sum of the two numbers mod 23).
`off_eq` = all other positions (predicting unpredictable numbers).

**Theoretical minimum** for L=2: `0.5 × log(23) = 1.568`. Model reaches 1.5865 — within ~1% of perfect.

### Findings

1. **Loop is critical for arithmetic, not for randomness.**
   `on_eq` CE drops **700×** (0.6346 → 0.0009) when going from 1 to 2 loops.
   `off_eq` CE is unchanged (2.12 → 2.12) — those tokens are unpredictable
   regardless of depth.

2. **Diminishing returns after 2 loops.** T=2 → T=4 gives 0.0009 → 0.0008
   — noise-level improvement. `T_max=2` would suffice for this task.

3. **Gate is difficulty-aware (heterogeneous):**

   | Position type | mean exit step | std |
   | --- | ---: | ---: |
   | `on_eq` (arithmetic) | 2.877 | 0.217 |
   | `off_eq` (random) | 2.519 | 0.029 |

   The gate learned to allocate more compute to arithmetic positions
   (Δ = 0.36 loops). This is the **opposite** of the homogeneous-exit
   failure mode reported for naive entropy reg in Qualcomm (2610.09013).

4. **Gate is suboptimal on the Pareto frontier.** `static_T=2` achieves
   the same loss (1.5869) with mean 2.0 loops. `gate_q(q=0.5)` uses
   mean **2.67** loops for 1.5867 — **33% more compute for the same loss**.
   Ideal policy: exit at 2 on `on_eq`, exit at 1 on `off_eq` → mean ~1.25.
   Uniform entropy reg (β=0.05) prevents gate from collapsing to this
   policy: the uniform prior over T_max=4 has expectation **E[t] = 2.5**,
   so entropy reg physically pulls the gate's mean exit toward ~2.5–2.7
   even when the task is solvable in 2 loops.
  
   ### Finding 5: Global prior (Qualcomm) — heterogeneous but not difficulty-aligned

Global prior enforcement (β=0.5) trains slower than local (converges ~9k vs ~4k
steps) but reaches similar loss (1.589 vs 1.587) with fewer mean loops (2.48
vs 2.61). Gate heterogeneity increases substantially (std 0.947 vs 0.191), but
difficulty alignment *decreases*: on_eq − off_eq gap shrinks from 0.358 to
0.162.

At β=0.05 (Qualcomm's setting), global prior breaks training entirely
(loss 2.35, on_eq not learned) — small models need either higher β or
local per-token prior as exploration.

Interpretation: local per-token entropy reg yields a tight, difficulty-aware
gate (high alignment, low variance). Global prior relaxes per-token constraint,
allowing more spread, but this spread is not correlated with task difficulty
(low alignment, high variance). Neither reaches Pareto-optimal policy
(exit 2 on on_eq, 1 on off_eq, mean ~1.25).

### Finding 6: Pareto sweep of exit strategies (local vs global)

We swept threshold-based exit heuristics (`hidden_diff` over ε ∈ {0.8, 1, 2, 4, 8, 10};
`logit_entropy` over τ ∈ {0.01, 0.05, 0.2, 0.5, 1.5, 3.0}) on both checkpoints and compared
them against static depth and the learned gate. Pareto plot: `pareto_local_global.png`.

**Local prior (β=0.05):**
- `static_T=2` (2.0 loops, val_loss 1.5869) is the Pareto point. No adaptive method beats it
  with fewer loops.
- `gate_q` (2.668, 1.5867) is dominated — 33% more loops for the same loss.
- `hidden_diff` (best: ε=4.0 → 2.660, 1.5867) matches `gate_q`, also dominated.
  At ε=8.0 → 1.504 loops, val_loss 1.7453 with `on_eq` 0.6346 — confirms that exiting before
  2 loops breaks the arithmetic (same `on_eq` as T=1).
- `logit_entropy` (τ≤0.5 → 2.688, 1.5866): low entropy on `on_eq` at t=2 triggers exit, but
  `off_eq` entropy (~3.17) never drops below τ → fallback to t=4. It spends extra loops on
  unpredictable tokens whose loss does not change with depth (off_eq CE ≈ 2.115 at any t),
  so it is equivalent to gate_q and dominated by `static_T=2`.

**Global prior (β=0.5):**
- `gate_q` (2.461, 1.5886) is Pareto-optimal: it beats `static_T=3` (3.0, 1.5951) and
  `static_T=4` (4.0, 1.5942) with fewer loops. This is the regime where the learned gate
  actually pays off — global prior's high-variance gate (std 0.95) lets it exit early on
  some off_eq tokens while keeping `on_eq` near 2 loops.
- `hidden_diff` (ε=4 → 2.246, 1.5980; ε=2 → 3.344, 1.5944) and `logit_entropy`
  (τ=0.05 → 2.914, 1.5931) remain dominated by `gate_q`.
- Absolute best loss is still local `static_T=2` (1.5869 vs global 1.5886).

**Takeaway:** threshold heuristics (`hidden_diff`, `logit_entropy`) do not beat
static_T=2 on this task. The learned gate is suboptimal under local prior (uniform entropy
reg pulls mean exit to 2.5) but becomes Pareto-optimal under global prior — where its
variance is high enough to allocate loops heterogeneously. However, global prior's static
baseline is slightly worse, so local `static_T=2` remains the best absolute point.

## Failure modes found during development

These were real bugs/gotchas, worth knowing for anyone reproducing:

| Symptom | Cause | Fix |
| --- | --- | --- |
| Loss stuck at marginal (3.14 for L=3) | `init_std=0.02` → blocks near-identity (`rel_diff < 0.02` per loop) | `init_std=0.1` |
| Gate collapses to exit=1 (`mean_exit_step=1.002`) | Residual over-accumulation on L=1 | `--use_residual_scale` (`1/sqrt(T_max)` per loop) |
| 50-step smoke identical to 300-step | `if args.smoke: args.train_steps = 50` overrode CLI | `default=None` + only fallback in main |
| Eval loss 6.07 instead of 1.57 | `gen_mini_mano` called without `min_expr_len`/`max_expr_len` → variable length | pass both args explicitly |
| Checkpoint lost after Colab session death | `/content/` is ephemeral | save to Google Drive + periodic save every 2000 steps |

## Honest limitations

- **Toy scale only.** 1.6M params, L=2 Mano, one seed (42). Results may not
  transfer to L=3+ or natural language.
- **L=3 not learned at this scale** (20k steps, loss 2.50 = "predicts `=`
  but not sum"). Needs larger model (`d=256, n=6`) or more steps.
- **One task only.** No TinyStories / FineWeb. Gate behavior on natural
  language is untested.
- **No KV-cache modeling.** `avg_exit_step` measures gate decisions, not
  actual inference speedup. In real batched inference, all tokens still
  pay for `T_max` loops due to attention dependencies (see Qualcomm
  2610.09013).
- **Suboptimal gate.** `gate_q` uses 33% more loops than necessary for the
  same loss — uniform entropy reg does not move gate to Pareto frontier.
- **Random exit is a stub.** `static_T`, `gate_q`, `hidden_diff`, and `logit_entropy` are fully implemented; `random` still returns a placeholder note. 

## What's next

- L=3 with `d_model=256, n_layers=6` (~6M params): does loop still help when task is harder?
- 3 configs × 2 seeds: `12×1` vs `6×2` vs `3×4` on L=2 → full Pareto frontier.
- Token-level adaptive regularization (weight entropy penalty per token by complexity).
- Integrate `pareto_local_global.png` into the Results section.

## Related work

- **Ouro (arXiv:2510.25741)** — looped LM with learned exit gate, entropy
  regularization, deep supervision. Our setup reproduces Stage I only.
- **Qualcomm critique (arXiv:2610.09013)** — shows naive uniform (per-token)
  entropy regularization gives homogeneous exit; proposes **global
  (batch-level) prior enforcement** `KL(mean_i π_i || π^p)` + **Ragged KV
  caching**. Our finding (4) is a small-scale confirmation.
- **nanoGPT** (Karpathy) — base transformer architecture.

## Reproduce

```bash
# CPU smoke test (50 steps)
python src/train.py --smoke --dataset tiny_mano --train_steps 50

# Full L=2 training (20000 steps, ~15 min on T4)
python src/train.py --smoke --dataset tiny_mano \
  --train_steps 20000 --mano_min_len 2 --mano_max_len 2 \
  --log_every 1000 --use_residual_scale --lr 3e-4 \
  --save_ckpt checkpoints/smoke_L2.pt

# Eval
python src/eval_early_exit.py --smoke \
  --ckpt checkpoints/smoke_L2.pt \
  --dataset tiny_mano --mano_min_len 2 --mano_max_len 2
  What's next
--prior_mode global (Qualcomm-style): does global entropy reg make
the gate more aggressive (exit 1 on off_eq, 2 on on_eq)?

Token-level adaptive regularization: weight entropy penalty per token
by complexity.

L=3 with d_model=256, n_layers=6 (~6M params): does loop still help
when task is harder?

3 configs × 2 seeds: 12×1 vs 6×2 vs 3×4 on L=2 → Pareto frontier
of loss vs mean loops.

License
MIT

text

---

## Что проверить перед коммитом

1. **`LICENSE` файл** — если хочешь MIT, создай `LICENSE` в корне (или убери секцию License из README). Можно без неё.
2. **`requirements.txt`** — если ещё нет:
torch>=2.1
numpy>=1.26
matplotlib>=3.7

text
3. **`.gitignore`** — `checkpoints/` можно добавить, если не хочешь пушить 6MB чекпоинтов. Или оставить — они маленькие и полезные (можно reproduce eval без retraining).
4. **Commit + push**:
```powershell
git add README.md requirements.txt
git commit -m "docs: README with L=2 results, heterogeneity, failure modes"
git push
