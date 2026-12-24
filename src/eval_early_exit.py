"""Early-exit evaluation across 5 exit methods (static and gate_q implemented; others stubbed)."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import torch
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import EQ_TOKEN, gen_mini_mano, gen_random_ids
from src.model import LoopedGPT, LoopedGPTConfig


def _eq_split(loss_tok: torch.Tensor, input_ids: torch.Tensor):
    """Split per-token CE into mean over '=' positions (target=total) and the rest."""
    eq_mask = input_ids == EQ_TOKEN
    n_eq = eq_mask.sum().clamp_min(1)
    n_off = (~eq_mask).sum().clamp_min(1)
    loss_on_eq = (loss_tok * eq_mask.float()).sum() / n_eq
    loss_off_eq = (loss_tok * (~eq_mask).float()).sum() / n_off
    return loss_on_eq, loss_off_eq


@torch.no_grad()
def eval_static(
    model: LoopedGPT,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    bsz, seq_len = targets.shape
    for t in range(1, model.cfg.t_max + 1):
        logits = model.forward_static(input_ids, num_loops=t)
        loss_tok = F.cross_entropy(
            logits.reshape(bsz * seq_len, -1),
            targets.reshape(bsz * seq_len),
            reduction="none",
        ).view(bsz, seq_len)
        loss = loss_tok.mean()
        loss_on_eq, loss_off_eq = _eq_split(loss_tok, input_ids)
        results.append(
            {
                "method": f"static_T={t}",
                "avg_exit_step": float(t),
                "val_loss": float(loss.item()),
                "loss_on_eq": float(loss_on_eq.item()),
                "loss_off_eq": float(loss_off_eq.item()),
            }
        )
    return results


def eval_random_stub(expected_t: float = 2.5) -> Dict[str, object]:
    """Stub: sample per-token exit t with expected mean T=2.5."""
    return {"method": "random", "avg_exit_step": float(expected_t), "note": "stub"}


def eval_hidden_diff_stub(epsilon: float = 1e-2) -> Dict[str, object]:
    """Stub: exit at first t where ||h_t - h_{t-1}||_2 < epsilon."""
    return {"method": "hidden_diff", "avg_exit_step": 0.0, "note": "stub"}


def eval_logit_entropy_stub(tau: float = 1.0) -> Dict[str, object]:
    """Stub: exit at first t where H(softmax(lm_head(h_t))) < tau (expensive per-loop lm_head)."""
    return {"method": "logit_entropy", "avg_exit_step": 0.0, "note": "stub"}


@torch.no_grad()
def eval_gate_q(
    model: LoopedGPT,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    q: float = 0.5,
) -> Dict[str, object]:
    """Compute CDF(n | x) from p_phi and exit at first n where CDF(n) >= q."""
    out = model(input_ids, return_logits=True)
    logits_list: List[torch.Tensor] = out["logits"]  # type: ignore[assignment]
    p_phi: torch.Tensor = out["p_phi"]                # type: ignore[assignment]

    bsz, seq_len = targets.shape
    t_max = p_phi.size(-1)
    cdf = torch.cumsum(p_phi, dim=-1)  # [B, S, T_max]

    reached = cdf >= q
    has_reached = reached.any(dim=-1)
    first_idx = torch.argmax(reached.to(torch.int64), dim=-1)  # 0-indexed
    exit_idx = torch.where(has_reached, first_idx, torch.full_like(first_idx, t_max - 1))
    fallback_frac = float((~has_reached).float().mean().item())

    per_step_ce = torch.stack(
        [
            F.cross_entropy(
                logits_t.reshape(bsz * seq_len, -1),
                targets.reshape(bsz * seq_len),
                reduction="none",
            ).view(bsz, seq_len)
            for logits_t in logits_list
        ],
        dim=-1,
    )  # [B, S, T_max]
    chosen_loss = per_step_ce.gather(dim=-1, index=exit_idx.unsqueeze(-1)).squeeze(-1)
    avg_exit_step = (exit_idx.float() + 1.0).mean().item()
    loss_on_eq, loss_off_eq = _eq_split(chosen_loss, input_ids)

    return {
        "method": f"gate_q(q={q})",
        "avg_exit_step": float(avg_exit_step),
        "val_loss": float(chosen_loss.mean().item()),
        "loss_on_eq": float(loss_on_eq.item()),
        "loss_off_eq": float(loss_off_eq.item()),
        "fallback_frac": round(fallback_frac, 4),
    }


def plot_pareto_stub(*args, **kwargs) -> None:
    raise NotImplementedError("Pareto plotting is stubbed out for later work.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate early-exit methods for LoopedGPT")
    p.add_argument("--smoke", action="store_true", help="Run smoke evaluation on CPU")
    p.add_argument("--ckpt", type=str, default="checkpoints/smoke.pt")
    p.add_argument("--gate_q", type=float, default=0.5)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--mano_min_len", type=int, default=1)
    p.add_argument("--mano_max_len", type=int, default=10)
    p.add_argument(
        "--dataset",
        type=str,
        default="mixed",
        choices=["tiny_mano", "tiny_stories_stub", "mixed"],
    )
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    input_ids, targets = gen_mini_mano(
    args.batch_size, args.seq_len,
    min_expr_len=args.mano_min_len,
    max_expr_len=args.mano_max_len,
    device=device, generator=gen,
)

    if args.ckpt and os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
        cfg = LoopedGPTConfig(**ckpt["config"])
        model = LoopedGPT(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        source = f"loaded checkpoint {args.ckpt}"
    else:
        cfg = LoopedGPTConfig()
        model = LoopedGPT(cfg).to(device)
        source = "freshly initialized model (no checkpoint found)"

    model.eval()

    if args.dataset == "tiny_mano":
        input_ids, targets = gen_mini_mano(args.batch_size, args.seq_len, device=device, generator=gen)
    elif args.dataset == "tiny_stories_stub":
        input_ids, targets = gen_random_ids(args.batch_size, args.seq_len, vocab_size=cfg.vocab_size, device=device, generator=gen)
    else:
        n_mano = max(1, args.batch_size // 2)
        n_rand = args.batch_size - n_mano
        x1, y1 = gen_mini_mano(n_mano, args.seq_len, device=device, generator=gen)
        if n_rand > 0:
            x2, y2 = gen_random_ids(n_rand, args.seq_len, vocab_size=cfg.vocab_size, device=device, generator=gen)
            input_ids = torch.cat([x1, x2], dim=0)
            targets = torch.cat([y1, y2], dim=0)
        else:
            input_ids, targets = x1, y1

    print(f"LoopedGPT early-exit eval | device={device} | {source}")
    print(f"eval batch: dataset={args.dataset} input_ids={tuple(input_ids.shape)} targets={tuple(targets.shape)}")
    print("-" * 100)

    all_results: List[Dict[str, object]] = []
    all_results.extend(eval_static(model, input_ids, targets))
    all_results.append(eval_random_stub(expected_t=2.5))
    all_results.append(eval_hidden_diff_stub())
    all_results.append(eval_logit_entropy_stub())
    all_results.append(eval_gate_q(model, input_ids, targets, q=args.gate_q))

    for row in all_results:
        method = str(row["method"])
        avg_exit = float(row["avg_exit_step"])
        if "val_loss" in row:
            on_eq = row.get("loss_on_eq")
            off_eq = row.get("loss_off_eq")
            extra = ""
            if on_eq is not None:
                extra += f" | on_eq={float(on_eq):.4f}"
            if off_eq is not None:
                extra += f" | off_eq={float(off_eq):.4f}"
            if "fallback_frac" in row:
                extra += f" | fallback={row['fallback_frac']}"
            print(f"{method:16s} | avg_exit_step={avg_exit:.3f} | val_loss={float(row['val_loss']):.4f}{extra}")
        else:
            print(f"{method:16s} | avg_exit_step={avg_exit:.3f} | note={row.get('note', 'stub')}")


if __name__ == "__main__":
    main()