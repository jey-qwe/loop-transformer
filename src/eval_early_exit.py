"""Early-exit evaluation across 5 exit methods (static, gate_q, hidden_diff, logit_entropy implemented; random stubbed)."""

from __future__ import annotations

import argparse
import json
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
def eval_hidden_diff_sweep(
    model: LoopedGPT,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    epsilons: List[float],
) -> List[Dict[str, object]]:
    """Sweep hidden-state diff thresholds: exit at first t where ||h_t - h_{t-1}||_2 < eps."""
    out = model(input_ids, return_logits=True, return_hidden=True)
    logits_list: List[torch.Tensor] = out["logits"]          # type: ignore[assignment]
    hidden_states: List[torch.Tensor] = out["hidden_states"]  # type: ignore[assignment]

    bsz, seq_len = targets.shape
    t_max = len(logits_list)

    norms = torch.stack(
        [
            torch.linalg.vector_norm(hidden_states[t] - hidden_states[t - 1], ord=2, dim=-1)
            for t in range(1, t_max + 1)
        ],
        dim=-1,
    )  # [B, S, T_max]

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

    results: List[Dict[str, object]] = []
    for eps in epsilons:
        below = norms < eps
        has_below = below.any(dim=-1)
        first_idx = torch.argmax(below.to(torch.int64), dim=-1)
        exit_idx = torch.where(has_below, first_idx, torch.full_like(first_idx, t_max - 1))
        chosen_loss = per_step_ce.gather(-1, exit_idx.unsqueeze(-1)).squeeze(-1)
        avg_exit_step = (exit_idx.float() + 1.0).mean().item()
        loss_on_eq, loss_off_eq = _eq_split(chosen_loss, input_ids)
        results.append(
            {
                "method": f"hidden_diff(eps={eps:.0e})",
                "threshold": float(eps),
                "avg_exit_step": float(avg_exit_step),
                "val_loss": float(chosen_loss.mean().item()),
                "loss_on_eq": float(loss_on_eq.item()),
                "loss_off_eq": float(loss_off_eq.item()),
                "fallback_frac": float((~has_below).float().mean().item()),
            }
        )
    return results


@torch.no_grad()
def eval_logit_entropy_sweep(
    model: LoopedGPT,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    taus: List[float],
) -> List[Dict[str, object]]:
    """Sweep logit-entropy thresholds: exit at first t where H(softmax(logits_t)) < tau."""
    out = model(input_ids, return_logits=True)
    logits_list: List[torch.Tensor] = out["logits"]  # type: ignore[assignment]

    bsz, seq_len = targets.shape
    t_max = len(logits_list)

    entropies_list: List[torch.Tensor] = []
    for logits_t in logits_list:
        p = F.softmax(logits_t, dim=-1)
        log_p = torch.log(p.clamp_min(1e-8))
        h = -(p * log_p).sum(dim=-1)  # [B, S]
        entropies_list.append(h)
    entropies = torch.stack(entropies_list, dim=-1)  # [B, S, T_max]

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

    results: List[Dict[str, object]] = []
    for tau in taus:
        below = entropies < tau
        has_below = below.any(dim=-1)
        first_idx = torch.argmax(below.to(torch.int64), dim=-1)
        exit_idx = torch.where(has_below, first_idx, torch.full_like(first_idx, t_max - 1))
        chosen_loss = per_step_ce.gather(-1, exit_idx.unsqueeze(-1)).squeeze(-1)
        avg_exit_step = (exit_idx.float() + 1.0).mean().item()
        loss_on_eq, loss_off_eq = _eq_split(chosen_loss, input_ids)
        results.append(
            {
                "method": f"logit_entropy(tau={tau})",
                "threshold": float(tau),
                "avg_exit_step": float(avg_exit_step),
                "val_loss": float(chosen_loss.mean().item()),
                "loss_on_eq": float(loss_on_eq.item()),
                "loss_off_eq": float(loss_off_eq.item()),
                "fallback_frac": float((~has_below).float().mean().item()),
            }
        )
    return results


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
    p.add_argument(
        "--hidden_diff_eps_list",
        type=str,
        default="1e-3,3e-3,1e-2,3e-2,1e-1,3e-1",
        help="Comma-separated epsilons for hidden_diff sweep.",
    )
    p.add_argument(
        "--logit_entropy_tau_list",
        type=str,
        default="0.1,0.3,0.5,1.0,2.0,3.0",
        help="Comma-separated taus for logit_entropy sweep.",
    )
    p.add_argument(
        "--save_json",
        type=str,
        default=None,
        help="If set, save the full all_results list as JSON to this path.",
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

    eps_list = [float(x.strip()) for x in args.hidden_diff_eps_list.split(",") if x.strip()]
    tau_list = [float(x.strip()) for x in args.logit_entropy_tau_list.split(",") if x.strip()]

    print(f"LoopedGPT early-exit eval | device={device} | {source}")
    print(f"eval batch: dataset={args.dataset} input_ids={tuple(input_ids.shape)} targets={tuple(targets.shape)}")
    print(f"[sweep] hidden_diff: {len(eps_list)} epsilons | logit_entropy: {len(tau_list)} taus")
    print("-" * 100)

    all_results: List[Dict[str, object]] = []
    all_results.extend(eval_static(model, input_ids, targets))
    all_results.append(eval_random_stub(expected_t=2.5))
    all_results.extend(eval_hidden_diff_sweep(model, input_ids, targets, epsilons=eps_list))
    all_results.extend(eval_logit_entropy_sweep(model, input_ids, targets, taus=tau_list))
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
                extra += f" | fallback={float(row['fallback_frac']):.4f}"
            print(f"{method:24s} | avg_exit_step={avg_exit:.3f} | val_loss={float(row['val_loss']):.4f}{extra}")
        else:
            print(f"{method:24s} | avg_exit_step={avg_exit:.3f} | note={row.get('note', 'stub')}")

    if args.save_json is not None:
        out_dir = os.path.dirname(args.save_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"saved json: {args.save_json}")


if __name__ == "__main__":
    main()