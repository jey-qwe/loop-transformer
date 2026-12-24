"""Stage I training loop for LoopedGPT with cosine beta warmup and prior_mode ablation."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import gen_mini_mano, gen_random_ids
from src.model import LoopedGPT, LoopedGPTConfig


def get_beta(step: int, beta_start: float, beta_end: float, warmup_steps: int) -> float:
    """Cosine warmup from beta_start -> beta_end over warmup_steps, then hold."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return beta_end
    progress = step / float(warmup_steps)
    cosine = 0.5 * (1.0 - math.cos(math.pi * progress))
    return beta_start + (beta_end - beta_start) * cosine


def compute_kl_to_uniform(
    p_phi: torch.Tensor,
    prior_mode: str = "local",
    eps: float = 1e-8,
) -> torch.Tensor:
    """KL divergence to the uniform distribution over T_max loops.

    local  : mean_{b,s} KL(p_phi[b, s, :] || Uniform)   (Ouro)
    global : KL(mean_{b,s} p_phi[b, s, :] || Uniform)   (Qualcomm)
    """
    t_max = p_phi.size(-1)
    log_uniform = -math.log(t_max)

    if prior_mode == "local":
        p_safe = p_phi.clamp_min(eps)
        kl_per_token = torch.sum(p_phi * (torch.log(p_safe) - log_uniform), dim=-1)
        return kl_per_token.mean()
    elif prior_mode == "global":
        p_bar = p_phi.mean(dim=0).mean(dim=0)  # [T_max]
        p_safe = p_bar.clamp_min(eps)
        return torch.sum(p_bar * (torch.log(p_safe) - log_uniform))
    else:
        raise ValueError(f"Unknown prior_mode: {prior_mode!r}")


def compute_stage1_loss(
    logits_list: List[torch.Tensor],
    p_phi: torch.Tensor,
    targets: torch.Tensor,
    beta: float,
    prior_mode: str,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    bsz, seq_len = targets.shape
    t_max = len(logits_list)

    per_step_ce = []
    per_step_ce_mean = []
    for logits_t in logits_list:
        loss_tok = F.cross_entropy(
            logits_t.reshape(bsz * seq_len, -1),
            targets.reshape(bsz * seq_len),
            reduction="none",
        ).view(bsz, seq_len)
        per_step_ce.append(loss_tok)
        per_step_ce_mean.append(loss_tok.detach().mean().item())

    stacked_ce = torch.stack(per_step_ce, dim=-1)  # [B, S, T_max]
    l_ce = torch.sum(p_phi * stacked_ce, dim=-1).mean()
    kl_reg = compute_kl_to_uniform(p_phi, prior_mode=prior_mode)
    total_loss = l_ce + beta * kl_reg

    step_idx = torch.arange(1, t_max + 1, device=p_phi.device, dtype=p_phi.dtype)
    mean_exit_step = torch.sum(p_phi * step_idx, dim=-1).mean()

    metrics: Dict[str, object] = {
        "loss": total_loss.detach().item(),
        "l_ce": l_ce.detach().item(),
        "kl_reg": kl_reg.detach().item(),
        "loss_t": per_step_ce_mean,
        "mean_exit_step": mean_exit_step.detach().item(),
    }
    return total_loss, metrics


def get_batch(
    dataset: str,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: str,
    generator: torch.Generator,
    mano_min_len: int = 1,
    mano_max_len: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if dataset == "tiny_mano":
        return gen_mini_mano(
            batch_size, seq_len,
            min_expr_len=mano_min_len,
            max_expr_len=mano_max_len,
            device=device,
            generator=generator,
        )
    elif dataset == "tiny_stories_stub":
        return gen_random_ids(batch_size, seq_len, vocab_size=vocab_size, device=device, generator=generator)
    elif dataset == "mixed":
        n_mano = max(1, batch_size // 2)
        n_rand = batch_size - n_mano
        x1, y1 = gen_mini_mano(
            n_mano, seq_len,
            min_expr_len=mano_min_len,
            max_expr_len=mano_max_len,
            device=device,
            generator=generator,
        )
        if n_rand > 0:
            x2, y2 = gen_random_ids(n_rand, seq_len, vocab_size=vocab_size, device=device, generator=generator)
            return torch.cat([x1, x2], dim=0), torch.cat([y1, y2], dim=0)
        return x1, y1
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")


def train_stage2_gate_only(*args, **kwargs) -> None:
    """Train the Stage I model while freezing the language-model backbone.

    Stage II is not fully specified in this project, so this entry point performs
    a deterministic, in-memory gate-only smoke training pass when invoked.
    """
    if not args or not hasattr(args[0], "train_steps"):
        raise ValueError("train_stage2_gate_only requires argparse arguments as its first positional argument")

    model = args[1] if len(args) > 1 and isinstance(args[1], torch.nn.Module) else kwargs.get("model")
    input_ids = kwargs.get("input_ids")
    targets = kwargs.get("targets")
    optimizer = kwargs.get("optimizer")

    if model is None:
        raise ValueError("Stage II gate-only training requires a model")
    if input_ids is None or targets is None:
        raise ValueError("Stage II gate-only training requires input_ids and targets")

    for name, parameter in model.named_parameters():
        parameter.requires_grad_("exit_gate" in name)

    if optimizer is None:
        gate_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not gate_parameters:
            raise RuntimeError("No trainable exit-gate parameters were found")
        train_args = args[0]
        optimizer = torch.optim.AdamW(
            gate_parameters,
            lr=train_args.lr,
            weight_decay=train_args.weight_decay,
        )

    train_args = args[0]
    model.train()
    for step in range(1, train_args.train_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids, return_logits=True)
        logits_list = out["logits"]
        p_phi = out["p_phi"]
        loss, _ = compute_stage1_loss(
            logits_list,
            p_phi,
            targets,
            train_args.beta_start,
            train_args.prior_mode,
        )
        loss.backward()
        optimizer.step()

        if step == 1 or step % train_args.log_every == 0 or step == train_args.train_steps:
            print(f"stage II gate-only step {step:4d}/{train_args.train_steps} | loss={loss.item():.4f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoopedGPT Stage I training (CPU smoke supported)")
    p.add_argument("--smoke", action="store_true", help="Run CPU smoke test with tiny config")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--t_max", type=int, default=4)
    p.add_argument("--vocab_size", type=int, default=8000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--train_steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--beta_start", type=float, default=0.0)
    p.add_argument("--beta_end", type=float, default=0.05)
    p.add_argument("--beta_warmup_steps", type=int, default=20)
    p.add_argument("--prior_mode", type=str, default="local", choices=["local", "global"])
    p.add_argument(
        "--dataset",
        type=str,
        default="mixed",
        choices=["tiny_mano", "tiny_stories_stub", "mixed"],
    )
    p.add_argument("--mano_min_len", type=int, default=1)
    p.add_argument("--mano_max_len", type=int, default=10)
    p.add_argument("--use_residual_scale", action="store_true")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_ckpt", type=str, default="checkpoints/smoke.pt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_steps is None:
        args.train_steps = 50
        if args.smoke:
            args.weight_decay = 0.0
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    cfg = LoopedGPTConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        t_max=args.t_max,
        max_seq_len=max(512, args.seq_len),
        use_residual_scale=args.use_residual_scale,
    )
    model = LoopedGPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"LoopedGPT Stage I | device={device} | params={n_params:,}")
    print(
        f"config: d_model={cfg.d_model} n_layers={cfg.n_layers} n_heads={cfg.n_heads} "
        f"T_max={cfg.t_max} vocab={cfg.vocab_size} batch={args.batch_size} seq_len={args.seq_len} "
        f"steps={args.train_steps} lr={args.lr} wd={args.weight_decay}"
    )
    print(
        f"reg: prior_mode={args.prior_mode} beta={args.beta_start}->{args.beta_end} "
        f"(cosine warmup {args.beta_warmup_steps} steps) | dataset={args.dataset} "
        f"| mano_len=[{args.mano_min_len}, {args.mano_max_len}]"
    )

    step_times: List[float] = []
    loss_history: List[float] = []
    nan_detected = False

    mano_x, mano_y = gen_mini_mano(
        args.batch_size, args.seq_len,
        min_expr_len=args.mano_min_len,
        max_expr_len=args.mano_max_len,
        device=device, generator=gen,
    )
    rand_x, rand_y = gen_random_ids(args.batch_size, args.seq_len, vocab_size=cfg.vocab_size, device=device, generator=gen)
    print(
        f"data shapes: tiny_mano=({tuple(mano_x.shape)}, {tuple(mano_y.shape)}) "
        f"tiny_stories_stub=({tuple(rand_x.shape)}, {tuple(rand_y.shape)})"
    )
    print("-" * 100)

    model.train()
    for step in range(1, args.train_steps + 1):
        t0 = time.perf_counter()
        input_ids, targets = get_batch(
            args.dataset, args.batch_size, args.seq_len, cfg.vocab_size, device, gen,
            mano_min_len=args.mano_min_len,
            mano_max_len=args.mano_max_len,
        )

        beta = get_beta(step - 1, args.beta_start, args.beta_end, args.beta_warmup_steps)

        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids, return_logits=True)
        logits_list: List[torch.Tensor] = out["logits"]  # type: ignore[assignment]
        lambdas: torch.Tensor = out["lambdas"]            # type: ignore[assignment]
        p_phi: torch.Tensor = out["p_phi"]                # type: ignore[assignment]

        loss, metrics = compute_stage1_loss(logits_list, p_phi, targets, beta, args.prior_mode)
        loss.backward()

        p_sum_err = (p_phi.sum(dim=-1) - 1.0).abs().max().item()
        grads_finite = all(
            p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()
        )
        if (
            not torch.isfinite(loss).item()
            or not torch.isfinite(lambdas).all().item()
            or not torch.isfinite(p_phi).all().item()
            or not grads_finite
            or p_sum_err > 1e-4
        ):
            nan_detected = True
            print(
                f"ERROR at step {step}: finite_loss={torch.isfinite(loss).item()} "
                f"finite_lam={torch.isfinite(lambdas).all().item()} "
                f"finite_p={torch.isfinite(p_phi).all().item()} "
                f"grads_finite={grads_finite} p_sum_err={p_sum_err:.2e}"
            )
            break

        optimizer.step()
        dt = time.perf_counter() - t0
        step_times.append(dt)
        loss_history.append(float(metrics["loss"]))

        if step == 1 or step % args.log_every == 0 or step == args.train_steps:
            loss_t_vals: List[float] = metrics["loss_t"]  # type: ignore[assignment]
            mean_lam = lambdas.detach().mean(dim=(0, 1)).tolist()
            loss_t_str = " ".join(f"loss_t={i+1}:{v:.4f}" for i, v in enumerate(loss_t_vals))
            lam_str = "[" + ", ".join(f"{v:.3f}" for v in mean_lam) + "]"
            print(
                f"step {step:4d}/{args.train_steps} | loss={metrics['loss']:.4f} "
                f"(ce={metrics['l_ce']:.4f} kl={metrics['kl_reg']:.4f} beta={beta:.4f}) | "
                f"{loss_t_str} | mean_lambda={lam_str} | "
                f"mean_exit_step={metrics['mean_exit_step']:.3f} | {dt*1000:.1f}ms"
            )

    avg_dt = sum(step_times) / max(1, len(step_times))
    max_dt = max(step_times) if step_times else 0.0
    start_loss = loss_history[0] if loss_history else float("nan")
    end_loss = loss_history[-1] if loss_history else float("nan")

    print("-" * 100)
    print(
        f"summary: start_loss={start_loss:.4f} end_loss={end_loss:.4f} "
        f"decreased={end_loss < start_loss} | "
        f"avg_step_time={avg_dt:.3f}s max_step_time={max_dt:.3f}s | "
        f"nan_detected={nan_detected}"
    )

    if args.save_ckpt and not nan_detected:
        ckpt_dir = os.path.dirname(args.save_ckpt)
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
        torch.save({"config": cfg.__dict__, "model_state_dict": model.state_dict()}, args.save_ckpt)
        print(f"saved checkpoint: {args.save_ckpt}")


if __name__ == "__main__":
    main()