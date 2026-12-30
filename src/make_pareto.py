"""Build a Pareto frontier plot (val_loss vs avg_exit_step) from local and global eval JSONs."""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def split_results(results: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    return {
        "statics": [r for r in results if str(r["method"]).startswith("static_T=")],
        "gates": [r for r in results if str(r["method"]).startswith("gate_q")],
        "hidden": [r for r in results if str(r["method"]).startswith("hidden_diff")],
        "logit": [r for r in results if str(r["method"]).startswith("logit_entropy")],
    }


def plot_source(
    ax: plt.Axes,
    results: List[Dict[str, object]],
    source_label: str,
    color: str,
) -> None:
    groups = split_results(results)

    statics = sorted(groups["statics"], key=lambda r: float(r["avg_exit_step"]))
    if statics:
        ax.plot(
            [float(r["avg_exit_step"]) for r in statics],
            [float(r["val_loss"]) for r in statics],
            color=color,
            linestyle="-",
            marker="o",
            label=f"static_T ({source_label})",
        )

    gates = groups["gates"]
    if gates:
        ax.scatter(
            [float(r["avg_exit_step"]) for r in gates],
            [float(r["val_loss"]) for r in gates],
            color=color,
            marker="*",
            s=200,
            zorder=5,
            label=f"gate_q ({source_label})",
        )

    hidden = sorted(groups["hidden"], key=lambda r: float(r["avg_exit_step"]))
    if hidden:
        ax.plot(
            [float(r["avg_exit_step"]) for r in hidden],
            [float(r["val_loss"]) for r in hidden],
            color=color,
            linestyle="--",
            marker="s",
            label=f"hidden_diff ({source_label})",
        )

    logit = sorted(groups["logit"], key=lambda r: float(r["avg_exit_step"]))
    if logit:
        ax.plot(
            [float(r["avg_exit_step"]) for r in logit],
            [float(r["val_loss"]) for r in logit],
            color=color,
            linestyle=":",
            marker="^",
            label=f"logit_entropy ({source_label})",
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot Pareto frontier from local and global eval JSONs")
    p.add_argument("--local_json", type=str, required=True, help="Path to local prior eval JSON.")
    p.add_argument("--global_json", type=str, required=True, help="Path to global prior eval JSON.")
    p.add_argument("--out", type=str, default="pareto_local_global.png", help="Output PNG path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.local_json, "r", encoding="utf-8") as f:
        local_results = json.load(f)
    with open(args.global_json, "r", encoding="utf-8") as f:
        global_results = json.load(f)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    plot_source(ax, local_results, source_label="local", color="tab:blue")
    plot_source(ax, global_results, source_label="global", color="tab:orange")

    ax.set_xlabel("avg_exit_step (mean loops per token)")
    ax.set_ylabel("val_loss")
    ax.set_title("Pareto: val_loss vs mean loops (L=2, local vs global prior)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved pareto plot: {args.out}")


if __name__ == "__main__":
    main()
