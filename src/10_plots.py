"""
10_plots.py — generate all report figures from pipeline outputs.

Figures produced
─────────────────
  1. profit_curve.png         Cumulative expected profit vs customers targeted
  2. roi_budget_curve.png     ROI vs budget level
  3. strategy_comparison.png  Bar chart: decision engine vs baselines
  4. scenario_heatmap.png     Profit heatmap across margin x uplift scenarios
  5. sim_distribution.png     Monte Carlo profit distribution with risk bands
"""
import sys
import importlib.util
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Load 07_simulation by file path (numeric filename workaround)
def _load(name, filename):
    src_dir = Path(__file__).parent
    spec = importlib.util.spec_from_file_location(name, src_dir / filename)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_sim = _load("simulation", "07_simulation.py")
run_simulation = _sim.run_simulation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import (
    OUT_DECISION, OUT_ACTION, OUT_SCENARIO,
    OUT_STRATEGY, FIG_DIR, BUDGET, N_SIM, RANDOM_SEED,
)

FIG_DIR.mkdir(parents=True, exist_ok=True)

BLUE  = "#2563EB"
TEAL  = "#0D9488"
CORAL = "#E85D04"
GRAY  = "#6B7280"
DARK  = "#111827"

plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.size":        11,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.color":       "#E5E7EB",
    "grid.linewidth":   0.6,
    "figure.dpi":       150,
})


def plot_profit_curve():
    df = pd.read_csv(OUT_DECISION)
    df = df[df["expected_profit"] > 0].sort_values("expected_profit", ascending=False).reset_index(drop=True)
    df["rank"]                = df.index + 1
    df["cum_expected_profit"] = df["expected_profit"].cumsum()
    df["cum_cost"]            = df["cost"].cumsum()
    cutoff = df[df["cum_cost"] <= BUDGET].iloc[-1]["rank"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["rank"], df["cum_expected_profit"] / 1000, color=BLUE, linewidth=2, zorder=3)
    ax.axvline(cutoff, color=CORAL, linestyle="--", linewidth=1.2,
               label=f"£{BUDGET/1000:.0f}k budget cutoff ({int(cutoff):,} customers)")
    ax.fill_between(df["rank"], df["cum_expected_profit"] / 1000, alpha=0.08, color=BLUE)
    ax.set_xlabel("Customers targeted (ranked by expected profit)", labelpad=8)
    ax.set_ylabel("Cumulative expected profit (£k)", labelpad=8)
    ax.set_title("Profit curve — knapsack-optimised selection", fontweight="bold", pad=12)
    ax.legend(frameon=False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:.0f}k"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "profit_curve.png", bbox_inches="tight")
    plt.close()
    print("Saved: profit_curve.png")


def plot_roi_budget():
    df = pd.read_csv(OUT_SCENARIO)
    base = df[(df["margin_rate"] == 0.70) & (df["uplift_scale"] == 1.0)].sort_values("budget")

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)

    ax1.plot(base["budget"] / 1000, base["mean_profit"] / 1000,
             color=BLUE, linewidth=2, marker="o", markersize=5, label="Mean profit")
    ax1.fill_between(base["budget"] / 1000, base["mean_profit"] / 1000, alpha=0.08, color=BLUE)
    ax2.plot(base["budget"] / 1000, base["roi_mean"],
             color=TEAL, linewidth=2, marker="s", markersize=5, linestyle="--", label="ROI")

    ax1.set_xlabel("Budget (£k)", labelpad=8)
    ax1.set_ylabel("Mean profit (£k)", color=BLUE, labelpad=8)
    ax2.set_ylabel("ROI (x)", color=TEAL, labelpad=8)
    ax1.tick_params(axis="y", colors=BLUE)
    ax2.tick_params(axis="y", colors=TEAL)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:.0f}k"))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper left")
    ax1.set_title("Budget sensitivity — profit and ROI", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roi_budget_curve.png", bbox_inches="tight")
    plt.close()
    print("Saved: roi_budget_curve.png")


def plot_strategy_comparison():
    df = pd.read_csv(OUT_STRATEGY).sort_values("mean_profit", ascending=True)
    colors = [GRAY if "knapsack" not in s else BLUE for s in df["strategy"]]
    labels = [s.replace(" (knapsack)", "") for s in df["strategy"]]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(labels, df["mean_profit"] / 1000, color=colors, height=0.5, zorder=3)
    xerr_lo = (df["mean_profit"] - df["p05_profit"]) / 1000
    xerr_hi = (df["p95_profit"] - df["mean_profit"]) / 1000
    ax.errorbar(df["mean_profit"] / 1000, labels,
                xerr=[xerr_lo, xerr_hi],
                fmt="none", color=DARK, capsize=4, linewidth=1.2, zorder=4)
    for bar, val, roi in zip(bars, df["mean_profit"], df["roi_mean"]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"£{val/1000:.0f}k  ({roi:.1f}x)",
                va="center", fontsize=10, color=DARK)
    ax.set_xlabel("Mean profit (£k)", labelpad=8)
    ax.set_title("Strategy comparison — £10k budget, 2,000 simulations\nError bars show 5th-95th percentile",
                 fontweight="bold", pad=12)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:.0f}k"))
    ax.set_xlim(0, df["mean_profit"].max() / 1000 * 1.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "strategy_comparison.png", bbox_inches="tight")
    plt.close()
    print("Saved: strategy_comparison.png")


def plot_scenario_heatmap():
    df = pd.read_csv(OUT_SCENARIO)
    sub = df[df["budget"] == 10000].copy()
    pivot = sub.pivot(index="margin_rate", columns="uplift_scale", values="mean_profit") / 1000

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{v:.0%}" for v in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{v:.0%}" for v in pivot.index])
    ax.set_xlabel("Uplift scale", labelpad=8)
    ax.set_ylabel("Margin rate", labelpad=8)
    ax.set_title("Mean profit (£k) — margin x uplift scenarios\n£10k budget", fontweight="bold", pad=12)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            color = "white" if val > pivot.values.mean() else DARK
            ax.text(j, i, f"£{val:.0f}k", ha="center", va="center",
                    fontsize=10, color=color, fontweight="500")
    plt.colorbar(im, ax=ax, label="Mean profit (£k)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "scenario_heatmap.png", bbox_inches="tight")
    plt.close()
    print("Saved: scenario_heatmap.png")


def plot_sim_distribution():
    action  = pd.read_csv(OUT_ACTION)
    profits = run_simulation(action, n_sim=N_SIM, seed=RANDOM_SEED)

    p05  = np.percentile(profits, 5)
    p95  = np.percentile(profits, 95)
    mean = profits.mean()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(profits / 1000, bins=60, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.3, zorder=3)
    ax.axvline(p05  / 1000, color=CORAL, linestyle="--", linewidth=1.2, label=f"5th pct  £{p05/1000:.0f}k")
    ax.axvline(mean / 1000, color=DARK,  linestyle="-",  linewidth=1.8, label=f"Mean     £{mean/1000:.0f}k")
    ax.axvline(p95  / 1000, color=TEAL,  linestyle="--", linewidth=1.2, label=f"95th pct £{p95/1000:.0f}k")
    ax.set_xlabel("Portfolio profit (£k)", labelpad=8)
    ax.set_ylabel("Simulation count", labelpad=8)
    ax.set_title(f"Monte Carlo profit distribution — 2,000 simulations\n{(profits > 0).mean()*100:.1f}% of runs profitable",
                 fontweight="bold", pad=12)
    ax.legend(frameon=False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:.0f}k"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sim_distribution.png", bbox_inches="tight")
    plt.close()
    print("Saved: sim_distribution.png")


def main():
    print("Generating figures...")
    plot_profit_curve()
    plot_roi_budget()
    plot_strategy_comparison()
    plot_scenario_heatmap()
    plot_sim_distribution()
    print(f"\nAll figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()