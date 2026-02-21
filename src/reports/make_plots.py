import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROFIT_CURVE_PATH = Path("outputs/profit_curve.csv")
BUDGET_CURVE_PATH = Path("outputs/budget_curve.csv")
FIG_DIR = Path("reports/figures")

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Profit Curve Plot ----
    profit_df = pd.read_csv(PROFIT_CURVE_PATH)

    plt.figure()
    plt.plot(profit_df["rank"], profit_df["cum_expected_profit"])
    plt.xlabel("Number of customers targeted")
    plt.ylabel("Cumulative expected profit (£)")
    plt.title("Profit Curve: Expected Profit vs Customers Targeted")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "profit_curve.png", dpi=200)
    plt.close()

    # ---- ROI vs Budget Plot ----
    budget_df = pd.read_csv(BUDGET_CURVE_PATH)

    plt.figure()
    plt.plot(budget_df["budget"], budget_df["roi"], marker="o")
    plt.xlabel("Budget (£)")
    plt.ylabel("ROI (Expected Profit / Cost)")
    plt.title("ROI Curve: ROI vs Budget Level")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roi_budget_curve.png", dpi=200)
    plt.close()

    print("Saved plots to:")
    print(FIG_DIR / "profit_curve.png")
    print(FIG_DIR / "roi_budget_curve.png")


if __name__ == "__main__":
    main()
