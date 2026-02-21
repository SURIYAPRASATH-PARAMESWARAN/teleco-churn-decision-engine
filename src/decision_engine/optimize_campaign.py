import pandas as pd
from pathlib import Path

DATA_PATH = Path("outputs/decision_table.csv")
OUT_PATH = Path("outputs/action_list.csv")

BUDGET = 10000  # £10k marketing budget


def main():
    df = pd.read_csv(DATA_PATH)

    # Only consider customers with positive expected profit
    df = df[df["expected_profit"] > 0].copy()

    # Sort by highest profit first
    df = df.sort_values("expected_profit", ascending=False)

    total_cost = 0
    selected_rows = []

    for _, row in df.iterrows():
        if total_cost + row["cost"] > BUDGET:
            break
        selected_rows.append(row)
        total_cost += row["cost"]

    action_df = pd.DataFrame(selected_rows)
    total_profit = action_df["expected_profit"].sum()

    print(f"\nCustomers selected: {len(action_df)}")
    print(f"Total campaign cost: £{total_cost:,.2f}")
    print(f"Expected profit: £{total_profit:,.2f}")
    print(f"ROI: {(total_profit / total_cost):.2f}x\n")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    action_df.to_csv(OUT_PATH, index=False)
    print(f"Saved action list to: {OUT_PATH}")


if __name__ == "__main__":
    main()
