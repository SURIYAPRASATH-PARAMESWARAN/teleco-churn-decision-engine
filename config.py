"""
config.py — single source of truth for all pipeline constants.
Edit here; every other module imports from here.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_RAW       = Path("data/raw/telco_churn.csv")
DATA_CLEAN     = Path("data/processed/telco_clean.csv")
DATA_FEATURES  = Path("data/processed/telco_features.csv")
DATA_CLV       = Path("data/processed/telco_clv.csv")

OUT_PROBS      = Path("outputs/churn_probs.csv")
OUT_DECISION   = Path("outputs/decision_table.csv")
OUT_ACTION     = Path("outputs/action_list.csv")
OUT_SIM        = Path("outputs/simulation_results.csv")
OUT_SCENARIO   = Path("outputs/scenario_results.csv")
OUT_STRATEGY   = Path("outputs/strategy_comparison.csv")
OUT_CURVES     = Path("outputs/budget_curves.csv")
FIG_DIR        = Path("reports/figures")
MODEL_DIR      = Path("models")

# ── Business assumptions ───────────────────────────────────────────────────
MARGIN_RATE      = 0.70   # gross margin on revenue
DISCOUNT_RATE    = 0.12   # annual customer discount rate (WACC proxy)
MONTHS_PER_YEAR  = 12

# Retention offer menu: name → cost (£)
OFFER_COSTS = {
    "email":    1.0,
    "discount": 10.0,
    "call":     15.0,
}

# ── Campaign ───────────────────────────────────────────────────────────────
BUDGET          = 10_000   # £ default campaign budget
BUDGETS_SWEEP   = [2_000, 5_000, 10_000, 20_000, 40_000]

# ── Modelling ──────────────────────────────────────────────────────────────
RANDOM_SEED     = 42
TEST_SIZE       = 0.20
CALIB_SIZE      = 0.15    # fraction of train kept for probability calibration
N_SIM           = 2_000   # Monte Carlo draws

# ── Scenario stress-test grid ──────────────────────────────────────────────
SCENARIO_MARGINS       = [0.70, 0.55, 0.40]
SCENARIO_UPLIFT_SCALES = [1.0,  0.75, 0.50]