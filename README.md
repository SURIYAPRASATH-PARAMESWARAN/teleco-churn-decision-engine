# Profit-Optimised Customer Retention Engine

> End-to-end ML system that converts churn prediction into financially optimal, risk-aware marketing decisions — maximising expected profit under a budget constraint, not just model accuracy. The trained model is served via a FastAPI REST API, containerised with Docker, returning churn probability, CLV, recommended offer, and expected profit per customer.

---

## Results at a glance

| Metric | Value |
|---|---|
| Churn model AUC | **0.838** (LightGBM, calibrated, held-out test set) |
| Brier score | **0.141** (well-calibrated probabilities) |
| Mean profit at £10k budget | **£81,534** |
| ROI at £10k budget | **8.15×** |
| Decision engine vs highest-churn-only | **+37.7% mean profit** |
| Decision engine vs random targeting | **+20.3% mean profit** |
| Downside risk (5th pct, £10k budget) | **£56,719** (always profitable across 2,000 simulations) |

---

## Why this project exists

Most churn models rank customers by probability of leaving. That ignores:

- **Customer value** — a £20/month customer churning is not the same as a £90/month customer churning
- **Offer cost** — a personal call costs £15; an email costs £1
- **Incremental effectiveness** — some customers would have stayed anyway; the offer only helps the persuadable ones
- **Budget limits** — you cannot contact everyone, so who you *don't* contact matters as much as who you do
- **Model uncertainty** — point estimates hide downside risk

This system addresses all five. It is a **decision engine**, not a churn scorecard.

---

## Architecture

```
data/raw/
  telco_churn.csv
        │
        ▼
  01_clean.py           ← type fixing, target encoding
        │
        ▼
  02_features.py        ← 12 behavioural + financial features
        │
        ▼
  03_churn_model.py     ← LightGBM, 3-way split, isotonic calibration
        │
        ▼
  04_clv.py             ← survival-adjusted CLV formula
        │
        ▼
  05_decision_engine.py ← T-learner uplift, offer assignment, E[profit]
        │
        ▼
  06_optimizer.py       ← 0/1 knapsack (PuLP MILP)
        │
        ├──▶ 07_simulation.py           Monte Carlo with market shock
        ├──▶ 08_strategy_comparison.py  Benchmark vs baselines
        ├──▶ 09_scenario_analysis.py    45-cell stress-test grid
        └──▶ 10_plots.py                Report figures
                   │
                   ▼
         FastAPI REST API
         (Dockerised — /predict
          /score-batch /health)
```

---

## Technical depth

### 1 · Churn model — zero data leakage

**Problem with the naive approach:** fit on all rows, score on all rows. AUC looks great; it is measuring memorisation.

**What this project does:**
- Strict 60 / 20 / 20 train / calibration / test split (stratified by churn label)
- LightGBM trained on train set with early stopping monitored on calibration set (best iteration: 192)
- Isotonic regression calibration fitted on held-out calibration set only — no leakage
- Final AUC and Brier score reported on test set exclusively — never seen during any training step
- Full dataset scored by the frozen model for downstream engine use

**Why LightGBM over Logistic Regression:**
LightGBM captures non-linear interactions (e.g. high charges × month-to-month contract) that logistic regression misses. The calibrated probabilities feed directly into CLV and uplift estimates — probability quality matters more than raw AUC here.

| Model | AUC | Brier |
|---|---|---|
| Logistic Regression (baseline) | 0.848 | 0.161 |
| LightGBM + isotonic calibration | **0.838** | **0.141** |

> AUC is marginally lower but Brier score is better — the LightGBM model produces better-calibrated probabilities, which is what matters for expected profit calculations downstream.

**Data split (from pipeline run):**

| Split | Rows | Churn rate |
|---|---|---|
| Train | 4,577 | ~26.5% |
| Calibration | 1,057 | ~26.5% |
| Test | 1,409 | ~26.5% |

### 2 · Customer Lifetime Value — survival-adjusted

**Problem with the naive approach:** three hardcoded `if/elif` branches on contract type. Ignores churn probability entirely. A month-to-month customer with 5 years of tenure gets the same CLV as a brand-new one.

**What this project does:**

```
monthly_churn_rate = churn_prob / 12
monthly_discount   = (1 + annual_discount_rate)^(1/12) − 1

CLV = MonthlyCharges × margin / (monthly_churn_rate + monthly_discount)
```

This is a geometric survival model. CLV is a continuous function of the model's output — customers the model is confident will leave soon get a low CLV; loyal customers get a high one.

**Actual CLV distribution (7,043 customers):**

| Stat | Value |
|---|---|
| Median CLV | £1,438 |
| Mean CLV | £1,984 |
| Min | £232 |
| Max | £8,019 |

### 3 · Uplift model — incremental save probability

**Problem with the naive approach:** `save_prob = churn_prob × magic_scalar`. High-churn customers get high save probability regardless of whether the offer actually works for them.

**What this project does (T-learner approximation):**

```
churn_treated = churn_prob × (1 − offer_effectiveness × segment_receptivity)
uplift        = churn_prob − churn_treated
```

A production system would replace these with A/B test labels; the architecture supports that swap — `uplift` is just a column in `decision_table.csv`.

**Expected profit formula:**

```
E[profit] = uplift × CLV × retention_effectiveness − cost
```

**Offer menu:**

| Offer | Cost | Effectiveness | Retention effectiveness |
|---|---|---|---|
| Email | £1 | 12% | 20% |
| Discount | £10 | 28% | 38% |
| Call | £15 | 42% | 52% |

**Offer mix at £10k budget (from pipeline run):**

| Offer | Customers |
|---|---|
| Email | 1,725 |
| Discount | 496 |
| Call | 221 |

### 4 · Budget optimisation — 0/1 knapsack (MILP)

**Problem with the naive approach:** greedy sort-and-pick is suboptimal when offer costs vary. A £15 call blocks three £5 emails that together yield more expected profit.

**What this project does:**

```
maximise    Σ  expected_profit_i × x_i
subject to  Σ  cost_i × x_i  ≤  budget
            x_i ∈ {0, 1}
```

Solved exactly by the CBC MILP solver via PuLP. On 7,043 customers this runs in under 5 seconds.

**Impact of exact vs greedy optimisation at £10k budget:**

| Method | Customers | Expected profit | ROI |
|---|---|---|---|
| Greedy (fallback) | 749 | £67,711 | 6.77× |
| Knapsack MILP (exact) | 2,442 | **£81,534** | **8.15×** |

### 5 · Monte Carlo simulation — correlated market shocks

**Problem with the naive approach:** independent Bernoulli draws per customer produce unrealistically tight confidence intervals.

**What this project does:**

```
shock_s  ~ Beta(20, 20) × 2   (mean = 1.0, std ≈ 0.14)
p_eff_i  = clip(uplift_i × shock_s, 0, 1)
saved_i  ~ Bernoulli(p_eff_i)
```

The correlated shock represents macro factors (economic conditions, competitor pricing) that shift all customers simultaneously.

---

## Key results

### Strategy comparison (£10k budget, 2,000 simulations)

| Strategy | Customers | Mean profit | 5th pct | 95th pct | ROI |
|---|---|---|---|---|---|
| **Decision engine (knapsack)** | **2,442** | **£81,534** | **£56,719** | **£106,278** | **8.15×** |
| Highest CLV first | 3,909 | £69,700 | £47,001 | £92,874 | 6.97× |
| Random targeting | 749 | £67,711 | £46,079 | £89,743 | 6.77× |
| Highest churn first | 746 | £59,213 | £40,100 | £78,392 | 5.92× |

### Budget sensitivity (margin=70%, uplift_scale=1.0)

| Budget | Mean profit | ROI |
|---|---|---|
| £2k | ~£14,500 | ~7.3× |
| £5k | ~£36,200 | ~7.2× |
| £10k | £81,534 | 8.15× |
| £20k | £115,870 | 5.79× |
| £40k | £142,269 | 5.39× |

### Scenario stress-test (top 5 by mean profit)

| Margin | Uplift scale | Budget | Mean profit | ROI |
|---|---|---|---|---|
| 70% | 1.00 | £40k | £142,269 | 5.39× |
| 70% | 1.00 | £20k | £115,870 | 5.79× |
| 55% | 1.00 | £40k | £107,369 | 4.15× |
| 70% | 0.75 | £40k | £100,765 | 3.90× |
| 55% | 1.00 | £20k | £87,649 | 4.38× |

---

## Deployment

### Local API (no Docker)

```bash
# 1. Run full pipeline first
python run_pipeline.py

# 2. Start the server
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

# 3. Interactive docs
open http://localhost:8000/docs
```

### Docker

```bash
# Build
docker build -t retention-api .

# Run — mount models directory so API loads trained weights
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/outputs:/app/outputs \
  retention-api

# Health check
curl http://localhost:8000/health
# → {"status":"ok","model_loaded":true,"error":null}
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check — returns 200 even if model not loaded |
| POST | `/predict` | Score one customer → churn prob, CLV, offer, expected profit |
| POST | `/score-batch` | Score up to 1,000 customers → ranked action list |

### Example: single prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customerID": "7590-VHVEG",
    "tenure": 1,
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
    "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check",
    "InternetService": "DSL",
    "OnlineBackup": "Yes",
    "PaperlessBilling": "Yes",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No"
  }'
```

```json
{
  "customerID": "7590-VHVEG",
  "churn_prob": 0.6389,
  "churn_risk": "HIGH",
  "clv": 333.10,
  "segment": "new",
  "recommended_offer": "discount",
  "offer_cost": 10.0,
  "uplift": 0.1431,
  "expected_profit": 8.11,
  "action": "CONTACT",
  "latency_ms": 3.8
}
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset and place at data/raw/telco_churn.csv
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn

# 3. Run full pipeline (~30 seconds)
python run_pipeline.py

# 4. Resume from a specific step
python run_pipeline.py --from 05

# 5. Run one step only
python run_pipeline.py --only 07
```

---

## Project structure

```
teleco-churn-decision-engine/
├── api/
│   └── app.py                        # FastAPI — /predict, /score-batch, /health
├── src/
│   ├── 01_clean.py                   # Data cleaning
│   ├── 02_features.py                # 12 engineered features
│   ├── 03_churn_model.py             # LightGBM, 3-way split, calibration
│   ├── 04_clv.py                     # Survival-adjusted CLV
│   ├── 05_decision_engine.py         # T-learner uplift, expected profit
│   ├── 06_optimizer.py               # 0/1 knapsack (MILP)
│   ├── 07_simulation.py              # Monte Carlo + correlated market shock
│   ├── 08_strategy_comparison.py     # Benchmark vs baselines
│   ├── 09_scenario_analysis.py       # Stress-test grid
│   └── 10_plots.py                   # Report figures
├── models/
│   └── churn_model.pkl               # Saved after run_pipeline.py
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
│   ├── action_list.csv               # 2,442 customers with offer assignments
│   ├── simulation_results.csv        # Risk-adjusted profit distribution
│   ├── strategy_comparison.csv       # Decision engine vs 3 baselines
│   └── scenario_results.csv          # 45-cell margin × uplift × budget grid
├── reports/figures/                  # All generated plots
├── Dockerfile
├── config.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```

---

## Assumptions & limitations

| Assumption | Value | Stress-tested? |
|---|---|---|
| Gross margin rate | 70% | ✅ (40%–70% grid) |
| Annual discount rate | 12% | Implicit in CLV formula |
| Uplift model type | T-learner approximation | ✅ (scale 50%–100%) |
| Market shock std | ~14% | Fixed — adjustable in `config.py` |
| Retention effectiveness | 20%–52% by offer | ✅ via uplift_scale |

**Key limitation:** The uplift model uses assumed effectiveness parameters, not randomised trial data. In a production setting, A/B test results would replace these. The architecture is designed to support that swap — `uplift` is a column in `decision_table.csv` that any model can populate.

---

## Tech Stack

`Python 3.11` · `LightGBM` · `scikit-learn` · `PuLP (CBC solver)` · `pandas` · `NumPy` · `matplotlib` · `joblib` · `FastAPI` · `uvicorn` · `Docker` · `pytest`