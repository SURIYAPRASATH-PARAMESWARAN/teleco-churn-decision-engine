# Profit-Optimized Customer Retention Engine

This project demonstrates how churn prediction can be transformed into **profit-driven marketing decisions** using customer lifetime value modeling, intervention impact estimation, budget-constrained optimization, and uncertainty simulation.

---

## 📌 Business Problem

Telecom companies often target customers with the highest churn probability.  
However, this ignores:

- Customer value (CLV)
- Cost of retention offers
- Different effectiveness of marketing channels
- Budget limitations
- Uncertainty in customer response

This project builds a **decision engine** that maximizes **expected profit**, not just model accuracy.

---

## 🧠 Solution Overview

Pipeline flow:

1. **Churn Prediction Model**
   - Logistic Regression with engineered behavioral features
   - AUC ≈ **0.848**
   - Probability calibration applied

2. **Customer Lifetime Value (CLV)**
   - Estimated from monthly charges and contract duration
   - Margin and discount assumptions applied

3. **Intervention Modeling**
   - Different retention offers: Email (£1), Discount (£10), Call (£15)
   - Persuadability modeled using segment + offer type
   - Retention effectiveness applied (not all CLV is recoverable)

4. **Profit Optimization**
   - Expected Profit = (Save Probability × Retained Value) − Cost
   - Customers ranked by expected profit
   - Budget constraint applied

5. **Uncertainty Simulation**
   - 1,000 Monte Carlo simulations
   - Measures risk, variance, and probability of profitability

---

## 💰 Key Results

Under a **£10k marketing budget**:

- Customers targeted: **1,225**
- Expected profit: **~£27,786**
- ROI: **~2.78x**

Monte Carlo simulation:

- Mean profit: **~£27,700**
- 5th–95th percentile: **~£24,444 to ~£31,027**
- Probability profitable: **100%**

### Strategy Comparison

| Strategy | Mean Profit |
|---------|-------------|
| Decision Engine | **~£27.7k** |
| Random Targeting | ~£18.8k |
| Highest Churn Only | ~£16.6k |

### Budget Sensitivity

| Budget | Expected Profit | ROI |
|--------|-----------------|-----|
| £5k | ~£15.1k | **3.02x** |
| £10k | ~£27.8k | 2.78x |
| £20k | ~£48.3k | 2.42x |

ROI decreases with budget due to diminishing returns — highest-value customers are targeted first.

---

## 📈 Profit Curve

![Profit Curve](reports/figures/profit_curve.png)

---

## 📉 ROI vs Budget

![ROI Curve](reports/figures/roi_budget_curve.png)

---

## 🧮 Assumptions

- Margin rate ≈ 70%
- Discount factor ≈ 0.95
- Retention effectiveness varies by offer:
  - Email: 20%
  - Discount: 35%
  - Call: 45%

These assumptions are stress-tested in scenario simulations.

---

## ▶ How to Run

1. Install dependencies:
```
pip install pandas scikit-learn xgboost matplotlib numpy
```

2. Run pipeline in order:
```
src/pipelines/
src/modeling/
src/decision_engine/
```

Key outputs:
- `outputs/action_list.csv` → campaign targeting list
- `outputs/simulation_results.csv` → risk-aware profit results

---

## 🎯 Project Outcome

This project shows how machine learning predictions can be transformed into **financially optimized, risk-aware marketing decisions** instead of simply ranking customers by churn probability.
