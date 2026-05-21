# Entain Customer Segmentation & Retention Analysis

**Domain:** Online Gambling / Gaming Analytics  
**Stack:** Python · pandas · scikit-learn · matplotlib · KMeans · Random Forest  
**Dataset:** 5,000 users · 169,645 transactions · 243,302 sessions (Jan 2022 – Mar 2024)

---

## What This Project Does

This is an end-to-end customer analytics project covering the full pipeline:
raw data → feature engineering → segmentation → churn prediction → CLV → retention strategy.

Built to demonstrate the skills required for a Data Analyst role in a CRM-heavy, 
data-driven business like Entain Group (Ladbrokes, Coral, bwin, partypoker).

---

## Key Results

| Metric | Value |
|---|---|
| Churn Model AUC | **0.9113** (CV: 0.90 ± 0.01) |
| Model Accuracy | **85%** on hold-out test set |
| Segments Identified | **5** behavioural clusters |
| Top Churn Predictor | **sessions_per_tx** (25.8% importance) |
| Champions CLV Share | **78%** of portfolio value from 14% of users |

---

## Customer Segments

| Segment | Users | Avg CLV (90d) | Churn Rate | Action |
|---|---|---|---|---|
| Champions | 706 (14%) | £555 | 3% | VIP Early Access |
| Loyal Regulars | 1,268 (25%) | £30 | 21% | Loyalty Reward |
| At-Risk Players | 1,873 (38%) | £30 | 17% | Retention Offer |
| Casual Dabblers | 432 (9%) | £2.40 | 69% | Standard Engagement |
| Sleeping Ghosts | 721 (14%) | £1.94 | 100% | No Spend — Let Go |

---

## Project Structure
---

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python 01_generate_dataset.py
python 02_feature_engineering.py
python 03_segmentation.py
python 04_churn_model.py
python 05_analysis_report.py
```

Or open `entain_customer_analytics.ipynb` in Jupyter for the full walkthrough.

---

## Charts

![RFM Distributions](reports/fig1_rfm_distributions.png)
![Segment Heatmap](reports/fig3_heatmap.png)
![Feature Importance](reports/fig4_feature_importance.png)
![Retention Actions](reports/fig5_retention_actions.png)
