"""
Entain Customer Analytics — Feature Engineering
================================================
Transforms raw transactions + sessions into a rich feature matrix
ready for clustering and churn modelling.

Inputs:  data/raw_transactions.csv, data/raw_sessions.csv, data/users.csv
Outputs: data/features.csv
"""

import pandas as pd
import numpy as np

SNAPSHOT = pd.Timestamp("2024-03-31")   # analysis cut-off date

# ── Load raw data ─────────────────────────────────────────────────────────
tx    = pd.read_csv("data/raw_transactions.csv", parse_dates=["tx_date"])
sess  = pd.read_csv("data/raw_sessions.csv",     parse_dates=["session_start"])
users = pd.read_csv("data/users.csv",            parse_dates=["reg_date"])

# ── Transaction-level features ────────────────────────────────────────────
rfm = tx.groupby("user_id").agg(
    last_tx       = ("tx_date",   "max"),
    frequency     = ("tx_date",   "count"),
    monetary      = ("stake",     "sum"),
    avg_stake     = ("stake",     "mean"),
    std_stake     = ("stake",     "std"),
    n_products    = ("product",   "nunique"),
    bonus_rate    = ("bonus_used","mean"),
    win_rate      = ("won",       "mean"),
    sports_share  = ("product",   lambda x: (x == "sports_betting").mean()),
    casino_share  = ("product",   lambda x: (x == "casino_slots").mean()),
).reset_index()

rfm["recency_days"] = (SNAPSHOT - rfm["last_tx"]).dt.days
rfm["std_stake"]    = rfm["std_stake"].fillna(0)

# RFM quintile scores (5 = best)
rfm["R_score"] = pd.qcut(rfm["recency_days"], 5, labels=[5,4,3,2,1]).astype(int)
rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
rfm["M_score"] = pd.qcut(rfm["monetary"].rank(method="first"),  5, labels=[1,2,3,4,5]).astype(int)
rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]

# ── Session-level features ────────────────────────────────────────────────
sess_feat = sess.groupby("user_id").agg(
    avg_session_dur  = ("duration_sec",   "mean"),
    total_sessions   = ("session_start",  "count"),
    avg_pages        = ("pages_viewed",   "mean"),
    conversion_rate  = ("converted",      "mean"),
    n_devices        = ("device",         "nunique"),
    mobile_share     = ("device",         lambda x: (x == "mobile_app").mean()),
).reset_index()

# ── Merge all features ────────────────────────────────────────────────────
feat = (rfm
        .merge(sess_feat, on="user_id", how="left")
        .merge(users[["user_id","archetype","reg_date","country","age",
                       "gender","channel_pref","promo_sensitive"]], on="user_id", how="left"))

feat["tenure_days"]      = (SNAPSHOT - pd.to_datetime(feat["reg_date"])).dt.days
feat["sessions_per_tx"]  = feat["total_sessions"] / feat["frequency"].clip(1)
feat["rev_per_session"]  = feat["monetary"] / feat["total_sessions"].clip(1)

# ── Churn label: no bets placed in last 90 days ──────────────────────────
feat["churned"] = (feat["recency_days"] > 90).astype(int)

feat.to_csv("data/features.csv", index=False)
print(f"Feature matrix: {feat.shape}  |  Churn rate: {feat['churned'].mean():.1%}")
