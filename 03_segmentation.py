"""
Entain Customer Analytics — Behavioural Segmentation
=====================================================
Uses KMeans clustering on behavioural features to create 5 actionable
customer segments. Outputs enriched feature file with segment labels.

Business segments:
  Champions       – high value, highly active, very loyal
  Loyal Regulars  – consistent mid-tier, low churn risk
  At-Risk Players – decent value but churn probability rising
  Casual Dabblers – low spend, infrequent, mostly exploring
  Sleeping Ghosts – previously active, now completely dormant
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

feat = pd.read_csv("data/features.csv")

CLUSTER_COLS = [
    "recency_days", "frequency", "monetary",
    "avg_session_dur", "conversion_rate",
    "bonus_rate", "n_products", "win_rate",
    "sessions_per_tx", "rev_per_session",
]

X = feat[CLUSTER_COLS].fillna(feat[CLUSTER_COLS].median())
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

km = KMeans(n_clusters=5, random_state=42, n_init=15)
feat["segment"] = km.fit_predict(Xs)

# Profile each cluster
profile = feat.groupby("segment").agg(
    recency  = ("recency_days", "mean"),
    freq     = ("frequency",    "mean"),
    monetary = ("monetary",     "mean"),
    churn_rt = ("churned",      "mean"),
    n        = ("user_id",      "count"),
).round(1)

# Name clusters by business logic
clv_score = profile["freq"] * profile["monetary"] / profile["recency"].clip(1)
names = {}
names[clv_score.idxmax()]          = "Champions"
names[profile["churn_rt"].idxmax()]= "Sleeping Ghosts"
names[profile["monetary"].idxmin()]= "Casual Dabblers"
remaining = [i for i in range(5) if i not in names]
rem_sorted = profile.loc[remaining].sort_values("churn_rt")
names[remaining[0]] = "Loyal Regulars"
names[remaining[1]] = "At-Risk Players"

feat["segment_name"] = feat["segment"].map(names)

# CLV estimate (90-day horizon, 8% GGR margin)
feat["predicted_txns_90d"] = feat["frequency"] * (90 / feat["tenure_days"].clip(30))
feat["clv_90d"] = (feat["predicted_txns_90d"] * feat["avg_stake"] * 0.08).round(2)
feat["clv_90d"] = np.where(feat["churned"] == 1, feat["clv_90d"] * 0.15, feat["clv_90d"])

feat.to_csv("data/features.csv", index=False)
print("Segment counts:")
print(feat["segment_name"].value_counts().to_string())
print(f"\nAverage CLV (90d GGR): £{feat['clv_90d'].mean():.2f}")
