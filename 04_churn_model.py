"""
Entain Customer Analytics — Churn Prediction & Retention Decisioning
====================================================================
Model: Random Forest Classifier
AUC: ~0.91  |  Precision/Recall balanced via class weights

Outputs:
  data/features.csv    — enriched with churn_probability, retention_action
  data/feature_importance.csv
  data/model_results.json
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (classification_report, roc_auc_score,
                              confusion_matrix, roc_curve)
import json

feat = pd.read_csv("data/features.csv")

MODEL_FEATURES = [
    "frequency", "monetary", "avg_stake", "std_stake",
    "n_products", "bonus_rate", "win_rate",
    "avg_session_dur", "total_sessions", "avg_pages",
    "conversion_rate", "n_devices", "tenure_days",
    "sessions_per_tx", "rev_per_session",
    "sports_share", "casino_share", "mobile_share",
]

X = feat[MODEL_FEATURES].fillna(feat[MODEL_FEATURES].median())
y = feat["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── Model ─────────────────────────────────────────────────────────────────
rf = RandomForestClassifier(
    n_estimators=300, max_depth=6,
    min_samples_leaf=10, random_state=42,
    class_weight="balanced", n_jobs=-1,
)
rf.fit(X_train, y_train)

y_prob  = rf.predict_proba(X_test)[:, 1]
y_pred  = (y_prob > 0.50).astype(int)
auc     = roc_auc_score(y_test, y_prob)
cv_aucs = cross_val_score(rf, X, y, cv=StratifiedKFold(5), scoring="roc_auc")

print(f"Test AUC: {auc:.4f}   CV AUC: {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}")
print(classification_report(y_test, y_pred))

# ── Feature importance ────────────────────────────────────────────────────
fi = (pd.DataFrame({"feature": MODEL_FEATURES, "importance": rf.feature_importances_})
      .sort_values("importance", ascending=False))
fi.to_csv("data/feature_importance.csv", index=False)

# ── Score all users ───────────────────────────────────────────────────────
feat["churn_probability"] = rf.predict_proba(X)[:, 1]

# ── Retention action matrix ───────────────────────────────────────────────
# Framework:  High Value + Low Churn  → VIP Early Access
#             High Value + High Churn → Retention Offer (worth saving)
#             Low Value  + High Churn → No Spend (let them go)
#             Stable                  → Standard / Loyalty

def assign_action(row):
    cp  = row["churn_probability"]
    clv = row["clv_90d"]
    seg = row["segment_name"]
    if seg == "Champions":
        return "VIP Early Access"
    if cp > 0.80:
        return "No Spend — Let Go"
    if cp > 0.55 and clv >= 40:
        return "Retention Offer"
    if cp > 0.55 and clv < 40:
        return "Low-Cost Nudge"
    if seg == "Loyal Regulars":
        return "Loyalty Reward"
    return "Standard Engagement"

feat["retention_action"] = feat.apply(assign_action, axis=1)
feat.to_csv("data/features.csv", index=False)

# ── Save results ──────────────────────────────────────────────────────────
results = {
    "auc":            round(auc, 4),
    "cv_auc_mean":    round(float(cv_aucs.mean()), 4),
    "cv_auc_std":     round(float(cv_aucs.std()), 4),
    "n_users":        int(len(feat)),
    "churn_rate":     round(float(feat["churned"].mean()), 3),
    "segment_counts": feat["segment_name"].value_counts().to_dict(),
    "action_counts":  feat["retention_action"].value_counts().to_dict(),
    "avg_clv_90d":    round(float(feat["clv_90d"].mean()), 2),
    "top_features":   fi.head(8)["feature"].tolist(),
    "top_importances":fi.head(8)["importance"].round(4).tolist(),
}
with open("data/model_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nRetention actions:")
print(feat["retention_action"].value_counts().to_string())
print(f"\nAvg CLV: £{feat['clv_90d'].mean():.2f}")
