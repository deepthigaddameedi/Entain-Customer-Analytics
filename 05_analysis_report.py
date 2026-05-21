"""
Entain Customer Analytics — Full Analysis Report Generator
==========================================================
Generates all charts and summary tables, saved to reports/
Run this after 01-04 scripts have been executed.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os, json

os.makedirs("reports", exist_ok=True)
feat = pd.read_csv("data/features.csv")
with open("data/model_results.json") as f:
    res = json.load(f)
fi = pd.read_csv("data/feature_importance.csv")

PALETTE = {
    "Champions":      "#1a472a",
    "Loyal Regulars": "#2196F3",
    "At-Risk Players":"#FF9800",
    "Casual Dabblers":"#9C27B0",
    "Sleeping Ghosts":"#F44336",
}

# ─── Fig 1: RFM Distribution by Segment ─────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("RFM Distribution by Segment", fontsize=16, fontweight="bold", y=1.01)
for ax, (col, label) in zip(axes, [("recency_days","Recency (days since last bet)"),
                                     ("frequency","Frequency (total bets placed)"),
                                     ("monetary","Monetary (total stakes £)")]):
    for seg, color in PALETTE.items():
        data = feat[feat["segment_name"]==seg][col].clip(upper=feat[col].quantile(0.98))
        ax.hist(data, bins=25, alpha=0.55, color=color, label=seg, density=True)
    ax.set_xlabel(label); ax.set_ylabel("Density"); ax.set_title(col.replace("_"," ").title())
    ax.spines[["top","right"]].set_visible(False)
handles = [mpatches.Patch(color=c,label=s) for s,c in PALETTE.items()]
fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5,-0.05), frameon=False)
plt.tight_layout()
plt.savefig("reports/fig1_rfm_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 1 saved")

# ─── Fig 2: Segment Bubble Chart (Monetary vs Recency, size=Frequency) ───
fig, ax = plt.subplots(figsize=(10, 7))
for seg, color in PALETTE.items():
    d = feat[feat["segment_name"]==seg]
    ax.scatter(d["recency_days"].clip(0,400), d["monetary"].clip(0,5000),
               s=d["frequency"].clip(0,80)*4, alpha=0.3, color=color, label=seg, edgecolors="none")
seg_means = feat.groupby("segment_name")[["recency_days","monetary","frequency"]].mean()
for seg, row in seg_means.iterrows():
    ax.annotate(seg, (min(row["recency_days"],380), min(row["monetary"],4800)),
                fontsize=10, fontweight="bold", color=PALETTE[seg],
                xytext=(8,4), textcoords="offset points")
ax.set_xlabel("Recency (days since last bet)", fontsize=12)
ax.set_ylabel("Total Stakes £", fontsize=12)
ax.set_title("Customer Segments — Bubble Chart\n(size = frequency)", fontsize=14, fontweight="bold")
ax.spines[["top","right"]].set_visible(False)
handles = [mpatches.Patch(color=c,label=s) for s,c in PALETTE.items()]
ax.legend(handles=handles, loc="upper right", frameon=False)
plt.tight_layout()
plt.savefig("reports/fig2_segment_bubble.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 2 saved")

# ─── Fig 3: Segment Profile Heatmap ──────────────────────────────────────
metrics = ["recency_days","frequency","monetary","churn_probability","clv_90d",
           "avg_session_dur","conversion_rate","bonus_rate"]
labels  = ["Recency\n(days)","Frequency","Monetary\n(£)","Churn\nProb",
           "CLV 90d\n(£)","Session\nDuration","Conversion\nRate","Bonus\nRate"]
profile = feat.groupby("segment_name")[metrics].mean()
seg_order = ["Champions","Loyal Regulars","At-Risk Players","Casual Dabblers","Sleeping Ghosts"]
profile = profile.loc[[s for s in seg_order if s in profile.index]]
norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)

fig, ax = plt.subplots(figsize=(12, 5))
im = ax.imshow(norm.values, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
ax.set_xticks(range(len(labels)));   ax.set_xticklabels(labels, fontsize=10)
ax.set_yticks(range(len(profile)));  ax.set_yticklabels(profile.index, fontsize=11, fontweight="bold")
for i in range(len(profile)):
    for j, m in enumerate(metrics):
        val = profile.iloc[i][m]
        fmt = f"{val:.0f}" if val > 10 else f"{val:.2f}"
        ax.text(j, i, fmt, ha="center", va="center", fontsize=9, color="black")
ax.set_title("Segment Profile Heatmap  (green = high, red = low)", fontsize=13, fontweight="bold", pad=12)
plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
plt.tight_layout()
plt.savefig("reports/fig3_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 3 saved")

# ─── Fig 4: Feature Importance ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
top = fi.head(12)
colors = ["#1a472a" if i < 3 else "#2196F3" if i < 6 else "#9E9E9E" for i in range(len(top))]
ax.barh(top["feature"][::-1], top["importance"][::-1], color=colors[::-1], edgecolor="none")
ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)", fontsize=11)
ax.set_title("Churn Model — Top 12 Features", fontsize=13, fontweight="bold")
ax.spines[["top","right","left"]].set_visible(False)
ax.axvline(0, color="gray", linewidth=0.5)
plt.tight_layout()
plt.savefig("reports/fig4_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 4 saved")

# ─── Fig 5: Retention Action Allocation ──────────────────────────────────
action_colors = {
    "VIP Early Access":      "#1a472a",
    "Loyalty Reward":        "#2196F3",
    "Retention Offer":       "#FF9800",
    "Low-Cost Nudge":        "#9C27B0",
    "Standard Engagement":   "#607D8B",
    "No Spend — Let Go":     "#F44336",
}
action_counts = feat["retention_action"].value_counts()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
bars = ax1.bar(action_counts.index, action_counts.values,
               color=[action_colors.get(a,"gray") for a in action_counts.index],
               edgecolor="none")
ax1.set_xticklabels(action_counts.index, rotation=30, ha="right", fontsize=10)
ax1.set_ylabel("Number of Users"); ax1.set_title("Retention Actions — User Allocation", fontweight="bold")
ax1.spines[["top","right"]].set_visible(False)
for b in bars:
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+15,
             f"{int(b.get_height()):,}", ha="center", va="bottom", fontsize=9)

clv_by_action = feat.groupby("retention_action")["clv_90d"].mean().reindex(action_counts.index)
ax2.barh(clv_by_action.index[::-1], clv_by_action.values[::-1],
         color=[action_colors.get(a,"gray") for a in clv_by_action.index[::-1]],
         edgecolor="none")
ax2.set_xlabel("Average 90-day CLV (£)"); ax2.set_title("Avg CLV by Retention Action", fontweight="bold")
ax2.spines[["top","right","left"]].set_visible(False)
plt.tight_layout()
plt.savefig("reports/fig5_retention_actions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 5 saved")

# ─── Fig 6: CLV Distribution ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
for seg, color in PALETTE.items():
    data = feat[feat["segment_name"]==seg]["clv_90d"].clip(0, 500)
    ax.hist(data, bins=30, alpha=0.55, color=color, label=seg, density=True)
ax.set_xlabel("Predicted 90-day CLV (£)"); ax.set_ylabel("Density")
ax.set_title("Customer Lifetime Value Distribution by Segment", fontsize=13, fontweight="bold")
ax.spines[["top","right"]].set_visible(False)
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig("reports/fig6_clv_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 6 saved")

print("\n✅  All charts saved to reports/")
