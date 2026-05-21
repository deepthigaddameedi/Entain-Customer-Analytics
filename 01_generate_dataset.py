"""
Entain Customer Analytics — Dataset Generation
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

RNG = np.random.default_rng(42)
os.makedirs("data", exist_ok=True)

N_USERS    = 10_000
SIM_START  = datetime(2022, 1, 1)
SIM_END    = datetime(2024, 3, 31)
TOTAL_DAYS = (SIM_END - SIM_START).days

ARCHETYPES = {
    "high_roller":    {"share": 0.05, "avg_txn": 280, "freq_per_month": 18, "churn_prob": 0.12},
    "regular_bettor": {"share": 0.20, "avg_txn": 65,  "freq_per_month": 8,  "churn_prob": 0.25},
    "casual_player":  {"share": 0.35, "avg_txn": 22,  "freq_per_month": 3,  "churn_prob": 0.50},
    "bonus_hunter":   {"share": 0.15, "avg_txn": 18,  "freq_per_month": 6,  "churn_prob": 0.60},
    "dormant_risk":   {"share": 0.15, "avg_txn": 30,  "freq_per_month": 1,  "churn_prob": 0.80},
    "vip_loyal":      {"share": 0.10, "avg_txn": 500, "freq_per_month": 22, "churn_prob": 0.05},
}

PRODUCTS = ["sports_betting","casino_slots","live_casino","poker","virtual_sports"]
CHANNELS = ["mobile_app","desktop_web","tablet"]
COUNTRIES= ["UK","IE","AU","NZ","DE","IT"]
PAYMENT  = ["card","paypal","bank_transfer","crypto","neteller"]

arch_labels = list(ARCHETYPES.keys())
arch_probs  = [ARCHETYPES[a]["share"] for a in arch_labels]
user_archetypes = RNG.choice(arch_labels, size=N_USERS, p=arch_probs)
reg_offsets     = RNG.integers(0, TOTAL_DAYS - 60, size=N_USERS)
reg_dates       = [SIM_START + timedelta(days=int(d)) for d in reg_offsets]

users = pd.DataFrame({
    "user_id":        [f"U{i:05d}" for i in range(N_USERS)],
    "archetype":      user_archetypes,
    "reg_date":       reg_dates,
    "country":        RNG.choice(COUNTRIES, size=N_USERS),
    "age":            RNG.integers(21, 72, size=N_USERS),
    "gender":         RNG.choice(["M","F","NB"], size=N_USERS, p=[0.62,0.35,0.03]),
    "channel_pref":   RNG.choice(CHANNELS, size=N_USERS, p=[0.58,0.34,0.08]),
    "payment_method": RNG.choice(PAYMENT, size=N_USERS),
    "promo_sensitive":RNG.choice([True,False], size=N_USERS, p=[0.4,0.6]),
    "kyc_verified":   RNG.choice([True,False], size=N_USERS, p=[0.88,0.12]),
})

tx_rows = []
for _, u in users.iterrows():
    arch = ARCHETYPES[u["archetype"]]
    days_active = (SIM_END - u["reg_date"]).days
    churned = RNG.random() < arch["churn_prob"]
    last_tx_day = int(RNG.integers(30, max(31, days_active))) if churned else days_active
    total_txns  = max(1, int(RNG.poisson(arch["freq_per_month"] * (last_tx_day / 30))))

    for _ in range(total_txns):
        day_offset = RNG.integers(0, max(1, last_tx_day))
        tx_date    = u["reg_date"] + timedelta(days=int(day_offset))
        if tx_date > SIM_END:
            continue
        amount = max(1.0, float(RNG.normal(arch["avg_txn"], arch["avg_txn"] * 0.45)))
        won    = RNG.random() < 0.46
        if u["archetype"] in ("high_roller","vip_loyal"):
            product = RNG.choice(["live_casino","poker","sports_betting"], p=[0.35,0.35,0.30])
        else:
            product = RNG.choice(PRODUCTS)
        tx_rows.append({
            "tx_id":      f"T{len(tx_rows):08d}",
            "user_id":    u["user_id"],
            "tx_date":    tx_date.date(),
            "product":    product,
            "stake":      round(amount, 2),
            "net_pl":     round(amount * (1.84 if won else -1.0), 2),
            "won":        won,
            "channel":    u["channel_pref"] if RNG.random() < 0.78 else RNG.choice(CHANNELS),
            "country":    u["country"],
            "payment":    u["payment_method"],
            "bonus_used": RNG.random() < (0.55 if u["promo_sensitive"] else 0.15),
            "archetype":  u["archetype"],
        })

tx_df = pd.DataFrame(tx_rows)
tx_df["tx_date"] = pd.to_datetime(tx_df["tx_date"])
tx_df.to_csv("data/raw_transactions.csv", index=False)

sess_rows = []
for _, u in users.iterrows():
    arch = ARCHETYPES[u["archetype"]]
    days_active = (SIM_END - u["reg_date"]).days
    n_sessions = max(1, int(RNG.poisson(arch["freq_per_month"] * 1.4 * (days_active / 30))))
    for _ in range(min(n_sessions, 300)):
        day_off  = RNG.integers(0, max(1, days_active))
        sess_dt  = u["reg_date"] + timedelta(days=int(day_off), hours=int(RNG.integers(6,23)), minutes=int(RNG.integers(0,59)))
        if sess_dt > SIM_END: continue
        duration = max(1, int(RNG.lognormal(3.8, 0.9)))
        sess_rows.append({
            "session_id":     f"S{len(sess_rows):09d}",
            "user_id":        u["user_id"],
            "session_start":  sess_dt,
            "duration_sec":   duration,
            "pages_viewed":   max(1, int(duration / 45)),
            "device":         u["channel_pref"] if RNG.random() < 0.75 else RNG.choice(CHANNELS),
            "product_viewed": RNG.choice(PRODUCTS),
            "converted":      RNG.random() < 0.62,
        })

sess_df = pd.DataFrame(sess_rows)
sess_df["session_start"] = pd.to_datetime(sess_df["session_start"])
sess_df.to_csv("data/raw_sessions.csv", index=False)
users.to_csv("data/users.csv", index=False)
print(f"Transactions: {len(tx_df):,}  |  Sessions: {len(sess_df):,}  |  Users: {len(users):,}")
