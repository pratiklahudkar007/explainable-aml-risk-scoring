"""Synthetic AML investigation triage: generation, group splits and evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import make_pipeline

SEED = 42
TARGET = "simulated_alert_label"
GROUP = "account_id"
FEATURES = ["log_amount", "amount_vs_account_median", "transactions_24h",
            "unique_counterparties_7d", "new_counterparty", "account_age_days",
            "night_activity", "channel_change", "prior_alert_count"]

def generate(n_accounts=1500, transactions_per_account=8, seed=SEED):
    """Generate entirely fictitious observations and a noisy latent risk label."""
    if n_accounts < 10 or transactions_per_account < 2:
        raise ValueError("At least 10 accounts and 2 transactions/account required")
    rng = np.random.default_rng(seed)
    n = n_accounts * transactions_per_account
    account = np.repeat(np.arange(n_accounts), transactions_per_account)
    account_location = rng.normal(0, .5, n_accounts)[account]
    account_median = np.exp(rng.normal(6.5, .9, n_accounts))[account]
    amount_ratio = np.exp(rng.normal(0, .85, n) + .12 * account_location)
    age = np.repeat(rng.integers(15, 3000, n_accounts), transactions_per_account)
    amount = account_median * amount_ratio
    velocity = rng.poisson(2.8, n) + 1
    counterparties = rng.poisson(3.5, n) + 1
    new = rng.binomial(1, .23, n)
    night = rng.binomial(1, .18, n)
    change = rng.binomial(1, .12, n)
    prior = rng.poisson(.25, n)
    logit = (-4.9 + .72*np.log1p(amount_ratio) + .13*velocity
             + .08*counterparties + .75*new + .55*night + .60*change
             + .30*prior + .55*(age < 120) + .35*account_location
             + .35*new*change + rng.normal(0, .48, n))
    prob = 1 / (1 + np.exp(-logit))
    label = rng.binomial(1, prob, n)
    frame = pd.DataFrame({
        "transaction_id": [f"TX{i:06d}" for i in range(n)],
        GROUP: [f"A{i:05d}" for i in account],
        "amount": amount.round(2), "log_amount": np.log1p(amount),
        "amount_vs_account_median": amount_ratio, "transactions_24h": velocity,
        "unique_counterparties_7d": counterparties, "new_counterparty": new,
        "account_age_days": age, "night_activity": night,
        "channel_change": change, "prior_alert_count": prior, TARGET: label,
    })
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)

def grouped_split(frame, seed=SEED):
    outer = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed)
    d, h = next(outer.split(frame, groups=frame[GROUP]))
    dev, holdout = frame.iloc[d], frame.iloc[h]
    inner = GroupShuffleSplit(n_splits=1, test_size=.20, random_state=seed + 1)
    t, v = next(inner.split(dev, groups=dev[GROUP]))
    return tuple(x.reset_index(drop=True) for x in (dev.iloc[t], dev.iloc[v], holdout))

def robust_outlier_summary(train):
    rows = []
    for col in FEATURES:
        x = train[col].astype(float)
        median = float(x.median())
        mad = float((x-median).abs().median())
        std = float(x.std(ddof=0))
        z = (x-x.mean())/std if std else np.zeros(len(x))
        robust_z = .6745*(x-median)/mad if mad else None
        rows.append({"feature":col,"mean":x.mean(),"std_dev":std,
                     "median":median,"mad":mad,"q05":x.quantile(.05),
                     "q95":x.quantile(.95),"classical_z_gt_3_rate":float(np.mean(np.abs(z)>3)),
                     "robust_z_gt_3_5_rate":float(np.mean(np.abs(robust_z)>3.5)) if robust_z is not None else None})
    return pd.DataFrame(rows)

def top_indices(score, capacity):
    score = np.asarray(score, dtype=float)
    if not np.isfinite(score).all() or not 1 <= capacity <= len(score):
        raise ValueError("Scores must be finite and capacity between 1 and len(score)")
    return np.argsort(-score, kind="stable")[:capacity]

def metrics(y, score, capacity, probability=False):
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    top = top_indices(score, capacity)
    tp = int(y[top].sum())
    return {
        "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "review_capacity": int(capacity), "true_positives_at_capacity": tp,
        "false_positives_at_capacity": int(capacity-tp),
        "precision_at_capacity": float(tp/capacity),
        "recall_at_capacity": float(tp/y.sum()),
        "prevalence": float(y.mean()),
        "brier_score": float(brier_score_loss(y, score)) if probability else None,
    }

def rule_score(df, reference):
    # Analyst-readable demonstration baseline, not a real institution's rules.
    values = []
    for col in FEATURES:
        ref = reference[col]
        if ref.nunique() > 2:
            scale = max(float(ref.quantile(.75)-ref.quantile(.25)), .1)
            delta = (df[col]-ref.median())/scale
            if col == "account_age_days":
                delta = -delta
            values.append(np.clip(delta,0,4))
        else:
            values.append(df[col].astype(float))
    return np.asarray(pd.concat(values, axis=1).mean(axis=1))

def isolation_scores(train, test):
    model = make_pipeline(RobustScaler(), IsolationForest(n_estimators=100,random_state=SEED,n_jobs=1))
    model.fit(train[FEATURES])
    return -model.decision_function(test[FEATURES])

def queue_with_reasons(test, scores, predict_proba, reference, capacity):
    """Rank for human review; perturb features toward a training median.
    Delta is local sensitivity, not SHAP, causal attribution or additive.
    """
    idx = top_indices(scores, capacity)
    x = test.iloc[idx][FEATURES].reset_index(drop=True)
    base = scores[idx]
    sensitivity = {}
    for col in FEATURES:
        changed = x.copy()
        changed[col] = reference[col].median()
        sensitivity[col] = base - predict_proba(changed)
    delta = pd.DataFrame(sensitivity)
    reason = []
    for _, row in delta.iterrows():
        ranked = row[row > 0.0001].sort_values(ascending=False).head(3)
        reason.append("; ".join(f"{k}: +{v:.4f}" for k,v in ranked.items()) or "No positive single-feature sensitivity")
    result = test.iloc[idx][["transaction_id",GROUP,"amount"]].reset_index(drop=True)
    result["risk_score"] = base
    result["reason_codes"] = reason
    result["review_status"] = "needs_human_review"
    return result
