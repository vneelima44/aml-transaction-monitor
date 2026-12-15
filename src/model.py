"""
Detection model and evaluation.

TWO DECISIONS DEFINE THIS FILE.

1. EVALUATION USES CROSS-VALIDATION, NOT A SINGLE HOLD-OUT SPLIT.

   There are 200 suspicious accounts in 50,000. A 70/30 split leaves 60
   positives to evaluate on, and a recall figure computed on 60 cases has
   confidence intervals wide enough to be useless. Five-fold stratified
   cross-validation, with out-of-fold predictions pooled, evaluates against
   all 200 - every account is scored by a model that never saw it in training.

   This costs five model fits instead of one. At this data size that is
   seconds, and it buys an evaluation that can be defended.

2. THE THRESHOLD IS SET BY ALERT CAPACITY, NOT BY F1.

   A financial crime team reviews a fixed number of alerts. The question is
   never "what is the best F1" - it is "given capacity for N reviews, which N
   accounts, and what share of them are real?" A model with excellent AUC that
   fills the queue with false positives is worse than useless: it burns the
   team's capacity and teaches them to ignore alerts.

   So the headline metrics are precision and recall AT A FIXED ALERT BUDGET,
   reported across several budgets because the right one depends on staffing.

Also here: a single-feature-drop diagnostic. Each feature is removed in turn
and the model refitted. If removing one feature collapses performance, that
feature is either the whole signal or a leak, and the difference matters.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402

SEED = 20261214
N_FOLDS = 5

# Alert budgets to report, as a count of accounts out of the whole population.
# A mid-size institution reviews a small fraction of its book per cycle.
ALERT_BUDGETS = [50, 100, 250, 500, 1000]


def _new_model():
    # HistGradientBoosting handles NaN natively, which matters: several
    # features are genuinely NULL rather than zero for accounts with no credit
    # activity, and that distinction should reach the model intact.
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=SEED,
    )


def out_of_fold_scores(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Every account scored by a model that never trained on it."""
    oof = np.zeros(len(X), dtype=float)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for train_idx, test_idx in skf.split(X, y):
        m = _new_model()
        m.fit(X.iloc[train_idx], y[train_idx])
        oof[test_idx] = m.predict_proba(X.iloc[test_idx])[:, 1]
    return oof


def wilson(k: int, n: int, z: float = 1.96):
    """
    Wilson score interval for a proportion.

    Used instead of the normal approximation because the counts here are small
    and the proportions near zero, where the normal interval misbehaves and can
    run below zero.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def capacity_report(y: np.ndarray, scores: np.ndarray,
                    budgets=ALERT_BUDGETS) -> pd.DataFrame:
    """Precision and recall at each alert budget, with intervals."""
    order = np.argsort(-scores)
    total_pos = int(y.sum())
    rows = []
    for k in budgets:
        top = order[:k]
        hits = int(y[top].sum())
        p_lo, p_hi = wilson(hits, k)
        r_lo, r_hi = wilson(hits, total_pos)
        rows.append({
            "alerts": k,
            "true_positives": hits,
            "precision": hits / k,
            "precision_95ci": f"{p_lo:.3f}-{p_hi:.3f}",
            "recall": hits / total_pos,
            "recall_95ci": f"{r_lo:.3f}-{r_hi:.3f}",
            "false_positives_per_hit": (k - hits) / hits if hits else float("inf"),
        })
    return pd.DataFrame(rows)


def per_typology_recall(df: pd.DataFrame, scores: np.ndarray,
                        budget: int) -> pd.DataFrame:
    """
    Which patterns does the model actually find?

    An aggregate recall figure can hide that one typology is never caught.
    That matters operationally: a monitoring system blind to structuring is not
    "90% effective", it is ineffective against structuring.
    """
    order = np.argsort(-scores)
    alerted = set(order[:budget].tolist())
    rows = []
    for typ, grp in df[df.is_suspicious == 1].groupby("typology"):
        idx = grp.index.to_numpy()
        hits = sum(1 for i in idx if i in alerted)
        lo, hi = wilson(hits, len(idx))
        rows.append({
            "typology": typ,
            "n": len(idx),
            "caught": hits,
            "recall": hits / len(idx),
            "recall_95ci": f"{lo:.3f}-{hi:.3f}",
        })
    return pd.DataFrame(rows).sort_values("recall", ascending=False)


def single_feature_drop(X: pd.DataFrame, y: np.ndarray,
                        baseline_auc: float) -> pd.DataFrame:
    """
    Drop each feature in turn, refit, and record the change in AUC.

    A feature whose removal collapses performance is carrying the outcome. It
    is then either the genuine dominant signal or a leak, and the only way to
    tell is to ask whether it could have been known at scoring time. On the
    HMDA capstone this diagnostic took an implausible 0.99 AUC down to an
    honest 0.82.
    """
    rows = []
    for col in X.columns:
        reduced = X.drop(columns=[col])
        auc = roc_auc_score(y, out_of_fold_scores(reduced, y))
        rows.append({
            "dropped": col,
            "auc_without": auc,
            "delta": auc - baseline_auc,
        })
    return pd.DataFrame(rows).sort_values("delta")


if __name__ == "__main__":
    import time

    df = pd.read_parquet("data/features.parquet").reset_index(drop=True)
    feats = F.feature_columns(df)
    X, y = df[feats], df["is_suspicious"].to_numpy()

    t0 = time.time()
    oof = out_of_fold_scores(X, y)
    elapsed = time.time() - t0

    auc = roc_auc_score(y, oof)
    ap = average_precision_score(y, oof)

    print(f"accounts            {len(df):,}")
    print(f"suspicious          {int(y.sum())} ({y.mean():.3%})")
    print(f"features            {len(feats)}")
    print(f"{N_FOLDS}-fold OOF in      {elapsed:.1f}s")
    print()
    print(f"ROC AUC             {auc:.4f}")
    print(f"Average precision   {ap:.4f}   (baseline = base rate {y.mean():.4f})")
    print()
    print("Average precision is the honest headline here, not AUC. At a 0.4%")
    print("base rate, AUC flatters: ranking almost all of the 49,800 normal")
    print("accounts correctly is easy and tells you little about the queue.")
    print()
    print("PRECISION AND RECALL AT A FIXED ALERT BUDGET")
    print(capacity_report(y, oof).to_string(index=False))
    print()
    print("RECALL BY TYPOLOGY, at a 250-alert budget")
    print(per_typology_recall(df, oof, 250).to_string(index=False))

    # The repository does not carry generated data, and git does not track
    # empty directories, so a fresh clone has no data/ to write into.
    os.makedirs("data", exist_ok=True)
    np.save("data/oof_scores.npy", oof)

    # Scored table for the dashboard.
    #
    # Committed to the repository, unlike the raw data, because the deployed
    # app has roughly a gigabyte of memory and cannot regenerate 10.9 million
    # transactions. 50,000 rows of scores and the features an investigator
    # actually reads is about 2 MB.
    #
    # `typology` and `segment` are included for the model-health view only.
    # Neither is knowable at scoring time and neither is a feature - they are
    # the answer, kept here so the dashboard can show WHY an alert fired and
    # what the queue is made of.
    export_cols = [
        "account_code", "tenure_days", "n_txn",
        "n_near_threshold", "n_cash_near_threshold", "near_threshold_share",
        "n_senders", "n_counterparties", "top_sender_share",
        "debit_credit_ratio", "net_retention", "burst_ratio",
        "cash_share", "wire_share", "max_amount", "total_value",
        "typology", "segment", "is_suspicious",
    ]
    scored = df[[c for c in export_cols if c in df.columns]].copy()
    scored["score"] = oof
    scored["rank"] = scored["score"].rank(ascending=False, method="first").astype(int)
    scored.sort_values("rank").to_parquet("data/scored.parquet", index=False)
    print()
    print(f"wrote data/scored.parquet  ({len(scored):,} rows) for the dashboard")
