"""
Investigator queue and model health.

Two audiences, two tabs, and they want opposite things.

An INVESTIGATOR wants a ranked list and a reason. They do not care about
average precision; they care whether the next account on the pile is worth an
hour. So the queue shows what drove each alert, in the language of the
typologies rather than feature names.

A MODEL OWNER wants to know whether the thing is still working, and in
particular whether it has gone blind to one pattern while the aggregate looks
fine. That happened twice in this project's own history, so the health tab
leads with per-typology recall rather than a single headline number.

Reads data/scored.parquet when it exists - written by `python src/model.py`
from the full 50,000-account population. When it does not, as on a fresh
deployment, the page builds a smaller sample itself and says so.
"""

import os

import numpy as np
import pandas as pd
import streamlit as st

SCORED = "data/scored.parquet"
CTR_THRESHOLD = 10_000

st.set_page_config(page_title="AML Transaction Monitoring",
                   page_icon="🔍", layout="wide")


DEMO_ACCOUNTS = 15_000


@st.cache_data(show_spinner=False)
def load():
    """
    Use the full scored table if it exists, otherwise build a smaller one.

    Running `python src/model.py` writes data/scored.parquet from the full
    50,000-account population. That file is 4 MB of binary and is NOT
    committed, so a deployment that only has the repository has to make its
    own.

    It makes a smaller one on purpose. The full population is 10.9 million
    transactions and about 220 MB in memory, which does not fit comfortably in
    the gigabyte a free host provides. 15,000 accounts at the same honest 0.4%
    rate is roughly 3.2 million transactions and 60 suspicious accounts -
    enough to show how the queue behaves, too few to quote a recall figure
    from. The app says so rather than letting the smaller numbers be mistaken
    for the ones in the README.
    """
    if os.path.exists(SCORED):
        try:
            return pd.read_parquet(SCORED), False
        except Exception:
            # A present-but-unreadable file - a partial write, an interrupted
            # run, a bad upload - must not take the page down. Fall through
            # and build the sample, exactly as if the file were absent.
            pass

    import sys
    sys.path.insert(0, "src")
    import tempfile
    import generate as G
    import features as F
    import model as M

    tmp = tempfile.mkdtemp()
    txns, accounts = G.generate(n_accounts=DEMO_ACCOUNTS)
    tp, ap = f"{tmp}/t.parquet", f"{tmp}/a.parquet"
    txns.to_parquet(tp, index=False)
    accounts.to_parquet(ap, index=False)
    del txns, accounts

    df = F.build_from(tp, ap).reset_index(drop=True)
    feats = F.feature_columns(df)
    df["score"] = M.out_of_fold_scores(df[feats], df["is_suspicious"].to_numpy())
    df["rank"] = df["score"].rank(ascending=False, method="first").astype(int)
    return df.sort_values("rank").reset_index(drop=True), True


def explain(row: pd.Series) -> str:
    """
    Why this account is on the pile, in words an investigator can act on.

    Deliberately rule-shaped rather than a SHAP plot. An investigator opening
    an alert needs to know what to go and look at; a feature-attribution chart
    tells them what the model weighted, which is a different question and not
    the one in front of them.
    """
    reasons = []
    if row.get("n_cash_near_threshold", 0) >= 3:
        reasons.append(
            f"{int(row['n_cash_near_threshold'])} cash deposits just under "
            f"${CTR_THRESHOLD:,} — possible structuring")
    if row.get("n_senders", 0) >= 20 and row.get("top_sender_share", 1) < 0.25:
        reasons.append(
            f"{int(row['n_senders'])} distinct senders with no dominant one — "
            f"possible fan-in")
    if 0.9 <= row.get("debit_credit_ratio", 0) <= 1.1 and row.get("net_retention", 1) < 0.15:
        reasons.append(
            "money in and out in near-equal amounts with little retained — "
            "possible pass-through")
    if row.get("burst_ratio", 0) > 2.5:
        reasons.append("activity concentrated in a short window")
    if not reasons:
        reasons.append(
            "no single rule fired; ranked on the combination of features")
    return " · ".join(reasons)


df, is_demo = load()

# The alert budget has to scale with the population, not sit at a fixed 250.
# A budget of 250 against 50,000 accounts reviews 0.5% of the book; the same
# 250 against a 15,000-account sample reviews four times every suspicious
# account in it and makes precision read like failure.
DEFAULT_BUDGET = max(25, int(round(len(df) * 0.005 / 25)) * 25)
MAX_BUDGET = max(50, min(1000, len(df) // 10))

st.title("AML Transaction Monitoring")
st.caption(
    "Synthetic data throughout. No real customer or transaction data is used "
    "anywhere in this project, and it is not connected to any institution."
)

if is_demo:
    st.warning(
        f"**Reduced sample.** The full scored table was not found, so this "
        f"page built its own from {DEMO_ACCOUNTS:,} accounts rather than the "
        f"50,000 used for the published results — the full population needs "
        f"more memory than free hosting provides. That leaves about 60 "
        f"suspicious accounts here, which is enough to show how the queue "
        f"behaves and too few to quote a recall figure from. The headline "
        f"numbers in the README come from the full run: `python src/model.py`.",
        icon="⚠️")

queue_tab, health_tab = st.tabs(["Investigator queue", "Model health"])

# ----------------------------------------------------------------- queue

with queue_tab:
    left, right = st.columns([1, 3])

    with left:
        budget = st.slider(
            "Alert budget (accounts reviewed)", 25, MAX_BUDGET, DEFAULT_BUDGET, step=25,
            help="A financial crime team reviews a fixed number of alerts. "
                 "This is the constraint the model is tuned against, not an "
                 "afterthought.")

    top = df.nsmallest(budget, "rank").copy()
    hits = int(top["is_suspicious"].sum())

    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Alerts", f"{budget:,}")
        c2.metric("Confirmed suspicious", f"{hits}",
                  help="Known only because this is synthetic data. In "
                       "production this is the SAR outcome and it arrives "
                       "weeks or months later.")
        c3.metric("Precision", f"{hits / budget:.1%}")

    st.caption(
        f"At this budget an investigator works through "
        f"{(budget - hits) / hits:.1f} false positives for every real case."
        if hits else "No confirmed cases at this budget.")

    st.divider()

    show = top.head(50)
    for _, row in show.iterrows():
        flag = "🔴" if row["is_suspicious"] else "⚪"
        with st.expander(
                f"{flag}  Rank {int(row['rank'])} · account "
                f"{int(row['account_code'])} · score {row['score']:.4f}"):
            st.write(f"**Why it is here:** {explain(row)}")
            cols = st.columns(4)
            cols[0].metric("Transactions", f"{int(row['n_txn']):,}")
            cols[1].metric("Distinct senders", f"{int(row['n_senders']):,}")
            cols[2].metric("Near-threshold cash",
                           f"{int(row.get('n_cash_near_threshold', 0))}")
            cols[3].metric("Account age", f"{int(row['tenure_days'])}d")
            if row["is_suspicious"]:
                st.success(f"Confirmed: {row['typology']}")
            elif row["segment"] != "retail":
                st.info(
                    f"False positive — this is a legitimate "
                    f"**{row['segment'].replace('_', ' ')}**, which is the "
                    f"category of account that makes this problem hard.")

    st.caption("Showing the first 50 of the queue.")

# ---------------------------------------------------------------- health

with health_tab:
    st.subheader("Recall by typology")
    st.caption(
        "Led with deliberately. An aggregate recall of 78% once hid a "
        "pass-through recall of 40%, and a later model lost structuring "
        "entirely while average precision moved only a few points. A single "
        "headline number cannot show a system going blind to one pattern."
    )

    budget_h = st.slider("Alert budget", 25, MAX_BUDGET, DEFAULT_BUDGET, step=25,
                         key="health_budget")
    alerted = set(df.nsmallest(budget_h, "rank")["account_code"])

    rows = []
    for typ, grp in df[df.is_suspicious == 1].groupby("typology"):
        caught = grp["account_code"].isin(alerted).sum()
        rows.append({
            "Typology": typ,
            "Cases": len(grp),
            "Caught": int(caught),
            "Recall": caught / len(grp),
        })
    recall_df = pd.DataFrame(rows).sort_values("Recall", ascending=False)

    st.dataframe(
        recall_df.style.format({"Recall": "{:.1%}"})
        .background_gradient(subset=["Recall"], cmap="RdYlGn", vmin=0, vmax=1),
        use_container_width=True, hide_index=True)

    worst = recall_df.iloc[-1]
    if worst["Recall"] < 0.6:
        st.error(
            f"**{worst['Typology']}** is detected at {worst['Recall']:.0%}. "
            f"The operational conclusion is not 'improve the model' — it is "
            f"that this system should not be relied upon for that typology, "
            f"and it needs a different control.")

    st.divider()

    st.subheader("What the queue is made of")
    st.caption(
        "False positives are not noise, they are specific kinds of legitimate "
        "business. Knowing which kind is what tells you whether the model is "
        "confused or the book has changed.")
    comp = (df.nsmallest(budget_h, "rank")["segment"]
            .value_counts().rename_axis("Segment").reset_index(name="Alerts"))
    st.dataframe(comp, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("Score distribution")
    st.caption(
        "Note the scale. 99.6% of accounts sit near zero, which is why "
        "population-level drift monitoring is blind here: binning by density "
        "spends every bin on that mass and none on the tail where the alerts "
        "come from.")
    hist = np.histogram(df["score"], bins=50)
    st.bar_chart(pd.DataFrame({"accounts": hist[0]},
                              index=np.round(hist[1][:-1], 4)))

    st.divider()
    st.subheader("Promotion history")
    log = "registry/history.jsonl"
    if os.path.exists(log):
        entries = [pd.read_json(log, lines=True)]
        hist_df = entries[0]
        st.dataframe(
            pd.DataFrame({
                "When": hist_df["timestamp"],
                "Run": hist_df["label"],
                "Decision": hist_df["decision"].apply(
                    lambda d: "PROMOTED" if d["promote"] else "BLOCKED"),
                "Failed gates": hist_df["decision"].apply(
                    lambda d: ", ".join(d["failed_gates"]) or "—"),
            }), use_container_width=True, hide_index=True)
    else:
        st.info("No promotion history yet — run `python src/retrain.py`.")
