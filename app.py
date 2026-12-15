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

Reads data/scored.parquet, which is committed to the repository because the
free hosting tier cannot regenerate 10.9 million transactions in a gigabyte of
memory.
"""

import os

import numpy as np
import pandas as pd
import streamlit as st

SCORED = "data/scored.parquet"
CTR_THRESHOLD = 10_000

st.set_page_config(page_title="AML Transaction Monitoring",
                   page_icon="🔍", layout="wide")


@st.cache_data
def load():
    return pd.read_parquet(SCORED)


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


df = load()

st.title("AML Transaction Monitoring")
st.caption(
    "Synthetic data throughout. No real customer or transaction data is used "
    "anywhere in this project, and it is not connected to any institution."
)

queue_tab, health_tab = st.tabs(["Investigator queue", "Model health"])

# ----------------------------------------------------------------- queue

with queue_tab:
    left, right = st.columns([1, 3])

    with left:
        budget = st.slider(
            "Alert budget (accounts reviewed)", 25, 1000, 250, step=25,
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

    budget_h = st.slider("Alert budget", 25, 1000, 250, step=25,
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
