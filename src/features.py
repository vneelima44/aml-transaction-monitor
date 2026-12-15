"""
Account-level feature engineering.

Turns 10.8 million transactions into one row per account. This is where the
typologies either become detectable or do not, so each feature below exists to
express a specific hypothesis about a specific laundering pattern, not because
it was convenient to compute.

Written as DuckDB SQL rather than pandas, for two reasons. It is the shape this
work takes in a real institution - the aggregation happens in the warehouse,
not on an analyst's laptop - and the SQL is standard enough (window functions,
CTEs, conditional aggregates) that moving it to Snowflake or BigQuery is a
connection change rather than a rewrite.

WHAT IS DELIBERATELY NOT A FEATURE
    account_code  - an identifier. Including it lets the model memorise which
                    accounts are labelled, which is the textbook leak.
    typology      - the label's own detail. Using it would be circular.
    is_suspicious - the label.

The suspicious accounts occupy the highest account_code values by construction
(see generate.py), so account_code is not merely useless here, it is a perfect
predictor and would hand the model the answer. That is exactly the class of
mistake the single-feature-drop check at the bottom of this file looks for.
"""

import os

import duckdb
import pandas as pd

CTR_THRESHOLD = 10_000

FEATURE_SQL_TEMPLATE = f"""
WITH base AS (
    SELECT
        account_code,
        day,
        amount,
        direction,
        counterparty,
        channel
    FROM read_parquet('{{txn_path}}')
),

-- One row per account: volume, value and channel mix.
volume AS (
    SELECT
        account_code,
        COUNT(*)                                        AS n_txn,
        COUNT(DISTINCT day)                             AS active_days,
        MAX(day) - MIN(day) + 1                         AS span_days,
        SUM(amount)                                     AS total_value,
        AVG(amount)                                     AS mean_amount,
        MEDIAN(amount)                                  AS median_amount,
        MAX(amount)                                     AS max_amount,
        STDDEV_POP(amount)                              AS sd_amount,
        SUM(CASE WHEN channel = 'cash' THEN 1 ELSE 0 END)::DOUBLE
            / COUNT(*)                                  AS cash_share,
        SUM(CASE WHEN channel = 'wire' THEN 1 ELSE 0 END)::DOUBLE
            / COUNT(*)                                  AS wire_share
    FROM base
    GROUP BY account_code
),

-- STRUCTURING. The pattern is deposits deliberately parked below the USD
-- 10,000 Currency Transaction Report threshold. No single transaction looks
-- wrong, so the features have to capture clustering just under the line and
-- the frequency of it.
structuring AS (
    SELECT
        account_code,
        SUM(CASE WHEN direction = 'credit'
                  AND amount BETWEEN {CTR_THRESHOLD} * 0.80
                                 AND {CTR_THRESHOLD} - 1
                 THEN 1 ELSE 0 END)                     AS n_near_threshold,
        SUM(CASE WHEN direction = 'credit'
                  AND channel = 'cash'
                  AND amount BETWEEN {CTR_THRESHOLD} * 0.80
                                 AND {CTR_THRESHOLD} - 1
                 THEN 1 ELSE 0 END)                     AS n_cash_near_threshold,
        -- Share, not just count: 12 near-threshold deposits mean something
        -- different on an account with 20 transactions than on one with 2,000.
        SUM(CASE WHEN direction = 'credit'
                  AND amount BETWEEN {CTR_THRESHOLD} * 0.80
                                 AND {CTR_THRESHOLD} - 1
                 THEN 1 ELSE 0 END)::DOUBLE
            / NULLIF(SUM(CASE WHEN direction = 'credit' THEN 1 ELSE 0 END), 0)
                                                        AS near_threshold_share
    FROM base
    GROUP BY account_code
),

-- PASS-THROUGH. Funds arrive and leave again with little resting balance, so
-- the tells are a debit/credit ratio near 1 and a short gap between the two.
flow AS (
    SELECT
        account_code,
        SUM(CASE WHEN direction = 'credit' THEN amount ELSE 0 END)
                                                        AS total_credit,
        SUM(CASE WHEN direction = 'debit'  THEN amount ELSE 0 END)
                                                        AS total_debit,
        SUM(CASE WHEN direction = 'debit'  THEN amount ELSE 0 END)
            / NULLIF(SUM(CASE WHEN direction = 'credit'
                              THEN amount ELSE 0 END), 0)
                                                        AS debit_credit_ratio,
        -- Net retained as a share of throughput. A pass-through account keeps
        -- almost nothing; an ordinary account accumulates or spends down.
        ABS(SUM(CASE WHEN direction = 'credit' THEN amount
                     ELSE -amount END))
            / NULLIF(SUM(amount), 0)                    AS net_retention
    FROM base
    GROUP BY account_code
),

-- FAN-IN. Many unrelated senders into one account. Raw counterparty count is
-- not enough on its own - a busy legitimate business has many too - so the
-- feature that matters is breadth measured against how long the account has
-- existed, and how concentrated the inbound flow is.
counterparties AS (
    SELECT
        account_code,
        COUNT(DISTINCT counterparty)                    AS n_counterparties,
        COUNT(DISTINCT CASE WHEN direction = 'credit'
                            THEN counterparty END)      AS n_senders,
        COUNT(DISTINCT counterparty)::DOUBLE
            / NULLIF(COUNT(*), 0)                       AS counterparty_ratio
    FROM base
    GROUP BY account_code
),

-- Inbound concentration: what share of credit value comes from the single
-- largest sender. Fan-in drives this DOWN (many small senders); an ordinary
-- salaried account drives it UP (one employer).
concentration AS (
    SELECT
        account_code,
        MAX(cp_value) / NULLIF(SUM(cp_value), 0)        AS top_sender_share
    FROM (
        SELECT account_code, counterparty, SUM(amount) AS cp_value
        FROM base
        WHERE direction = 'credit'
        GROUP BY account_code, counterparty
    )
    GROUP BY account_code
),

-- Burstiness: the busiest 14-day window against the account's own average.
-- Every typology here is time-concentrated; ordinary activity is not.
burst AS (
    SELECT
        account_code,
        MAX(window_count)::DOUBLE
            / NULLIF(AVG(window_count), 0)              AS burst_ratio
    FROM (
        SELECT
            account_code,
            day,
            COUNT(*) OVER (
                PARTITION BY account_code
                ORDER BY day
                RANGE BETWEEN 13 PRECEDING AND CURRENT ROW
            )                                           AS window_count
        FROM base
    )
    GROUP BY account_code
)

-- EVERY ACCOUNT MUST SURVIVE THIS JOIN.
--
-- The first version started FROM volume and used INNER JOINs throughout. That
-- silently dropped 15 of 50,000 accounts: any account with no credit
-- transactions produces no row in `concentration`, so the inner join removed
-- it. In a monitoring system an account that falls out of the pipeline is an
-- account that is never screened, which is a control failure rather than a
-- data quirk - and it fails silently, which is worse.
--
-- Now the query is anchored on the account list and every aggregate is a LEFT
-- JOIN. Counts coalesce to 0; ratios stay NULL, because "no credit activity"
-- is genuinely unknown rather than zero, and the model should see the
-- difference. The row count is asserted against the account table on every run.
SELECT
    a.account_code,
    a.tenure_days,
    v.n_txn, v.active_days, v.span_days,
    v.total_value, v.mean_amount, v.median_amount, v.max_amount, v.sd_amount,
    v.cash_share, v.wire_share,
    s.n_near_threshold, s.n_cash_near_threshold, s.near_threshold_share,
    f.total_credit, f.total_debit, f.debit_credit_ratio, f.net_retention,
    c.n_counterparties, c.n_senders, c.counterparty_ratio,
    -- Breadth against tenure. This is the fan-in feature that matters: wide
    -- breadth on a long-standing account is unremarkable, the same breadth on
    -- a young account is the pattern.
    c.n_senders::DOUBLE / NULLIF(a.tenure_days, 0)      AS senders_per_tenure_day,
    con.top_sender_share,
    b.burst_ratio,
    a.typology,
    a.segment,
    a.is_suspicious
FROM read_parquet('{{acct_path}}') a
LEFT JOIN volume         v   USING (account_code)
LEFT JOIN structuring    s   USING (account_code)
LEFT JOIN flow           f   USING (account_code)
LEFT JOIN counterparties c   USING (account_code)
LEFT JOIN concentration  con USING (account_code)
LEFT JOIN burst          b   USING (account_code)
"""

# Columns the model must never see. See the note at the top of this file.
EXCLUDE = ["account_code", "typology", "segment", "is_suspicious"]


DEFAULT_TXNS = "data/transactions.parquet"
DEFAULT_ACCOUNTS = "data/accounts.parquet"


def build_from(txn_path: str = DEFAULT_TXNS,
               acct_path: str = DEFAULT_ACCOUNTS,
               db_path: str = ":memory:") -> pd.DataFrame:
    """
    Build the feature table from an arbitrary pair of parquet files.

    Parameterised rather than hardcoded because drift monitoring has to run
    this same transformation over a LATER period. If the monitoring pipeline
    computed features differently from the training pipeline, every drift
    figure it produced would measure the difference between two code paths
    instead of a change in the world. One function, two inputs.
    """
    sql = FEATURE_SQL_TEMPLATE.format(txn_path=txn_path, acct_path=acct_path)
    con = duckdb.connect(db_path)
    try:
        con.execute("SET enable_progress_bar=false")
        df = con.execute(sql).df()
        n_accounts = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{acct_path}')"
        ).fetchone()[0]
    finally:
        con.close()

    # Assert, do not hope. An account that silently leaves the pipeline is an
    # account that is never screened. This caught 15 missing accounts once.
    if len(df) != n_accounts:
        raise AssertionError(
            f"feature table has {len(df):,} rows but there are "
            f"{n_accounts:,} accounts - {n_accounts - len(df):,} dropped out "
            f"of the pipeline. Check the joins before trusting anything "
            f"downstream."
        )
    return df


def build(db_path: str = ":memory:") -> pd.DataFrame:
    """Reference-period convenience wrapper over build_from()."""
    return build_from(db_path=db_path)


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in EXCLUDE]


def separation_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    For every feature, how far apart are the two classes?

    Reported as a standardised mean difference so features on different scales
    are comparable. This is a SMELL TEST, not a model: a feature with an
    enormous separation is either the single best signal in the data or a leak,
    and the only way to tell is to look at it and ask whether it could have
    been known at scoring time.

    The generator bug in brick 1 would have shown up here as a huge value on
    n_txn, which is exactly why this runs before any model is fitted.
    """
    feats = feature_columns(df)
    pos = df[df.is_suspicious == 1][feats]
    neg = df[df.is_suspicious == 0][feats]

    pooled_sd = ((pos.std() ** 2 + neg.std() ** 2) / 2) ** 0.5
    smd = (pos.mean() - neg.mean()) / pooled_sd.replace(0, pd.NA)

    out = pd.DataFrame({
        "suspicious_mean": pos.mean(),
        "normal_mean": neg.mean(),
        "std_mean_diff": smd,
    })
    return out.reindex(out.std_mean_diff.abs().sort_values(ascending=False).index)


if __name__ == "__main__":
    import time
    t0 = time.time()
    df = build()
    elapsed = time.time() - t0

    # The repository does not carry generated data, and git does not track
    # empty directories, so a fresh clone has no data/ to write into.
    os.makedirs("data", exist_ok=True)
    df.to_parquet("data/features.parquet", index=False)

    print(f"built in        {elapsed:.1f}s")
    print(f"rows            {len(df):,}")
    print(f"features        {len(feature_columns(df))}")
    print(f"suspicious      {int(df.is_suspicious.sum())}")
    print()
    print("CLASS SEPARATION per feature (standardised mean difference).")
    print("A very large value is either the best signal in the data or a leak.")
    print("Decide which by asking: could this be known at scoring time?")
    print()
    print(separation_report(df).to_string(
        float_format=lambda x: f"{x:>12,.3f}"))
