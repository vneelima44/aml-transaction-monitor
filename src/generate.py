"""
Synthetic transaction generator for AML transaction monitoring.

EVERYTHING THIS PRODUCES IS SYNTHETIC. No real customer or transaction data is
used anywhere in this project, and the word "synthetic" belongs in every
description of it.

Two code paths on purpose:

  Ordinary accounts are generated in BULK with numpy. There are tens of
  thousands of them and they are not interesting; building one Python dict per
  transaction would mean ~11 million dicts and gigabytes of overhead.

  Typology accounts are generated with READABLE PER-ACCOUNT LOOPS. There are
  only a couple of hundred, and this is the part a reviewer will actually read.
  Clarity is worth more than speed here.

Labels attach at ACCOUNT level, not transaction level: an institution files a
Suspicious Activity Report on a subject, not on a line item. One $9,400 cash
deposit is unremarkable; eleven across three weeks is the pattern.

Typologies implemented:

  structuring   Cash deposits kept under the USD 10,000 Currency Transaction
                Report threshold, repeated over days.
  pass_through  Funds arrive and leave quickly, little resting balance.
  fan_in        Many unrelated senders into one young account, then
                consolidation outward.

Deliberately NOT implemented: trade-based laundering and shell-company
layering. Both need entity and invoice data this generator does not model.
"""

import numpy as np
import pandas as pd

SEED = 20261214
CTR_THRESHOLD = 10_000  # USD. The reporting threshold structuring hides under.
CHANNELS = ["ach", "wire", "cash", "card"]
CHANNEL_P = [0.45, 0.15, 0.10, 0.30]


# ---------------------------------------------------------------- bulk path

def _bulk_normal(rng, n, days):
    """
    Ordinary retail and small-business behaviour, vectorised.

    Per-account parameters are drawn as arrays, then expanded to transactions
    with np.repeat. Nothing here is conceptually different from the readable
    loop it replaced - it is the same distributions, computed column-wise.
    """
    tenure = rng.integers(30, 3650, size=n)
    base_rate = rng.gamma(2.0, 1.2, size=n)          # transactions per day
    n_txn = np.maximum(1, rng.poisson(base_rate * days))
    total = int(n_txn.sum())

    # Which account each transaction belongs to.
    acct_code = np.repeat(np.arange(n, dtype=np.int32), n_txn)

    # Amount distribution is per-account: people have characteristic spend.
    mu = rng.normal(5.6, 0.7, size=n)
    sigma = rng.uniform(0.6, 1.3, size=n)
    amount = np.exp(rng.normal(mu[acct_code], sigma[acct_code]))

    # Each account transacts with a limited, stable set of counterparties.
    # Tenure matters: wide breadth on a long-standing account is unremarkable,
    # the same breadth on a new account is not. That contrast is what the
    # fan_in typology exploits, so the baseline has to have it.
    n_cp = np.maximum(1, rng.gamma(3.0, 2.0, size=n).astype(np.int32))
    cp_base = rng.integers(0, 50_000, size=n, dtype=np.int32)
    cp_offset = (rng.random(total) * n_cp[acct_code]).astype(np.int32)
    counterparty = (cp_base[acct_code] + cp_offset) % 50_000

    txns = pd.DataFrame({
        "account_code": acct_code,
        "day": rng.integers(0, days, size=total).astype(np.int16),
        "amount": amount,
        "direction": pd.Categorical(
            np.where(rng.random(total) < 0.5, "credit", "debit")),
        "counterparty": counterparty,
        "channel": pd.Categorical(
            rng.choice(CHANNELS, size=total, p=CHANNEL_P)),
    })
    return txns, tenure


# ------------------------------------------------------- readable typologies

def _structuring(rng, days):
    """Repeated cash deposits parked just under the CTR threshold."""
    rows = []
    n_events = int(rng.integers(6, 20))
    start = int(rng.integers(0, max(1, days - 20)))
    for _ in range(n_events):
        rows.append({
            "day": min(days - 1, start + int(rng.integers(0, 20))),
            # Jittered, not a constant. A generator that always deposits
            # $9,900 teaches the model one magic number instead of the idea
            # of proximity to a threshold.
            "amount": float(CTR_THRESHOLD - rng.uniform(100, 1500)),
            "direction": "credit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": "cash",
        })
    # Structured funds do not sit still.
    for _ in range(int(rng.integers(2, 6))):
        rows.append({
            "day": min(days - 1, start + int(rng.integers(5, 25))),
            "amount": float(rng.uniform(15_000, 60_000)),
            "direction": "debit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": "wire",
        })
    return rows


def _pass_through(rng, days):
    """Money in, money out, little resting balance."""
    rows = []
    for _ in range(int(rng.integers(4, 14))):
        day_in = int(rng.integers(0, max(1, days - 3)))
        amt = float(np.exp(rng.normal(9.5, 0.8)))
        rows.append({
            "day": day_in, "amount": amt, "direction": "credit",
            "counterparty": int(rng.integers(0, 50_000)), "channel": "wire",
        })
        rows.append({
            "day": min(days - 1, day_in + int(rng.integers(0, 3))),
            "amount": amt * rng.uniform(0.90, 0.99),  # a small cut retained
            "direction": "debit",
            "counterparty": int(rng.integers(0, 50_000)), "channel": "wire",
        })
    return rows


def _fan_in(rng, days):
    """Many unrelated senders in, then consolidation out."""
    rows = []
    n_senders = int(rng.integers(25, 90))
    window = int(rng.integers(0, max(1, days - 14)))
    for _ in range(n_senders):
        rows.append({
            "day": min(days - 1, window + int(rng.integers(0, 14))),
            "amount": float(np.exp(rng.normal(7.0, 0.5))),
            "direction": "credit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": str(rng.choice(["ach", "card"], p=[0.7, 0.3])),
        })
    for _ in range(int(rng.integers(1, 4))):
        rows.append({
            "day": min(days - 1, window + int(rng.integers(7, 20))),
            "amount": float(rng.uniform(20_000, 90_000)),
            "direction": "debit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": "wire",
        })
    return rows


BUILDERS = {
    "structuring": _structuring,
    "pass_through": _pass_through,
    "fan_in": _fan_in,
}


# ------------------------------------------------------------------ assembly

def generate(n_accounts=50_000, days=90, suspicious_rate=0.004, seed=SEED):
    """
    suspicious_rate is the share of accounts carrying a typology.

    0.4% is a deliberate choice. Real SAR filing rates sit well below 1% of
    accounts, and a generator producing a 10% positive rate would quietly make
    the modelling problem easy and the result meaningless. It is the single
    most consequential number in this file, and it is why n_accounts has to be
    large: 5,000 accounts at this rate yields only 20 positives, too few to
    measure a detection rate on.
    """
    rng = np.random.default_rng(seed)

    n_susp = max(1, int(round(n_accounts * suspicious_rate)))
    n_normal = n_accounts - n_susp

    txns, tenure = _bulk_normal(rng, n_accounts, days)

    # The LAST n_susp account codes are the suspicious ones. They already have
    # an ordinary activity profile from the bulk path; the typology is layered
    # ON TOP. An earlier version gave them typology transactions and nothing
    # else, which left them averaging 30 transactions against 215 for everyone
    # else - the classes separated on transaction count alone, an artifact of
    # the generator rather than any property of laundering.
    susp_codes = np.arange(n_normal, n_accounts, dtype=np.int32)
    typologies = list(BUILDERS)
    labels = {}

    extra = []
    for i, code in enumerate(susp_codes):
        typ = typologies[i % len(typologies)]
        for row in BUILDERS[typ](rng, days):
            row["account_code"] = int(code)
            extra.append(row)
        labels[int(code)] = typ

    extra_df = pd.DataFrame(extra)
    extra_df["day"] = extra_df["day"].astype(np.int16)
    extra_df["counterparty"] = extra_df["counterparty"].astype(np.int32)
    extra_df["account_code"] = extra_df["account_code"].astype(np.int32)
    extra_df["direction"] = pd.Categorical(
        extra_df["direction"], categories=txns["direction"].cat.categories)
    extra_df["channel"] = pd.Categorical(
        extra_df["channel"], categories=txns["channel"].cat.categories)

    txns = pd.concat([txns, extra_df[txns.columns]], ignore_index=True)
    txns["amount"] = txns["amount"].round(2)
    txns = txns.sort_values(["account_code", "day"], ignore_index=True)

    accounts = pd.DataFrame({
        "account_code": np.arange(n_accounts, dtype=np.int32),
        "tenure_days": tenure.astype(np.int16),
    })
    accounts["typology"] = accounts["account_code"].map(labels).fillna("none")
    accounts["is_suspicious"] = (accounts["typology"] != "none").astype(np.int8)
    accounts["n_txn"] = (
        txns.groupby("account_code", observed=True).size()
        .reindex(accounts["account_code"], fill_value=0).to_numpy())

    return txns, accounts


if __name__ == "__main__":
    import time
    t0 = time.time()
    txns, accounts = generate()
    elapsed = time.time() - t0

    txns.to_parquet("data/transactions.parquet", index=False)
    accounts.to_parquet("data/accounts.parquet", index=False)

    n_sus = int(accounts.is_suspicious.sum())
    print(f"generated in    {elapsed:.1f}s")
    print(f"accounts        {len(accounts):,}")
    print(f"transactions    {len(txns):,}")
    print(f"suspicious      {n_sus} ({n_sus / len(accounts):.3%} of accounts)")
    print(f"memory          {txns.memory_usage(deep=True).sum() / 1e6:.0f} MB")
    print()
    print("typology mix:")
    print(accounts.loc[accounts.is_suspicious == 1, "typology"]
          .value_counts().to_string())
    print()
    print("transactions per account, by class (must OVERLAP, or the generator")
    print("has handed the model a free separator):")
    print(accounts.groupby("is_suspicious")["n_txn"]
          .describe()[["count", "mean", "50%", "max"]].to_string())
