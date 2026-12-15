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

import os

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
    # mu is returned so typology amounts can be scaled to each account's OWN
    # spending scale. See the note on scaling in generate().
    return txns, tenure, mu


# ------------------------------------------------------- readable typologies

def _structuring(rng, days, scale, band=None):
    """
    Repeated cash deposits parked just under the CTR threshold.

    The near-threshold deposits are NOT scaled to the account. They cannot be:
    the USD 10,000 reporting threshold is a legal constant, and sitting just
    under it is the entire point of the typology. That is realistic, and it is
    why `near_threshold_share` should carry this signal rather than raw amount.

    The consolidation debits that follow ARE scaled, because how much a
    launderer moves out depends on the account they are using as a funnel.
    """
    rows = []
    n_events = int(rng.integers(6, 20))
    start = int(rng.integers(0, max(1, days - 20)))
    # A SMALL, STABLE set of counterparties. Structuring is typically the same
    # person or two depositing cash repeatedly - it is not a broad network.
    # An earlier version drew a fresh random counterparty for every typology
    # transaction, which inflated distinct-counterparty count for all three
    # typologies and made that one feature the top signal for the wrong
    # reason. Breadth should belong to fan_in alone.
    depositors = [int(rng.integers(0, 50_000)) for _ in range(int(rng.integers(1, 4)))]
    sinks = [int(rng.integers(0, 50_000)) for _ in range(int(rng.integers(1, 3)))]

    for _ in range(n_events):
        rows.append({
            "day": min(days - 1, start + int(rng.integers(0, 20))),
            # Jittered, not a constant. A generator that always deposits
            # $9,900 teaches the model one magic number instead of the idea
            # of proximity to a threshold.
            #
            # `band` lets a later period move the deposits elsewhere, which is
            # how an adaptive adversary is simulated: once launderers notice
            # that deposits just under $10,000 draw attention, they drop to a
            # quieter range. See DRIFT_SCENARIOS.
            "amount": (float(rng.uniform(*band)) if band
                       else float(CTR_THRESHOLD - rng.uniform(100, 1500))),
            "direction": "credit",
            "counterparty": depositors[int(rng.integers(0, len(depositors)))],
            "channel": "cash",
        })
    # Structured funds do not sit still. Scaled to the account's own level.
    for _ in range(int(rng.integers(2, 6))):
        rows.append({
            "day": min(days - 1, start + int(rng.integers(5, 25))),
            "amount": float(scale * rng.uniform(8, 25)),
            "direction": "debit",
            "counterparty": sinks[int(rng.integers(0, len(sinks)))],
            "channel": "wire",
        })
    return rows


def _pass_through(rng, days, scale):
    """
    Money in, money out, little resting balance.

    Amounts are a multiple of the account's OWN typical transaction, not a
    fixed dollar range. An earlier version drew these from a fixed distribution
    centred near $13,000, which on a retail account averaging $562 made the
    pattern visible from amount magnitude alone - detection at 3.1 standard
    deviations on max_amount. Laundering that conspicuous is caught by a
    threshold rule and never reaches a model. The cases that matter look
    ordinary, so the signal has to be "unusual FOR THIS ACCOUNT".
    """
    rows = []
    # A handful of parties, not a network. Same reasoning as _structuring:
    # breadth is fan_in's signal and should not be smeared across every
    # typology by the way counterparties are drawn.
    sources = [int(rng.integers(0, 50_000)) for _ in range(int(rng.integers(2, 5)))]
    sinks = [int(rng.integers(0, 50_000)) for _ in range(int(rng.integers(2, 5)))]

    for _ in range(int(rng.integers(4, 14))):
        day_in = int(rng.integers(0, max(1, days - 3)))
        amt = float(scale * rng.uniform(3, 12))
        rows.append({
            "day": day_in, "amount": amt, "direction": "credit",
            "counterparty": sources[int(rng.integers(0, len(sources)))],
            "channel": "wire",
        })
        rows.append({
            "day": min(days - 1, day_in + int(rng.integers(0, 3))),
            "amount": amt * rng.uniform(0.90, 0.99),  # a small cut retained
            "direction": "debit",
            "counterparty": sinks[int(rng.integers(0, len(sinks)))],
            "channel": "wire",
        })
    return rows


def _fan_in(rng, days, scale):
    """
    Many unrelated senders in, then consolidation out.

    Inbound amounts are modest multiples of the account's own scale - the
    signal here is meant to be counterparty BREADTH against tenure, not
    transaction size. If the amounts also screamed, the model would never need
    to learn the breadth feature at all.
    """
    rows = []
    n_senders = int(rng.integers(25, 90))
    window = int(rng.integers(0, max(1, days - 14)))
    for _ in range(n_senders):
        rows.append({
            "day": min(days - 1, window + int(rng.integers(0, 14))),
            "amount": float(scale * rng.uniform(0.8, 2.5)),
            "direction": "credit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": str(rng.choice(["ach", "card"], p=[0.7, 0.3])),
        })
    for _ in range(int(rng.integers(1, 4))):
        rows.append({
            "day": min(days - 1, window + int(rng.integers(7, 20))),
            "amount": float(scale * rng.uniform(10, 40)),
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


# ------------------------------------------------------ legitimate lookalikes

def _cash_business(rng, days, scale):
    """
    A restaurant, laundromat or car wash. Deposits cash constantly, often in
    the thousands, sometimes just under the reporting threshold because that
    is simply what the week's takings came to.

    THIS ACCOUNT IS NOT SUSPICIOUS, and it is the whole reason structuring
    detection is difficult. Without accounts like this in the population,
    "three near-threshold cash deposits" is a perfect label and the model has
    nothing to learn.
    """
    rows = []
    # A THIRD of these businesses have takings that naturally sit in the
    # near-threshold band - a busy Saturday at a restaurant lands around
    # $9,000. These are the hard false positives, and they are the reason a
    # near-threshold cash deposit cannot by itself be an alert. Without them,
    # "clustered just under $10,000" is a perfect label rather than a signal.
    hugs_threshold = rng.random() < 0.33
    for _ in range(int(rng.integers(30, 80))):
        if hugs_threshold:
            amount = float(rng.uniform(7_000, 9_900))
        else:
            amount = float(rng.uniform(1_500, 11_000))
        rows.append({
            "day": int(rng.integers(0, days)),
            "amount": amount,
            "direction": "credit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": "cash",
        })
    for _ in range(int(rng.integers(10, 30))):
        rows.append({
            "day": int(rng.integers(0, days)),
            "amount": float(scale * rng.uniform(2, 15)),
            "direction": "debit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": "ach",
        })
    return rows


def _payment_hub(rng, days, scale):
    """
    A property manager, a small payment processor, a club treasurer. Receives
    money from many unrelated people every month. Looks exactly like fan_in on
    counterparty breadth, and is entirely legitimate.
    """
    rows = []
    for _ in range(int(rng.integers(40, 140))):
        rows.append({
            "day": int(rng.integers(0, days)),
            "amount": float(scale * rng.uniform(0.5, 3.0)),
            "direction": "credit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": str(rng.choice(["ach", "card"], p=[0.6, 0.4])),
        })
    for _ in range(int(rng.integers(3, 12))):
        rows.append({
            "day": int(rng.integers(0, days)),
            "amount": float(scale * rng.uniform(5, 30)),
            "direction": "debit",
            "counterparty": int(rng.integers(0, 50_000)),
            "channel": "wire",
        })
    return rows


def _high_velocity(rng, days, scale):
    """
    A broker, travel agent or freight forwarder. Money arrives and leaves the
    same week by design, with thin margins retained. Indistinguishable from
    pass_through on flow ratios alone.
    """
    rows = []
    sources = [int(rng.integers(0, 50_000)) for _ in range(int(rng.integers(3, 10)))]
    sinks = [int(rng.integers(0, 50_000)) for _ in range(int(rng.integers(3, 10)))]
    for _ in range(int(rng.integers(15, 50))):
        day_in = int(rng.integers(0, max(1, days - 4)))
        amt = float(scale * rng.uniform(2, 10))
        rows.append({
            "day": day_in, "amount": amt, "direction": "credit",
            "counterparty": sources[int(rng.integers(0, len(sources)))],
            "channel": "wire",
        })
        rows.append({
            "day": min(days - 1, day_in + int(rng.integers(0, 4))),
            "amount": amt * rng.uniform(0.92, 0.985),
            "direction": "debit",
            "counterparty": sinks[int(rng.integers(0, len(sinks)))],
            "channel": "wire",
        })
    return rows


LOOKALIKES = {
    "cash_business": _cash_business,
    "payment_hub": _payment_hub,
    "high_velocity": _high_velocity,
}


# --------------------------------------------------------------- drift

# Scenarios for generating a LATER period whose behaviour has shifted. The
# point of the monitoring brick is to detect a shift before labels arrive to
# confirm that performance dropped - which matters because in this field
# confirmations are Suspicious Activity Report outcomes and they lag by weeks
# or months. By the time performance can be measured, the damage is done.
DRIFT_SCENARIOS = {
    # The adversary adapts. Having noticed that deposits just under the
    # USD 10,000 reporting threshold attract attention, launderers drop into a
    # quieter band. Nothing about the typology changes except where the
    # amounts sit - and that is enough to take the structuring signal away.
    "adaptive_structuring": {
        "structuring_band": (5_000, 7_000),
        "note": "structuring moved from just-under-$10k to the $5-7k band",
    },
    # The customer base changes rather than the criminals: a marketing push
    # brings in many more cash-intensive small businesses, so near-threshold
    # cash deposits become far more common among LEGITIMATE accounts.
    "more_cash_businesses": {
        "lookalike_rate": 0.09,
        "note": "cash-intensive legitimate businesses tripled, 3% to 9%",
    },
}


# ------------------------------------------------------------------ assembly

def generate(n_accounts=50_000, days=90, suspicious_rate=0.004,
             lookalike_rate=0.03, seed=SEED, drift=None):
    """
    suspicious_rate is the share of accounts carrying a typology.

    0.4% is a deliberate choice. Real SAR filing rates sit well below 1% of
    accounts, and a generator producing a 10% positive rate would quietly make
    the modelling problem easy and the result meaningless. It is the single
    most consequential number in this file, and it is why n_accounts has to be
    large: 5,000 accounts at this rate yields only 20 positives, too few to
    measure a detection rate on.
    """
    scenario = DRIFT_SCENARIOS.get(drift, {}) if drift else {}
    if drift and not scenario:
        raise ValueError(
            f"unknown drift scenario {drift!r}; "
            f"choose from {sorted(DRIFT_SCENARIOS)}")
    structuring_band = scenario.get("structuring_band")
    lookalike_rate = scenario.get("lookalike_rate", lookalike_rate)

    rng = np.random.default_rng(seed)

    n_susp = max(1, int(round(n_accounts * suspicious_rate)))
    n_normal = n_accounts - n_susp

    txns, tenure, mu = _bulk_normal(rng, n_accounts, days)

    # The LAST n_susp account codes are the suspicious ones. They already have
    # an ordinary activity profile from the bulk path; the typology is layered
    # ON TOP. An earlier version gave them typology transactions and nothing
    # else, which left them averaging 30 transactions against 215 for everyone
    # else - the classes separated on transaction count alone, an artifact of
    # the generator rather than any property of laundering.
    susp_codes = np.arange(n_normal, n_accounts, dtype=np.int32)
    typologies = list(BUILDERS)
    labels = {}

    # Typology AMOUNTS are scaled to each account's own transaction scale, so
    # a laundering pattern looks unusual FOR THAT ACCOUNT rather than large in
    # absolute terms. Laundering that is large in absolute terms gets caught by
    # a threshold rule and never reaches a model; the cases worth modelling
    # look ordinary.
    #
    # Typology ASSIGNMENT stays random across accounts. Picking high-value
    # accounts to carry the patterns would reintroduce the same artifact
    # through the back door - amount would still separate the classes, by
    # selection instead of injection.
    extra = []
    for i, code in enumerate(susp_codes):
        typ = typologies[i % len(typologies)]
        scale = float(np.exp(mu[code]))  # this account's typical transaction
        kwargs = {"band": structuring_band} if typ == "structuring" else {}
        for row in BUILDERS[typ](rng, days, scale, **kwargs):
            row["account_code"] = int(code)
            extra.append(row)
        labels[int(code)] = typ

    # LEGITIMATE LOOKALIKES. Cash-intensive businesses, payment hubs and
    # high-velocity traders: entirely lawful accounts whose behaviour overlaps
    # the typologies. Without them the detection problem is fake. An earlier
    # run without lookalikes scored 100% precision on the top 100 alerts and an
    # AUC of 0.9987 - figures that do not exist in this field, where false
    # positive rates of 90-95% are the defining operational problem. These
    # accounts are the false positives, and learning to rank around them is the
    # actual task.
    n_look = int(round(n_accounts * lookalike_rate))
    look_codes = np.arange(n_normal - n_look, n_normal, dtype=np.int32)
    look_kinds = list(LOOKALIKES)
    lookalike_labels = {}

    for i, code in enumerate(look_codes):
        kind = look_kinds[i % len(look_kinds)]
        scale = float(np.exp(mu[code]))
        for row in LOOKALIKES[kind](rng, days, scale):
            row["account_code"] = int(code)
            extra.append(row)
        lookalike_labels[int(code)] = kind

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
    # Recorded for analysis only. NEVER a feature - it is not knowable at
    # scoring time, and it is the answer to "why did this alert fire".
    accounts["segment"] = (
        accounts["account_code"].map(lookalike_labels).fillna("retail"))
    accounts.loc[accounts.is_suspicious == 1, "segment"] = "suspicious"
    accounts["n_txn"] = (
        txns.groupby("account_code", observed=True).size()
        .reindex(accounts["account_code"], fill_value=0).to_numpy())

    # SHUFFLE THE ACCOUNT CODES.
    #
    # Up to this point the suspicious accounts occupy the highest codes and
    # the lookalikes the block below them, because that is the simplest way to
    # build them. That makes account_code a perfect predictor of the label.
    #
    # Excluding it from the feature list is a mitigation, not a fix - it
    # leaves a trap for anyone who later adds "all numeric columns" to a
    # model, and it was plainly visible in the dashboard, where every
    # top-ranked alert carried a code above 49,800. An identifier that encodes
    # the answer is a defect wherever it is excluded.
    #
    # Permuting the codes removes it at the source. Nothing else changes: the
    # codes are opaque identifiers, so every per-account feature keeps exactly
    # the value it had.
    perm = rng.permutation(n_accounts).astype(np.int32)
    txns["account_code"] = perm[txns["account_code"].to_numpy()]
    accounts["account_code"] = perm[accounts["account_code"].to_numpy()]
    txns = txns.sort_values(["account_code", "day"], ignore_index=True)
    accounts = accounts.sort_values("account_code", ignore_index=True)

    return txns, accounts


if __name__ == "__main__":
    import time
    t0 = time.time()
    txns, accounts = generate()
    elapsed = time.time() - t0

    # The repository does not carry generated data, and git does not track
    # empty directories, so a fresh clone has no data/ to write into.
    os.makedirs("data", exist_ok=True)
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
