"""
Regression tests for the data and feature pipeline.

EVERY TEST HERE EXISTS BECAUSE SOMETHING WENT WRONG ONCE.

This is not coverage for its own sake. Four separate times during the build,
the synthetic data made the launderers easier to find than they would be in
reality, and each time it was caught by looking rather than by anything
automatic. These tests make each of those failures loud instead of silent, so
that a later change to the generator cannot quietly reintroduce one and leave
the model scoring beautifully for the wrong reason.

The tests that matter most are the ones asserting that detection is HARD
enough. A test suite that only checks the pipeline runs would have passed
happily through all four defects.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

import features as F  # noqa: E402
import generate as G  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Generate once, reuse across the module. Roughly six seconds."""
    d = tmp_path_factory.mktemp("data")
    txns, accounts = G.generate()
    tp, ap = str(d / "transactions.parquet"), str(d / "accounts.parquet")
    txns.to_parquet(tp, index=False)
    accounts.to_parquet(ap, index=False)
    feats = F.build_from(tp, ap).reset_index(drop=True)
    return {"txns": txns, "accounts": accounts, "features": feats}


# ---------------------------------------------------------------- structure

def test_no_account_is_lost_in_the_feature_pipeline(data):
    """
    An account that falls out of the pipeline is an account that is never
    screened. That is a control failure, not a data quirk, and it failed
    silently once: inner joins dropped 15 of 50,000 accounts because accounts
    with no credit transactions produced no row in the concentration step.
    """
    assert len(data["features"]) == len(data["accounts"])
    assert set(data["features"]["account_code"]) == set(
        data["accounts"]["account_code"])


def test_identifiers_never_reach_the_model(data):
    """
    Suspicious accounts occupy the highest account codes by construction, so
    account_code is a perfect predictor. typology and segment are the answer.
    """
    feats = F.feature_columns(data["features"])
    for forbidden in ("account_code", "typology", "segment", "is_suspicious"):
        assert forbidden not in feats


def test_suspicious_rate_stays_realistic(data):
    """
    Real Suspicious Activity Report filing rates sit well below 1%. A
    generator drifting toward a convenient 5% or 10% positive rate would make
    every downstream metric flattering and meaningless.
    """
    rate = data["accounts"]["is_suspicious"].mean()
    assert 0.002 <= rate <= 0.008, f"suspicious rate {rate:.4%} is unrealistic"


# ------------------------------------------- the four artifacts, as tests

def _smd(df, column):
    """Standardised mean difference between classes for one feature."""
    pos = df.loc[df.is_suspicious == 1, column]
    neg = df.loc[df.is_suspicious == 0, column]
    pooled = ((pos.std() ** 2 + neg.std() ** 2) / 2) ** 0.5
    if not np.isfinite(pooled) or pooled == 0:
        return 0.0
    return abs((pos.mean() - neg.mean()) / pooled)


def test_artifact_1_transaction_count_does_not_separate_the_classes(data):
    """
    ARTIFACT 1. The first generator gave typology accounts their suspicious
    transactions and nothing else, so they averaged 30 transactions against
    215 and the classes separated on volume alone. Launderers operate inside
    ordinary activity, so suspicious accounts now get a full baseline profile
    with the typology layered on top.
    """
    smd = _smd(data["features"], "n_txn")
    assert smd < 0.5, (
        f"transaction count separates the classes at {smd:.2f} standard "
        f"deviations. Suspicious accounts have probably lost their ordinary "
        f"activity baseline again.")


def test_artifact_2_amount_magnitude_does_not_dominate(data):
    """
    ARTIFACT 2. Typology amounts were drawn from fixed dollar ranges, so on a
    retail account averaging $562 a $13,000 transfer screamed - max_amount
    separated the classes at 3.085 standard deviations. Laundering that
    conspicuous is caught by a threshold rule and never reaches a model.
    Amounts now scale to each account's own transaction size.
    """
    smd = _smd(data["features"], "max_amount")
    assert smd < 1.0, (
        f"max_amount separates the classes at {smd:.2f} standard deviations. "
        f"Typology amounts are probably no longer scaled to each account's "
        f"own baseline.")


def test_artifact_3_no_single_feature_gives_the_answer_away(data):
    """
    ARTIFACT 3. Every typology transaction drew a fresh random counterparty
    while normal accounts reuse about five, so all three patterns inflated
    distinct-counterparty count and that one feature became the top signal for
    the wrong reason. Breadth should belong to fan-in alone.

    The general form of the check: no feature should be a near-perfect
    separator. If one is, it is either a leak or the generator has handed the
    model a tell.
    """
    df = data["features"]
    worst = max(((c, _smd(df, c)) for c in F.feature_columns(df)),
                key=lambda t: t[1])
    assert worst[1] < 2.0, (
        f"feature {worst[0]!r} separates the classes at {worst[1]:.2f} "
        f"standard deviations, which is close to a giveaway. Check whether it "
        f"is a genuine signal or an artifact of the generator.")


def test_artifact_4_legitimate_lookalikes_exist_and_are_labelled_clean(data):
    """
    ARTIFACT 4, the most important. Without legitimate accounts whose
    behaviour overlaps the typologies, "three near-threshold cash deposits" is
    a perfect label rather than a signal, and the model scored 100% precision
    on its top 100 alerts - a figure that does not exist in this field, where
    false positive rates of 90-95% are the defining operational problem.
    """
    accounts = data["accounts"]
    segments = set(accounts["segment"])
    for kind in ("cash_business", "payment_hub", "high_velocity"):
        assert kind in segments, f"lookalike segment {kind!r} is missing"

    lookalikes = accounts[accounts["segment"].isin(
        ["cash_business", "payment_hub", "high_velocity"])]
    assert len(lookalikes) > 0
    # They are legitimate. If any carries a suspicious label the whole premise
    # of the false-positive problem collapses.
    assert lookalikes["is_suspicious"].sum() == 0, (
        "a legitimate lookalike has been labelled suspicious")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "KNOWN LIMITATION, not a flaky test. Precision on the top 100 alerts "
        "is currently 1.000 - the synthetic population is still easier at the "
        "top of the queue than any real book. This is recorded as an expected "
        "failure rather than papered over by relaxing the threshold until it "
        "passes, because relaxing it would be tuning the test to the data "
        "instead of the data to reality. strict=True means that if someone "
        "makes the generator harder and this starts passing, CI fails and "
        "forces the xfail to be removed deliberately."),
)
def test_the_problem_is_not_too_easy(data):
    """
    A CEILING on performance, which is an unusual thing to assert and the most
    important test in this file.

    The feature-separation tests above catch artifacts 1 to 3, where the
    generator plants a tell in the suspicious accounts. They are structurally
    unable to catch artifact 4, which was the OPPOSITE problem: the suspicious
    accounts were fine, and the population simply contained no legitimate
    accounts that resembled them. Removing the lookalikes entirely leaves the
    worst feature separation at 1.08 standard deviations - comfortably inside
    every threshold above - while precision on the top 100 alerts goes to
    100%.

    Transaction monitoring in practice runs at 90-95% false positives. A model
    finding a hundred launderers with no false alarms is not a good model, it
    is evidence that the test set has stopped resembling the world. So this
    asserts an upper bound.
    """
    import model as M

    df = data["features"]
    feats = F.feature_columns(df)
    y = df["is_suspicious"].to_numpy()
    scores = M.out_of_fold_scores(df[feats], y)

    order = np.argsort(-scores)[:100]
    precision_at_100 = y[order].sum() / 100
    assert precision_at_100 < 1.0, (
        "precision on the top 100 alerts is 100%. No real transaction "
        "monitoring system achieves this. The population has probably lost "
        "the legitimate accounts that resemble the typologies, which makes "
        "the detection problem artificially easy.")


def test_cash_businesses_overlap_the_structuring_band(data):
    """
    The specific mechanism that makes structuring detection hard: some
    legitimate cash businesses genuinely deposit in the near-threshold band,
    because a busy Saturday's takings land around $9,000.
    """
    txns = data["txns"]
    accounts = data["accounts"]
    cash_codes = set(accounts.loc[accounts.segment == "cash_business",
                                  "account_code"])
    near = txns[(txns.account_code.isin(cash_codes))
                & (txns.direction == "credit")
                & (txns.amount.between(8_000, 9_999))]
    assert len(near) > 0, (
        "no legitimate cash business deposits in the near-threshold band, so "
        "that feature is a perfect label again")


# ----------------------------------------------------------------- drift

def test_drift_scenario_moves_structuring_and_nothing_else(data):
    """
    The adaptive-adversary scenario should change where structuring deposits
    sit and leave the rest of the population alone. If it moved everything,
    the drift demonstration would be measuring noise.
    """
    txns, accounts = G.generate(drift="adaptive_structuring")
    struct = set(accounts.loc[accounts.typology == "structuring",
                              "account_code"])
    cash_credits = txns[(txns.account_code.isin(struct))
                        & (txns.direction == "credit")
                        & (txns.channel == "cash")]
    in_new_band = cash_credits.amount.between(5_000, 7_000).mean()
    assert in_new_band > 0.5, (
        f"only {in_new_band:.1%} of structuring cash credits landed in the "
        f"new band; the drift scenario is not doing what it claims")


def test_unknown_drift_scenario_is_refused():
    """A typo in a scenario name must fail loudly, not silently run clean."""
    with pytest.raises(ValueError, match="unknown drift scenario"):
        G.generate(drift="not_a_real_scenario")


# ------------------------------------------------------------ promotion gate

def test_promotion_gate_blocks_a_typology_regression():
    """
    The gate that aggregate metrics cannot provide. A candidate that improves
    overall while losing coverage of one typology must be visible, because an
    aggregate recall of 78% once hid a pass-through recall of 40%.
    """
    import retrain as R

    incumbent = {
        "avg_precision": 0.80, "precision_at_budget": 0.60,
        "recall_by_typology": {"structuring": 0.95, "fan_in": 0.95,
                               "pass_through": 0.40},
    }
    candidate = {  # better overall, blind to structuring
        "avg_precision": 0.86, "precision_at_budget": 0.68,
        "recall_by_typology": {"structuring": 0.05, "fan_in": 0.97,
                               "pass_through": 0.70},
    }
    decision = R.apply_gates(incumbent, candidate)
    assert not decision["promote"]
    assert "recall_structuring" in decision["failed_gates"]


def test_promotion_gate_allows_a_genuine_improvement():
    import retrain as R

    incumbent = {
        "avg_precision": 0.80, "precision_at_budget": 0.60,
        "recall_by_typology": {"structuring": 0.95, "fan_in": 0.95,
                               "pass_through": 0.40},
    }
    candidate = {
        "avg_precision": 0.86, "precision_at_budget": 0.68,
        "recall_by_typology": {"structuring": 0.96, "fan_in": 0.97,
                               "pass_through": 0.70},
    }
    assert R.apply_gates(incumbent, candidate)["promote"]
