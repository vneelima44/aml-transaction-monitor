"""
Retraining with a promotion gate.

A retraining job that always ships the new model is not a safety mechanism, it
is an automated way to deploy regressions. This one trains a candidate,
evaluates it against the incumbent on data neither has seen, and promotes only
if it passes every gate. Every decision is appended to an audit log.

THE GATES, AND WHY EACH ONE EXISTS

  1. AGGREGATE  Average precision must not regress materially.
                Obvious, and insufficient on its own - see gate 2.

  2. PER-TYPOLOGY RECALL  No individual typology may drop by more than the
                tolerance, even if the aggregate improves.
                This is the gate that matters. Brick 4 found an aggregate
                recall of 78% hiding a pass-through recall of 40%, and brick 5
                found structuring collapsing from 97% to 3% while average
                precision fell only 0.85 to 0.54. An aggregate metric will
                wave through a model that has gone blind to one pattern. In a
                regulated control that is not a performance regression, it is
                a coverage gap the institution has to report.

  3. OPERATING POINT  Precision at the alert budget must not regress
                materially. A model can improve on paper and still hand the
                investigation team a worse queue, which is the only thing they
                experience.

GATES COMPARE AGAINST THE INCUMBENT, NOT AGAINST FIXED THRESHOLDS.

That matters after drift. If the live model has already gone blind to
structuring at 3% recall, an absolute threshold would block every replacement
for failing to hit a number the incumbent also fails. The question at
promotion time is always "is this better than what is running", not "is this
good".

THE LABEL LAG IS REAL AND IS ENCODED HERE.

A label is the outcome of a Suspicious Activity Report investigation, which
takes weeks or months. A retraining job cannot train on last week's data
because last week has no labels yet. `LABEL_LAG_NOTE` records that this
pipeline trains on a period old enough to be labelled, and that the model is
therefore always fitted to a world some months behind the one it scores. No
amount of scheduling fixes that; it is a property of the problem.
"""

import json
import os
import pickle
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402
import model as M  # noqa: E402

REGISTRY = "registry"
MANIFEST = os.path.join(REGISTRY, "history.jsonl")
LIVE = os.path.join(REGISTRY, "live.pkl")

BUDGET = 250

# Tolerances. Negative numbers are permitted regressions.
GATE_AP_DELTA = -0.02           # average precision
GATE_PRECISION_DELTA = -0.05    # precision at the alert budget
GATE_TYPOLOGY_DELTA = -0.10     # any single typology's recall

LABEL_LAG_NOTE = (
    "Trained on a period old enough for SAR outcomes to have returned. The "
    "deployed model is therefore always fitted to a world some months behind "
    "the one it scores."
)


def evaluate(fitted, df: pd.DataFrame, feats: list) -> dict:
    """Score a fitted model on a dataset it has not seen."""
    y = df["is_suspicious"].to_numpy()
    scores = fitted.predict_proba(df[feats])[:, 1]
    order = np.argsort(-scores)[:BUDGET]
    hits = int(y[order].sum())
    alerted = set(order.tolist())

    per_typ = {}
    for typ, grp in df[df.is_suspicious == 1].groupby("typology"):
        idx = grp.index.to_numpy()
        per_typ[typ] = sum(1 for i in idx if i in alerted) / len(idx)

    return {
        "avg_precision": float(average_precision_score(y, scores)),
        "precision_at_budget": hits / BUDGET,
        "recall_at_budget": hits / int(y.sum()),
        "recall_by_typology": per_typ,
    }


def apply_gates(incumbent: dict, candidate: dict) -> dict:
    """Return a decision plus the reasoning for every gate."""
    checks = []

    ap_delta = candidate["avg_precision"] - incumbent["avg_precision"]
    checks.append({
        "gate": "aggregate_avg_precision",
        "delta": ap_delta,
        "tolerance": GATE_AP_DELTA,
        "passed": ap_delta >= GATE_AP_DELTA,
    })

    p_delta = (candidate["precision_at_budget"]
               - incumbent["precision_at_budget"])
    checks.append({
        "gate": f"precision_at_{BUDGET}",
        "delta": p_delta,
        "tolerance": GATE_PRECISION_DELTA,
        "passed": p_delta >= GATE_PRECISION_DELTA,
    })

    # The gate an aggregate metric cannot provide.
    for typ in sorted(set(incumbent["recall_by_typology"])
                      | set(candidate["recall_by_typology"])):
        inc = incumbent["recall_by_typology"].get(typ, 0.0)
        can = candidate["recall_by_typology"].get(typ, 0.0)
        delta = can - inc
        checks.append({
            "gate": f"recall_{typ}",
            "delta": delta,
            "tolerance": GATE_TYPOLOGY_DELTA,
            "passed": delta >= GATE_TYPOLOGY_DELTA,
        })

    failed = [c["gate"] for c in checks if not c["passed"]]
    return {
        "promote": not failed,
        "failed_gates": failed,
        "checks": checks,
    }


def record(entry: dict) -> None:
    os.makedirs(REGISTRY, exist_ok=True)
    with open(MANIFEST, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def retrain(train_df, holdout_df, incumbent_path=LIVE, label="scheduled"):
    """
    Fit a candidate, compare against the incumbent, promote only if it passes.

    Returns the decision dict. Writes the candidate to the registry whether or
    not it is promoted - a rejected candidate is evidence, and throwing it away
    means the next investigation into why the model did not improve has nothing
    to look at.
    """
    feats = F.feature_columns(train_df)
    y = train_df["is_suspicious"].to_numpy()

    candidate = M._new_model().fit(train_df[feats], y)
    cand_metrics = evaluate(candidate, holdout_df, feats)

    if os.path.exists(incumbent_path):
        with open(incumbent_path, "rb") as fh:
            incumbent = pickle.load(fh)
        inc_metrics = evaluate(incumbent, holdout_df, feats)
        decision = apply_gates(inc_metrics, cand_metrics)
    else:
        # Nothing deployed yet: the first model is promoted by definition,
        # and that is recorded rather than dressed up as having passed gates.
        inc_metrics = None
        decision = {"promote": True, "failed_gates": [],
                    "checks": [], "note": "no incumbent; first deployment"}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    os.makedirs(REGISTRY, exist_ok=True)
    cand_path = os.path.join(REGISTRY, f"candidate-{stamp}.pkl")
    with open(cand_path, "wb") as fh:
        pickle.dump(candidate, fh)

    if decision["promote"]:
        with open(LIVE, "wb") as fh:
            pickle.dump(candidate, fh)

    entry = {
        "timestamp": stamp,
        "label": label,
        "n_train": int(len(train_df)),
        "n_train_positive": int(y.sum()),
        "candidate_path": cand_path,
        "incumbent": inc_metrics,
        "candidate": cand_metrics,
        "decision": decision,
        "label_lag": LABEL_LAG_NOTE,
    }
    record(entry)
    return entry


def _print_decision(entry: dict) -> None:
    d = entry["decision"]
    print(f"  train rows        {entry['n_train']:,} "
          f"({entry['n_train_positive']} positive)")
    if entry["incumbent"]:
        print(f"  incumbent AP     {entry['incumbent']['avg_precision']:.4f}   "
              f"precision@{BUDGET} {entry['incumbent']['precision_at_budget']:.3f}")
    print(f"  candidate AP     {entry['candidate']['avg_precision']:.4f}   "
          f"precision@{BUDGET} {entry['candidate']['precision_at_budget']:.3f}")
    if d["checks"]:
        print()
        print("  gate                      delta  tolerance  result")
        for c in d["checks"]:
            print(f"  {c['gate']:<22} {c['delta']:>+8.4f}  "
                  f"{c['tolerance']:>+8.2f}  "
                  f"{'pass' if c['passed'] else 'FAIL'}")
    print()
    if d["promote"]:
        print("  DECISION: PROMOTE" + (f" ({d['note']})" if d.get("note") else ""))
    else:
        print(f"  DECISION: BLOCKED - {', '.join(d['failed_gates'])}")


if __name__ == "__main__":
    import generate as G

    # A holdout neither model has seen, used for every comparison.
    txns, accounts = G.generate(seed=G.SEED + 7)
    os.makedirs("data/holdout", exist_ok=True)
    txns.to_parquet("data/holdout/transactions.parquet", index=False)
    accounts.to_parquet("data/holdout/accounts.parquet", index=False)
    holdout = F.build_from("data/holdout/transactions.parquet",
                           "data/holdout/accounts.parquet").reset_index(drop=True)

    reference = pd.read_parquet("data/features.parquet").reset_index(drop=True)

    if os.path.exists(LIVE):
        os.remove(LIVE)

    print("=" * 72)
    print("RUN 1 - first deployment, nothing live yet")
    print("=" * 72)
    _print_decision(retrain(reference, holdout, label="initial"))
    # Kept so run 5 can be compared against the ORIGINALLY deployed model.
    # Without that, run 5 is measured against whatever run 3 promoted, and the
    # comparison conflates two changes at once.
    import shutil
    shutil.copy(LIVE, os.path.join(REGISTRY, "initial.pkl"))

    print()
    print("=" * 72)
    print("RUN 2 - a deliberately WEAK candidate, trained on 2% of the data")
    print("        The gate should block this even though nothing is wrong")
    print("        with the code that produced it.")
    print("=" * 72)
    weak = reference.sample(frac=0.02, random_state=G.SEED)
    _print_decision(retrain(weak, holdout, label="weak_candidate"))

    print()
    print("=" * 72)
    print("RUN 3 - retrain including the drifted period, which is what the")
    print("        brick 5 alert should trigger. The incumbent is blind to")
    print("        the new structuring band; the candidate has seen it.")
    print("=" * 72)
    if not os.path.exists("data/drifted/transactions.parquet"):
        print("  (run src/monitor.py first to produce the drifted period)")
    else:
        drifted = F.build_from(
            "data/drifted/transactions.parquet",
            "data/drifted/accounts.parquet").reset_index(drop=True)
        combined = pd.concat([reference, drifted], ignore_index=True)
        _print_decision(retrain(combined, holdout, label="post_drift"))

    print()
    print("=" * 72)
    print("RUN 4 - the case gate 2 exists for, and the only one that tests it.")
    print("        A candidate trained ONLY on the drifted period. It learns")
    print("        the new structuring band and forgets the old one, so on a")
    print("        holdout drawn from the original world it should look")
    print("        acceptable in aggregate while having gone blind to one")
    print("        typology. An aggregate-only gate would wave this through.")
    print("=" * 72)
    if os.path.exists("data/drifted/transactions.parquet"):
        drifted_only = F.build_from(
            "data/drifted/transactions.parquet",
            "data/drifted/accounts.parquet").reset_index(drop=True)
        _print_decision(retrain(drifted_only, holdout, label="drifted_only"))
    else:
        print("  (run src/monitor.py first)")

    print()
    print("=" * 72)
    print("RUN 5 - the marginal case, and the most instructive one.")
    print("        A candidate that gains on two typologies and loses on one.")
    print("        Aggregate metrics IMPROVE while coverage of one pattern")
    print("        degrades. This is what gate 2 is for, and it is also where")
    print("        the tolerance - not the gate - decides the outcome.")
    print("=" * 72)
    if os.path.exists("data/drifted/transactions.parquet"):
        drifted = F.build_from(
            "data/drifted/transactions.parquet",
            "data/drifted/accounts.parquet").reset_index(drop=True)
        # Sees the new structuring band and extra pass-through volume, but
        # never the ORIGINAL structuring band.
        ref_no_struct = reference[
            reference.typology != "structuring"].reset_index(drop=True)
        mixed = pd.concat([ref_no_struct, drifted], ignore_index=True)
        # Compared against the ORIGINALLY deployed model, not against whatever
        # run 3 promoted. Otherwise this run measures two changes at once and
        # the point it is making is lost in the noise of the better incumbent.
        shutil.copy(os.path.join(REGISTRY, "initial.pkl"), LIVE)
        print("  (incumbent reset to the run-1 model, so this isolates one change)")
        entry = retrain(mixed, holdout, label="uneven_coverage")
        _print_decision(entry)

        struct = next(c for c in entry["decision"]["checks"]
                      if c["gate"] == "recall_structuring")
        ap = next(c for c in entry["decision"]["checks"]
                  if c["gate"] == "aggregate_avg_precision")
        print()
        print("        READ THIS ROW PAIR TOGETHER:")
        print(f"          aggregate average precision {ap['delta']:+.4f}")
        print(f"          structuring recall          {struct['delta']:+.4f}")
        print()
        if ap["delta"] > 0 and struct["delta"] < 0:
            print("        The aggregate says this model is BETTER. The")
            print("        per-typology gate says the system is losing coverage")
            print("        of one pattern. Both are true at once, and only one")
            print("        of them is visible to an aggregate-only gate.")
        else:
            print("        Here both the aggregate and the typology gate moved")
            print("        the same way, so this run does not isolate the")
            print("        divergence. Reported as measured rather than")
            print("        reshaped until it made the point.")
        print()
        print("        Either way, the ACTION turns on the tolerance, currently")
        print(f"        {GATE_TYPOLOGY_DELTA:+.2f}, which this regression of "
              f"{struct['delta']:+.4f}")
        print(f"        {'clears' if struct['passed'] else 'breaches'}. "
              f"That number is a POLICY CHOICE about")
        print("        acceptable coverage loss. It belongs to whoever owns the")
        print("        control, not to whoever wrote this script, and it is")
        print("        declared at the top of this file so it can be argued")
        print("        with rather than discovered.")
    else:
        print("  (run src/monitor.py first)")

    print()
    print(f"Audit log: {MANIFEST}")
