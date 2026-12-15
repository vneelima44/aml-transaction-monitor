# AML Transaction Monitoring

A transaction monitoring system of the kind a financial institution's financial
crime team runs: it scores accounts for money-laundering risk, ranks them into
an alert queue sized to what investigators can actually review, and carries the
production machinery that keeps the model honest — drift detection, scheduled
retraining behind a promotion gate, regression tests, and a dashboard.

**All data in this project is synthetic.** No real customer or transaction data
is used anywhere. Real transaction data with laundering labels is not publicly
available, and for good reason: the labels are Suspicious Activity Report
filings, which are confidential by law.

This is a portfolio project. It is not a deployed system, it is not connected
to any institution's data, and it has not been used to make a real decision
about a real customer.

---

## The result worth reading first

The model catches **76% of laundering at a 250-alert budget with 61%
precision**. That average hides the finding:

| Typology | Cases | Caught | Recall |
|---|---|---|---|
| structuring | 67 | 66 | **99%** |
| fan_in | 66 | 65 | **98%** |
| **pass_through** | 67 | 21 | **31%** |

Pass-through detection fails, and the cause is identifiable. The population
contains legitimate high-velocity businesses — brokers, travel agents, freight
forwarders — that move money in and out the same week with thin margins
retained. That is the same flow signature as layering. On the features
available they are indistinguishable, and no threshold separates them.

**The operational conclusion is not "improve the model."** It is that this
system should not be relied upon for pass-through detection, and that typology
needs a different control: counterparty risk scoring, jurisdiction data, or
beneficial-ownership information, none of which this data contains.

A single 76% figure would have buried that, which is why recall is reported per
typology everywhere in this project — in the evaluation, in the promotion gate,
and on the dashboard.

---

## Why alert capacity, not accuracy

The question a monitoring system answers is not "how accurate is the model".
A financial crime team can investigate a fixed number of alerts per day. The
real question is: **given fifty investigator-hours, which fifty accounts?**

That makes the governing metric precision at a fixed alert budget. A model with
excellent AUC that fills the queue with false positives is worse than useless —
it burns capacity and teaches investigators to ignore alerts.

ROC AUC here is 0.9948 and means very little: at a 0.4% base rate, ranking
almost all of the 49,800 normal accounts correctly is easy. **Average precision
is 0.8070** against a 0.0040 baseline, and that is the honest headline.

| Alerts | True positives | Precision | Recall | False positives per hit |
|---|---|---|---|---|
| 50 | 50 | 1.000 | 0.250 | 0.00 |
| 100 | 100 | 1.000 | 0.500 | 0.00 |
| 250 | 152 | 0.608 | 0.760 | 0.64 |
| 500 | 174 | 0.348 | 0.870 | 1.87 |
| 1000 | 183 | 0.183 | 0.915 | 4.46 |

### On the precision of these numbers

Every figure above comes from one run and carries real run-to-run variance.
Per-typology recall is computed on about 67 cases, so one case is 1.5 points,
and the 95% intervals are wide — pass-through recall sits at 31% with an
interval of roughly 22% to 43%. Those intervals are printed by `src/model.py`
and should be read alongside every point estimate here.

The headline numbers also move by a few points when the data is regenerated,
because floating-point aggregation in the feature SQL is order-dependent and
row order is not fixed. The findings are stable; the third decimal place is
not. Nothing here should be quoted to more precision than it was measured at.

---

## Run it

```bash
pip install -r requirements.txt
python src/generate.py     # ~6s   synthetic data, 10.9M transactions
python src/features.py     # ~4s   account-level features in DuckDB
python src/model.py        # ~3s   model, evaluation, scored export
python src/monitor.py      # drift, including the adaptive-adversary scenario
python src/retrain.py      # retraining behind a promotion gate
pytest tests/              # the regression suite
streamlit run app.py       # investigator queue and model health
```

Generated data is gitignored and fully reproducible from the seed in
`src/generate.py`. The repository carries the generator, not the data. The one
exception is `data/scored.parquet`, the 50,000-row scored table, committed so
that a deployed dashboard has something to read.

If that file is absent — a fresh clone, or a stale checkout — the dashboard
builds a smaller sample itself rather than failing, because the full 10.9
million transactions do not fit in the memory free hosting provides. It says
which of the two it is using, so the reduced figures cannot be mistaken for
the published ones.

---

## How it is built

| Brick | What | Where |
|---|---|---|
| 1 | Synthetic data with planted typologies and legitimate lookalikes | `src/generate.py` |
| 2 | Account-level features in DuckDB SQL | `src/features.py` |
| 3–4 | Model, and evaluation at a fixed alert budget | `src/model.py` |
| 5 | Drift monitoring, including alert-region drift | `src/monitor.py` |
| 6 | Retraining with a promotion gate and an audit log | `src/retrain.py` |
| 7 | Regression tests and CI | `tests/`, `.github/workflows/` |
| 8 | Investigator queue and model-health dashboard | `app.py` |

### The data

50,000 accounts, 10,837,000 transactions over 90 days, 200 suspicious accounts
at **0.4%** — because real SAR filing rates sit well under 1%, and a generator
producing a 10% positive rate would make the problem easy and every metric
flattering. Holding the honest rate is why the population must be large: at
0.4%, five thousand accounts yields twenty positives, which split into train
and test leaves six to evaluate on.

| Typology | Pattern | What gives it away |
|---|---|---|
| **Structuring** | Cash deposits kept under the USD 10,000 Currency Transaction Report threshold, repeated over days | Clustering below the threshold plus unusual frequency |
| **Pass-through** | Funds arrive and leave quickly, little resting balance | Short dwell time, near-equal in and out totals |
| **Fan-in** | Many unrelated senders, then consolidation outward | Counterparty breadth against account tenure |

Out of scope on purpose: **trade-based laundering** and **shell-company
layering**. Both need entity-relationship and invoice data this generator does
not model. Labelling them would claim a detection the data cannot support.

And 3% of accounts are **legitimate businesses whose behaviour overlaps the
typologies** — cash businesses, payment hubs, high-velocity traders. They are
the false positives, and ranking around them is the actual task.

### Labels attach to accounts, not transactions

An institution files a report on a subject, not a line item. One $9,400 cash
deposit is unremarkable; eleven across three weeks is the pattern. Consequence:
every feature is an aggregate over a window.

---

## Four artifacts, and why they matter more than the model

Four separate times the synthetic data made the launderers easier to find than
they would be in reality. Each is now a test in `tests/test_pipeline.py` so it
cannot return silently.

**1. Transaction count.** The first generator gave typology accounts their
suspicious transactions and nothing else, so they averaged 30 transactions
against 215 and the classes separated on volume alone. Suspicious accounts now
receive a full ordinary activity profile with the typology layered on top.

**2. Amount magnitude.** Typology amounts came from fixed dollar ranges, so on
a retail account averaging $562 a $13,000 transfer screamed — `max_amount`
separated the classes at 3.085 standard deviations. Amounts now scale to each
account's own transaction size, which took that to 0.530. Typology *assignment*
stays random: selecting high-value accounts would have reintroduced the same
artifact through the back door.

**3. Counterparty inflation.** Every typology transaction drew a fresh random
counterparty while normal accounts reuse about five, so all three patterns
inflated distinct-counterparty count. Structuring and pass-through now use
small stable counterparty sets; breadth belongs to fan-in alone.

**4. No legitimate lookalikes.** The most important. Normal accounts averaged
0.014 near-threshold cash deposits, so any account with three was a launderer
by construction, and the model scored 100% precision on its top 100 alerts.
Adding cash businesses, payment hubs and high-velocity traders took average
precision from 0.94 to 0.81 and pass-through recall from 81% to 31%.

### Where it was right to stop

The top 50 alerts are still 100% precise, which is better than reality.
Continuing to add friction until precision looked industry-standard would be
reverse-engineering the data to produce a believable number — undocumented
tuning toward a desired result, which is worse than an optimistic figure
honestly labelled.

The limitation, plainly: detection is easier here than in production. There are
no entity-resolution failures, no missing or miscoded fields, no customers
whose behaviour changes mid-window, and no typologies that adapt to the
detector. Above all the labels are perfect, whereas real labels are SAR
outcomes, which are themselves incomplete and noisy.

That limitation is encoded as a **deliberately failing test**
(`test_the_problem_is_not_too_easy`, marked `xfail(strict=True)`) rather than
papered over by relaxing a threshold. If someone makes the generator harder and
it starts passing, CI fails and forces the marker to be removed deliberately.

---

## Drift monitoring, and why the conventional version fails here

The scenario is an **adaptive adversary**: having noticed that deposits just
under the reporting threshold attract attention, launderers move to the
$5,000–7,000 band. Nothing else changes.

Structuring recall fell from **97% to 4.5%**. Average precision fell from 0.815
to 0.514. The model went blind to an entire typology.

**Conventional monitoring did not notice.**

| Check | Reading | Verdict |
|---|---|---|
| Population input drift, all 24 features | max PSI < 0.001 | stable |
| Prediction drift (PSI on scores) | 0.0000 | stable |

Neither is a bug. They measure the wrong thing, for two distinct structural
reasons. **Input drift is diluted**: the suspicious accounts are 0.4% of the
book, so their behaviour changing completely moves the population distribution
by a rounding error. **PSI on scores is tail-blind**: it allocates bins by
population density, and with a median score near 0.0001 almost every bin is
spent on that mass and none on the extreme tail, which is the only region an
alerting system draws from.

### What did work: watching the queue

| Signal | Reading |
|---|---|
| Score at rank 250, the alert cutoff | 0.0369 → 0.0247, **−32.9%** |
| Tail PSI, computed over the top 250 only | 0.5500, **significant** |
| Features shifted inside the queue | **12 of 24** |

And the composition check named the cause without being told it:

| Feature | PSI inside the queue |
|---|---|
| n_cash_near_threshold | 2.4513 |
| near_threshold_share | 1.5428 |
| n_near_threshold | 1.5222 |

Those three are exactly what the adversary moved away from. An analyst reading
that output on day one would know to go and look at structuring.

This matters because performance is the lagging indicator by months. The
conclusion is not "add monitoring" — it is that **monitoring aimed at the
population will not protect a rare-event detector**.

A methodological note: an earlier version compared out-of-fold scores on the
training period against a fitted model's scores on new data. Those are
different quantities, and the comparison produced a prediction-drift PSI of
7.76 that was an artifact of the mismatch. The fix was a control period with no
drift, drawn with the same seed as the drifted one, both unseen by the model.

---

## Retraining behind a promotion gate

A retraining job that always ships the new model is not a safety mechanism, it
is an automated way to deploy regressions. This one trains a candidate,
evaluates it against the incumbent on a holdout neither has seen, promotes only
if every gate passes, and appends the decision to `registry/history.jsonl`,
which is committed.

Gates compare against **the incumbent, not fixed thresholds**. After drift, an
absolute threshold would block every replacement for failing a number the
incumbent also fails. The question is always "is this better than what is
running", never "is this good".

| Gate | Tolerance |
|---|---|
| Aggregate average precision | −0.02 |
| Precision at the 250-alert budget | −0.05 |
| **Recall, each typology separately** | **−0.10** |

### The run that justifies the whole gate

A candidate that saw the new structuring band and extra pass-through volume but
never the original structuring band:

| Gate | Delta | Result |
|---|---|---|
| Aggregate average precision | **+0.0581** | pass |
| Precision at 250 | **+0.0800** | pass |
| Recall, pass_through | **+0.4478** | pass |
| Recall, fan_in | +0.0000 | pass |
| **Recall, structuring** | **−0.1493** | **FAIL** |

**Decision: blocked, on the typology gate alone.** Every aggregate metric says
this model is better. It lost 15 points of structuring coverage. An
aggregate-only pipeline ships it.

The tolerance is a **policy choice** about acceptable coverage loss. It belongs
to whoever owns the control, not to whoever wrote the script, which is why it
is declared at the top of the file rather than buried in a condition.

### The label lag is encoded, not glossed

A label is the outcome of a SAR investigation, which takes weeks or months. A
retraining job cannot train on last week's data because last week has no
labels. The deployed model is always fitted to a world some months behind the
one it scores. That is why the scheduled workflow runs monthly rather than
nightly — the schedule is set by the label lag, not by convenience.

---

## Tests

```bash
pytest tests/
```

Thirteen tests, and every one exists because something went wrong once. The
ones that matter assert that detection is **hard enough**: a suite that only
checked the pipeline runs would have passed happily through all four artifacts.

CI runs them on every push (`.github/workflows/ci.yml`). Retraining runs
monthly behind the gate (`.github/workflows/retrain.yml`), on GitHub Actions
rather than cloud compute, which keeps the whole project free to run.

---

## Dashboard

```bash
streamlit run app.py
```

Two tabs, because two audiences want opposite things. An **investigator** wants
a ranked list and a reason, so each alert explains itself in the language of
the typologies rather than feature names. A **model owner** wants to know
whether the system has gone blind to one pattern while the aggregate looks
fine, so the health tab leads with per-typology recall and shows what the queue
is made of.

---

## Design notes

The generator has two code paths on purpose. Ordinary accounts are built in
bulk with numpy — tens of thousands of them, not interesting, and one Python
dictionary per transaction would mean eleven million dictionaries. Typology and
lookalike accounts are built with readable per-account loops: a few hundred,
and the code a reviewer will actually read.

Account codes are **shuffled** at the end of generation. Before that the
suspicious accounts occupied the highest codes, which made the identifier a
perfect predictor. Excluding it from the feature list is a mitigation, not a
fix — it leaves a trap for anyone who later feeds "all numeric columns" to a
model, and it was plainly visible in the dashboard, where every top-ranked
alert carried a code above 49,800.

Developed against DuckDB rather than a cloud warehouse. The SQL is standard —
window functions, CTEs, conditional aggregates — so the pipeline is
warehouse-portable; moving it to Snowflake or BigQuery is a connection change.
