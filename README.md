# AML Transaction Monitoring

A transaction monitoring system of the kind a financial institution's financial
crime team runs: it scores accounts for money-laundering risk, ranks them into
an alert queue sized to what investigators can actually review, and carries the
production machinery that keeps the model honest over time — drift detection,
scheduled retraining, and a promotion gate that refuses to ship a worse model.

**All data in this project is synthetic.** No real customer or transaction data
is used anywhere. Real transaction data with laundering labels is not publicly
available, and for good reason: the labels are Suspicious Activity Report
filings, which are confidential by law.

This is a portfolio project. It is not a deployed system, it is not connected
to any institution's data, and it has not been used to make a real decision
about a real customer.

---

## Why alert capacity, not accuracy

The question a monitoring system answers is not "how accurate is the model."
A financial crime team can investigate a fixed number of alerts per day. The
real question is: **given fifty investigator-hours, which fifty accounts?**

That makes the governing metric precision at a fixed alert budget, not AUC or
F1. A model with excellent AUC that fills the queue with false positives is
worse than useless — it burns the team's capacity and trains them to ignore
alerts.

---

## Status

| Brick | What it is | State |
|---|---|---|
| 1 | Synthetic data generation with planted typologies | **Done** |
| 2 | Account-level feature engineering in DuckDB SQL | **Done** |
| 3 | Detection model, threshold set by alert capacity | **Done** |
| 4 | Evaluation: per-typology recall, alert precision, confidence intervals | **Done** |
| 5 | Drift monitoring, including alert-region drift | **Done** |
| 6 | Retraining with a promotion gate | **Done** |
| 7 | CI on every push | Next |
| 8 | Investigator queue and model-health dashboard | |

---

## Brick 1 — the data

```bash
pip install -r requirements.txt
python3 src/generate.py
```

Takes about 6 seconds and writes ~72 MB of parquet to `data/`. The output is
gitignored and fully reproducible from the seed in `src/generate.py`, so the
repository carries the generator rather than the data.

Current output:

- 50,000 accounts, 10,837,384 transactions over 90 days
- 200 suspicious accounts — 0.400% — split 67 structuring, 67 pass-through,
  66 fan-in

### Typologies

| Typology | Pattern | What gives it away |
|---|---|---|
| **Structuring** | Cash deposits kept under the USD 10,000 Currency Transaction Report threshold, repeated over days | Amounts clustered just below the threshold combined with unusual frequency. No single transaction is suspicious |
| **Pass-through** | Funds arrive and leave quickly, little resting balance | Short dwell time, near-equal in and out totals |
| **Fan-in** | Many unrelated senders pay one account in a short window, which then consolidates outward | Counterparty breadth measured against account tenure |

Deliberately out of scope: **trade-based laundering** and **shell-company
layering**. Both require entity-relationship and invoice data this generator
does not model. Labelling them would mean claiming a detection the data cannot
support.

### Three decisions worth knowing about

**Labels attach to accounts, not transactions.** An institution files a report
on a subject, not a line item. One $9,400 cash deposit is unremarkable; eleven
across three weeks is the pattern. Consequence: every feature must be an
aggregate over a window, which is what brick 2 is.

**The suspicious rate is 0.4%, and that is why the population is 50,000.**
Real filing rates sit well under 1%. A generator producing a 10% positive rate
would make the problem easy and the metrics flattering. Holding the honest rate
means needing a large population to get enough positives to measure anything:
at 0.4%, five thousand accounts yields twenty positives, which split into train
and test leaves six to evaluate on. Nothing can be measured on six.

**The first version of the generator was broken, and the bug is instructive.**
It gave typology accounts their suspicious transactions and nothing else, so
they averaged 30 transactions against 215 for everyone else. The classes were
separable on transaction count alone — an artifact of the generator, not a
property of laundering. Suspicious accounts now receive a full ordinary
activity profile with the typology layered on top, because launderers operate
inside ordinary-looking activity. After the fix the distributions overlap:
216.6 mean transactions for normal accounts against 241.1 for suspicious,
medians 182 against 216.5.

That last one generalises, and it is the reason the check is printed on every
run: **a model that looks excellent and isn't will clear most review
processes.** Finding that is the job.

---

## Design notes

The generator has two code paths on purpose. Ordinary accounts are built in
bulk with numpy — there are tens of thousands of them, they are not
interesting, and one Python dictionary per transaction would mean eleven
million dictionaries. Typology accounts are built with readable per-account
loops: there are only two hundred, and that is the code a reviewer will
actually read. Clarity is worth more than speed there.

Developed against DuckDB rather than a cloud warehouse. The SQL is standard —
window functions, CTEs — so the pipeline is warehouse-portable; moving it to
Snowflake or BigQuery is a connection change.


---

## Results

Five-fold out-of-fold cross-validation over 50,000 accounts, 200 suspicious,
24 features. Cross-validation rather than a hold-out split because 200
positives split 70/30 leaves 60 to evaluate on, and a recall figure computed on
60 cases has confidence intervals wide enough to be useless.

ROC AUC is 0.9935 and means very little: at a 0.4% base rate, ranking almost
all of the 49,800 normal accounts correctly is easy. **Average precision is
0.8117** against a 0.0040 baseline, and that is the honest headline.

| Alerts | True positives | Precision | Recall | False positives per hit |
|---|---|---|---|---|
| 50 | 50 | 1.000 | 0.250 | 0.00 |
| 100 | 99 | 0.990 | 0.495 | 0.01 |
| 250 | 156 | 0.624 | 0.780 | 0.60 |
| 500 | 169 | 0.338 | 0.845 | 1.96 |
| 1000 | 182 | 0.182 | 0.910 | 4.49 |

### The finding that matters

Recall splits sharply by pattern. At a 250-alert budget:

| Typology | n | Caught | Recall | 95% CI |
|---|---|---|---|---|
| structuring | 67 | 65 | 0.970 | 0.898–0.992 |
| fan_in | 66 | 64 | 0.970 | 0.896–0.992 |
| **pass_through** | 67 | **27** | **0.403** | 0.294–0.523 |

Pass-through detection fails, and the cause is identifiable: the legitimate
high-velocity accounts in the population — brokers, travel agents, freight
forwarders — move money in and out the same week with thin margins retained,
which is the same flow signature as layering. On the features available they
are the same thing, and no threshold separates them.

The operational conclusion is not "improve the model". It is that **this system
should not be relied upon for pass-through detection**, and that typology needs
a different control: counterparty risk scoring, jurisdiction data, or
beneficial-ownership information, none of which this data contains.

An aggregate recall figure of 78% would have hidden this completely. That is
why recall is reported per typology.

### Leakage check

Single-feature-drop against the 0.8117 baseline. The largest loss is burstiness
at 12 points of average precision; the signal is distributed rather than
concentrated in any one giveaway. No feature carries the outcome.

### Limitation, stated plainly

Detection is easier in this synthetic population than it would be in
production. The reasons are nameable: no entity-resolution failures, no missing
or miscoded fields, no customers whose behaviour changes mid-window, and no
typologies that adapt to the detector. Above all the labels here are perfect,
whereas real labels are Suspicious Activity Report filings, which are
themselves incomplete and noisy.

Four separate artifacts that made detection artificially easy were found and
corrected during the build — transaction count, amount magnitude, counterparty
inflation, and the absence of legitimate lookalikes. Each is documented with
before-and-after figures in the decisions log. The decision to **stop** there
rather than keep tuning until the numbers looked industry-realistic is itself
documented: past that point, adjusting the generator to produce a believable
result is reverse-engineering the answer.


---

## Brick 5 — drift monitoring, and why the conventional version fails here

```bash
python3 src/monitor.py
```

The scenario is an **adaptive adversary**: having noticed that cash deposits
just under the USD 10,000 reporting threshold attract attention, launderers
move down to the $5,000–7,000 band. Nothing else about the typology changes.

Three periods are generated, not two. A control period with no drift and the
drifted period are drawn with the same seed so they differ in exactly one
respect, and both are unseen by the model. An earlier version compared
out-of-fold scores on the training period against a fitted model's scores on
new data — different quantities — and produced a prediction-drift PSI of 7.76
that was an artifact of that mismatch rather than any change in the world.

### What happened

Structuring recall fell from **97% to 3%**. Average precision fell from 0.852
to 0.538. The model went blind to an entire typology.

**Conventional monitoring did not notice.**

| Check | Reading | Verdict |
|---|---|---|
| Population input drift, all 24 features | max PSI 0.0008 | stable |
| Prediction drift (PSI on scores) | 0.0000 | stable |

Neither is a bug. They are measuring the wrong thing, for two distinct
structural reasons:

**Input drift is diluted.** The suspicious accounts are 0.4% of the book. When
their behaviour changes completely, the population distribution of any feature
moves by a rounding error.

**PSI on scores is tail-blind.** PSI allocates bins by population density. The
median score is 0.000088 and the 99th percentile is 0.0104, so almost every bin
is spent resolving the near-zero mass and almost none on the extreme tail —
which is the only region an alerting system draws from. The 99.9th percentile
of the score distribution fell from 0.962 to 0.831 and PSI read zero.

### What did work

Monitoring the **alert queue** rather than the population. None of these needs a
label; all are available on the first scoring run.

| Signal | Reading |
|---|---|
| Score at rank 250 (the alert cutoff) | 0.0398 → 0.0243, **−38.9%** |
| Tail PSI, computed over the top 250 only | 0.5904, **SIGNIFICANT** |
| Features shifted inside the queue | **12 of 24** |

And the composition check named the cause without being told it:

| Feature | PSI inside the queue |
|---|---|
| n_cash_near_threshold | 2.4513 |
| n_near_threshold | 1.6026 |
| near_threshold_share | 1.5646 |

Those three are exactly what the adversary moved away from. An analyst reading
that output on day one would know to go and look at structuring.

### Why this matters operationally

In financial crime, performance is the lagging indicator by months: a label is
the outcome of a Suspicious Activity Report investigation. By the time recall
can be computed, the model has been missing cases for a quarter.

The conclusion is not "add monitoring". It is that **monitoring aimed at the
population will not protect a rare-event detector**. The bins, the dilution and
the thresholds all work against you. Watch the queue.

PSI thresholds used throughout are the industry convention — below 0.10 stable,
0.10–0.25 moderate, above 0.25 significant — and they are stated in the source
because a monitoring system whose thresholds are undocumented is one nobody can
argue with.


---

## Brick 6 — retraining with a promotion gate

```bash
python3 src/retrain.py
```

A retraining job that always ships the new model is not a safety mechanism, it
is an automated way to deploy regressions. This one trains a candidate,
evaluates it against the incumbent on a holdout neither has seen, promotes only
if every gate passes, and appends the decision to `registry/history.jsonl`.

Gates compare against **the incumbent, not fixed thresholds**. That matters
after drift: if the live model has already gone blind to structuring at 3%
recall, an absolute threshold would block every replacement for failing a
number the incumbent also fails. The question at promotion time is always "is
this better than what is running", never "is this good".

| Gate | Tolerance |
|---|---|
| Aggregate average precision | −0.02 |
| Precision at the 250-alert budget | −0.05 |
| **Recall, each typology separately** | **−0.10** |

### Five scenarios, and what each one proves

| Run | Candidate | Outcome |
|---|---|---|
| 1 | First deployment, nothing live | Promoted — recorded as "no incumbent", not dressed up as having passed gates |
| 2 | Trained on 2% of the data, 3 positives | **Blocked**, all five gates |
| 3 | Retrained including the drifted period | Promoted, AP 0.822 → 0.929 |
| 4 | Trained *only* on the drifted period | **Blocked** — learned the new structuring band, forgot the old |
| 5 | Gains on two typologies, loses one | **Promoted**, and this is the interesting one |

### Run 5 is the reason gate 2 exists

A candidate that saw the new structuring band and extra pass-through volume but
never the original structuring band, compared against the originally deployed
model:

| Measure | Delta |
|---|---|
| Aggregate average precision | **+0.0591** |
| Precision at 250 | +0.0920 |
| Recall, pass_through | +0.4179 |
| Recall, fan_in | +0.0152 |
| **Recall, structuring** | **−0.0896** |

The aggregate says this model is better. The per-typology gate says the system
is losing coverage of one pattern. Both are true at once, and an
aggregate-only gate sees only the first.

It promoted, because a 9.0 point regression clears a 10 point tolerance by one
point. **The gate surfaced the problem; the tolerance made the call.** That
number is a policy choice about acceptable coverage loss — it belongs to
whoever owns the control, not to whoever wrote the script, which is why it is
declared at the top of the file rather than buried in a condition.

Runs 4 and 5 also required a controlled comparison to mean anything. An earlier
version measured run 5 against whatever run 3 had promoted, which conflated two
changes and made the commentary contradict its own output. Run 5 now resets the
incumbent to the run-1 model so exactly one thing varies.

### The label lag is encoded, not glossed

A label is the outcome of a Suspicious Activity Report investigation, which
takes weeks or months. A retraining job cannot train on last week's data
because last week has no labels. The deployed model is therefore always fitted
to a world some months behind the one it scores. That is a property of the
problem, not a scheduling defect, and it is recorded in every audit entry.
