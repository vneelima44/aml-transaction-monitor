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
| 2 | Account-level feature engineering over rolling windows | Next |
| 3 | Detection model, threshold set by alert capacity | |
| 4 | Evaluation: per-typology recall, alert precision, confidence intervals | |
| 5 | Drift monitoring: inputs, predictions, performance | |
| 6 | Scheduled retraining with a promotion gate | |
| 7 | CI on every push | |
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
