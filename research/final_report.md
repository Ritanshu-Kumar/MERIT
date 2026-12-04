# MERIT — Final Research Report

## 1. Executive summary

MERIT is a Python research platform for studying temporal prediction and decision evaluation using high-frequency equity-market data.

It combines event-driven market-data processing, Level-2 order-book reconstruction, microstructure feature engineering, hypothetical execution modelling, portfolio accounting, risk controls and machine-learning experiments.

The central applied-ML question is:

> Can information in the current order-book state and recent event flow predict passive-quote outcomes, and do those predictions improve the estimated value of downstream decisions?

The project establishes an important distinction between predicting an event and improving the decision that follows it.

The M9 cross-date experiment uses a Logistic Regression classifier to rank hypothetical quote opportunities. Its frozen-threshold policy produced more full fills than the M8 heuristic, but its estimated economic value per selected candidate was not demonstrably better.

A retrospective activity-matched diagnostic was worse than M8 under the conservative, central and optimistic proxy scenarios evaluated.

These findings do not establish a profitable market-making strategy. The August 2019 evaluation date was inspected during development and is not an untouched confirmatory test.

The current release is therefore classified as an **exploratory research checkpoint**.

## 2. System and engineering work

The repository contains components for:

- Normalizing and processing historical market events.
- Reconstructing symbol-specific Level-2 order books.
- Computing depth and market-microstructure features.
- Maintaining deterministic event-driven simulation components.
- Modelling hypothetical quote activation, execution, latency and queue-position approximations.
- Applying portfolio accounting and risk constraints.
- Evaluating rule-based and machine-learning policies.
- Auditing markout timestamps and candidate-level economic diagnostics.

Level-2 feeds contain aggregated displayed size rather than individual order identities. Exact queue position is not observable from this data. MERIT estimates queue position using explicit assumptions; it does not treat estimated queue position as ground truth.

## 3. Data

The M9 experiments use Nasdaq TotalView ITCH 5.0 data for five equities:

- AAPL
- AMZN
- GOOG
- INTC
- MSFT

The two dates used in the cross-date analysis are:

- 30 July 2019
- 30 August 2019

Each regular-session, one-second sampled dataset contains 233,950 rows, or 46,790 rows per symbol. The two datasets therefore contain 467,900 sampled rows combined.

The raw local source files are:

```text
data/itch/07302019.NASDAQ_ITCH50.gz
data/itch/08302019.NASDAQ_ITCH50.gz
```

The cross-date evaluation scripts expect these generated local inputs:

```text
research/m9_time_sampled_2019-07-30_regular_asof.csv
research/m9_time_sampled_2019-08-30_regular_asof.csv
```

Raw ITCH data and large generated intermediate datasets are not committed to the Git repository. A clean clone is not sufficient to reproduce the full empirical analysis. The source data and generated intermediate inputs must first be made available locally.

Curated research summaries and diagnostic outputs are committed under `research/`.

## 4. M8: frozen heuristic and prior findings

M8 provides the non-ML comparison policy.

Its frozen score is:

`relative_spread_pct × signed_imbalance`

where signed imbalance is positive for a passive BUY quote and negative for a passive SELL quote.

The frozen selection threshold is:

`0.00957966`

In the documented M8 conditional fill-quality test:

- Test observations: 5,736
- Selected observations: 1,654
- Selected-versus-unselected conditional post-fill difference: approximately +1.512 bps at one second

The temporal-placebo results decayed as increasingly stale imbalance was substituted. Within-symbol randomization produced a near-zero null result.

These findings support a short-horizon conditional fill-quality relationship. They do not establish market-making strategy profitability.

### M8 economic replay

The later audited Date 1 economic replay reported:

| Metric | Result |
|---|---:|
| Baseline P&L | +$313.87 |
| M8 P&L | +$161.78 |
| M8 minus baseline | −$152.09 |

The time-block bootstrap intervals for the difference were:

| Block length | 95% interval |
|---|---|
| 1 minute | [−$1,041.59, +$717.82] |
| 5 minutes | [−$696.33, +$453.82] |
| 10 minutes | [−$656.33, +$388.68] |

All intervals include zero. The single-day replay therefore does not establish a statistically robust economic P&L advantage for M8 over the baseline.

Older preliminary replay estimates were superseded by the later consistency-audited figures.

## 5. Earlier M9 single-date findings

The earlier M9 Date 1 study investigated whether current market state, state transitions and recent order flow contained information about hypothetical quote outcomes and post-fill price movement.

That study processed:

- 282,229,684 ITCH messages
- 134,832 execution observations
- 269,664 hypothetical quote candidates

The candidate outcomes were:

| Outcome | Candidates |
|---|---:|
| `FILL` | 13,805 |
| `ADVERSE` | 121,203 |
| `TIMEOUT` | 134,656 |

### Fill-outcome discrimination

The earlier single-date analysis reported:

| Feature set | Fill-outcome AUC |
|---|---:|
| State + queue | 0.7376 |
| State + queue + transitions | 0.7378 |
| State + queue + recent flow | 0.7435 |

Recent order flow provided measurable incremental information about fill probability in that experiment.

For adverse-selection hazard, adding transitions and recent flow did not provide meaningful improvement over the state-and-queue specification.

### Post-fill markout modelling

The earlier study reported modest predictive structure in post-fill markouts. Adding state transitions produced only small incremental changes in the reported R² values.

### Joint quote value

The earlier state-aware joint quote-value model was worse than its side-specific baseline at 10 ms, 100 ms, 500 ms and one second. The reported bootstrap confidence intervals for the expected-value gap were below zero.

The earlier M9 findings are single-date results. Their AUC values must not be presented as the classification performance of the newer July-trained/August-evaluated cross-date classifier.

The newer cross-date evaluation does not report a separate August classification AUC, precision/recall report or calibration study.

## 6. Two-date one-second markout comparison

The two-date analysis compares one-second signed markouts for hypothetical fills on 30 July and 30 August 2019.

Midpoint observations use the current as-of convention: the selected midpoint is the last available observation at or before the target horizon. The timestamp audit checks the relationship between the fill timestamp, target horizon and selected midpoint timestamp.

Mean one-second signed markout is reported in USD per share.

| Symbol | 30 Jul fills | 30 Jul mean | 30 Aug fills | 30 Aug mean |
|---|---:|---:|---:|---:|
| AAPL | 1,130 | −0.004270 | 1,113 | −0.005054 |
| AMZN | 39 | +0.036538 | 17 | −0.123529 |
| GOOG | 15 | −0.163667 | 10 | −0.065500 |
| INTC | 737 | −0.003494 | 653 | −0.003453 |
| MSFT | 787 | −0.004104 | 1,254 | −0.003860 |

AAPL, INTC and MSFT have negative one-second mean markouts on both dates, with the documented familywise intervals excluding zero.

AMZN and GOOG have sparse fill counts. Their point estimates are consequently unstable and should not support broad conclusions.

This table describes conditional markouts on observed hypothetical fills, not portfolio P&L. Two dates do not establish generalization across market regimes.

## 7. M9 cross-date ML evaluation

### 7.1 Model and feature set

The cross-date classifier is Logistic Regression.

July 30, 2019 is used for training and August 30, 2019 is used for exploratory evaluation.

The numeric features are:

- `imbalance`
- `relative_spread`
- `delta_imbalance`
- `delta_microprice`
- `delta_spread`
- `queue_ahead_initial`

The categorical features are:

- `symbol`
- `quote_side`

The target is the three-class outcome:

- `FILL`
- `ADVERSE`
- `TIMEOUT`

The ML ranking score is:

`P(FILL) − P(ADVERSE)`

The model uses median imputation and standardization for numeric features, most-frequent imputation and one-hot encoding for categorical features, followed by Logistic Regression.

This score is a ranking function. No separate calibration analysis or expected-net-payoff model is reported for this cross-date experiment.

### 7.2 Chronological split and threshold

The July dataset is sorted by unique decision timestamps. The first 70% of those timestamps define the chronological training boundary.

The implementation removes a two-second decision-time band before the boundary. It does not implement a label-window-aware five-second purge.

The M8 threshold remains frozen at `0.00957966`.

The M9 threshold is selected using July training data to approximate the M8 training selection rate. That threshold is then applied to the August evaluation sample.

The actual August selection counts differ between the policies. M8 selects 47,766 candidates; frozen-threshold M9 selects 40,434 candidates.

### 7.3 Central economic scenario

The central proxy scenario uses:

- Markout horizon: 100 ms
- Assumed fee: 0.5 bps
- Quantity haircut: 100%

The candidate-level calculation uses the signed future-midpoint movement relative to the quote price, multiplied by evaluated quantity, less assumed fees.

The main economic proxy includes candidates with a `FILL` outcome and positive filled quantity.

Partial quantities associated with `ADVERSE` outcomes are excluded from this economic proxy. Their associated fees are not included. This means that the proxy does not account for all executed quantities or their corresponding costs.

### 7.4 Central scenario results

| Policy | Selected candidates | Full fills | Gross proxy | Fees | Net proxy | Net per selected candidate |
|---|---:|---:|---:|---:|---:|---:|
| M8 frozen rule | 47,766 | 91 | −$213.50 | $172.38 | −$385.88 | −$0.008079 |
| M9 frozen threshold | 40,434 | 499 | −$198.50 | $155.76 | −$354.26 | −$0.008762 |
| M9 activity-matched diagnostic | 47,766 | 221 | −$283.00 | $291.68 | −$574.68 | −$0.012031 |

The frozen-threshold M9 policy produced more full fills than M8, despite selecting fewer candidates.

However, its net proxy per selected candidate was slightly worse than M8.

The frozen-threshold M9-minus-M8 difference was:

**−$0.000683 per selected candidate**

The 95% 60-second block-bootstrap interval from the primary frozen-threshold evaluation was:

**[−$0.004877, +$0.004001]**

This interval includes zero. The frozen-threshold comparison is inconclusive; it does not establish that M9 is economically better or worse than M8.

### 7.5 Activity-matched diagnostic

The activity-matched diagnostic matches the August M8 selection count within each symbol and quote side. Within each group, it selects the candidates with the highest August M9 scores.

The ranking uses M9 scores rather than August outcome labels or P&L. However, the selection quota is determined using August M8 selections. This makes it a retrospective evaluation-date-dependent diagnostic, not a frozen deployable policy.

The central M9 activity-matched minus M8 difference was:

**−$0.003953 per selected candidate**

The 95% 60-second block-bootstrap interval was:

**[−$0.006051, −$0.001972]**

The interval is below zero.

The activity-matched difference was also below zero in the conservative and optimistic scenarios:

| Scenario | M9 activity-matched minus M8 | 95% interval |
|---|---:|---|
| Conservative: 1 s, 1 bps fee, 50% quantity | −$0.003178 | [−$0.004995, −$0.001652] |
| Central: 100 ms, 0.5 bps fee, 100% quantity | −$0.003953 | [−$0.006051, −$0.001972] |
| Optimistic: 10 ms, zero fee, 100% quantity | −$0.002439 | [−$0.003963, −$0.001215] |

The activity-matched results are retrospective diagnostics. They should not be presented as independent out-of-sample policy performance.

### 7.6 Interpretation

The M9 frozen-threshold ranking identified more full fills than M8 in the August sample. That did not translate into demonstrably better economic value per selected candidate.

The frozen-threshold comparison is inconclusive. The retrospective activity-matched diagnostic is worse than M8 under all three tested proxy scenarios.

This is consistent with a gap between predicting a fill and predicting the economic value of that fill. The analysis does not establish a single causal explanation.

The all-sampled-candidates row in the committed CSVs is a diagnostic that evaluates all sampled quote opportunities. It is not a true never-quote policy and must not be described as one.

## 8. Economic methodology and limitations

The cross-date evaluation is a candidate-level mark-to-market proxy, not a full portfolio simulation.

Its limitations include:

1. **Overlapping opportunities:** Candidate rows represent hypothetical quote opportunities. They are not a non-overlapping sequence of fully simulated portfolio decisions.
2. **No complete inventory lifecycle:** The cross-date proxy does not enforce a complete inventory-constrained order lifecycle.
3. **No order replacement interaction:** Interactions between successive quote placements, cancellations and replacements are not fully modelled in this evaluation.
4. **No exit-cost model:** The proxy does not model complete liquidation or realized exit costs.
5. **Partial fills:** Partial quantities associated with `ADVERSE` outcomes are excluded from the proxy, as are their associated fees.
6. **Fee assumptions:** The central 0.5 bps fee is an assumed scenario input, not a documented venue-specific fee schedule.
7. **Metric:** The output is USD proxy payoff per selected candidate, not the originally planned net payoff in bps of notional.
8. **Never-quote baseline:** A proper zero-payoff never-quote comparison is not included in the committed cross-date evaluation.
9. **Inference:** The cross-date economic scripts use a 60-second block bootstrap with 2,000 bootstrap repetitions. A 300-second sensitivity analysis is not complete.
10. **Multiple testing:** The cross-date economic confidence intervals are exploratory and are not multiple-testing adjusted.
11. **Date selection:** August was inspected repeatedly during development and cannot be treated as an untouched confirmatory date.

These limitations prevent the candidate-level proxy from being interpreted as executable portfolio P&L.

## 9. Protocol deviations

The executed experiments differ from the original research roadmap.

The most important deviations are:

- The original five-second label-aware purge-and-embargo requirement was not implemented. The cross-date classifier removes a two-second decision-time band before the July chronological boundary.
- The original one-second primary economic horizon is not the central scenario in the cross-date report; the central scenario uses 100 ms.
- The central fee assumption is not supported by a documented venue-specific fee source.
- The primary output is USD proxy payoff per selected candidate rather than net payoff in bps of notional.
- Partial quantities associated with `ADVERSE` outcomes are not monetized in the cross-date proxy.
- A true never-quote baseline is not included.
- The 300-second bootstrap sensitivity was not completed.
- The activity-matched diagnostic uses August M8 selection counts and is retrospective.
- August is not an untouched confirmatory date.
- A shared, tested label-aware purged split utility is not implemented across the research scripts.

The full retrospective record is in `docs/m9_protocol_deviation_record.md`.

The deviation record is not a preregistration and does not retroactively make the experiments confirmatory.

## 10. Software validation and reproducibility

The GitHub Actions run for the M9 audit-fix commit (`8ba402a8f91a15674d592d8959b5f9680ec2500a`) completed successfully on 4 December 2026.

- Python: 3.12
- Core-package Ruff checks: passed
- Automated tests: 278 passed

The workflow runs:

```bash
python -m pip install -e ".[dev]"
ruff check src/ --select E4,E7,E9,F
python -m pytest -q
```

The evaluation scripts are:

```text
scripts/m9/evaluate_m9_cross_date_economics.py
scripts/m9/evaluate_m9_cross_date_activity_matched.py
```

They require the two generated regular-session CSV inputs listed in [Section 3](#3-data).

Raw ITCH data and generated time-sampled datasets are not committed. The empirical evaluation therefore requires those inputs to be made available locally before execution.

The software test suite does not require the large research datasets.

The lint workflow currently covers `src/` using the selected Ruff rules. It does not claim that every historical research script is lint-clean.

## 11. Final conclusion

MERIT demonstrates an end-to-end applied research workflow over event-driven financial data:

- Reconstructing market state
- Engineering temporal and microstructure features
- Modelling candidate outcomes
- Ranking hypothetical quote opportunities
- Evaluating downstream economic proxies
- Auditing timestamp integrity
- Quantifying uncertainty
- Maintaining automated software tests

The main ML lesson is:

> Predicting fills is not the same as predicting economic value.

M9 selected more full fills than M8 in the frozen-threshold comparison, but it did not establish better economic value. The frozen-threshold comparison is inconclusive, while the retrospective activity-matched diagnostic is worse than M8 under the evaluated proxy assumptions.

The evidence supports an exploratory research conclusion, not a profitable strategy or a broad market-generalization claim.

## 12. Future research: M9.2

A future M9.2 study should estimate expected net payoff rather than relying only on fill-minus-adverse ranking:

```text
E[net payoff | x] = P(fill | x) × E[net markout | fill, x]
```

Before a new confirmatory evaluation, the study should:

1. Implement and test a shared chronological split utility with label-window purging and a five-second embargo.
2. Freeze a one-second primary horizon or document any change before running the study.
3. Define a zero-payoff never-quote baseline.
4. Use net payoff in bps of notional, with unfilled opportunities contributing zero.
5. Account explicitly for partial fills and their fees.
6. Document fee assumptions and breakeven fee sensitivity.
7. Compare M9.2, frozen M8 and never-quote under identical execution assumptions.
8. Use paired 60-second and 300-second block-bootstrap intervals.
9. Freeze the model, features, thresholds and analysis before evaluating genuinely untouched dates.

These are future research requirements, not completed features of the current release.