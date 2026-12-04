# MERIT — Applied ML for Market Microstructure

**Market Execution, Risk & Intelligence Testbed**

MERIT is an applied machine-learning research platform for studying temporal prediction and decision evaluation using high-frequency equity-market data.

The project investigates whether information from Level-2 order-book state, market imbalance, spread dynamics and recent order flow can predict passive-quote outcomes—and whether those predictions improve downstream decision value.

The central research question is:

> Can market-microstructure features predict quote outcomes, and does using those predictions lead to better economic decisions than a frozen rule-based baseline?

MERIT combines event-driven market-data processing, Level-2 order-book reconstruction, feature engineering, outcome modelling, hypothetical execution approximations, risk controls and statistical evaluation.

It is a research and simulation platform, not a production trading bot. The project does not claim to demonstrate a profitable live strategy.

## Project highlights

- Developed Python components for event processing, Level-2 book reconstruction, market-microstructure features, hypothetical execution and portfolio/risk modelling.
- Built temporal research workflows for fill outcomes, adverse selection and post-fill markout analysis.
- Implemented a Logistic Regression classifier to estimate three candidate outcomes: `FILL`, `ADVERSE` and `TIMEOUT`.
- Compared an ML-based ranking against a frozen spread-and-imbalance heuristic.
- Implemented cross-date exploratory evaluation, timestamp-integrity checks, candidate-level economic diagnostics and time-block bootstrap uncertainty analysis.
- Added automated tests and GitHub Actions CI.

## Research findings

| Study | Finding | Interpretation |
|---|---|---|
| M8 frozen heuristic | Selected observations showed approximately +1.512 bps higher one-second conditional post-fill return than unselected observations in the documented test sample. | Evidence of conditional fill-quality information, not strategy P&L. |
| Earlier M9 outcome modelling | Fill-outcome AUC increased from approximately 0.7376 to 0.7435 after recent-flow features were added. | Recent order flow contained incremental information in the single-date experiment. |
| M9 cross-date economics | The frozen ML threshold selected more full fills than M8, but its central economic comparison was inconclusive. | More predicted/observed fills did not establish better economic value. |
| M9 activity-matched diagnostic | The retrospective activity-matched ML proxy was worse than M8 in all three tested fee/horizon scenarios. | The result does not support an economic improvement over the frozen M8 rule. |

**Current research status:** M9 is an exploratory research release. It has not demonstrated an economic advantage over M8. The August 2019 evaluation date was inspected during development and is not an untouched confirmatory test.

See [research/final_report.md](research/final_report.md) for the consolidated methodology, results, limitations and conclusions.

## Machine-learning workflow

The cross-date M9 classifier uses Logistic Regression to estimate three candidate outcomes:

- `FILL`
- `ADVERSE`
- `TIMEOUT`

**Numeric features:**

- Imbalance
- Relative spread
- Change in imbalance
- Change in microprice
- Change in spread
- Initial queue ahead

**Categorical features:**

- Symbol
- Quote side

The model's ranking score is:

`P(FILL) - P(ADVERSE)`

The M8 benchmark uses the frozen score:

`relative_spread × 100 × signed_imbalance`

with threshold:

`0.00957966`

The M9 threshold is selected using July training data to approximate the M8 training selection rate.

The cross-date experiment uses July 30, 2019 for training and August 30, 2019 for exploratory evaluation, across AAPL, AMZN, GOOG, INTC and MSFT.

The two regular-session, one-second sampled datasets contain 233,950 rows each, or 467,900 rows combined.

The cross-date experiment evaluates economic proxies. It does not report a separate August classification AUC, calibration study or a complete expected-net-payoff model. The ranking score must not be interpreted as calibrated expected economic value.

## Main economic result

In the central scenario (100 ms markout horizon, assumed 0.5 bps fee and no quantity haircut):

| Policy | Selected candidates | Full fills | Net proxy | Net per selected candidate |
|---|---:|---:|---:|---:|
| M8 frozen rule | 47,766 | 91 | −$385.88 | −$0.008079 |
| M9 frozen threshold | 40,434 | 499 | −$354.26 | −$0.008762 |
| M9 activity-matched diagnostic | 47,766 | 221 | −$574.68 | −$0.012031 |

The frozen-threshold M9-minus-M8 difference was approximately −$0.000683 per selected candidate, with a 95% 60-second block-bootstrap interval of approximately [−$0.004877, +$0.004001]. The interval includes zero.

The activity-matched diagnostic uses August M8 selection counts within each symbol and quote side, then ranks August candidates by the M9 score. It is a retrospective diagnostic, not a frozen deployable policy. Its central M9-minus-M8 difference was approximately −$0.003953 per selected candidate, with a 95% interval of approximately [−$0.006051, −$0.001972].

The candidate-level economic calculation excludes partial quantities associated with `ADVERSE` outcomes. It therefore does not account for every executed quantity or its associated fees. The figures are simplified proxies, not complete portfolio P&L.

The all-sampled-candidates result is a diagnostic that evaluates all sampled quote opportunities. It is not a true never-quote baseline.

## System architecture

```text
NASDAQ ITCH MARKET EVENTS
          |
          v
EVENT NORMALIZATION
          |
          v
SYMBOL-SPECIFIC LEVEL-2 BOOK
          |
          v
TEMPORAL / MICROSTRUCTURE FEATURES
          |
          v
OUTCOME MODELLING
(FILL / ADVERSE / TIMEOUT)
          |
          v
POLICY RANKING
(M8 HEURISTIC vs M9 ML SCORE)
          |
          v
HYPOTHETICAL EXECUTION / RISK APPROXIMATIONS
          |
          v
MARKOUT AND ECONOMIC EVALUATION
          |
          v
TIME-BLOCK BOOTSTRAP + RESEARCH REPORT
```

Level-2 feeds expose aggregated displayed depth rather than individual order identities. Exact queue position is therefore not observable from the data alone. MERIT estimates queue position using explicit assumptions; it does not treat that estimate as ground truth.

## Data

The M9 experiments use Nasdaq TotalView ITCH 5.0 data for five US equities:

- AAPL
- AMZN
- GOOG
- INTC
- MSFT

The two dates used in the cross-date analysis are:

- 30 July 2019
- 30 August 2019

The raw local source files are:

```text
data/itch/07302019.NASDAQ_ITCH50.gz
data/itch/08302019.NASDAQ_ITCH50.gz
```

The generated regular-session inputs required by the cross-date evaluation are:

```text
research/m9_time_sampled_2019-07-30_regular_asof.csv
research/m9_time_sampled_2019-08-30_regular_asof.csv
```

Raw ITCH files and the large generated intermediate datasets are not committed to the repository. A clean clone is therefore not sufficient to reproduce the full empirical analysis. The source data and generated intermediate inputs must first be made available locally.

Curated result summaries and diagnostic CSVs are committed under `research/`.

## Quick start

Python 3.12 or newer is required.

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run the automated test suite:

```bash
python -m pytest -q
```

The GitHub Actions workflow also runs Ruff against the core `src/` package:

```bash
ruff check src/ --select E4,E7,E9,F
```

## CI status

At commit `853a4567e309d447c7a4a7338d9403acf8ee3760`, the GitHub Actions run completed successfully:

- Python 3.12
- Core-package Ruff checks passed
- 278 tests passed

This is the verified status of that commit. Subsequent changes should be checked using their own CI run.

View the successful GitHub Actions run.

## Reproducing the cross-date analysis

The main evaluation scripts are:

```text
scripts/m9/evaluate_m9_cross_date_economics.py
scripts/m9/evaluate_m9_cross_date_activity_matched.py
```

Both scripts expect the two generated regular-session input files listed in the [Data](#data) section.

The scripts write curated summary and difference CSVs under `research/`.

The large source datasets and generated time-sampled files are intentionally excluded from the repository. The full empirical analysis therefore requires those inputs to be obtained or regenerated locally before the scripts can be run.

The automated software test suite does not require the large research datasets.

## Repository structure

```text
MERIT/
├── data/                 # Local source datasets; large data excluded
├── configs/              # Experiment configurations
├── docs/                 # Research protocols and deviation records
├── research/
│   ├── m8/               # M8 research notes and results
│   └── m9/               # M9 research notes and curated results
├── scripts/
│   ├── m8/               # M8 analysis and replay scripts
│   └── m9/               # M9 sampling, modelling and evaluation
├── src/
│   └── merit/            # Core Python package
├── tests/                # Automated tests
├── .github/workflows/    # GitHub Actions CI
├── pyproject.toml
├── README.md
└── LICENSE
```

## Historical research documents

The repository retains earlier experiments as research history. They should not be confused with the latest consolidated cross-date report.

- M8 research protocol
- M8 research log
- Earlier M9 Date 1 results
- Earlier M9 v1 experiment snapshot

The earlier M9 documents describe single-date experiments and, in places, historical methodology or test counts. Use `research/final_report.md` for the current consolidated findings and limitations.

## Limitations and next research step

The current M9 cross-date economic evaluation is a candidate-level mark-to-market proxy with overlapping hypothetical quote opportunities. It does not implement a complete inventory-constrained order lifecycle, order-replacement interaction model, exit-cost model or realized liquidation simulation.

The central 0.5 bps fee is an assumed scenario input, not a documented venue-specific fee schedule. Conservative and optimistic scenarios use 1 bps and zero bps respectively.

The economic proxy includes fully filled candidates only. Partial quantities associated with `ADVERSE` outcomes are excluded from the proxy and their associated fees are not included.

The current comparison reports USD proxy payoff per selected candidate, not the originally planned net payoff in bps of notional. It uses a 60-second block bootstrap; a 300-second sensitivity analysis is not complete.

The July training split excludes a two-second decision-time band around its chronological boundary. It does not implement the original five-second, label-aware purge-and-embargo requirement.

The next substantive research extension would be an M9.2 economic-value model:

```text
E[net payoff | x] = P(fill | x) × E[net markout | fill, x]
```

That work should include:

- a shared and tested label-aware five-second purged split
- a proper never-quote baseline
- partial-fill accounting
- a notional-normalized primary metric
- documented fee assumptions
- 60- and 300-second block bootstrap analysis
- genuinely untouched evaluation dates

These are future research requirements, not completed features of this release.

## Final research position

MERIT demonstrates an end-to-end applied research workflow over event-driven financial data: reconstructing market state, engineering temporal features, modelling event outcomes, evaluating downstream decisions, auditing timestamps, quantifying uncertainty and maintaining automated software tests.

The main ML lesson is that predicting fills is not the same as predicting economic value.

M9 selected more full fills than M8 in the frozen-threshold comparison, but it did not establish better economic value. The retrospective activity-matched diagnostic was worse than M8 under the tested proxy assumptions.

The evidence supports an exploratory research conclusion, not a profitable strategy or a broad market-generalization claim.

## License

This project is released under the MIT License. See `LICENSE`.