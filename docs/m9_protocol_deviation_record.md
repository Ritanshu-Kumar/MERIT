# M9 Protocol Deviation Record

## 1. Purpose and status

This document records the differences between the original MERIT research roadmap and the M9 experiments actually executed.

It was written after the exploratory analyses. It is not a preregistration and does not retroactively make the August 2019 evaluation date an untouched test period.

Its purpose is to make the methodology, limitations and remaining research requirements transparent.

## 2. Original plan versus executed analysis

| Area | Original research plan | Executed analysis | Consequence |
|---|---|---|---|
| Data roles | July training, August development, genuinely new dates for confirmation | July training and August evaluation; August was inspected repeatedly | August is not confirmatory |
| Chronological split | Label-aware purge and five-second embargo | First 70% of unique July timestamps used for training; two-second decision-time exclusion before the boundary | Original leakage-control specification is not met |
| Label-window purge | Exclude training observations whose target windows overlap the evaluation boundary | No shared label-window-aware purge is implemented in the cross-date script | The two-second exclusion is not equivalent to a full purge |
| Primary horizon | One second | Central economic scenario uses 100 ms; 10 ms and 1 s are sensitivity scenarios | The executed central scenario differs from the original primary-horizon plan |
| Fee assumptions | Document fee source, fee grid and breakeven fee | 0, 0.5 and 1 bps scenarios; the 0.5 bps central assumption has no documented venue-specific source | Fees are scenario assumptions |
| Primary metric | Net payoff per opportunity in bps of notional, with unfilled candidates contributing zero | USD proxy payoff per selected candidate | Not equivalent to the original primary metric |
| Partial fills | Account for executable quantities and their associated economics | Cross-date proxy includes `FILL` outcomes with positive quantity; partial quantities associated with `ADVERSE` outcomes are excluded | Executed quantities and fees are not fully represented |
| Baselines | Frozen M8 and a never-quote baseline | Frozen M8 is compared; all sampled candidates are a diagnostic reference, not a never-quote policy | Proper never-quote comparison remains incomplete |
| Activity matching | Freeze thresholds using training data | Additional August ranking within symbol and quote side to match M8 selection counts | Retrospective diagnostic, not a deployable frozen policy |
| Bootstrap | Paired 60-second and 300-second blocks | Cross-date economic scripts use 60-second blocks and 2,000 repetitions | 300-second sensitivity remains incomplete |
| Shared splitting | One shared purged split helper, tested and used across scripts | No completed shared label-aware purge-and-embargo utility across the research scripts | Leakage-control and reproducibility requirement remains future work |
| Economic realism | Complete quote lifecycle, costs, inventory and risk in final evaluation | Overlapping candidate-level quote proxy without complete inventory or exit modelling | Results are not executable portfolio P&L |
| Confirmatory evaluation | New untouched dates | August was repeatedly inspected during development | No untouched confirmatory result exists |

## 3. Detailed methodological deviations

### 3.1 Two-second exclusion instead of five-second purge and embargo

The cross-date evaluation script uses:

```python
EMBARGO_NS = 2_000_000_000
```

It sorts July's unique decision timestamps, identifies the 70% chronological boundary and trains on observations strictly before the boundary minus two seconds.

This creates a two-second decision-time exclusion band.

It does not implement the original five-second label-aware purge-and-embargo requirement. In particular, it does not use a shared utility that verifies each training observation's target window against the evaluation boundary.

This difference must remain explicit in any description of the experiment.

### 3.2 Central economic horizon

The original plan designated one second as the primary horizon.

The cross-date economic script instead uses:

- **Conservative:** 1 second, 1 bps fee, 50% quantity haircut
- **Central:** 100 ms, 0.5 bps fee, 100% quantity
- **Optimistic:** 10 ms, zero fee, 100% quantity

The 100 ms scenario is the central scenario in the reported cross-date comparison. It must not be described as the originally preregistered primary horizon.

### 3.3 Fee assumptions

The scenarios test 0, 0.5 and 1 bps fee assumptions.

The central 0.5 bps value is an assumption used for sensitivity analysis. A venue-specific fee schedule has not been documented as its source.

Consequently, the economic result is conditional on these assumed costs.

### 3.4 Candidate-level metric

The cross-date output reports:

```text
net_pnl_proxy_per_selected_candidate_usd
```

This is USD proxy payoff per selected candidate. It is not the originally planned net payoff in bps of notional.

The metric should not be represented as a notional-normalized return or as a complete portfolio performance measure.

### 3.5 Partial-fill treatment

The cross-date economic calculation includes candidates whose outcome is `FILL` and whose filled quantity is positive.

Partial quantities associated with `ADVERSE` outcomes are excluded from the calculation. The fees associated with those partial quantities are also excluded.

The resulting proxy therefore does not account for all executed quantities or their costs.

### 3.6 Never-quote baseline

The cross-date results include an all-sampled-candidates diagnostic.

This diagnostic evaluates all sampled hypothetical quote opportunities. It is not equivalent to a never-quote policy with zero payoff.

A proper never-quote baseline remains a future requirement.

### 3.7 Retrospective activity matching

The activity-matched diagnostic uses the August M8 selection counts within each symbol and quote side.

Within each group, it selects the candidates with the highest M9 scores.

The ranking uses the ML score, not August outcome labels or P&L. However, its selection quota is determined using August M8 selections.

This makes it retrospective and evaluation-date-dependent. It is not an independent frozen policy.

### 3.8 Bootstrap inference

The cross-date economic scripts use 60-second time blocks with 2,000 bootstrap repetitions.

The originally planned 300-second sensitivity has not been completed for this comparison.

The reported intervals are exploratory and are not multiple-testing adjusted.

### 3.9 Markout timestamp convention

The current `scripts/m9/build_fill_hazard.py` implementation uses as-of markout semantics:

- For each target horizon, retain the last midpoint observed at or before the target.
- Freeze that midpoint when the event stream advances beyond the target.
- Never substitute a midpoint observed after the target.

The cross-date evaluation script checks that markout timestamps are not before fill time or after the relevant target horizon.

Some older M9 documentation and the older `scripts/m9/audit_markout_alignment.py` describe a midpoint observed at or after the target. That wording is not consistent with the current as-of builder.

The current builder and cross-date timestamp validation are authoritative for the current cross-date analysis. Older documents should be treated as historical experiment snapshots unless their underlying calculations are independently revalidated.

## 4. Current interpretation

The M9 cross-date evidence supports the following conclusions:

1. The frozen-threshold M9 policy selected more full fills than M8 in the August sample, despite selecting fewer candidates.
2. Its estimated central net proxy per selected candidate was slightly worse than M8.
3. The frozen-threshold M9-minus-M8 bootstrap interval includes zero, so the comparison is inconclusive.
4. The retrospective activity-matched M9 diagnostic was worse than M8 in all three tested fee/horizon scenarios.
5. The candidate-level proxy is not a complete portfolio or realized execution result.
6. The August evaluation is exploratory, not confirmatory.

The M9 v1 result is therefore classified as:

> **Exploratory research, with no demonstrated economic advantage over M8.**

## 5. Requirements for a future M9.2 confirmatory study

Before collecting or inspecting a new confirmatory evaluation:

1. Implement a shared chronological split helper.
2. Purge training observations whose label or target windows overlap the evaluation boundary.
3. Apply a five-second embargo, covering the longest relevant target horizon.
4. Freeze the one-second primary horizon, or document and justify any change before the study.
5. Define a never-quote policy with zero payoff.
6. Use net payoff per opportunity in bps of notional, with unfilled candidates contributing zero.
7. Account explicitly for partial fills, executed quantities and associated fees.
8. Document the source and sensitivity range for fees, including breakeven fees.
9. Compare M9.2, frozen M8 and never-quote using identical data and execution assumptions.
10. Use paired 60-second and 300-second block-bootstrap intervals.
11. Report date-level and symbol-level results.
12. Freeze the model, features, thresholds and analysis before evaluating genuinely untouched dates.

Do not tune the policy on August again and describe the resulting estimate as confirmatory.

## 6. Final release position

The current MERIT M9 release is an exploratory applied-ML research artifact.

It demonstrates a working temporal prediction and evaluation workflow, but it does not establish profitable market making, a complete executable strategy or generalization across market regimes.

The remaining items above are future research requirements, not completed features of this release.