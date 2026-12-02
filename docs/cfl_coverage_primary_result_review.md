# Recovered heterogeneous primary endpoint: result review

**Conclusion:** the combined learned-group method with the frozen coverage
guard meets the original primary criteria on all ten fresh complementary
fleets. Its mean clean yaw-rate prediction RMSE is 13.9% lower than SharedPrior,
with nine fleet wins and a positive fleet-paired bootstrap interval. Individual
and family failures remain, and the guard's incremental benefit is not
established by its direct comparison. The paired coverage endpoint is still
unavailable; the original full confirmation remains incomplete.

## Evidence and scope

The user archived recovery freeze `3d2fb4e`, execution `a50342d`, and analysis
`efb0919`. The recovery follows the pre-evaluation execution amendment in
`docs/cfl_coverage_primary_recovery.md`. It uses every original complementary
fleet, seeds 2501–2510, and all 180 vehicles. No fitting, seed replacement,
case exclusion, restart reselection, weight tuning or iteration extension
was performed during recovery. The original source fits and failure record
remain preserved.

The primary endpoint averages the four unseen-anchor-speed/probe cases per
vehicle, then within fleet and across ten fleets. These are 720 constant-speed
forecast cases per method. The complete forecast grid has 2,520 cases over
seven query speeds and two probes; 20,160 case/method rows include seven
reported methods plus the Exact numerical reference. Fleets are the
independent replication units.

## Primary comparison

| Method | Mean yaw-rate RMSE [deg/s] | CoverageGuard mean reduction versus method |
|---|---:|---:|
| LocalOE | 0.013222 | 42.0% |
| NominalPrior | 0.008982 | 14.6% |
| SharedPrior | 0.008908 | 13.9% |
| MixedGroups | 0.009244 | 17.0% |
| LearnedGroups | 0.007948 | 3.5% |
| CoverageGuard | **0.007672** | — |
| OracleFamily reference | 0.006909 | — |

The fixed primary decision passes:

| Required comparison | Mean reduction | Fleet wins | 95% paired fleet bootstrap interval for absolute reduction [deg/s] |
|---|---:|---:|---:|
| SharedPrior minus CoverageGuard | 13.87% | 9/10 | [0.000223, 0.002223] |
| NominalPrior minus CoverageGuard | 14.59% | 9/10 | [0.000379, 0.002257] |

Both mean reductions exceed the predeclared 5% practical margin; both win
counts exceed 8/10; both interval lower bounds are positive. Pooled means
also improve against LocalOE and MixedGroups. The selected operational
fits, training operating checks and all forecast operating checks pass.
The 5% condition applies to the point estimate, not the lower confidence
bound. The original 10,000 resamples and seed 552910 are retained.

CoverageGuard improves on SharedPrior for 124/180 vehicles, ties two through
fallback, and loses on 54. Fleet 2510 remains worse: 0.014327 versus 0.012043
deg/s, an 18.96% increase. All ten fleets remain in every primary estimate.
The combined method retains about 61.8% of the observed OracleFamily
improvement relative to SharedPrior. OracleFamily is a privileged reference
partition, not an optimal performance bound.

## The guard and learned sharing are separate conclusions

Unguarded LearnedGroups improves the primary mean by 10.78% over SharedPrior
and wins on 8/10 fleets, but its interval for that absolute improvement is
[-0.000549, 0.002208] deg/s. It does not meet the positive-bound criterion.

The guard changes only 16/720 primary cases across six vehicles in three
fleets. Three vehicles improve and three worsen. Fleet means improve in
2502 and 2510 and worsen in 2508. Its direct comparison against unguarded
LearnedGroups gives a 3.47% mean reduction, with interval
[-0.000068, 0.000820] deg/s. Thus the primary result supports the **combined
method**; it does not independently establish a positive incremental guard
effect. The different pass/fail results against SharedPrior must not be used
as a substitute for this direct comparison.

The guard changes from LearnedGroups to SharedPrior by speed support alone;
its losses are not removed. The six vehicle outcomes are saved in
`results/tables/paper_cfl_coverage_primary_recovery_review_guard_changes.csv`.

## Family means and the remaining large error

| Family | SharedPrior [deg/s] | CoverageGuard [deg/s] | Guard mean reduction | Family fleet wins | Vehicle wins |
|---|---:|---:|---:|---:|---:|
| Compact | 0.005687 | 0.006351 | **−11.68%** | 8/10 | 45/60 |
| Sport | 0.013702 | 0.010485 | 23.48% | 8/10 | 41/60 |
| SUV | 0.007334 | 0.006180 | 15.73% | 9/10 | 38/60 |

The adverse Compact mean is strongly affected by one vehicle despite most
Compact vehicles and fleet-family means improving. Seed 2510, Compact
vehicle_13 has primary RMSE 0.095323 versus 0.015915 deg/s for SharedPrior,
about six times larger. Its oracle-family reference is 0.013896 deg/s.

Retrospective labels show this vehicle grouped with all six Sport clients.
The group spans 13, 21 and 29 m/s, so it has full speed support and the
coverage rule leaves the learned forecasts in use. This example demonstrates
that speed support does not certify compatible or accurate sharing. Family
labels were not used for fitting, selection, routing or any repair.

## Distribution and extrapolation

| Primary vehicle statistic | SharedPrior [deg/s] | CoverageGuard [deg/s] |
|---|---:|---:|
| Median | 0.004397 | 0.003474 |
| p90 | 0.024185 | 0.015972 |
| p95 | 0.031615 | 0.027243 |
| Maximum | 0.088125 | 0.095323 |

Median, p90 and p95 improve by about 21.0%, 34.0% and 13.8%. The maximum is
8.2% higher. This is a fleet-average benefit with improved central and upper
quantiles, without an individual worst-case guarantee.

At 9 and 33 m/s every group falls back to SharedPrior. Their combined
extrapolation mean is 0.016580 deg/s versus 0.015725 for unguarded LearnedGroups,
a 5.44% increase. By definition the guarded result equals SharedPrior there.
The useful scope is prediction at locally unseen speeds within the observed
fleet range, not superior extrapolation beyond that range. Per-query-speed
and region tables retain every such case.

## Integrity and interpretation

The additive audit verifies all 592 pinned source files, all 180 evaluation
checkpoints and all 14 producer tables/report outputs. It reconstructs the
case table from checkpoint metrics, verifies training-only selection and
saved routing against group speed metadata, checks exact copying of both
RMSE metrics from the chosen forecast, and recomputes the primary means and
decision. All original hashes remain unchanged. No optimizer or simulator
is called. Source fitting, recovery evaluation and scalar analysis retain
their original Windows/Python 3.12.15 provenance; this review records its
separate Linux verification runtime.

This verifies the integrity and internal consistency of the saved numerical
results; it does not regenerate the ignored trajectories or rerun simulations.
The tested exact array-restoration command remains in the recovery protocol.

Same13 fleets 2506 and 2509 still have no eligible learned restart under the
80-round protocol. Consequently the paired complementary-versus-same-speed
coverage endpoint is unavailable. The positive recovered primary endpoint
cannot be relabelled as a successful complete original confirmation.

The absolute primary difference against SharedPrior is 0.001236 deg/s under
the matched tanh/relaxation simulator, known geometry and constant-speed
forecast protocol. A tracking improvement, robustness to nonlinear Pacejka
mismatch, or safe switching during changing-speed operation is not measured
by this result.

## Recommended paper claim and next step

Freeze this result and consolidate the heterogeneous identification evidence
around the following claim:

> With locally narrow speed data from heterogeneous vehicles, learned-group
> sharing with a fixed speed-support rule improves fleet-average yaw-rate
> prediction at locally unseen speeds within fleet coverage compared with a
> shared prior, a fixed nominal prior and local-only identification.

Keep the Compact failure, worst-vehicle outcome, mixed incremental guard
evidence and unavailable paired endpoint visible. This supports a bounded
heterogeneous identification result. It does not establish that clustering
is required for every vehicle or that the guard alone improves prediction.
Further fitting on these fleets is not needed to report the primary result.
Any claim about heterogeneous closed-loop benefit needs its own evaluation.

The review can be reproduced without fitting or simulation:

```bat
python code\experiments\review_cfl_coverage_primary_recovery.py
```

If rerunning the review changes its runtime receipt, archive that update with:

```bat
git add results/tables/paper_cfl_coverage_primary_recovery_result_review.json results/tables/paper_cfl_coverage_primary_recovery_review_*.csv
git commit -m "Verify recovered heterogeneous primary results"
git push origin main
```
