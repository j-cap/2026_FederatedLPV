# K-selection development: results and interpretation

Evidence: the frozen run at `7ce836f`, development fleets 2301–2303. The
additive audit is `results/tables/paper_cfl_k_selection_review.json`; the
original numerical outputs and `report/cfl_k_selection.html` are preserved.

## Main finding

The training-only K=1–6 rule selects **K=3 in all three fleets**. All nine
leave-one-restart-out choices also select three. Its forecasts equal the
existing fixed-K=3 forecasts, retaining their **31.77% mean improvement over
SharedPrior** and **31.46% over NominalPrior**, with three fleet wins against
each. SharedPrior is already personalized FL; this measures the additional
benefit of grouping over an unclustered federated prior.

This supports the supplied count of three within these development fleets
and shows that the tested automatic rule can retain the useful solution.
It does not demonstrate a prediction improvement over fixed K=3, optimal
cluster-count selection for each fleet, or independent confirmation of the
automatic procedure.

## Completeness and numerical checks

- All **48 group attempts converge**: 36 newly fitted and 12 reused.
- All six K values have an eligible restart in each fleet.
- All **54 vehicles** and **216 primary cases per method** are included.
- The saved primary table has 4,104 case/method rows across 19 reported methods.
- Snapshot bounds, final center means, penalty/objective identities,
  convergence criteria, training-only restart and K decisions, routing and
  exact copying of reused/source forecast metrics pass the additive checks.
- The case-to-vehicle and vehicle-to-fleet means reproduce the saved tables.

The original push omitted the 36 client-update `.jsonl` journals because of
the repository ignore rules. The final model snapshots, selection locks and
forecasts are available, so the scalar findings can be checked. The tracking
exception is now fixed. **Full execution-archive verification additionally
requires the original journals**; their expected hashes are already in the
execution manifest. The companion audit records current availability in
`full_execution_archive_complete` and `missing_journals`. No journal is
reconstructed or replaced from a final model snapshot.

## Prediction versus model count

Primary clean yaw RMSE, averaged within vehicle, fleet, then the three fleets:

| K | Without guard [deg/s] | With guard [deg/s] | Guarded reduction vs SharedPrior | Guarded error increase vs K=3 |
|---|---:|---:|---:|---:|
| 1: SharedPrior | 0.007777 | 0.007777 | 0.00% | 46.56% |
| 2 | 0.006241 | 0.006241 | 19.76% | 17.60% |
| **3** | **0.005307** | **0.005307** | **31.77%** | **0.00%** |
| 4 | 0.006239 | 0.005378 | 30.85% | 1.34% |
| 5 | 0.006982 | 0.005854 | 24.73% | 10.32% |
| 6 | 0.008080 | 0.006259 | 19.53% | 17.95% |

The fixed nominal prior is 0.007742 deg/s, Local OE is 0.008931, MixedGroups
is 0.007988 and the privileged OracleFamily reference is 0.004850.

The best penalized training objective decreases monotonically in K in every
fleet. Increasing K from three to six lowers that objective by only
0.177%/0.063%/0.144%, while guarded prediction error rises in the aggregate.
At K=6 the unguarded mean is even 3.89% worse than SharedPrior.

K=4 is close to K=3 in aggregate and improves one fleet. The result is a lack
of overall benefit from extra groups, not a claim that every larger-K solution
is worse for every fleet.

With the guard, every tested K from two through six beats SharedPrior in all
three fleet means; their pooled gains range from 19.5% to 31.8%. Thus the
development benefit of grouping is not confined to selecting exactly three.
This robustness concerns the guarded method and these opened fleets; the
unguarded K=6 mean has the adverse result above.

## Group support and the safeguard

Every selected K=3 group contains all three anchor speeds. Consequently **the
automatic model never invokes the guard** on these primary cases. This study
does not independently validate an extra guard benefit for its automatic
choice.

Larger K values create smaller groups and narrower support:

| K | Smallest group in fleets 2301/2302/2303 | Primary fallback cases across all fleets |
|---|---|---:|
| 3 | 4 / 6 / 5 vehicles | 0 / 216 |
| 4 | 3 / 2 / 2 vehicles | 26 / 216 |
| 5 | 1 / 2 / 1 vehicles | 40 / 216 |
| 6 | 1 / 1 / 1 vehicles | 52 / 216 |

The guard reduces the higher-K prediction errors but does not make their
overall means better than K=3. This is consistent with excessive partitioning
reducing useful sharing and speed support. Changing K also changes the centers,
membership and regularization bias, so these results do not isolate support
loss as the sole cause.

The K=3 partitions are not exact family labels in every fleet: their family
ARI is 0.693, 1.000 and 0.828. Some K=4 partitions agree more closely with
families without producing a better overall prediction result. Family recovery
and prediction utility are different endpoints.

## What the selector does and does not resolve

The frozen method uses no labels or forecast errors, and its K=3 choice is
stable under dropping each restart. A separate post-hoc search-range diagnostic
exposes an elbow limitation:

| Maximum K used in the diagnostic chord | Fleet 2301 | Fleet 2302 | Fleet 2303 |
|---|---:|---:|---:|
| 4 | 2 | 2 | 2 |
| 5 | 3 | 3 | 2 |
| **6: frozen protocol** | **3** | **3** | **3** |

These are computations from the already saved training objectives, not new
fits or alternative reported test results. The actual choices remain unchanged.
For fleet 2303, normalized chord scores at K=2 and K=3 differ by only 0.00209.
Thus restart stability does not establish stability to the search range or
to new recorded data. The prescribed upper bound remains part of the method.

Retrospectively, the best guarded K on each fleet's test errors is 2, 3 and 4.
The selected K=3 is 10.6%, 0% and 12.4% above those respective minima. This
privileged diagnostic must not be used to replace the training-only choices.
The automatic rule selects the best overall K in this three-fleet mean, but
not each fleet's best tested prediction model.

## Vehicle-level outcomes

The automatic model improves 38/54 vehicles and worsens 16; there are no ties.
All three family means improve over SharedPrior in this development cohort:
Compact by 10.75%, Sport by 44.94% and SUV by 22.18%.

Median, p90, p95 and maximum vehicle errors also improve here. Nevertheless,
Compact vehicle_06 in fleet 2302 has 0.002854 deg/s versus 0.001538 for its own
SharedPrior fit, an 85.6% increase. These are aggregate improvements with
remaining individual losses.

This does not erase the Compact and worst-vehicle failures in the separate
fresh fixed-K=3 confirmation. Its 13.9% ten-fleet result and this 31.8%
three-fleet development result have different cohorts and must not be pooled
or interpreted as an improvement caused by learning K. Here the automatic
model is exactly the original K=3 model.

## Efficiency and next step

The new fits record 11,772 local optimization updates and 805.9 seconds of
summed client-update durations. This sum spans parallel workers and excludes
other stages; it is not the end-to-end wall time or a measured whole-run
speedup. No original local or K=1/K=3 fitting was repeated.

The defensible conclusion is:

> In the three development fleets, training-only cluster-count selection
> retains the useful three-prior solution. Increasing the candidate group
> count beyond three lowers training loss but does not improve the overall
> unseen-speed prediction mean.

Complete the journal archive first. If automatic K selection becomes part of
the paper's method, retain the exact range, thresholds and tie rules before a
fresh confirmation. A small homogeneous/two-family check would directly probe
whether the rule adapts its count when the population structure changes; the
present three fleets all have the same designed three-family composition.
Further fitting on these opened fleets is not needed to report this outcome.

Reproduce the additive audit, without optimizer or simulator calls:

```bat
python code\experiments\review_cfl_k_selection.py
```

The original producer tables/report are not overwritten. The audit's
`paper_cfl_k_selection_review*` outputs separately record available source
hashes, missing journals, replayed choices and scalar diagnostics.
