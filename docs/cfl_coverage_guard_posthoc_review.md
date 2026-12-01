# Coverage safeguard: result review

**Conclusion:** speed-support routing removes the diagnosed unsupported-group
failure and improves the primary fleet average. It does not repair errors in
fully supported groups and gives up some useful extrapolation. This is a
post-hoc diagnostic on two previously inspected cohorts. The original failed
confirmation remains failed; no independent confirmation is claimed.

## Rule and primary result

Use the selected LearnedGroups model when the query speed lies inside the
closed interval of its group's observed training speeds. Otherwise use the
same vehicle's frozen SharedPrior prediction. Apply the rule uniformly to both
conditions and all saved speeds/probes. Labels and errors do not enter routing.
No refit, alternative restart, new simulation or change to source evidence was
performed. The protocol is in `docs/cfl_coverage_guard_posthoc.md`.

Primary yaw-rate prediction RMSE, averaged per vehicle over the other two
anchor speeds and both probes, then per fleet and cohort, in deg/s:

| Method | Development: 3 fleets | Opened confirmation: 10 fleets |
|---|---:|---:|
| LocalOE | 0.008931 | 0.011615 |
| NominalPrior | 0.007742 | 0.008335 |
| SharedPrior | 0.007777 | 0.008260 |
| MixedGroups | 0.007988 | 0.008729 |
| LearnedGroups | 0.005307 | 0.007442 |
| CoverageGuard | 0.005307 | 0.007012 |
| OracleFamily reference | 0.004850 | 0.006154 |

In the opened confirmation cohort, CoverageGuard reduces RMSE by **15.1%**
relative to SharedPrior, versus 9.9% for unguarded LearnedGroups. It wins on
9/10 fleets versus SharedPrior (previously 8/10) and 116/180 vehicles, with two
additional vehicles tied through fallback. The descriptive paired fleet
bootstrap interval for SharedPrior minus CoverageGuard is
[0.000602, 0.001915] deg/s. This interval uses already opened data and is not
a replacement confirmation test. Gains versus NominalPrior, LocalOE and
MixedGroups are 15.9%, 39.6% and 19.7%, respectively.

Only **8/720 primary cases, belonging to 2/180 vehicles**, fall back: seed 2402,
Sport vehicles 07 and 08, whose selected group contains only 13 m/s training
records. The remaining 178 vehicles' primary results are identical to the
unguarded method. Fleet 2402 changes from 0.010681 to 0.006378 deg/s, compared
with 0.006738 for SharedPrior. Thus all incremental primary improvement comes
from one fleet. The descriptive interval for improvement over unguarded
LearnedGroups itself includes zero. Development primary results are unchanged.

## Tradeoffs that remain visible

**Same-speed comparison.** On the 60 low-speed confirmation targets evaluated
at 21/29 m/s:

| Method | Complementary-speed peers | Same-speed peers |
|---|---:|---:|
| LearnedGroups | 0.016017 | 0.018718 |
| CoverageGuard | 0.014727 | 0.019958 |

The complementary condition improves by 8.1%, but the same-speed condition
worsens by 6.6% because every unseen-speed query falls back to SharedPrior.
The revised 26.2% paired coverage contrast, with 10/10 fleet wins, therefore
includes a worse comparator. It cannot all be attributed to an improvement
in the complementary condition. On development, the complementary condition
is unchanged and the same-speed condition worsens by 31.3%.

**Outside fleet support.** At 9 and 33 m/s every group falls back to SharedPrior.
In the complementary condition this increases mean RMSE from 0.013063 to
0.013154 deg/s on confirmation (+0.7%), and from 0.007566 to 0.010287 on
development (+36.0%). This loss must accompany the primary benefit. SharedPrior
is also extrapolating here; fallback is not a forecast-accuracy certificate.

**Fully supported groups.** Compact primary mean remains 0.008359 versus
0.007693 for SharedPrior, **8.7% worse**. The worst primary vehicle remains
0.159117 versus SharedPrior's 0.131796 deg/s; the rule does not detect this
failure. Sport improves from 0.008829 to 0.007538, and SUV is unchanged at
0.005138. Fleet 2403 still loses to SharedPrior. Speed support is an eligibility
condition for learned-group use; it does not establish that the grouping or
model is accurate whenever that condition is satisfied.

## Integrity and reproducibility

The routing checkpoint contains 2,184 metadata-only decisions. The analysis
replays 1,008 development and 3,360 confirmation cases, including all regions,
with no exclusion or pooled-cohort estimate. Selected LearnedGroups and
SharedPrior source fits are converged. The original same-speed oracle
convergence limitations remain documented in the source report.

All 26 targeted tests passed. The audit verifies the source evidence, routing,
exact copying of both saved RMSE metrics, archived primary means and original
decisions. An isolated checkout reconstructed every diagnostic table, report,
execution manifest and analysis manifest with identical hashes (12 files).
The existing routing command was also checked for idempotent reuse. These
initial checks ran on Linux at commit `b42806a`.

### Windows replay review, 2026-12-01

User commit `938747e` reran the analysis on Windows, Python 3.12.15. Comparing
its manifests with `b42806a` verifies identical cohort statistics, routing
execution, table hashes and report hash. The analysis manifest changes only
its analysis runtime; the audit records the new manifest hash and omits the
optional isolated-checkout receipt. No new fleets, fit or test predictions
were added. This confirms reproducibility of the saved-case analysis across
platforms, without adding independent scientific evidence.

The original auditor wrote `native_windows_tested: false` as a constant. That
field did not inspect the runtime. It is now replaced by explicit
`source_analysis_runtime` and `audit_runtime` records, keeping the Windows
analysis separate from a later Linux audit. The original pre-execution
validation receipt remains unchanged and correctly records its Linux tests.
The original Windows analysis manifest is preserved.

The scientific assessment above is unchanged: the safeguard removes a
specific support failure, its incremental primary benefit occurs in one
fleet, and Compact, worst-vehicle and extrapolation failures remain. Freeze
the rule before evaluating fresh fleets; do not treat this replay as a new
confirmation or tune the rule using these outcomes.

```bat
python code\experiments\audit_cfl_coverage_guard_posthoc.py
```

The HTML report is `report/cfl_coverage_guard_posthoc.html`; per-vehicle,
fleet, family, paired-condition, region and routing data are saved under
`results/tables/paper_cfl_coverage_guard_posthoc_*`.

This is sufficient to justify freezing this safeguard for fresh validation if
we pursue the revision. Further tuning on these fleets would not establish
generalization. A fresh confirmation must retain the primary metric and also
report the family, tail and extrapolation tradeoffs above.
