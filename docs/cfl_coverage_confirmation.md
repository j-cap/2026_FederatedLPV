# Fresh-fleet confirmation of coverage-aware learned priors

## Purpose and frozen scope

The earlier safeguard was chosen after opening the ten-fleet learned-group
confirmation. That original confirmation remains failed. This new experiment
uses ten independently generated fleets, seeds **2501–2510**, with 18 vehicles
per fleet: six Compact, six Sport and six SUV. It tests the proposed inference
rule prospectively. Earlier cohorts are never pooled into its estimates.

The configuration is `code/config/paper_cfl_coverage_confirmation.json`.
It commits every physical draw and pins the previous fitter and inference
code. Seeds 2301–2303 and 2401–2410 are explicitly excluded. Smoke checks use
seed 92501, never a confirmation fleet. Preflight checks all saved draws with
the existing 1e-12 relative / 1e-14 absolute tolerance, retaining the stored
values for fitting; IDs, families, speeds and partitions remain exact.
There is no resampling after inspecting outcomes.

The physical model, inputs, 12-second records, noise, integration, parameter
bounds, nominal center, initialization, penalties, K=3, three restart seeds
1701–1703, 80-round limit and 50-evaluation local-update limit are unchanged.
This inherits the documented CFL-FF population adaptation to a matched
tanh/tire-relaxation model. It does not introduce Pacejka mismatch or a new
controller. State availability and geometry assumptions remain unchanged.

## Conditions, methods and routing

| Condition | Training records | Evaluated targets |
|---|---|---|
| `complement` | 18 records; two vehicles/family at each of 13, 21, 29 m/s | All 18 vehicles/fleet |
| `same13` | The same physical 18 vehicles, all measured at 13 m/s | The six original 13 m/s targets/fleet |

The six matched targets reuse their exact complementary-condition arrays,
LocalOE fits and NominalPrior fits. The twelve changed peers get new training
records and fits. Both conditions have the same record count and duration.
New fleets reuse no fits, models or predictions from earlier studies.

Fit LocalOE, NominalPrior, SharedPrior, MixedGroups, OracleFamily and
LearnedGroups with the original code. Exact remains an evaluation reference.
Choose the lowest final penalized training objective among converged learned
restarts, using the existing deterministic tie break. Labels and forecast
errors never enter learned grouping or restart selection.

CoverageGuard selects the same vehicle's LearnedGroups forecast inside the
closed interval of its assigned group's observed training speeds; otherwise
it selects that vehicle's SharedPrior forecast. The 1e-10 m/s tolerance only
addresses roundoff. One training speed supports that speed only; bracketing
speeds allow interpolation. The rule applies uniformly in both conditions,
at all seven query speeds and both probes. All 9/33 m/s queries fall back.
There are no seed-specific, family-based or error-based exceptions.

The run finishes all fitting and restart selection, then saves all routing
decisions using only membership and speed metadata. A second lock pins **all
600 local/group/selection/routing checkpoints before any test forecasts are
evaluated**. This boundary is verified on resumption and during analysis.
Routing is constant within each constant-speed case. CoverageGuard therefore
copies the selected saved whole-case forecast errors exactly; it has no extra
fit or simulator call. Source arrays retain the original numerical map.

## Endpoints and claims

**Primary sharing endpoint:** clean yaw-rate RMSE over the two locally unseen
anchor speeds, with both test probes. Average four errors within each of the
180 vehicles, then within each fleet, then across ten fleets. The independent
replication unit is the fleet. CoverageGuard must achieve:

- At least 5% lower pooled mean than each of SharedPrior and NominalPrior.
- Improvement in at least 8/10 fleets for each comparison.
- A positive lower 95% paired fleet bootstrap bound for each comparison.
- Lower pooled mean than LocalOE and MixedGroups.
- Passing numerical and operating checks for the operational comparisons.

These are the previous practical primary criteria, now applied to the frozen
CoverageGuard method. Bootstrap settings remain 10,000 resamples and seed
552910. A passing fleet mean is not a family or individual-vehicle guarantee.

**Paired coverage endpoint:** compare the 60 unchanged 13 m/s targets on the
21/29 m/s probes. Report both conditions for every method. Confirmation of
coverage additionally requires complementary CoverageGuard to beat **both**
guarded and unguarded LearnedGroups in `same13`, with positive mean reduction,
8/10 fleet wins and a positive lower bootstrap bound for each comparison.
The unguarded comparator prevents a positive coverage claim based solely on
worsening the guarded same-speed comparator. This is a separate, predeclared
secondary claim, not a change to the primary prediction metric.

**Incremental safeguard endpoint:** report the reduction from unguarded
LearnedGroups to CoverageGuard on the same complementary primary cases, its fleet bootstrap
interval and every affected vehicle/case. Mark incremental improvement as
confirmed only when its positive lower bound and operational numerical checks
support it. A primary sharing result does not by itself establish an extra
benefit from the guard; a cohort with no primary fallback must show that.
This endpoint does not gate the primary sharing decision.

**Mandatory secondary reporting:** primary errors by family and training
speed; median, p90, p95 and maximum across vehicles and within each fleet;
all seven query speeds and regions, especially 9/33 m/s; selected and
unselected restart outcomes; family/speed ARI retrospectively; routing counts
and affected primary cases. Report negative family, tail and extrapolation
results alongside any mean gain. No thresholds for these diagnostics are
tuned using the new data.

**Numerical scope:** primary checks cover complementary-condition local and
nominal fits, SharedPrior, MixedGroups and the selected learned restart,
plus complementary training/test operating checks. Paired checks cover these
operational methods and operating checks in both conditions. Unselected
learned restarts may exhaust their fixed budget, but selection requires a
converged candidate. If none converges, execution stops and preserves all
attempts. An unconverged operational source is retained in the saved results
and fails its numerical gate; it is never replaced based on test errors.

OracleFamily is a privileged diagnostic reference, so its convergence is
reported separately. Unlike the original all-method quality flag, an
unconverged diagnostic oracle does not veto an otherwise valid operational
comparison. This distinction is fixed before the new data are evaluated.
Oracle-gain retention is omitted when its relevant reference has not
converged. No oracle budget, operational budget or stopping rule is extended.

## Windows execution and commit checkpoints

From the repository root in the existing Conda environment. Preflight performs
no fitting. Smoke checks a real residual/Jacobian/fit and spawned worker on
the short separate-seed record; it evaluates no confirmation test case.

```bat
git pull --ff-only
conda activate federated_lpv
python code\experiments\paper_cfl_coverage_confirmation.py preflight
python code\experiments\paper_cfl_coverage_confirmation.py smoke
python code\experiments\paper_cfl_coverage_confirmation.py freeze
git add results/tables/paper_cfl_coverage_confirmation_freeze.json results/tables/paper_cfl_coverage_confirmation_smoke.json
git commit -m "Freeze fresh-fleet coverage safeguard confirmation"
git push origin main
python code\experiments\paper_cfl_coverage_confirmation.py run --workers 5
```

Repeat `run --workers 5` after interruption. The same code, configuration,
fitting runtime and source hashes are required for resumption. Each optimizer
start, each client update, each group round and each forecast case is saved.
OS locks prevent simultaneous writers. Failure histories are saved with the
partial checkpoint inventory. No completed task is silently refitted.

There are 360 local checkpoints (60 attributed target copies and 300 new
record fits), 200 group jobs, 20 selections, 20 routing checkpoints and 240
evaluation jobs: **840 job checkpoints and 3,360 test records**. The primary
subset has 720 records. Multiple workers run independent client/group tasks
with one BLAS thread each. The two conditions' fitting finishes before their
test predictions are opened.

Push execution results before analysis. The wildcard also includes the two
locks, smoke receipt, and any failure history. If execution stops, use these
same commit commands to preserve its partial JSON checkpoints.

```bat
git add results/tables/paper_cfl_coverage_confirmation_*.json
git commit -m "Run fresh-fleet coverage safeguard confirmation"
git push origin main
python code\experiments\paper_cfl_coverage_confirmation.py analyze
start report\cfl_coverage_confirmation.html
git add results/tables/paper_cfl_coverage_confirmation_*.json results/tables/paper_cfl_coverage_confirmation_*.csv report/cfl_coverage_confirmation.html
git commit -m "Analyze fresh-fleet coverage safeguard confirmation"
git push origin main
```

Analysis verifies every locked checkpoint, the training-only restart rule,
matched target data/fits and metadata-only routing before writing tables,
the HTML report and an audit. It never fits or simulates. Scalar analysis may
run on another platform while preserving fitting provenance and recording
the analysis runtime. A rerun of already complete `run` verifies its saved
execution manifest and returns without new fits.

## Restoring ignored arrays

Keep `results/data/paper_cfl_coverage_confirmation` on the fitting machine.
From committed checkpoints, reconstruct or verify available training and
evaluation arrays without changing any JSON manifest or scalar result:

```bat
python code\experiments\paper_cfl_coverage_confirmation.py restore
```

This also supports partial runs. It verifies every saved array hash. Use the
original fitting runtime/platform: floating-point differences across operating
systems can prevent exact array restoration even when scalar analysis is
portable. No approximate arrays replace original evidence. CoverageGuard
requires no extra arrays because it chooses whole saved forecasts.

## Implementation verification

```bat
python -m pytest code\tests\test_cfl_coverage_confirmation.py code\tests\test_cfl_coverage_guard.py -q
```

Integration checks use the separate smoke fleet and short records, with
optimizer stubs to exercise all workflow stages quickly. They verify the
pre-evaluation boundary, exact matched-target reuse, resumption, no refitting
or simulation during analysis, stale-parent rejection, failure capture and
hash-checked restoration. The separate CLI smoke uses a real numerical fit
and a spawned process. Native Windows execution remains a local smoke check;
the preparation tests are recorded with their actual Linux runtime.
