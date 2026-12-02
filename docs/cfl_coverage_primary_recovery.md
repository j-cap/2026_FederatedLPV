# Failure review and recovery of the original primary endpoint

## Archived outcome

Source commit `f692e54` preserves the failed fresh-fleet confirmation. The
archive contains all **360 local checkpoints, 200 group attempts, and 30 saved
selection/routing checkpoints**. Their 590 hashes match the failure inventory;
the recovery configuration additionally pins the source freeze and failure
manifest. All original files and the original numerical failure are retained.

| Condition and method | Converged | Budget exhausted |
|---|---:|---:|
| Complement: SharedPrior | 10 | 0 |
| Complement: MixedGroups | 30 | 0 |
| Complement: OracleFamily | 30 | 0 |
| Complement: learned restarts | 30 | 0 |
| Same13: SharedPrior | 10 | 0 |
| Same13: MixedGroups | 30 | 0 |
| Same13: OracleFamily | 23 | 7 |
| Same13: learned restarts | 24 | 6 |

Both **same13 fleets 2506 and 2509** have no eligible learned restart. The
original runner stopped at fleet 2506 before reaching the second failure in
selection. Its records already contain all the completed group attempts.
Missing later selections are a consequence of that stop, not missing fitting.

At fleet 2506, assignments were stable and local optimizers converged in all
three restarts. At round 80, maximum log-parameter movements were 0.002406,
0.002123 and 0.003792, above the 0.001 limit. Relative objective changes were
6.34e-7, 4.64e-7 and 1.94e-6; the third also missed the 1e-6 objective limit.
These are fixed-budget outer convergence failures. They are preserved rather
than relabelled, assigned extra rounds, or selected by prediction quality.

There are **no original evaluation checkpoints**. No primary prediction result
or coverage benefit can be inferred from this fitting archive alone. The
paired coverage endpoint is unavailable across the full original cohort;
the two failed same-speed fleets are not dropped to manufacture a comparison.

## What is recovered

All original ten complementary fleets have valid saved models and routing
decisions. An additive evaluation-only command recovers their original primary
endpoint. It uses all 180 vehicles, the same seven query speeds, both probes,
the same fitting outputs, and the same inference rule. No optimizer is called.

The original primary subset remains 720 cases: four unseen-anchor-speed/probe
cases per vehicle, averaged within vehicle, fleet, then the ten fleets. The
5% improvement, 8/10 fleet-win and positive fleet-paired bootstrap-bound
criteria against SharedPrior and NominalPrior remain unchanged. Pooled
LocalOE and MixedGroups must also improve, with the original primary numerical
and operating checks. The 10,000 resamples and seed 552910 are unchanged.

This is an **execution amendment after training failure and before test
evaluation**. A supported recovered primary endpoint must not be presented
as a completed full confirmation. Paired coverage stays explicitly unavailable.
There is no refitting, seed replacement, case exclusion, stopping-rule change
or comparison on only successful same-speed fleets.

Routing metadata shows eight primary queries, hence 16 probe cases, falling
back to SharedPrior. They involve six clients across three fleets:
2502/vehicle_08, 2502/vehicle_15, 2508/vehicle_05, 2508/vehicle_09,
2510/vehicle_02 and 2510/vehicle_11. This says where the guard will act; its
accuracy remains unknown until the forecast evaluation. Incremental benefit
over unguarded LearnedGroups is reported separately from the sharing result.

All primary families, training-speed strata, vehicle quantiles and per-fleet
quantiles, individual errors, and all query speeds including 9/33 m/s are
saved. Negative family, tail or extrapolation results must accompany the
primary mean. No closed-loop or within-rollout switching benefit is tested.

## Provenance and isolation

The new namespace is `paper_cfl_coverage_primary_recovery`. Its configuration
pins the 592 source files. Its own freeze pins the recovery code and actual
forecast-evaluation runtime before new predictions are opened. The source
fits retain their original Windows/Python 3.12.15 provenance.

Each new evaluation checkpoint explicitly distinguishes:

- `provenance` with `provenance_scope: source_fitting`: the locked source model
  provenance, retained for the original parent-chain verifier.
- `evaluation_provenance`: the recovery code and actual forecast runtime.

Analysis records its own runtime separately and can run on another platform.
Forward forecasts can be evaluated on another platform under the new freeze;
these are new evaluations of frozen models, not restored original trajectories.
Source models, data, assignments, selections, routes and failure records keep
their original hashes. The 180 new evaluation jobs produce 2,520 forecast
cases and no new fitting jobs. The original source training arrays are not
needed for this phase.

## Windows commands and checkpoints

Use the existing environment. The smoke check runs one short forecast from
separate seed 92501 in a spawned worker and does no fitting.

```bat
git pull --ff-only
conda activate federated_lpv
python code\experiments\paper_cfl_coverage_primary_recovery.py preflight
python code\experiments\paper_cfl_coverage_primary_recovery.py smoke
python code\experiments\paper_cfl_coverage_primary_recovery.py freeze
git add results/tables/paper_cfl_coverage_primary_recovery_*.json results/tables/paper_cfl_coverage_primary_recovery_source_*.csv
git commit -m "Freeze evaluation-only primary recovery"
git push origin main
python code\experiments\paper_cfl_coverage_primary_recovery.py run --workers 8
```

Repeat the same `run` command to resume. Changing only the worker count is
supported. Wait for old workers to stop before resuming; retain the same
recovery code, evaluation environment and folders. Every complete forecast
case is checkpointed atomically. Completed cases and clients are reused.

Push execution before analysis. If interrupted, these JSON commands also
preserve the partial new evaluation checkpoints.

```bat
git add results/tables/paper_cfl_coverage_primary_recovery_*.json
git commit -m "Evaluate frozen complementary fleet models"
git push origin main
python code\experiments\paper_cfl_coverage_primary_recovery.py analyze
git add results/tables/paper_cfl_coverage_primary_recovery_*.json results/tables/paper_cfl_coverage_primary_recovery_*.csv report/cfl_coverage_primary_recovery.html
git commit -m "Analyze recovered primary endpoint with paired coverage unavailable"
git push origin main
```

The source fit audit can be repeated without any simulation:

```bat
python code\experiments\paper_cfl_coverage_primary_recovery.py audit
```

To reconstruct or verify the new ignored forecast arrays from their committed
checkpoints, without changing JSON manifests or calling an optimizer:

```bat
python code\experiments\paper_cfl_coverage_primary_recovery.py restore
```

Use the original **recovery evaluation** platform/runtime for exact restoration.
Original source training arrays remain in their separate namespace. The
restore command supports partial new evaluation runs and checks trace hashes.

## Verification

The preparation tests use short separate-seed records and controlled source
fit stubs. They induce the secondary convergence failure, forbid any optimizer
call during recovery, exercise all original primary vehicles, check resumption
and hash-identical array restoration, reject incomplete evaluation inventories
and changed source files, and verify separate fitting/evaluation/analysis
provenance. Passing a primary gate cannot mark paired confirmation complete.

```bat
python -m pytest code\tests\test_cfl_coverage_primary_recovery.py code\tests\test_cfl_coverage_guard.py -q
```

Preparation checks ran on Linux. Native Windows forward evaluation is checked
by the local smoke command. No production recovery forecasts were evaluated
while preparing this code.
