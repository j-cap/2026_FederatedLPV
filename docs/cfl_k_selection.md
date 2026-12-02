# Efficient development study: choosing K for physical-model priors

This is the next development experiment for the continuous-time physical-model
paper. It uses only the already opened Compact/Sport/SUV fleets 2301–2303,
under complementary-speed training. It is not fresh confirmation. The existing
fixed-K results and the incomplete same13 confirmation remain unchanged.

## Question and comparisons

Does a reproducible training-only rule select a useful number of personalized
prior centers without being supplied the designed family count?

Candidates are K=1,2,3,4,5,6. **K=1 is SharedPrior: unclustered personalized FL.**
Every vehicle retains its own physical parameters for every K. K>1 learns
several regularization centers and assignments; it does not force vehicles to
share one parameter vector per group.

The model, observations, weights, bounds and numerical stopping rules are the
same as the preceding learned-group study: one 12-second yaw record per vehicle,
known steering/speed/geometry and settled zero initial state; six positive
physical ratios/relaxation parameters; W=diag(10,10,10,0,4,4); 80 outer rounds,
50 evaluations per client update; restart seeds 1701–1703. Family labels and test
errors never enter the choice of K.

| Work | Reused | New |
|---|---:|---:|
| Local/nominal fitting checkpoints | 54 | 0 |
| K=1 SharedPrior fits | 3 | 0 |
| K=3 restart fits | 9 | 0 |
| K=2,4,5,6, three restarts, three fleets | 0 | **36 group fits** |

The resulting inventory has 48 group-job checkpoints: 12 attributed reuse
records and 36 new fits. K=1 has one deterministic fit, not three duplicate
restarts. Original K=1/K=3 and baseline forecast errors are also reused.
Only the two locally unseen anchor speeds and the two primary probes are
evaluated for the new models. The same13 condition and seven-speed diagnostic
grid are not rerun in this focused study.

## Efficiency and numerical equivalence

`fast_relaxation.py` compiles the original RK4 map and its complex-step
sensitivities using Numba, with fast-math disabled. The model, internal maximum
step (0.001 s), sampling (0.01 s) and nonlinear solver are unchanged. The new
client inherits the frozen solver and regularizer and replaces the expensive
Python-level simulation loop. It is a numerically equivalent implementation,
not a claim of bit-identical floating-point arithmetic.

The smoke check compares predictions and all six derivatives against the
original implementation at 13/21/29 m/s and over one full 12-second record.
It also runs a real bounded fit in a spawned worker. Its receipt records the
actual platform, runtime, differences and a warm full-record kernel benchmark.
Do not interpret the kernel speedup as a guaranteed full-run speedup.

Each worker has one BLAS thread and reuses loaded records and local client
objects across jobs. A compiled disk cache is warmed before spawning workers.
There is no GPU dependency. Install only the small isolated accelerator extra;
the existing NumPy version remains pinned at 2.3.5.

Training arrays are copied from existing local caches when present. If absent,
the unchanged original generator restores them once and verifies the committed
source array hash. A mismatch stops execution: copy the original Windows NPZs
or use the original environment rather than substituting approximate records.
The accelerated fitter never changes those source data.

## Frozen development selector

1. For each K, retain the lowest penalized training objective among **converged**
   restarts, with a deterministic key tie break. Preserve all failed attempts.
2. A smaller-K solution is feasible with unused extra centers. Form the running
   minimum of the six objectives and retain the actual originating model for
   every at-most-K cap. Save raw curves and numerical reversals too.
3. Normalize the cap index and objective range to [0,1]. Select the largest
   positive vertical distance below the chord joining the two endpoints.
   Ties choose the smallest cap. Return the retained model's originating K and
   its actual active group count separately.
4. Choose K=1 when total training reduction is below **0.5%** or maximum
   normalized chord distance is below **0.10**. These are explicit provisional
   development thresholds, not statistical guarantees or already validated values.
5. If any K lacks an eligible restart, mark automatic selection unavailable.
   Do not silently drop it or extend its optimizer budget.

Repeat this choice leaving out each restart seed in turn, without fitting
again. This is **restart sensitivity**, not data-resampling stability. The
three resulting choices and any incomplete sensitivity curves are saved.

Selection uses the training objective only. More groups can lower that objective
without improving prediction; even a sharp elbow does not certify useful
cross-speed transfer. The forecast evaluation assesses that question after
selection. A final selector, including its thresholds, will need to be fixed
after development review and tested on fresh fleets. No new confirmation cohort
is generated or run by this code.

## Forecasts and reporting

All training attempts finish before `select` writes a lock covering every K
choice. `evaluate` verifies this lock before opening test results. It reports
both raw and speed-guarded predictions for each eligible K and the automatic
choice. The guard is the unchanged group-speed-interval rule with SharedPrior
fallback. This separates cluster-count effects from routing effects.

The primary error averages the four unseen-anchor cases within each vehicle,
then vehicles within fleet, then the three fleets. CSVs retain every case,
vehicle and fleet. Incomplete method rows receive no pooled mean. The report
shows training curves, prediction curves, selected caps/model counts, active
groups, group sizes and speed support, post-hoc family/speed ARI, convergence,
and actual numerical cost. A 5%/two-of-three-fleets screen against the nominal
and shared priors is descriptive development evidence only.

## Windows commands

From the repository root in the existing Conda environment:

```bat
git pull --ff-only origin main
conda activate federated_lpv
python -m pip install -r code\requirements-k-selection.txt
python code\experiments\paper_cfl_k_selection.py preflight
python code\experiments\paper_cfl_k_selection.py smoke
python code\experiments\paper_cfl_k_selection.py freeze
git add results/tables/paper_cfl_k_selection_*
git commit -m "Freeze K-selection development protocol and numerical smoke"
git push origin main
python code\experiments\paper_cfl_k_selection.py run --workers 8
```

Archive fitting before selection or forecast evaluation:

```bat
git add results/tables/paper_cfl_k_selection_*
git commit -m "Run K-selection development group fits"
git push origin main
python code\experiments\paper_cfl_k_selection.py select
git add results/tables/paper_cfl_k_selection_*
git commit -m "Lock training-only cluster-count choices"
git push origin main
python code\experiments\paper_cfl_k_selection.py evaluate --workers 8
git add results/tables/paper_cfl_k_selection_*
git commit -m "Evaluate frozen cluster-count choices"
git push origin main
python code\experiments\paper_cfl_k_selection.py analyze
start report\cfl_k_selection.html
git add results/tables/paper_cfl_k_selection_* report/cfl_k_selection.html
git commit -m "Analyze cluster-count sensitivity and training-only selection"
git push origin main
```

`analyze` reads saved scalar outputs only and can run on a different platform;
it calls neither the optimizer nor the simulator. No fitting/evaluation is
hidden inside `run` or `analyze`.

## Progress, interruption and resumption

```bat
python code\experiments\paper_cfl_k_selection.py status
```

The status output distinguishes missing/running/finished attempts, convergence
failures, completed rounds, pending client updates and time since the last
checkpoint. `all_jobs_finished=true` means all attempts terminated; inspect
the numerical counts and the selection status separately.

Each completed client update is appended to a checksummed, fsynced `.jsonl`
journal. The compact model snapshot is rewritten once per completed round.
This avoids rewriting the full history after every client. Resumption verifies
the applied journal prefix and reuses pending completed updates. A torn final
uncommitted line is preserved as a `.partial_tail` file; it does not replace a
completed update. All these files match the checkpoint wildcard above.
The repository fixes journal line endings to LF so byte offsets remain valid
after Windows/Linux checkouts.

Press Ctrl+C once. The parent asks workers to finish their current client
updates, save and exit. Wait for the process to return before restarting:

```bat
python code\experiments\paper_cfl_k_selection.py run --workers 12
```

Worker count is not part of the frozen numerical protocol. Completed jobs and
saved client updates are reused. An optimization interrupted before its update
was saved may repeat. Evaluation is likewise resumable per saved test case:

```bat
python code\experiments\paper_cfl_k_selection.py evaluate --workers 12
```

OS locks reject simultaneous writers. Do not edit the code, configuration or
numerical environment while this frozen study is in progress.

## Restore ignored arrays without changing results

On the fitting/evaluation machine in its original frozen environment:

```bat
python code\experiments\paper_cfl_k_selection.py restore --kind training
python code\experiments\paper_cfl_k_selection.py restore --kind evaluation
```

Training restoration checks original recorded-array hashes. Evaluation
restoration reconstructs the new forecasts from frozen models and verifies
their committed array hashes. Existing arrays are checked too. Both commands
leave model checkpoints, scalar metrics, selection locks and manifests unchanged.
Old baseline predictions are referenced through their committed scalar outputs;
their original restoration commands remain in the preceding experiment protocol.

## Archiving journals from the first run

The original repository ignore rules excluded `.jsonl` files even when using
the checkpoint wildcard above. The tracking exception now includes this study's
journals and incomplete-tail receipts. If the first execution archive was pushed
before that fix, add its existing 36 journals on the original run machine:

```bat
git add -f results/tables/paper_cfl_k_selection_*.jsonl
git commit -m "Archive K-selection client-update journals"
git push origin main
```

No refitting or simulation is needed. The execution manifest already pins their
expected hashes. A full execution audit and resumption from a clean checkout
require those files; final model and forecast summaries alone do not replace
the journal archive.

## Preparation verification

```bat
python -m pytest code\tests\test_cfl_k_selection.py -q
```

The checks cover the compiled response and six derivatives, finite-difference
agreement, elbow fallback, incomplete curves, restart eligibility, training-only
selection, a mid-round crash, journal corruption, no refitting of completed or
reused work, locked evaluation, exact array restoration and simulation-free
analysis. The smoke receipt identifies its actual runtime; local Windows smoke
is required before freezing the production run.
