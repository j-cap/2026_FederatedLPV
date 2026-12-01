# Coverage safeguard: post-hoc diagnostic

This diagnostic follows the support failure documented in
`docs/cfl_learned_groups_confirmation_review.md`. The original confirmation
failed its frozen criteria and remains unchanged. The new rule was chosen after
those results were inspected. Both the development cohort and the opened
confirmation cohort are therefore descriptive evidence for this revision, not
independent confirmation. Keep them separate throughout reporting.

## Rule fixed before routing the saved cases

For each query speed, obtain the training speeds of all members of that
vehicle's selected learned group. Use that vehicle's frozen LearnedGroups model
inside the closed interval from the smallest to the largest group training
speed. Otherwise use that vehicle's frozen SharedPrior model. The only tolerance
is 1e-10 m/s for numerical roundoff.

- A group observed only at 13 m/s supports 13 m/s only.
- A group observed at 13 and 29 m/s supports interpolation, including 17, 21
  and 25 m/s. This is eligibility based on speed coverage, not an accuracy test.
- Apply the rule uniformly to both `complement` and `same13`, every vehicle,
  both probes, and all seven saved query speeds. All groups fall back at 9 and
  33 m/s because those speeds are outside fleet support.
- Do not use family labels, physical parameters, fitted parameter distances,
  residuals, prediction errors, test operating checks or seed-specific rules.
  Do not change assignments, models, restart selection or optimization budgets.
- SharedPrior is a fallback, not an accuracy or safety certificate. It too
  extrapolates outside fleet support. No claim is made for switching models
  within a changing-speed rollout or for closed-loop control.

`code/config/paper_cfl_coverage_guard_posthoc.json` pins the source files and
evidence. The router consumes a whitelist of membership and speed metadata.
`run` writes decisions without computing revised performance aggregates.
`analyze` verifies those decisions and copies each selected frozen whole-case
error exactly. This is valid because speed and routing are constant throughout
each saved test case. No optimizer, new fit, trajectory generation or simulation
is needed.

## Evaluation and interpretation

Keep the original metrics and targets. Primary prediction is the mean over the
other two anchor speeds and both probes, per vehicle, then fleet, then cohort.
Compare CoverageGuard with unguarded LearnedGroups, SharedPrior, NominalPrior,
LocalOE and MixedGroups; keep OracleFamily as a reference. Report fleet/vehicle
wins, family means, primary tails, and prediction regions, including the 9 and
33 m/s extrapolation region. Save every fallback's routing metadata.

The paired coverage comparison uses the original 13 m/s targets evaluated at
21 and 29 m/s. Report both conditions separately. In `same13`, every unseen
query falls back to SharedPrior. This can worsen the same-speed condition, so
an increased complementary-versus-same-speed contrast must not be presented as
an improvement to both conditions. Show the changes from unguarded LearnedGroups
on both sides.

Use the original 10,000 paired fleet bootstrap resamples, seed 552910, only as
descriptive intervals. Do not apply a new pass/fail gate to the already opened
confirmation, pool cohorts, remove hard cases or claim independent validation.
The original same-speed oracle convergence limitations remain in its report;
SharedPrior and selected LearnedGroups predictions used by this rule must be
converged. All original source evidence must retain its committed hashes.

## Local commands and checkpoints

From the repository root in the existing `federated_lpv` environment:

```bat
git pull --ff-only
python code\experiments\paper_cfl_coverage_guard_posthoc.py preflight
python code\experiments\paper_cfl_coverage_guard_posthoc.py run
git add results/tables/paper_cfl_coverage_guard_posthoc_routes.csv results/tables/paper_cfl_coverage_guard_posthoc_execution.json
git commit -m "Archive post-hoc coverage safeguard routing"
git push origin main
python code\experiments\paper_cfl_coverage_guard_posthoc.py analyze
git add results/tables/paper_cfl_coverage_guard_posthoc_*.csv results/tables/paper_cfl_coverage_guard_posthoc_analysis.json report/cfl_coverage_guard_posthoc.html
git commit -m "Analyze post-hoc coverage safeguard tradeoffs"
git push origin main
```

If the results are already committed, `run` verifies the saved routing checkpoint
and reports `routing_already_complete`; do not create an empty commit. Analysis
can be rerun on another platform while preserving the original routing runtime
and recording the new analysis runtime. CSV output uses LF line endings and
source hashing normalizes CRLF for Windows checkouts.

No ignored source trajectories are needed to restore this diagnostic. The
committed frozen scalar predictions and learned membership checkpoints are
sufficient. To reproduce in an isolated checkout without overwriting archived
diagnostic files:

```bat
git worktree add --detach ..\FederatedLPV-coverage-replay HEAD
cd ..\FederatedLPV-coverage-replay
python -c "from pathlib import Path; [(p.unlink()) for p in Path('results/tables').glob('paper_cfl_coverage_guard_posthoc_*') if p.name not in ['paper_cfl_coverage_guard_posthoc_validation.json']]; Path('report/cfl_coverage_guard_posthoc.html').unlink(missing_ok=True)"
python code\experiments\paper_cfl_coverage_guard_posthoc.py run
python code\experiments\paper_cfl_coverage_guard_posthoc.py analyze
```

The source checksums are verified on every command. This reconstruction retains
the source results; new diagnostic execution provenance records the local
runtime. Unit checks:

```bat
python -m pytest code\tests\test_cfl_coverage_guard.py -q
```
