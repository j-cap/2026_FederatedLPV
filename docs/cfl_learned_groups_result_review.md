# Learned vehicle groups: development result review

The predeclared development screen passes for both compatible sharing and
complementary-speed coverage. This supports freezing the current method and
running the reserved ten-fleet confirmation without further tuning.

## Primary unseen-speed prediction

| Method | Mean clean yaw RMSE [deg/s] | Vehicles improved by LearnedGroups / 54 |
|---|---:|---:|
| LocalOE | 0.008931 | 37 |
| NominalPrior | 0.007742 | 39 |
| SharedPrior | 0.007777 | 38 |
| OracleFamily | 0.004850 | 14 |
| MixedGroups | 0.007988 | 38 |
| LearnedGroups | 0.005307 | — |

LearnedGroups reduces error by 31.8% versus SharedPrior, 31.5% versus
NominalPrior, 40.6% versus LocalOE and 33.6% versus MixedGroups. It improves
each comparison in all three fleets. It retains 84.4% of the observed oracle
improvement over SharedPrior; its mean error is 9.4% above OracleFamily.
The absolute reduction versus SharedPrior is 0.002471 deg/s.

These are 216 primary test records nested within 54 vehicles and three fleets.
The three fleets, rather than the individual records, are the independent
replication units. Three-fleet bootstrap intervals are descriptive, and this
is a development result rather than completed confirmation.

| Family | Shared prior [deg/s] | Learned groups [deg/s] | Reduction |
|---|---:|---:|---:|
| Compact | 0.005378 | 0.004800 | 10.8% |
| Sport | 0.012533 | 0.006901 | 44.9% |
| SUV | 0.005421 | 0.004219 | 22.2% |

Eight of nine family/fleet means improve versus SharedPrior. Compact in fleet
2303 worsens by 18.8%, and only 8/18 compact vehicles improve, compared with
16/18 sport and 14/18 SUV vehicles. Thus pooled family means do not imply
uniform client benefit. Overall, 38/54 vehicles improve versus SharedPrior.
The fleet-wide 90th percentile improves from 0.018468 to 0.011598 deg/s,
while the largest individual absolute deterioration is 0.004586 deg/s.

## Matched coverage control

The same eighteen low-speed target vehicles keep exactly the same training
arrays, LocalOE fits and nominal-prior fits. Both conditions retain 18 records
of 12 seconds per fleet. Only the peers' training speeds change. Targets are
evaluated on the same probes at 21/29 m/s.

| Fleet | Complementary peers [deg/s] | Same-speed peers [deg/s] | Reduction |
|---|---:|---:|---:|
| 2301 | 0.013020 | 0.019130 | 31.9% |
| 2302 | 0.011761 | 0.016612 | 29.2% |
| 2303 | 0.008501 | 0.012118 | 29.8% |

Across the paired targets, LearnedGroups improves from 0.015954 to 0.011094
deg/s, a 30.5% reduction. All three fleet means and 17/18 target vehicles
improve. LocalOE and NominalPrior are identical between conditions, verifying
that target data and these controls are matched.

OracleFamily also benefits from complementary peers by 23.8%, despite fixed
family assignments. This supports a coverage contribution beyond merely
changing learned assignments. LearnedGroups retrains both assignments and
centers, so its total coverage gain combines both effects; the two percentages
are not an additive decomposition.

## Grouping diagnostics

| Condition | Fleet | Family ARI | Group sizes |
|---|---:|---:|---|
| complement | 2301 | 0.693 | [8, 4, 6] |
| same13 | 2301 | 0.244 | [6, 6, 6] |
| complement | 2302 | 1.000 | [6, 6, 6] |
| same13 | 2302 | 0.578 | [6, 5, 7] |
| complement | 2303 | 0.828 | [7, 6, 5] |
| same13 | 2303 | 0.509 | [8, 4, 6] |

All selected learned solutions have three active groups. Every complementary
group spans all three training speeds. Complementary-condition family ARI is
0.693, 1.000 and 0.828; speed ARI is near zero or negative. The assignments
therefore show family-related structure across operating speeds. Same-speed
family recovery is weaker. These are retrospective diagnostics: labels do not
enter initialization, updates, restart selection or progression decisions.

## Integrity and scope

All 246 result checkpoints pass payload, source, runtime-consistency and parent
checks. All 60 group jobs, including all 18 learned restarts, converge. All
216 selected local/prior fit entries are converged, including reused copies.
All 1008 test records pass operating checks. The 4536 frozen baseline metric
entries agree with the original diagnostic. Independent scalar reconstruction
agrees with the committed analysis. The original Windows analysis manifest is
preserved. This review runs no optimizers or simulations.

This supports learned compatible sharing and complementary-speed prediction
in the present controlled population. K=3 is prescribed. The plant remains
the matched tanh/relaxation model with known geometry; unseen physical classes,
nonlinear Pacejka mismatch and closed-loop benefit are not established.
Absolute yaw errors remain small. Weak friction identification and compact
client losses remain limitations to report rather than reasons to remove cases.

## Next step

Freeze the current algorithm, restarts, weights and endpoints, then run the
already reserved ten independent confirmation fleets. Keep all existing
controls, paired targets and tail reporting. No further method change is
needed before this confirmation. The confirmation lock must be made in the
original fitting environment (Windows, Python 3.12.15 and the saved package
versions); scalar analysis can be performed elsewhere.

The execution, commit/push and analysis commands are in
[the experiment protocol](cfl_learned_groups_experiment.md#confirmation-after-development-review).

To reproduce only this review:

```bat
python code\experiments\analyze_cfl_learned_groups_review.py
git add docs/cfl_learned_groups_result_review.md
git add results/tables/paper_cfl_learned_groups_development_review.json
git commit -m "Review learned vehicle groups development results"
git push origin main
```
