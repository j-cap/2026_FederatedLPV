# Learned vehicle groups: ten-fleet confirmation review

The frozen confirmation criteria are not met. The method improves average
prediction error, but both primary confidence intervals and the coverage
confidence interval include zero. Three selected reference baselines also
exhaust their iteration budget. Preserve this result as a failed confirmation;
do not merge it with development to claim confirmation success.

## Primary comparison

Ten fresh fleets, 180 vehicles, and 720 unseen-speed test records were evaluated.
Each vehicle contributes two probes at each of its two locally unobserved anchor
speeds. The independent replication units are the ten fleets.

| Method | Mean clean yaw-rate RMSE [deg/s] | Vehicles improved by LearnedGroups / 180 |
|---|---:|---:|
| LocalOE | 0.011615 | 127 |
| NominalPrior | 0.008335 | 124 |
| SharedPrior | 0.008260 | 116 |
| OracleFamily | 0.006154 | 63 |
| MixedGroups | 0.008729 | 116 |
| LearnedGroups | 0.007442 | — |

LearnedGroups improves the pooled mean by 9.9% over SharedPrior, 10.7% over
NominalPrior, 35.9% over LocalOE and 14.7% over MixedGroups. It beats the shared
and nominal priors in 8/10 fleets, satisfying the mean and fleet-count parts
of the frozen screen. However, the paired fleet-bootstrap 95% interval for
the absolute improvement over SharedPrior is [-0.000476, 0.001859] deg/s and
the interval versus NominalPrior is [-0.000442, 0.001896] deg/s. Both fail the
predeclared positive-lower-bound requirement.

| Fleet | Shared prior [deg/s] | Learned groups [deg/s] | Reduction |
|---|---:|---:|---:|
| 2401 | 0.005533 | 0.004453 | 19.5% |
| 2402 | 0.006738 | 0.010681 | -58.5% |
| 2403 | 0.008723 | 0.009170 | -5.1% |
| 2404 | 0.006976 | 0.004965 | 28.8% |
| 2405 | 0.007302 | 0.004991 | 31.7% |
| 2406 | 0.007116 | 0.006457 | 9.3% |
| 2407 | 0.008479 | 0.006121 | 27.8% |
| 2408 | 0.013081 | 0.012301 | 6.0% |
| 2409 | 0.009834 | 0.006783 | 31.0% |
| 2410 | 0.008820 | 0.008499 | 3.6% |

OracleFamily improves over SharedPrior by 25.5% and wins all ten fleet means.
LearnedGroups retains only 38.8% of that pooled oracle improvement, compared
with 84.4% in development. Thus the useful oracle partition remains evident,
while the present hard learned grouping does not attain it reliably.

## Family and individual behavior

| Family | Shared prior [deg/s] | Learned groups [deg/s] | Reduction |
|---|---:|---:|---:|
| Compact | 0.007693 | 0.008359 | -8.7% |
| Sport | 0.011669 | 0.008829 | 24.3% |
| SUV | 0.005419 | 0.005138 | 5.2% |

Compact becomes worse on average. Overall, 116/180 vehicles improve over
SharedPrior, while some individual losses are large. The 90th percentile
improves from 0.020007 to 0.014203 deg/s, but the maximum worsens from 0.131796
to 0.159117 deg/s. Average and upper-tail improvements therefore coexist with
poor worst-case transfer.

## Paired coverage comparison

The 60 original low-speed targets keep identical local training arrays,
LocalOE fits and nominal-prior fits across conditions. Both conditions have
the same 18 physical vehicles and 216 seconds of data per fleet.

LearnedGroups improves from 0.018718 to 0.016017 deg/s with complementary
peers: a 14.4% pooled reduction. Nine of ten fleet means and 40/60 target
vehicles improve. The paired fleet-bootstrap interval is [-0.002504,
0.007210] deg/s and therefore fails the frozen coverage criterion.

## A concrete failure mechanism: fleet 2402

The selected converged solution isolates vehicle_07 and vehicle_08, both sport
vehicles trained at 13 m/s, in a two-client group containing only 13 m/s data.
This is the only selected complementary-condition group that lacks one or
more anchor speeds. Its members have no complementary-speed peer support
inside their group. Four other sport clients are grouped with the compact
clients. Family labels here are retrospective diagnostics only.

The two low-speed sport vehicles obtain unseen-speed errors of 0.065402 and
0.052024 deg/s, versus 0.024087 and 0.015898 under SharedPrior. The fleet mean
becomes 58.5% worse than SharedPrior. All three restarts for this fleet converge;
the failure is not caused by an exhausted optimizer budget.

The selected restart's training objective is 21405.10, versus 21409.49 for
another converged restart, a gap of only about 0.021%. Its local models are
very close to their assigned center despite poor extrapolation. For example,
their front relaxation estimates are about 0.875/0.846 m against generating
values of 0.4 m. Nearest-center distance alone would look confident here.
The stored alternatives expose training-objective ambiguity; no alternative
is selected using its test outcomes in this review.

Other losses occur even in groups spanning all three speeds, so lack of
coverage is a concrete failure mode rather than a complete explanation of
every error.

## Numerical completeness

190/200 group jobs converge. Ten jobs reach the frozen 80-round limit:

| Condition | Fleet | Job | Rounds |
|---|---:|---|---:|
| complement | 2403 | LearnedGroups_r1702 | 80 |
| same13 | 2404 | LearnedGroups_r1701 | 80 |
| same13 | 2404 | LearnedGroups_r1703 | 80 |
| same13 | 2404 | OracleFamily_Sport | 80 |
| same13 | 2408 | LearnedGroups_r1701 | 80 |
| same13 | 2408 | LearnedGroups_r1703 | 80 |
| same13 | 2409 | OracleFamily_Sport | 80 |
| same13 | 2409 | LearnedGroups_r1701 | 80 |
| same13 | 2409 | LearnedGroups_r1703 | 80 |
| same13 | 2410 | OracleFamily_Sport | 80 |

Seven are unselected learned restarts. The other three are selected same-speed
OracleFamily_Sport baselines in fleets 2404, 2409 and 2410. All twenty selected
learned models and all complementary-condition fixed controls converge.
The original global numerical gate correctly fails because of these reference
baselines. Even if that numerical flag is set aside diagnostically, both
statistical confidence-interval gates still fail. Numerical cleanup alone
cannot establish the intended claim from the current selected predictions.

Any subsequent optimizer continuation should preserve these checkpoints and
the objective, apply a uniform numerical policy to exhausted jobs, and be
reported as a continuation audit. It must not be used to relabel this frozen
finite-budget confirmation as a fresh successful confirmation.

## Integrity and next step

All 820 checkpoint payloads, execution/source hashes and parent links verify.
The 260 development files covered by the freeze lock match. All 720 selected
local/prior fit entries are converged, including reused copies; all 3360 test
records pass operating checks. Independent scalar reconstruction agrees with
the saved report. No fit, simulation, reassignment, alternative prediction
evaluation or case exclusion is performed by this review.

The next method question is whether sharing should require complementary
operating-region support as well as local parameter similarity. A narrow
training-data-based safeguard could use the shared prior when an assigned
group lacks support for the requested unobserved speed, or enforce coverage
when forming groups. It uses observable speed metadata rather than family
labels or test errors. Its treatment of assignment uncertainty also needs
attention because other covered groups still fail on some vehicles.

These are prospective design directions motivated by the opened confirmation
data. They require a new frozen protocol and fresh validation. Keep the current
negative confirmation and its compact-client limitations visible. Closed-loop
benefit and nonlinear model mismatch remain untested.

To reproduce this review after pulling the committed analysis:

```bat
python code\experiments\analyze_cfl_confirmation_review.py
git add docs/cfl_learned_groups_confirmation_review.md
git add results/tables/paper_cfl_learned_groups_confirmation_review.json
git commit -m "Review failed learned-groups confirmation criteria"
git push origin main
```
