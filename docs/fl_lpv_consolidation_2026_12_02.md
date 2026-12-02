# FL + LPV: consolidated knowledge and scope

Evidence snapshot: 2 December 2026. This is a synthesis of committed evidence,
not a new experiment or a change to any frozen result. Its structured source
manifest is `results/tables/fl_lpv_consolidation_2026_12_02.json`.

**Paper focus clarified on 2 December:** the user confirmed that the paper
must center on Markus's continuous-time physical-model direction and the
latest Compact/Sport/SUV results. The earlier recommendation to retain the
OE-to-LPV coefficient-map method as the primary story was misplaced. The
method distinction and numerical evidence below remain valid; the paper
disposition is corrected accordingly. The short active story is in
`docs/continuous_time_paper_story.md`.

## The common problem and the main finding

A vehicle needs a useful lateral-dynamics model across its operating speeds,
while its local identification data cover only part of that range. Other
vehicles can supply useful information, but their dynamics differ. Sharing
therefore involves a tradeoff between additional information and transfer bias.

Our evidence supports **conditional identification benefit from compatible
sharing under restricted local data**. It supports fleet-average improvements
under the tested protocols. It does not establish that federation is necessary
for every vehicle, that physical families define the best groups, or that a
better prediction metric automatically improves closed-loop tracking.

Two distinct effects must remain visible. In a flexible LPV coefficient model,
missing local speeds create missing scheduling directions. In a compact
physical model, known equations already supply the speed law; a short record
may predict at other speeds if it identifies the parameters sufficiently well.
The latter problem is substantially about parameter uncertainty and
regularization. Missing operating coverage has different consequences in
these two representations.

## Two implemented pipelines

| Item | Current manuscript: OE to LPV maps | Physical-prior follow-up |
|---|---|---|
| Local observations | Noisy sideslip and yaw-rate states; known applied steering and speed | Noisy yaw rate; known applied steering, speed and geometry; known zero initial state in the experiment |
| Identified object | Fixed-speed affine state-space matrices, then group-specific LPV coefficient maps | Six positive physical ratios/parameters per vehicle in a nonlinear four-state tanh/relaxation model |
| Speed dependence | Frozen seven-function basis fitted from operating-point estimates | Prescribed physical equations with explicit speed dependence |
| Federation | Additive regression statistics and local assignment scores | Local nonlinear OE updates, shared log-parameter prior centers and scalar training losses |
| Group selection | Alternating regression and BIC-based group-count selection | Fixed K=3 in the Compact/Sport/SUV study; training-only restart selection |
| Principal population | 30 vehicles/fleet from nominal, heavy and handling centers | Related-family development: 9/fleet; later Compact/Sport/SUV: 18/fleet with broader physical variation |
| Local speed data | Two or three speeds in a contiguous block | One fixed training speed per vehicle |
| Principal metric | Relative matrix error at locally unobserved speeds | Clean yaw forecast RMSE at the other two anchor speeds |
| Control evidence | Scheduled LQI evaluated from these identified maps | No closed-loop benefit established by the recent peer or broad-family prediction studies |

These are related research directions, not interchangeable implementations of
one estimator. The 13.9% physical-prior result cannot be inserted as a direct
confirmation of the manuscript's coefficient-map algorithm. Matrix percentages
and yaw-rate RMSE also cannot be pooled into one method ranking.

The original manuscript benchmark was already heterogeneous. Compact, Sport
and SUV introduce a broader population through the second pipeline; they do
not turn a formerly homogeneous manuscript experiment into a heterogeneous one.

## What the current OE--LPV manuscript establishes

The local interface now uses closed-loop calibration trajectories and OE from
state measurements, rather than relying on the earlier equilibrium-centered
perturbation regression as its primary estimator. State availability and
known applied steering remain explicit assumptions.

Across ten independent OE evaluation fleets, all 830 local vehicle-speed fits
converge. Local matrix estimates have median error 0.247% and p95 1.206%.
Accurate fixed-speed estimates alone do not supply a locally complete speed map:
each local block provides only two or three scheduling directions for a
seven-function representation. The learned primary groups achieve full rank.
This scheduling-regressor rank is distinct from identifiability of the local
fixed-speed state-space fit.

| Method | Mean locally unobserved-speed matrix error |
|---|---:|
| Restricted Local | 20.44% |
| Smooth Local | 3.94% |
| Global | 4.48% |
| Federated grouped maps | **2.05%** |

Grouped maps improve in all ten fleet means against Smooth Local and Global.
The mean paired reductions are 1.89 percentage points versus Smooth Local
(95% interval 1.39--2.39) and 2.43 points versus Global (2.02--2.83).
The mean paired percentage gains are 48.0% and 54.5%; these are averages of
fleet-relative changes, not ratios of the grand means.

Centralized and federated fixed-partition solutions agree to about 5.12e-14
in coefficients and 2.24e-14 in predictions. This validates the distributed
calculation. The accuracy benefit comes from the information and grouping;
federation provides a data-local way to compute the corresponding solution.

The clean-state diagnostic is an important boundary: more accurate local
matrices can still produce a group missing a scheduling direction and poor
unseen-speed prediction. Family-label partitions can also perform poorly.
Local accuracy, family membership, group coverage and within-group mismatch
are separate properties. Full rank alone is not an accuracy guarantee.

### Supporting control result for this pipeline

The same ten fitted fleets supply scheduled-LQI evaluations with noise-free
state feedback. In moderate/hard varying-speed tests, mean yaw tracking RMSE
is 0.0409/0.1513 deg/s for grouped maps, 0.0447/0.1533 for Global, and
0.0540/0.2026 for the fixed nominal controller.

Mean paired gains over the nominal controller are 24.25%/25.33%. The relevant
additional gains over Global are smaller: 8.36%/1.29%, corresponding to
0.00374/0.00203 deg/s. All 1,500 grouped-model fixed-speed and varying-speed
tests satisfy the tested bounds. Benefits remain recipient-dependent; the
handling-family vehicles worsen relative to Global in the varying-speed tests.

Large gains against failed local controllers are not the central practical
comparison. Noise-free feedback, prescribed speeds and frozen-speed diagnostics
do not establish observer-based performance, nonlinear scheduled stability or
full path-tracking benefit. These control findings belong to the OE--LPV
pipeline, not to the subsequent six-parameter physical estimator.

## What the physical-model studies add

### Related-family matched peer-speed development

The numerically completed three-fleet comparison keeps each target's record,
peer identities and data duration fixed while changing peer speeds. All nine
same-speed conditions ultimately meet their original stopping tolerances;
two continued from round 30 to rounds 32 and 46. This numerical closure is
development evidence, not fresh confirmation.

| Method | Mean unseen-anchor yaw RMSE [deg/s] |
|---|---:|
| Local OE | 0.007817 |
| Fixed nominal prior | 0.004246 |
| Learned prior, same-speed peers | 0.004118 |
| Learned prior, complementary-speed peers | 0.003949 |

A fixed prior already reduces error by 45.7% relative to unregularized local
OE. Complementary learned sharing adds about 7.0% over that fixed prior and
4.1% over same-speed sharing. The latter is 0.000169 deg/s in absolute terms.
It mainly benefits targets trained at 13 m/s; the 21 and 29 m/s strata slightly
worsen. Only 15/27 vehicle means improve in that peer-speed comparison.

This establishes a small, conditional benefit of the tested peer-speed change.
It does not establish that coverage completion explains most of the total
gain over Local OE: regularization already explains much of that gain.
Changing peer speed also changes response amplitude, sensitivity and output
signal-to-noise ratio. The intervention does not isolate coverage geometry
from those effects. The three reused fleets are exploratory evidence.

### Compact/Sport/SUV learned groups

The broader-family study adds personalized models, learned prior groups and
the fixed speed-support inference rule. It retains a matched tanh/relaxation
plant and common true relaxation lengths of 0.4/0.7 m. The broader variation
in mass, inertia, geometry and tire parameters does not test arbitrary
unmodeled dynamics. Its relevant evidence sequence is:

| Stage | Status and permitted use |
|---|---|
| Initial three-fleet learned-group development | Encouraging exploratory results; not confirmation |
| Unguarded ten-fleet confirmation, seeds 2401--2410 | Original criteria failed; preserve this outcome |
| Guard replay on opened cohorts | Post-hoc diagnostic; not independent confirmation |
| Fresh seeds 2501--2510 | All complementary fits converged; same13 fleets 2506 and 2509 lacked an eligible learned restart |
| Pre-evaluation primary-only recovery | All ten complementary fleets retained; fixed primary endpoint passes; paired coverage remains unavailable |

The recovered primary mean is 0.007672 deg/s versus 0.008908 for SharedPrior,
0.008982 for NominalPrior and 0.013222 for LocalOE. It improves by 13.9%,
14.6% and 42.0%, respectively. It wins on 9/10 fleets versus SharedPrior,
and the absolute paired interval is positive. Size-matched MixedGroups is
also worse in mean. This supports the combined guarded learned-group method
on the stated primary prediction endpoint.

The guard alone has mixed evidence: its 3.5% mean improvement over unguarded
groups has an interval crossing zero. Three affected vehicles improve and
three worsen. The Compact mean is 11.7% worse than SharedPrior despite
45/60 Compact vehicles improving. One Compact vehicle has nearly six times
its own SharedPrior error while belonging to a fully speed-covered group.
The worst vehicle error rises 8.2% relative to SharedPrior's population maximum.
Outside fleet coverage, fallback increases error by 5.4% versus unguarded groups.

These results support a fleet-average identification benefit. They establish
neither an individual safety guarantee nor superior extrapolation outside
the fleet range. The full paired coverage endpoint is unavailable; the
original confirmation is not relabelled as complete.

The related-family 7.0% and broad-family 14.6% gains against nominal priors
come from different populations, nominal centers and protocols. Their change
is not a causal estimate of the effect of increasing heterogeneity.

## Conclusions that survive the whole sequence

1. **The representation determines the information bottleneck.** Flexible
   LPV maps need scheduling directions; physical structure already supplies
   a speed law but leaves uncertain parameters to estimate.
2. **Strong local regularization is an essential baseline.** Improvement
   over unregularized local OE alone does not establish a federation benefit.
3. **Sharing can add useful information, with transfer bias.** Both current
   pipelines show positive fleet-average identification results in their
   respective evaluated regimes. Benefits are not uniform across recipients.
4. **Coverage and compatibility need separate checks.** Rank or interval
   support does not certify that sharing partners are appropriate. Numerical
   convergence does not provide that certification either.
5. **The guard is a limited engineering rule.** It handles unsupported speed
   queries, but cannot detect the high-error Compact vehicle inside a fully
   covered group. Its independent performance benefit is unconfirmed.
6. **Identification, forecasting and control are distinct endpoints.** The
   OE--LPV controller results are supporting evidence for that pipeline. The
   physical-prior branch still lacks a demonstrated closed-loop benefit.
7. **The data are simulated and every evaluated vehicle contributes local
   training data.** These studies do not establish measured-fleet performance
   or frozen-library transfer to wholly held-out vehicles. Data-local messages
   are not a formal privacy guarantee.

## Paper disposition and next step

The primary direction is **personalized continuous-time physical identification
with learned group-specific regularization**, centered on the latest
Compact/Sport/SUV study. Markus's four-parameter model initiated this direction;
the latest implementation extends it with two force-relaxation lengths. Its
central supported claim is:

> With locally narrow speed data from heterogeneous vehicles, learned-group
> sharing with a fixed speed-support rule improves fleet-average yaw-rate
> prediction at locally unseen speeds within fleet coverage compared with a
> shared prior, a fixed nominal prior and local-only identification.

Physical structure already supplies speed dependence. The main question is the
additional benefit of learning compatible regularization centers beyond strong
local physical identification and fixed-prior baselines. Structural rank loss
in the old flexible coefficient basis is not the central explanation here.

The existing LaTeX source still describes the earlier OE-to-LPV method. Moving
to the active direction therefore requires a substantive problem, method and
results rewrite. Old matrix-error and LQI numbers cannot be presented as
validation of the newer learned-prior estimator. The strong physical baseline,
development peer-speed comparison, fresh primary result, mixed guard effect,
Compact failure and incomplete paired endpoint belong in the new story.

No further fitting is required to state the supported prediction findings.
Additional experiments should follow a specific retained claim: complete paired
coverage evidence if that comparison is essential, or a new closed-loop
evaluation if a control claim for the physical-prior method is essential.

The older October consolidation and earlier discussion HTML remain historical
snapshots. The README now points to this synthesis and distinguishes current
paper direction from the earlier manuscript. Manuscript source and frozen
experimental results are unchanged.

## Source map and reproduction

- Current manuscript and numeric inputs: `paper/main.tex`,
  `paper/oe_confirmation_numbers.tex`, `paper/oe_control_numbers.tex` and
  `paper/oe_transient_numbers.tex`.
- OE evaluation: `results/tables/paper_oe_lpv_confirmation_analysis.json` and
  `results/tables/paper_oe_lpv_confirmation_fleet_summary.csv`.
- OE controller evaluation: `results/tables/paper_oe_lqi_validation_analysis.json`.
- Completed physical-prior peer study:
  `report/federated_relaxation_consolidation.html`,
  `results/tables/paper_federated_relaxation_peers_finish_analysis.json` and
  `results/tables/paper_federated_relaxation_peers_finish_summary.csv`.
- Broad-family results and limits: `docs/cfl_coverage_primary_result_review.md`
  and its frozen analysis/review JSONs under `results/tables/`.

Rebuild the additive evidence summary without fitting or simulation:

```bat
python paper\consolidate_current_evidence.py
```

The script checks source checkpoint envelopes, recomputes table means and
gain conventions, and records the 16 input hashes. It is a consolidation of
existing reviewed outputs, not a new numerical trajectory audit. It leaves
all source inputs untouched.
