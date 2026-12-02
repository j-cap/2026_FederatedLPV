# Continuous-time physical identification: paper story

Working scope, 2 December 2026. This is the active direction confirmed by the
user. The existing `paper/main.tex` still describes the earlier OE-to-LPV
coefficient-map approach and has not yet been rewritten.

The self-contained [colleague discussion](../report/continuous_time_identification_discussion.html)
includes equations, comparisons, figures, assumptions and open questions.

## Problem and story

Each vehicle provides only a short steering/yaw record at one speed. A compact
continuous-time physical model supplies the speed dependence, but limited noisy
data leave parameter uncertainty. A fixed nominal prior can already help;
sharing one learned prior across heterogeneous vehicles can introduce bias.
The paper asks whether learning compatible groups supplies more useful prior
information while retaining an individual model for each vehicle.

The main claim is a fleet-average prediction improvement at locally unseen
speeds within fleet coverage. It is not a claim that a physically structured
local model cannot generalize in speed or that every vehicle needs clustering.

## Model and method

Markus's analytical four-parameter continuous-time model motivated this line
of work. The latest model extends the physical bicycle dynamics with front
and rear force relaxation. Its state is
`[beta, r, F_yf/m, F_yr/m]`, and each vehicle estimates
`theta_i = [C_f/m, C_r/m, m/I_z, mu, sigma_f, sigma_r]`.
Known speed enters the equations explicitly; local numerical integration
generates yaw predictions for nonlinear output-error fitting.

- **Local identification:** one 12-second yaw record at 13, 21 or 29 m/s;
  applied steering, speed and geometry are known. Sideslip and axle forces are
  latent. Records start from a known settled zero state.
- **Personalized sharing:** every vehicle retains its own parameters. Its local
  yaw simulation-error objective is regularized toward a learned group center
  in log-parameter space. With K fixed to three, assignments and centers are
  learned by alternating local fits and server updates. Clients send fitted log parameters
  and scalar training losses. Labels and test errors do not enter fitting or
  restart selection. The friction coordinate has zero regularization weight;
  recovering all six physical parameters is not an established result.
- **Coverage rule:** use the learned-group fit within the assigned group's
  training-speed interval; otherwise use that vehicle's SharedPrior fit.
  Interval support is an eligibility rule, not an accuracy certificate.

## Main evidence

Ten fresh fleets, seeds 2501--2510, contain 18 vehicles each: six Compact,
six Sport and six SUV. Each family supplies two records at each anchor speed.
The primary metric is clean yaw prediction RMSE on two new probes at the two
locally unobserved anchor speeds: 720 cases per method, averaged within vehicle,
within fleet and across fleets. Fleets are the replication units.

| Method | Mean primary yaw RMSE [deg/s] |
|---|---:|
| Local OE | 0.013222 |
| Fixed nominal prior | 0.008982 |
| One learned shared prior | 0.008908 |
| Size-matched mixed groups | 0.009244 |
| Learned groups | 0.007948 |
| **Learned groups with coverage rule** | **0.007672** |
| Oracle family reference | 0.006909 |

The combined method improves by **13.9% over SharedPrior**, **14.6% over
NominalPrior**, **42.0% over Local OE**, and **17.0% over MixedGroups**.
It wins on 9/10 fleets against both primary controls, with positive paired
fleet-bootstrap intervals. Every complementary fleet is retained. The primary
evaluation follows a documented recovery amendment made before test evaluation.

The earlier completed three-fleet peer-speed development comparison adds
mechanism context: a fixed nominal prior improves by 45.7% over Local OE;
complementary learned sharing adds 7.0% over the nominal prior and 4.1% over
same-speed sharing. These are exploratory reused fleets, not a second fresh
confirmation or a causal estimate of increasing heterogeneity.

## Limits that shape the claim

- The guard's direct 3.5% improvement over unguarded groups has an interval
  crossing zero. The primary result supports the combined method.
- Compact mean error is 11.7% worse than SharedPrior. One Compact vehicle has
  nearly six times its own SharedPrior error inside a fully speed-covered group.
- Same-speed learned fits for fleets 2506 and 2509 lack a converged restart.
  The full paired coverage endpoint is unavailable; the original confirmation
  is incomplete despite the supported recovered primary endpoint.
- The simulator matches the tanh/relaxation model and uses common true
  relaxation lengths of 0.4/0.7 m. The study does not demonstrate robustness to
  arbitrary unmodeled dynamics, measured-fleet performance or closed-loop benefit.

The paper should lead with personalized physical identification and the added
value of learned compatible priors. The older coefficient-map matrix errors
and scheduled-LQI improvements remain evidence for their original estimator.

Sources: `docs/cfl_learned_groups_experiment.md`,
`docs/cfl_coverage_primary_result_review.md`,
`docs/fl_lpv_consolidation_2026_12_02.md`,
`code/src/federated_lpv/physical_ct_oe.py`,
`code/src/federated_lpv/tire_relaxation.py` and
`code/src/federated_lpv/federated_relaxation.py`.
