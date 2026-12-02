# Revised manuscript outline and claim–evidence map

Working plan, 2 December 2026. Companion structured map:
`paper/continuous_time_claim_evidence_map.json`.

## 1. Paper decision and central argument

**Working title:** Personalized Federated Identification of Continuous-Time
Vehicle Dynamics.

The paper centers on the physical-model direction initiated by Markus. Its
identified object is an individual continuous-time vehicle model. Its shared
object is a group-specific regularization center in log-parameter space.
The target method includes training-only selection of K and the fixed
speed-support forecast rule. These are practical method components; the main
contribution is personalized physical identification under local data limits.

The physical equations already provide speed dependence. A vehicle's short
record can therefore generalize beyond its training speed. The scientific
question is whether learned sharing supplies useful regularization beyond a
strong physical local model and an independently designed nominal prior.
Heterogeneity can make one learned population center unsuitable for some
vehicles. Several centers may reduce that transfer bias while retaining
individual models.

**Claim supported now, at its tested configuration:** learned groups with the
frozen speed-support rule improve fleet-average yaw prediction at locally
unseen speeds within fleet coverage, compared with nominal-prior and shared-prior
identification, in the ten-fleet fixed-K=3 benchmark.

**Target claim for the complete final method:** the same prediction benefit is
retained when the number of prior centers is selected from training information.
This target has three-fleet development support. Its fresh confirmation is
pending. The 13.9% ten-fleet result must not be presented as confirmation of
the untested adaptive-K pipeline.

Two contribution statements are proposed:

1. A trajectory-local formulation of personalized physical vehicle
   identification with learned group regularization centers, training-only
   cluster-count selection and an explicit speed-support forecast rule.
2. A controlled heterogeneous-fleet evaluation against local identification,
   a fixed nominal prior and unclustered personalized FL. The evaluation
   quantifies average prediction gains and reports group-count sensitivity,
   harmful transfer and the limits of speed support.

The second statement currently describes the evaluation program and the
available fixed-count/development findings. Claims about the complete adaptive
method will be finalized only after its primary confirmation.

## 2. Revised outline

### I. Introduction

**Purpose:** establish the local data constraint, useful sharing opportunity
and transfer-bias problem.

- Motivate a vehicle model needed across speeds while each participating
  vehicle supplies a short record at one speed.
- Explain why physical structure is a strong starting point. Do not claim
  that every one-speed physical fit is structurally incapable of prediction
  elsewhere.
- Introduce personalized FL before clustering. SharedPrior is already FL;
  the grouped method learns several centers instead of one.
- Position the work relative to regularized personalized FL, clustered FL
  and vehicle/system identification. State the two bounded contributions.

**Takeaway:** learn which prior information is useful for each vehicle while
keeping its measured trajectories local.

### II. Physical Identification Problem

**Purpose:** define the actual estimator, observations and prediction task.

- Present the nonlinear continuous-time bicycle dynamics with tanh axle-force
  targets and front/rear force relaxation.
- Define the state `[beta, r, F_yf/m, F_yr/m]` and the individual parameters
  `[C_f/m, C_r/m, m/I_z, mu, sigma_f, sigma_r]`.
- Define noisy yaw observations and known applied steering, speed and geometry.
  State the settled zero initial condition. Sideslip and forces remain latent.
- Define local simulated-output-error fitting in bounded log coordinates.
- Define the target: clean yaw prediction at locally unseen speeds within
  the fleet-covered interval.

**Terminology:** the fitted model is nonlinear and continuous time. Known speed
enters its equations explicitly. Do not describe the current nonlinear ODE as
the old seven-function LPV coefficient model. Any LPV terminology must refer to
an explicitly defined linearization or representation, not merely to the
presence of speed in a nonlinear equation.

**Takeaway:** limited measurements leave parameter uncertainty even though the
physical model already supplies a speed law.

### III. Personalized Federated Identification

**Purpose:** derive one complete algorithm from its objective and information
boundary.

1. **Local and nominal-prior identification.** Define the normalized yaw
   simulation-error loss `L_i(z_i)` with `z_i = log(theta_i)` and the fixed
   engineering-center baseline.
2. **One learned shared prior.** Explain K=1 as unclustered personalized FL.
   Each client retains its own parameters and exchanges a fitted log vector
   and scalar training loss.
3. **Learned group priors.** Introduce

   \[
   \min_{\{z_i,c_i\},\{\eta_g\}}
   \sum_i\left[L_i(z_i)+\|W(z_i-\eta_{c_i})\|_2^2\right],
   \qquad W=\operatorname{diag}(10,10,10,0,4,4).
   \]

   Give the local OE update, nearest-center assignment and mean log-center
   update. Explain that the friction coordinate is unregularized. The centers
   are regularizers, not calibrated posterior distributions.
4. **Training-only K selection.** Describe K=1–6, converged-restart selection,
   the feasible at-most-K objective envelope, normalized endpoint-chord elbow
   and conservative K=1 fallback. State the 0.5%/0.10 thresholds, search bound
   and tie rules explicitly. Missing an eligible K currently makes automatic
   selection unavailable; do not silently change that policy.
5. **Speed-support inference.** Use a vehicle's grouped fit within its assigned
   group's training-speed interval; otherwise use its own SharedPrior fit.
   This is an eligibility rule, not an accuracy or uncertainty certificate.

Close with one algorithm box and an exchange table. Include stopping tolerances,
restart budgets and actual versus nominal active group count in reproducibility
material. A short fixed-K descent observation may be included with its local
solve assumptions. Numerical termination does not prove a global optimum.

**Takeaway:** federation learns regularization centers and assignments. It does
not replace individual vehicle parameters with one common group model.

### IV. Experimental Setup and Evaluation

**Purpose:** make each comparison answer a specific question without mixing
cohorts or estimators.

- Describe the Compact/Sport/SUV population and its CFL-FF-to-tanh adaptation.
  State the matched plant/estimator structure, known geometry, common true
  friction and common true relaxation lengths of 0.4/0.7 m.
- Give the 18-client fleet, one 12-second record per client, 13/21/29 m/s
  anchors, sampling, steering excitation and yaw noise.
- Explain the independent population-design construction of NominalPrior.
  Its nominal relaxation lengths equal the common true lengths; this is a
  strong engineering prior.
- Separate development, failed earlier confirmation, fixed-count primary
  confirmation and the pending final adaptive-K confirmation.
- Use a comparison table with the information available to each method.

| Comparison | Purpose | Interpretation constraint |
|---|---|---|
| Local OE | Physical identification without regularization | Improvement here alone does not establish a sharing benefit |
| NominalPrior | Strong fixed-prior local identification | Primary control for the value of learned information |
| SharedPrior, K=1 | Unclustered personalized FL | Primary control for the added value of grouping |
| Fixed K=3 | Count-supplied grouped method | Separates K selection from the underlying learned-prior method |
| MixedGroups | A controlled mixed partition | Existing control has three equal-size groups; learned groups can be unbalanced |
| OracleFamily | Privileged known-family reference | A useful reference partition, not an optimal performance bound |
| Grouped raw versus guarded | Direct routing comparison | Needed before claiming an incremental safeguard benefit |

For fresh adaptive-K evaluation, a mixed-partition control must match the chosen
count if it is used to attribute gains specifically to membership rather than
model count. Matching group sizes and training-speed histograms would strengthen
that attribution. This is secondary to the main NominalPrior/SharedPrior
comparisons; the existing K=3 mixed control must be labeled accurately.

Define the primary metric as the mean of four clean-yaw forecast RMSEs per
vehicle, then means within fleets and across fleets. Fleets are the replication
units. State absolute errors and differences alongside relative gains. Preserve
numerical failures and all fleets. No test error enters fitting, restart
selection, K selection or routing.

### V. Prediction Results and Analysis

**Purpose:** answer the primary question first, then explain the tradeoffs.

**A. Complete adaptive-K pipeline — reserved primary result.**
Report its fresh-cohort comparison with NominalPrior and SharedPrior, fleet
wins and paired fleet uncertainty. This subsection is pending. Until those
results exist, its draft must say so and contain no borrowed headline numbers.

**B. Existing fixed-count heterogeneous benchmark.**
Report the ten-fleet fixed-K=3 primary result: 0.007672 deg/s versus 0.008908
for SharedPrior and 0.008982 for NominalPrior; gains 13.87% and 14.59%, with
9/10 fleet wins against each and positive paired intervals. Explain the
pre-evaluation primary-only recovery and the unavailable paired coverage
endpoint. This is evidence for that configuration, not the final adaptive method.

**C. Cluster-count development and sensitivity.**
Report automatic K=3 on all three development fleets and all nine restart
omissions. Its 0.005307 deg/s mean equals fixed K=3. Guarded K=2–6 all improve
their three fleet means over SharedPrior; pooled gains range from 19.5% to
31.8%. Increasing K lowers training loss but does not improve the overall
prediction mean. Include search-bound sensitivity and the per-fleet predictive
optima of 2/3/4 as retrospective diagnostics, not replacement selections.

**D. Vehicle variation and the safeguard's limits.**
Show family and individual outcomes rather than only the mean. Retain the
fixed-count Compact-family loss, the nearly sixfold adverse vehicle case and
the guard's direct interval crossing zero. Automatic K=3 uses no primary
fallback in development, so that study does not independently validate the
safeguard. Keep outcomes from each cohort separately labeled.

**Optional background/supplement:** the related-family matched peer-speed
development comparison finds a 4.1% mean advantage over same-speed sharing.
It uses different fleets and nominal centers. It is not required for the
primary prior-sharing claim and cannot establish a fresh causal coverage result.

### VI. Discussion

**Purpose:** explain the supported practical meaning and boundaries.

- The added value is learned regularization and selective sharing. It is not
  proof that physical local identification always needs federation.
- Group count and physical family count serve different purposes. A predictor
  need not recover the generating family partition.
- Speed support and compatible sharing are different properties. The guard
  misses harmful transfers inside a fully covered group.
- The absolute fixed-count gain over SharedPrior is 0.001236 deg/s under the
  prescribed excitation. Its practical control value remains unmeasured.
- Matched dynamics, known geometry/initial state, common true relaxation
  lengths, participating clients and simulated data bound generalization.
- No measured-fleet, new-client-library, full-parameter-recovery, formal privacy
  or closed-loop stability claim is established.

### VII. Conclusion

Answer the stated identification question at the tested scope. Distinguish the
fixed-count evidence and development selection findings until adaptive-K
confirmation is complete. End with the concrete unresolved transfer/validation
question. Do not introduce the old LQI results as evidence for this estimator.

## 3. Claim–evidence map

Status refers to the current evidence, not the intended final abstract.

| ID | Proposed statement | Evidence and status now | Permitted interpretation / boundary |
|---|---|---|---|
| C1 | Individual physical models can be learned with trajectory-local sharing of prior centers | E0: implemented interface and numerical checks | Method statement. Messages include fitted parameters and losses; no formal privacy guarantee |
| C2 | Learned group priors add value beyond a fixed nominal prior and one federated shared prior | E2: supported for fixed K=3; 14.59%/13.87% gains, 9/10 wins | State the fixed configuration, matched simulator and primary endpoint |
| C3 | The complete adaptive-K method retains that benefit on fresh fleets | E3: development support; E4: pending | This is the remaining primary confirmation target, not a result already established by E2 |
| C4 | A supplied count of exactly three is unnecessary for the observed development benefit | E3: all guarded K=2–6 improve every fleet mean; selector chooses three | Three opened fleets. No claim of optimal K or exact family recovery |
| C5 | The safeguard independently improves prediction | E2: direct 3.47% mean gain has interval crossing zero; E3: automatic rule uses no fallback | Incremental benefit is not established; describe the rule and its mixed effects |
| C6 | Complementary speed coverage is the principal cause of the improvement | E1: modest development speed-intervention effect; E2 paired endpoint unavailable | Not established. Restricted coverage motivates the task; geometry, SNR and regularization effects are not isolated |
| C7 | The method improves every vehicle or family | E2: Compact mean worsens 11.68%; one vehicle is about 5.99× its SharedPrior error | Contradicted as a universal claim. Report fleet-average benefit with individual losses |
| C8 | The method improves forecasts beyond fleet speed coverage | E2: fallback equals SharedPrior and is 5.44% worse than raw groups at 9/33 m/s | Not established. Bound the principal claim to locally unseen speeds within fleet coverage |
| C9 | Prediction improvement translates into better closed-loop control | No evaluation for this final physical-prior pipeline | Outside current paper scope. Old coefficient-map LQI results do not support this claim |
| C10 | The scheme is a new general clustered/personalized FL algorithm or beats existing FL algorithms | Related-work positioning and matched algorithm comparisons incomplete | Claim a vehicle-identification formulation and controlled evidence. Do not assert general algorithmic novelty or SOTA superiority |
| C11 | All six physical parameters, or absolute mass/inertia/stiffness, are recovered | Ratios are fitted; friction is weakly excited and unregularized; true relaxation lengths are common | Not established. Forecast accuracy is the measured endpoint |

## 4. Evidence ledger

| ID | Cohort / artifact | Proper role |
|---|---|---|
| E0 | Physical ODE, federated objective, group updates, K selector, guard; code/tests and numerical smoke | Establishes what is implemented and its information boundary |
| E1 | Related-family peer-speed development, seeds 1301–1303, 27 targets | Optional mechanism context: fixed prior already explains much of the Local OE gain; complementary sharing adds 4.1% over same-speed peers |
| E2 | Fresh fixed-K=3 fleets 2501–2510; 180 vehicles, 720 primary cases/method | Supported recovered primary endpoint; full paired coverage confirmation remains incomplete |
| E3 | Opened Compact/Sport/SUV development fleets 2301–2303; 54 vehicles, 216 primary cases/method | Automatic-K and K-sensitivity development; 48 converged attempts, 36 new fits, no fresh confirmation |
| E4 | Complete adaptive-K pipeline on new fleets | Not run. Protocol, failure handling and final selector must be frozen before evaluation |
| EH | Earlier unguarded confirmation 2401–2410 and guard replay | Preserve failed criteria and post-hoc rule development in the protocol history; do not pool with E2/E3 |

E2 and E3 use different cohorts. Their 13.9% and 31.8% figures cannot be
interpreted as a performance increase caused by introducing K selection.
The latter selects the already existing K=3 model in every development fleet.

The E3 numerical snapshots and scalar audit pass. Its full execution archive
still lacks the 36 client-update journals at this planning snapshot. The
expected hashes are committed; the archive repair requires no new simulation.

## 5. Figure and table plan

| Item | Message | Source/readiness |
|---|---|---|
| Fig. 1: complete method | Local yaw OE → individual physical models → learned center(s), K selection and speed-support routing | Redraw for this estimator; existing physical-model diagram can supply the starting layout |
| Fig. 2: primary performance | Full adaptive method versus strong local/federated controls, including paired fleet differences | E4 pending; use no fixed-K numbers under an adaptive-method label |
| Fig. 3: model-count analysis | Training and prediction curves over K; mark the training-only choices | E3 available; label development and search-bound dependence |
| Fig. 4: transfer distribution | Vehicle scatter/quantiles and family outcomes; expose adverse cases | E2 available for its fixed configuration; E4 version pending if used for final-method claims |
| Table I: setup and cohorts | What is measured, known and simulated; where development and confirmation differ | Current source protocols available |
| Table II: comparisons | Fixed prior, one learned prior, grouped prior, fixed-count/mixed/oracle controls | Current definitions available; count-matched control needed for specific adaptive membership attribution |
| Table III: primary endpoint | Mean RMSE, absolute gains, paired intervals, fleet wins and completeness | E2 can be explicitly labeled fixed-count benchmark; final adaptive table awaits E4 |

Use the headline table for exact values and the figure for fleet variation or
paired differences. Avoid repeating a mean bar chart and a full identical table
without an additional message.

## 6. Migration from the existing LaTeX

| Existing material | Action for the continuous-time draft |
|---|---|
| Abstract and contribution list | Rewrite around physical identification, regularization and selective sharing |
| Fixed-speed state-measurement OE and seven-function speed basis | Replace with yaw-only nonlinear physical OE and explicit speed dependence |
| Additive LPV regression and BIC group selection | Replace with personalized group-prior objective and training-only elbow rule |
| Centralized/federated coefficient-map equivalence and scheduling rank results | Exclude as evidence for the new estimator |
| Matrix-error tables and old LPV figures | Exclude from the new primary results; preserve historical artifacts |
| LQI controller design and tracking results | Exclude from this paper's evidence unless the new estimator receives its own evaluation |
| Generic fleet motivation and document tooling | Reuse after checking wording and assumptions |
| Discussion and conclusion | Rewrite against C1–C11 and the actual final primary endpoint |

No numerical source, model or LaTeX text is changed by this plan.

## 7. Gates before further compute and before a final results claim

**Draft now:** write Sections II–III and the cohort/comparison structure of
Section IV against this plan. Use the existing E2/E3 results in their explicitly
labeled slots. This is sufficient to establish a coherent manuscript skeleton.

**Before additional compute:** close the journal archive, verify the related-work
positioning and specify the fresh E4 protocol. Retain the K=1–6 range, thresholds,
budgets, training-only selection and guard unless a separately documented design
change is agreed before new evaluation. Record what happens if a K lacks an
eligible restart; the current implementation marks the selector unavailable.
Do not exclude failed fleets from a claimed full-cohort comparison.

**Minimal confirmation to support C3:** evaluate the complete frozen pipeline
on fresh fleets using the same primary prediction definition. A prospective
ten-fleet design can inherit the earlier practical conditions: at least 5%
mean improvement over each of NominalPrior and SharedPrior, at least 8/10
fleet wins, positive paired fleet-bootstrap bounds, and valid operational
numerical/operating checks. These are proposed carry-over criteria, not a
newly frozen or executed experiment.

**Conditional studies only:** variable family composition is needed for an
empirical count-adaptation claim across different population structures;
matched same-speed peers are needed for a stronger coverage-mechanism claim;
closed-loop or mismatch studies are needed for control or robustness claims.
Those claims are outside the minimal present scope and do not justify launching
all of these simulations now.

## 8. Literature-positioning boundary and sources

Regularized personalization and alternating clustered FL are established
foundations. The paper must explain its physical identification objective,
parameterization, observation assumptions and forecast task relative to them.

- [Dinh, Tran and Nguyen, *Personalized Federated Learning with Moreau Envelopes*,
  NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/file/f4f1f13c8289ac1b1ee0ff176b56fc60-Paper.pdf),
  Section 3, Eqs. (2)–(3): local personalized objectives are regularized toward a
  shared reference. Our bounded weighted log-parameter problem and implemented
  updates must be compared explicitly; pFedMe's guarantees are not inherited.
- [Ghosh et al., *An Efficient Framework for Clustered Federated Learning*,
  NeurIPS 2020](https://papers.nips.cc/paper/2020/file/e32cc80bf07915058ce90722ee17bb71-Paper.pdf),
  Section 4: IFCA alternates membership estimation and cluster-model updates.
  Here individual physical parameters are retained and assignment uses distance
  to regularization centers. This distinction alone is not proof of novelty or
  superiority over the wider clustered-personalized FL literature.

These are positioning anchors, not an exhaustive system-identification
literature review. Domain-specific comparisons remain part of the introduction
and related-work task.

Repository evidence: `docs/cfl_coverage_primary_result_review.md`,
`docs/cfl_k_selection_result_review.md`, their checkpointed JSON/CSV outputs,
`code/src/federated_lpv/tire_relaxation.py`, `federated_relaxation.py`,
`cluster_count.py` and `coverage_guard.py`. The structured companion map records
the exact source hashes used for this planning snapshot.
