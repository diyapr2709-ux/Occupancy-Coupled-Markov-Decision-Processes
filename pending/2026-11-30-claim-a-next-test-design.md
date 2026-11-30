# Claim A: a proposal for a third, more severe test of the crossing theory

Status: a design proposal, nothing more. It is not a preregistration and freezes nothing. It launches nothing and
licenses no run. Every element below needs the owner's decision, and the test needs a new dated preregistration with
fresh held-out settings and fresh evaluation episodes.

## 1. Preconditions, stated plainly

- The committed second-test design bars a third attempt. The preregistration
  preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml (episode_seeds) says: "a third Claim A test would
  have no fresh test-tier episodes; the design already rules one out." A further test is therefore a new claim about
  accuracy (call it A-acc), not a third attempt at Claim A's sentence. Whether the bar extends to such a claim is the
  owner's decision. Nothing here is pooled with tests 1 and 2, and their verdicts stand as recorded.
- Fresh episodes do not exist. Claim A has used every evaluation episode of the test tier [1000, 1299]. A new test
  needs a new episode range, which means an edit to seeds.yaml, and only the owner makes that edit.
- Fresh settings are needed. The two family settings, (kappa, delta) = (0.8, 0.05) and (0.8, 0.1), are spent: they
  have been measured and scored, the exploratory variants included. So are all the other settings already measured,
  and the sqrt-2 neighbour rule of 2026-11-29 still applies.
- The theory and every comparator are frozen before any map at a new setting exists. That covers the stage-3 scripts
  and their sensitivity variants, unchanged in their equations; the null scripts; the scorer; and the setting-draw
  seed. Extending the theory's evaluation to a new sigma grid is a code change, committed before any prediction is
  computed (section 3, E5).
- Disclosure required in the preregistration: this design was written after the post hoc exploratory scores of the
  second test had been seen (section 2). The comparators were chosen knowing that, on the spent settings, the theory
  scored better than each of its variants. The settings and episodes are new, so the outcome is not determined, but
  the choice of comparator was informed.

## 2. What the second test leaves open

From runs/claim_a/2026-11-29-claim-a-second-family/primary.json:

- D = E - E_null, [1.25, 98.75] interval [-1.480, -0.890], verdict pass;
- E = 0.0226, 95% [0.0079, 0.0658];
- E_null = 1.188.

From runs/claim_a/2026-11-29-claim-a-second-family-exploratory/ (post hoc on test data, exploratory, 95% marginal),
E for the crude variants of the same closure:

| variant | E | 95% interval | D5 against the carry-over null |
|---|---|---|---|
| gain x0.6 | 0.325 | [0.257, 0.420] | pass |
| gain x0.75 | 0.150 | [0.072, 0.224] | pass |
| gain x1.25 | 0.198 | [0.130, 0.242] | pass |
| gain x1.5 | 0.343 | [0.277, 0.394] | pass |
| no-fold | 0.222 | [0.122, 0.275] | pass |

All five pass the preregistered rule. That rule therefore separates "knows kappa" from "ignores kappa", not an
accurate closure from a crude one (adversarial review, decisions/2026-11-29.md, about 21:00). The other weaknesses
the review named:

- the null ignores kappa, and the family was chosen where ignoring kappa fails worst;
- the 0.8 sigma cap sets D's size; 15 of the theory's 40 placements are at the cap;
- shared-side censoring counts as a hit;
- the familywise error as run is 0.0375;
- the lines are not independent.

A warning about margins. On these numbers, any margin between about 0.066 (the theory's upper bound) and 0.224 (the
smallest variant upper bound) would have passed the theory and failed every variant. Any margin written now is
therefore chosen after seeing them. For that reason the recommended primary rule below needs no margin.

## 3. Elements

The planning costs are estimates from the wall times in decisions/2026-11-29.md. They are not measurements.

- Base-map rerun: 140 cells, 6 policies, 40 dev episodes, one hpc-a node at 70 workers, "landed (27 min)".
- Each test report: 140 cells, 200 episodes, one node at 70 workers. Submitted at 15:58, landed about 18:18, so about
  2.3 node-hours from submission to landing, queue included.
- Stage-3 predictions, gate and power for 18 candidates: run on the Mac between 19:39Z and 19:45Z.

The estimates assume that the cost per cell is linear in episodes and independent of sigma. That is not measured.

### E1. The comparator set: the theory must beat the strongest crude predictors (the most important element)

- What: change the primary comparator from the kappa-blind carry-over to every predictor that already encodes kappa.
  The theory passes only if it beats each one (an intersection-union rule). The comparators, all fixed before the
  data:
  - V1, V2, V3: the closure's own preregistered variants, gain x0.75, gain x1.25 and no-fold. These come from the
    stage-3 code that produced stage3_table.json, so they are not newly invented. Gain x0.6 and x1.5 are reported
    as weaker negative controls and do not enter the rule.
  - N1, N2 (E2): two kappa-aware nulls that use no closure.
  - N0: the carry-over null, kept for continuity. It is reported and does not enter the rule.
- Statistic, per comparator c: D_c = median over lines of (e_theory,l - e_c,l), where e is |log(sigma_hat /
  sigma_pred)| on the scorer's placement. It is paired per line (the per-line statistic suggested in the 2026-11-29
  literature pass). The interval is a percentile bootstrap over the shared episodes, jointly, as the pinned scorer
  draws them. The theory passes if the upper one-sided bound of every D_c is below 0. Under an intersection-union
  test each comparison runs at the full level with no multiplicity correction. A tie with any comparator fails, so
  the severity clause has teeth: a theory identical to V1 gives D_V1 identically 0 and fails.
- Pre-launch severity gate, simulated on the Mac and part of the preregistration:
  - (a) power: with the theory's curve true, the rule passes on at least 0.80 of the simulated data sets;
  - (b) the ability to fail a crude theory: with V1's curve true, and again with V2's, the rule fails the unscaled
    theory on at least 0.80 of the data sets.
  - (b) is the direct answer to "can the test fail an accurate-but-crude theory". If the gate fails on a drawn
    setting, the draw rule (E6) moves to the next setting.
  - (b) needs the variants' contrast curves C_v(sigma), not only their placed crossings. Whether stage 3 writes those
    curves is not checked. If it does not, writing them is a stage-3 output change, committed before any prediction.
- Cost: 0 cluster hours. New code is a scorer (a new file; the pinned scorers are not touched), the simulation, and
  tests, all on the Mac. The run time of the simulation is not measured; the 2026-11-29 power step ran inside the
  window given above.
- What a pass licenses: "On these lines, the closure placed the crossing closer than the same closure with its noise
  gain off by 25% in either direction, or without its folded-variance correction, and closer than the two kappa-aware
  nulls."
- What a fail licenses: losing to V1 or V2 means "the closure's gain is not identified to within 25% at these
  settings". Losing to N1 or N2 means "the closure adds nothing over the noise-free gap and a generic noise law".
  Both are results and are reported as such.

### E2. Kappa-aware nulls that use no closure

- N1, the noise-free-gap scaling null. It takes the small-noise form C(sigma) ~ C(0) - a sigma^2, the quadratic
  leading term of small-noise expansions (inbox/2026-11-30-claim-a-improvement-lit.md, section 1). It keeps the base
  line's curvature a and rescales the crossing: sigma*_new = sigma*_base * sqrt(C0_new / C0_base). C0 is the
  measured contrast at sigma = 0.
  - If C0_new <= 0, the line is placed "crosses below".
  - C0_new comes from a separate dev-tier run of the sigma = 0 column at each new setting. That keeps the test map
    sealed; the sigma = 0 column reveals the gap, not the crossing.
  - The null has no free parameter. It is kappa-aware only through the noise-free dynamics, which is exactly what
    the review says the theory encodes. Beating N1 is the evidence that the closure's noise model, not its
    noise-free skeleton, carries the prediction.
  - Whether the quadratic form holds for planned_once_minus_greedy is not measured. That is the null's risk, not
    the test's.
- N2, the relaxation-time null. The stationary variance of an Ornstein-Uhlenbeck process is sigma^2 / (2 theta), so
  equal spread at relaxation rate theta = kappa + delta needs sigma proportional to sqrt(theta). The null is
  sigma*_new = sigma*_base * sqrt((kappa_new + delta_new) / (kappa_base + delta_base)). It uses no measurement at the
  new setting.
- N3, optional: a fitted model-free null. A simple preregistered regression of log sigma* on (delay, lam, log C0,
  log kappa, log delta) is fitted only on dev maps at spent settings. This follows the forecasting precedent that
  fitted model-free predictors can beat correct mechanistic ones (PNAS 2013, inbox file, section 3). Which dev maps
  exist to fit on is not checked here. Fitting on test-tier reports of tests 1 and 2 is possible but uses test data
  to build a comparator, and is for the owner.
- Cost: N1 needs one sigma = 0 column (20 cells) per setting at 40 dev episodes. By proportion of the base map's
  27 minutes over 7 sigma columns, that is about 4 node-minutes per setting. N2 and N3 cost 0 cluster hours.
- What it licenses: the sentence in E1, with "kappa-aware" replacing "kappa-blind", which is the reviewer's chief
  objection.

### E3. Interior lines chosen from predictions alone, with censoring that cannot score free hits

- What: the primary population is the lines on which the theory and every rule comparator place the crossing
  strictly inside the new grid's [lowest positive, highest] sigma. It is computed from predictions only, before any
  measurement, and is pinned by hash in the preregistration. A measured crossing that is censored on such a line
  still scores, so no comparator gets a shared-side zero for free. The counts censored below, inside and above are
  reported. Selection on the measured crossing is not allowed, because it is an outcome.
- Cost: 0 cluster hours. It reduces the line count, so the power gate (E1a) decides how many settings are needed.
  Each added setting costs about 2.3 node-hours on the 7-sigma grid or about 4.7 on the E5 grid.
- What it licenses: placement of interior crossings. This answers "the 19 lines without an interior measured
  crossing" and "the cap set the size".

### E4. Random draw of the settings, not selection for disagreement

- What: draw the new settings from a committed lattice of unspent settings with a seed committed beforehand, as a
  committed permutation. Settings that fail the pre-launch gate are skipped in permutation order. The gate is
  computed from predictions and simulation alone. Take 4 settings (80 lines before E3).
- Cost: 0 cluster hours for the draw. The size cost is in the cost summary below.
- What it licenses: the sentence drops "chosen for theory-null disagreement". With a secondary two-level bootstrap
  (settings, then episodes), a descriptive statement about the lattice becomes possible. The primary inference stays
  on the drawn lines.

### E5. A denser and wider sigma grid

- What: the grid {0, 0.025, 0.035, 0.05, 0.071, 0.1, 0.141, 0.2, 0.283, 0.4, 0.566, 0.8, 1.131, 1.6}, half-octave
  steps, 14 values and 280 cells per setting.
  - The extension past 0.8 removes the cap as the source of D's size.
  - The half-octave step lets a crossing be localised finely enough to make a sub-octave accuracy statement.
  - In the environment, a shock larger than min(r, 1 - r) is reflected (ocmdp/envs/toy.py, step()), so the
    effective noise saturates as sigma grows. Whether any line changes sign beyond 0.8 is not measured.
  - Sigma beyond 0.8 is a severity device, not a realistic regime (section 7).
- Code: the stage-3 closure's evaluation points must extend to the new grid; the no-fold variant is now computed
  only at 0.2, 0.4 and 0.8. That is a committed code change before any prediction. Whether claim_a2_score.py and
  score_phase_predictions.py accept an arbitrary grid is not checked. The clamp script reads the grid from the
  settings file.
- Cost: about 4.7 node-hours per setting at 200 episodes, within the 12-hour Slurm limit. A dev base map on the new
  grid at 40 episodes is about 0.9 node-hours, and its run-1 rerun about 0.9 more.
- What it licenses: D no longer bounded by the cap, and the secondary margin of E6.

### E6. A secondary absolute margin and the multiplicity account

- Margin: report E against m = log(2) / 4, about 0.173, a quarter-octave (half the E5 step). It is fixed by the grid,
  not by the data. It lies inside the 0.066-0.224 window of section 2, so it was not chosen blind, and that is why it
  is descriptive, not a verdict.
- Multiplicity: A-acc gets its own one-sided level of 0.025, and the intersection-union rule needs no split. The
  write-up states that tests 1 and 2 bound the familywise error at 0.0375 as run, and keeps A-acc separate. The owner
  may instead put A-acc in Claim A's family with explicit alpha spending.

## 4. Cost summary (planning estimates, not measurements)

| component | node-hours on hpc-a |
|---|---|
| dev base map on the E5 grid, 40 episodes | about 0.9 |
| run-1 rerun of that map (reproduction gate) | about 0.9 |
| N1 sigma = 0 columns, 4 settings, 40 dev episodes | about 0.3 |
| 4 test settings on the E5 grid, 200 episodes each | about 19 |
| total | about 21 (about 5 hours of wall time on 4 nodes in parallel) |
| minimal variant: 2 settings, 7-sigma grid plus 1.131 and 1.6, 200 episodes | about 6, plus about 0.6 for the base map |

Mac-side work is the new scorer, the nulls, the severity and power simulation, stage-3 predictions on the new grid,
and tests. Stage 3 for 18 candidates fitted inside a 6-minute window on 2026-11-29. The simulation's run time is not
measured.

## 5. Recommended design

- E1 as the primary rule: beat V1, V2, V3, N1 and N2, paired per line, intersection-union, one-sided 0.025, 10 000
  resamples.
- The pre-launch gate with both power and severity.
- E2's N1 and N2 (N3 if dev maps suffice).
- E3's interior population fixed from predictions.
- E4's random draw of 4 settings.
- E5's grid.
- E6's margin as a secondary, descriptive figure.
- Fresh episodes from a new seeds.yaml range, which the owner creates.
- A new dated preregistration, with an approval file only the owner creates.

The single most important element is E1: changing the comparator from the kappa-blind carry-over to the strongest
crude predictors that already know kappa, and requiring the theory to beat every one of them. It is the only element
that, by construction, fails an accurate-but-crude theory, which the second test could not do. The other elements
sharpen it: E3 and E5 stop the cap and censoring from deciding comparisons, and E4 removes the selection critique.

## 6. What this proposal does not decide

All of these are the owner's:

- whether a test on accuracy is wanted at all, given the barred third attempt;
- the seeds.yaml range;
- which comparators enter the rule;
- the level and its family;
- whether test-tier reports may be used to fit N3;
- whether sigma beyond 0.8 belongs in the instance family.

None of the code above exists. No run is proposed for launch from this file.

## 7. Grounding sigma (from the data search, inbox/2026-11-30-claim-a-improvement-lit.md, section 4)

- Definition: Var(Delta r | r) = sigma^2 r (1 - r) per quarter, reflected at the boundaries. This is a
  Wright-Fisher-form diffusion coefficient for true prevalence.
- For scale, as arithmetic on the definition and not as a measurement: at the default r0 = 0.05, sigma = 0.8 gives a
  per-quarter shock sd of 0.8 * sqrt(0.0475), about 0.17 in absolute prevalence.
- Realistic sigma is not measured. An estimate needs:
  - per unit (trust, ICB or hospital) and per quarter, the count of tested isolates n_t and resistant isolates k_t,
    not only percentages. The UKHSA dashboard shows rolling monthly percentages, and its counts are not confirmed
    downloadable.
  - the unit's prescribing series, so that the use-driven drift (the model's kappa and delta terms) is removed
    before the residual is read as noise;
  - a state-space fit with a binomial or beta-binomial observation layer. Binomial sampling adds about
    p (1 - p) / n_t to each observed quarter's variance, and without the subtraction it inflates sigma.
  - rolling averages undone, or raw counts used, because smoothing removes variance and induces autocorrelation;
  - a choice of spatial scale matched to the model's single population. Aggregating independent sub-units shrinks
    the apparent process variance roughly in proportion to their number, so sigma at the national scale (EARS-Net,
    GLASS: annual and national) is not sigma at the ward scale.
- Candidate sources, in order of fit: the UKHSA dashboard (monthly, sub-national; counts to be checked); the Boston
  two-hospital monthly isolate data with a public repository (PLoS Biology 2022; MIC units, needs a resistance
  breakpoint, repository not reviewed); published monthly hospital ARIMA and transfer-function residual variances
  (via the 2023 systematic review, not read); and EARS-Net isolate-level data by access request.
- Any such estimate is a new instance parameter, which under CLAUDE.md means an arena and then a stop. It does not
  enter any Claim A test without a new preregistration.
