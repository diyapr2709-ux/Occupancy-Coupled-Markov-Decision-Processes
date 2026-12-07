# Claim S: status of the two future-work items, and a design for the adaptive extension

Pending, 2026-12-07; not a preregistration and not a claim. Part 1 says what the logged runs now show for the item
"simulate the case where random drawing raises failure". Part 2 is the design for "extend Claim S from fixed prescribing
plans to adaptive ones", written before anything in it was computed. Every number is quoted from the file under runs/
named beside it. Any sentence for a slide or draft is the owner's call.

## Part 1. "Simulate the case where random drawing raises failure"

### What the fresh-cell dev run shows

Source: runs/sampling/claim_s_fresh_20261207_010400_28742.json, scored in
runs/sampling/score_claim_s_fresh_20261207_010400_28742.json (dev seeds 0-99; predictions hashed before simulation;
committed script; clean commit ee8dae0). Reviewed by the run-auditor and the adversarial reviewer
(decisions/2026-12-07-claim-s.md, step 2).

Nine cells were predicted to show harm (G2 > 0). In all nine, the family-Bonferroni interval of the exact long-run
sampled-minus-mixed gap lies entirely above 0. After the review they count as eight distinct cells (C05 is C01 shifted by
one quarter under common random numbers), and they fall into three groups:
- M = 2, oppositely monotone C, small memory: C01 (TD(0.35), p (0.6, 0.4), lam 0.0533, interval [8.838e-05, 1.155e-04]),
  C08 (TD(0.6), p (0.8, 0.2), heterogeneous rates, lam 0.0841, [3.081e-05, 4.638e-05]), C11 (TD(0.45), kappa 0.35,
  lam 0.0278, [6.571e-05, 7.812e-05]). Corollary 8.3 of the proof note already proves positivity on some [0, lam_0);
  these cells show, on dev sequences, a positive gap at their own lam values only (a point, not the interval [0, lam]).
- M = 2, fast relaxation (kappa 0.25, delta 0.72), lam about 0.28: D03 (TD(0.85), lam 0.28855, [3.200e-05, 3.233e-05])
  and D06 (TD(0.6), lam 0.28309, [7.483e-05, 7.818e-05]). These are the cells farthest from lam = 0. Their instances are
  close neighbours of a scratch instance seen on 2026-11-29 (the review's I2), so they are weak as fresh evidence.
- M = 3, lam below 0.02: C14 (broad mechanism), C17 (broad drug), C23 (a reciprocal pair inside four drugs). A scratch
  derivation check this session (decisions/2026-12-07-claim-s.md, the review of the fresh-cell reading; not a run file)
  found the exact lam = 0 closure positive on all three instances, and continuity carries that sign a little way; only
  C17 has a drug carrying three mechanisms; C23 was declared underpowered before the run.

The effect sizes are small: the intervals above lie between about 3e-05 and 1.7e-04 in long-run failure probability per
quarter.

### What is now shown, in one sentence each (dev tier; for the owner to word)
- In the open-loop mean-field model, with cross-resistance whose columns are negatively correlated under the draw on a
  pair of mechanisms that some drug carries, at small memory, drawing one drug per quarter raised long-run failure on
  each of the eight distinct designed cells where the second-order form predicted it, on 100 dev sequences. Of these,
  C23 was declared underpowered before the run and D03 and D06 sit near a seen scratch instance, so the reading should
  rest on the other five.
- The certification (runs/sampling/claim_s_certify_20261207_124312_44529.json, scored in
  runs/sampling/score_claim_s_certify_20261207_124312_44529.txt; reviewed in decisions/2026-12-07-claim-s.md, step 5)
  adds enclosures with no sampling error on six fresh two-drug instances in a fast-relaxing corner (kappa 0.45, delta 0.2
  or 0.3). On each, the exact gap is certified positive at half G2's root, which is harm from drawing, and negative at
  G2's root and at twice it. So there is at least one certified zero, between lam 0.0563 and 0.267 depending on the
  instance. Its scored verdicts are H1 pass, H2 pass and H3 pass. Its review found H1's unresolved-point clause nearly
  vacuous, H3 a single rational value, and the corner in effect chosen where G2 is accurate (decisions/2026-12-07-claim-s.md,
  step 5). These are statements about named instances only.

### What is not shown
- Nothing at test tier. No preregistration covers harm.
- Nothing for one-hot or per-drug comonotone C under open loop, where the proof note proves harm impossible (Theorems
  5.2, 6.2). Under feedback this no longer holds: see part 2's post-run section (one unscored one-hot cell).
- Nothing about a population of instances: every cell was designed, and none was sampled from a declared distribution.
- Nothing about measured cross-resistance matrices, the 40-quarter objective, learned policies or line B; closed loop
  only as part 2's dev diagnostic.
- No lam threshold for the exact gap in general, no "memory sets the sign", no strict positivity for M >= 3 as a class
  (all still in the proof note's 14.3).
- How large harm can be relative to the benefit in the one-hot case: not measured.

## Part 2. Adaptive extension: design, fixed before anything runs

### The object
A stationary feedback policy q(r) gives a mix over drugs at the start of each quarter, from the current resistance r.
Two executions of the same policy are compared:
- Sampled: one drug per quarter, a_t drawn from q(r_t).
- Mixed: the share q(r_t) applied every quarter (the mean execution). This system is deterministic; when its fixed point
  z* is stable and unique, its long run applies the fixed share q(r*) of that point. So "the same mix applied as a fixed
  share" and "the mean execution" coincide in the long run, and the comparison point is well defined.

The closed-loop gap is G_cl = E_stat[Psi(z)] - Psi(z*), with Psi(z) = sum_a q_a(r) F_a(r), the conditional failure of the
quarter's own mix. The conditional estimator stays valid: a_t is drawn from q(r_t) with a fresh uniform, so
E[F_{a_t}(r_t) | r_t] = Psi.

Policy family for this design (cell file experiments/cells/2026-12-07-claim-s-adaptive-cells.json):
q_a(r) = p_a exp(-beta F_a(r)) / Z. beta = 0 is the open-loop mix p (the frozen claim's object). beta > 0 prefers drugs
that currently fail less (use-when-low, the stewardship-shaped case). beta < 0 is a control that leans the other way.

### What carries over from the proof note, and what does not
- The mean execution is exactly the mean map. The quarter update is affine in the share, so
  E[z_{t+1} | z_t] = g(z_t, q(r_t)), the mixed system's map. Sampling adds zero-mean noise B xi_t with
  Cov(xi_t | r_t) = diag(q(r_t)) - q(r_t) q(r_t)^T.
- An exact stationarity identity still holds for any policy (the proof of Theorem 4.1 uses only stationarity):
  E r_m = r*_m(pibar_m) - kappa_m Cov(pi_m, r_m) / (delta_m + kappa_m pibar_m), with pibar = C^T E q(r).
  pibar now differs from the fixed point's pressure, so the comparison point moves.
- No sign theorem. Lemma 3.1 onwards fails, because a_t depends on r_t: r is no longer a monotone function of independent
  inputs (proof note section 11). The sign of G_cl is not fixed even for one-hot C.

### Expected closed form: the closed-loop second-order term
Write z = (r, mu, pending) for the state at a quarter's start. Let A be the Jacobian of the mean map at z*, with the
feedback dq/dr included, and Q = B Sigma_q B^T with Sigma_q = diag(q*) - q* q*^T. Expanding to second order in the
fluctuation (the linear-noise approximation):
- the stationary covariance P solves P = A P A^T + Q;
- the mean shift is delta_z = (I - A)^{-1} (1/2) D^2 g : P;
- G2_cl = grad Psi . delta_z + (1/2) D^2 Psi : P.

This is the open-loop construction of the proof note's section 9, with the feedback added to A, to g's curvature and
to Psi. Its status is the same: G2_cl's expansion is algebra, and G_cl = G2_cl + O(eps^2) as rates shrink is a sketch
only. The closed form predicts the sign of G_cl and, in mild cells, its size. It may predict a positive sign for one-hot
C under feedback, which open loop rules out.

### Falsifying checks, cheapest first
1. **Reduction (no simulation; run first).** At beta = 0, G2_cl must equal the proof note's G2
   (claim_s_fresh.second_order_parts) for any C, lam and delay. A mismatch means the derivation or the code is wrong.
   The test also checks the closed-loop simulator at beta = 0 against MeanFieldModel.simulate on the same draws, and the
   mean execution against MeanFieldModel stepped one quarter at a time with share q(r_t).
2. **Dev diagnostic.** 3 instances x 4 betas x 3 lams = 36 cells:
   - instances O2 (one-hot, classes (2, 1)), O3 (one-hot, three classes) and TD (two_drug(0.35));
   - mild rates kappa 0.07 and delta 0.035; delay 1;
   - dev seeds 0-99, with common random numbers within an instance;
   - windows by the rule in the cell file;
   - predictions hashed before any simulation, under the same protocol as experiments/claim_s_fresh.py.

### Rules, fixed now (family-Bonferroni level 1 - 0.05/36)
- **K, controls (beta = 0).**
  - One-hot cells at lam > 0 must have intervals entirely below 0 (Corollary 5.2, proved). One-hot cells at lam = 0 must
    contain 0 (Theorem 7.1, exactly 0).
  - TD controls are scored against sign(G2).
  - A one-hot control that fails means a code error; scoring stops.
- **S, sign (beta != 0, sign-powered cells).**
  - Fail if any cell's interval excludes 0 on the side opposite to sign(G2_cl).
  - Pass if none does and at least 75% resolve at the predicted sign.
  - Inconclusive otherwise. An unresolved cell is never support.
- **A, accuracy (beta != 0, accuracy-powered cells; every cell is mild).**
  - The relative error interval is checked against ±0.15.
  - Fail if any interval lies entirely outside; pass if all lie inside; inconclusive otherwise.
- **Reversal list, declared by predict.** These are the beta != 0 cells whose sign(G2_cl) differs from the sign of the
  same instance and lam at beta = 0. "Feedback reversed the sampling effect" is open only for reversal cells that agree
  under S, and only for those named cells.

### What a pass and a fail would license
- **Pass (dev; a diagnostic):** "On these designed dev cells, the closed-loop second-order form predicted the sign of the
  effect of drawing one drug per quarter from a resistance-feedback policy, against executing its mix, (and its size
  within 15% where powered)." A test-tier version needs a new dated preregistration on fresh cells, with the owner's
  approval.
- **Fail of S:** "The closed-loop second-order form does not predict the sign under feedback at cell X." The open-loop
  results stand, since they are proved.
- **Fail of A only:** the sign is predicted but the size is not, at mild rates.

### Not covered
Learned policies, policies that read pressure or occupancy, other feedback forms, the 40-quarter episode, measured C,
and noise in the observation. Line B's agents are not this policy family.

### Post-run corrections and review (added after the dev run; the design above is left as written)

Run: runs/sampling/claim_s_adaptive_20261207_125413_50170.json, scored in
runs/sampling/score_claim_s_adaptive_20261207_125413_50170.txt: K pass, S pass (23 of 23 sign-powered cells agree),
A pass (19 accuracy-powered cells), reversals TD-b3-l0 and TD-b10-l0 agree. Reviewed by the run-auditor and the
adversarial reviewer (decisions/2026-12-07-claim-s.md, step 6).

- **The freshness note in the cell file is false.** It says no closed-loop gap had been computed in this project. The
  2026-11-29 dev diagnostic (decisions/2026-11-29.md, the sampling dev diagnostic, part C) ran the same softmax family on
  the 40-quarter objective and found every one-hot cell at lam > 0, and every beta > 0 cell at lam = 0, below 0. So the
  one-hot use-when-low sign results here repeat a seen direction and are not fresh evidence of it. The cell file is not
  edited, because its hash is recorded in the predictions and the report; this paragraph is the correction.
- **"In mild cells, its size" is false as a general sentence.** All cells used the same mild rates. In 4 of the 6
  one-hot beta = -3 cells G2_cl lies outside the gap interval, and three of them would score "inaccurate" under A's
  band. A passed because the accuracy-power filter, fixed before the run, removed 8 of the 9 beta < 0 cells. Under
  use-when-low feedback the relative error grows with beta: at beta = 10, 8 of 9 error intervals exclude 0, all above
  it. The product of beta and the resistance fluctuation, not the rates alone, is the expansion's parameter. Any size
  sentence names the covered cells (beta 3 and 10, and TD-b-3-l0) and says "within 0.15, biased upwards at beta 10".
- **S's severity rests on about four cells.** A predictor that always said "negative" would have scored 22 of 23. The
  cells that carried risk are TD-b3-l0 and TD-b10-l0 (the reversals), TD-b-3-l0 (positive) and O2-b-3-l0. Common
  random numbers make the 23 cells three correlated blocks.
- **The reversal rule's control is the open-loop gap at p, not at the closed loop's own mix q*.** The two named
  reversals are at lam = 0, where Theorem 8.2 (iv) proves the open-loop gap positive for every interior mix. So they stand,
  but at lam > 0 the rule would not isolate feedback.
- **The comparison is not at equal use.** The sampled execution's average mix E q(r) differs from q*, so the gap mixes
  randomisation with a shift in average prescribing. E q(r) was not logged.
- **The power model under-predicts the variance** by up to about 4 to 5 times (reviewer's derivation from realised and
  predicted half-widths). No verdict changed.
- **The uniqueness check is weak under beta < 0.** It used three starts at the same share; spectral radius 0.975 to 0.982.
- **K's two-drug clause could not fail** (the scorer reports it only).
- **The unscored cell O3-b-3-l0.** It was declared unscored before the run (predicted ratio 1.1). Its interval is
  [+5.494e-04, +9.411e-04] at the family level, positive like G2_cl (+2.059e-04) but several times larger. It is
  reported only as such, never as a passed test. Its meaning: under use-when-high feedback, the open-loop one-hot result
  that sampling never raises failure does not carry over. O3 at these settings is now seen, and any test of
  "feedback can create harm for one-hot C" needs fresh instances.
- **Likely prior work, not yet checked:** G2_cl is a discrete-time linear-noise expansion (van Kampen's system-size
  expansion; effective mesoscopic rate equations), from the reviewer's knowledge. A lit-scout must check it before any
  wording.

What the run supports, dev tier only, as a candidate sentence for the owner: "On designed dev cells of the mean-field
model, a closed-loop linear-noise term predicted the sign of the effect of drawing one drug per quarter from a
resistance-feedback policy, against executing its mix, in every powered cell, including two cells where use-when-low
feedback turned the open-loop harm at lam = 0 into a benefit; its size was within 0.15 under use-when-low feedback, with
an upward bias growing in beta, and it failed to give the size under use-when-high feedback."

Before any confirmatory step (reviewer's list, adopted):
- an eps-scaling at fixed beta and a beta scan on dev, to establish the expansion's regime;
- an open-loop arm at the fixed share q*, for attribution;
- logging E q(r) and E r;
- uniqueness over a grid of starts;
- variance from a pilot rather than the first-order formula;
- commit the script and cell file before predict.
A test-tier preregistration on designed cells would protect nothing, since G2_cl has no fitted parameter; held-out
seeds matter only if cells are drawn from a declared distribution by a frozen sampler.
