# Decisions, 2026-12-05 and 2026-12-06: Claim A-acc, the local build

Brief: build the no-cluster part of the next Claim A test, named A-acc by arena/2026-12-05-results-programme-outcome.md
(decision section, Claim A), from pending/2026-11-30-claim-a-next-test-design.md (E1-E5, N1, N2, the power and severity
gate). Nothing here launches a run, edits a committed preregistration, or touches ocmdp/, seeds.yaml, budget.yaml or
.claude/. Everything is uncommitted; the owner commits.

## Blindness

- No file under runs/claim_a/ was read in this work, by me or by the power and calibration scripts; both say so in their
  output ("blindness" field). The one command that would have listed the key names (not values) of runs/claim_a files was
  refused by the permission classifier and was not retried. The lattice script does open runs/claim_a files, as the brief
  asks, and extracts only (kappa, delta, horizon) identifiers from objects that carry them; it keeps and prints nothing
  else. I did not look at those files.
- The only measured input is the pinned dev map runs/phase/phase_20261126_184038_27744.json (dev tier, base setting,
  sigmas {0, 0.1, 0.2, 0.4}, 40 episodes). The true curves of the simulation are stage-3 predictions
  (predictions/claim-a-2026-11-29/stage3_table.json), never a measured held-out value.
- No val or test seed was used; nothing ran on the cluster.

## What was built (experiments/, tests/)

- experiments/claim_a_acc_grid.py: the E5 grid, 0 and 0.025 x 2^(k/2) for k = 0..12 rounded to three decimals, which is
  exactly the design's list {0, 0.025, 0.035, 0.05, 0.071, 0.1, 0.141, 0.2, 0.283, 0.4, 0.566, 0.8, 1.131, 1.6}; censoring
  [0.025, 1.6]; the secondary margin log(2) / 4. The sweep and the environment accept sigma > 1 (finite, non-negative), so
  the grid needs no owner-side code change; whether sigma beyond 0.8 belongs in the instance family stays the owner's.
- experiments/claim_a_acc_nulls.py: N2 (relaxation time) sigma*_new = sigma*_base sqrt((kappa + delta) / (kappa_base +
  delta_base)), no measurement at the new setting; N1 (noise-free-gap scaling) sigma*_new = sigma*_base sqrt(gap_new /
  gap_base) with gap = -sign_beyond_crossing x mean contrast at sigma 0 (the advantage of the side that loses beyond the
  crossing), gap_new from a dev-tier sigma = 0 column at the new setting, matched by its recorded instance. gap_new <= 0
  places the line below the grid. A base line with no crossing or gap_base <= 0 is carried unchanged (listed under
  `carried`), as the carry-over null does; those lines leave the population anyway.
- experiments/claim_a_acc_score.py: the E1 intersection-union rule with the E3 population. Population = lines the theory
  and every rule comparator place strictly inside (0.025, 1.6), from predictions alone (`population` subcommand prints
  it with a content hash before any measurement). D_c = median over the population of e_theory - e_c on the same measured
  placement; percentile bootstrap on claim_a2_score.draws, 10 000 resamples, seed 0; pass only if the 97.5th percentile of
  every D_c is below 0; a tie fails. Failure modes named by the comparator not beaten. `--reported` predictors (N0, no-fold)
  get the same fields and enter no verdict. Secondary, descriptive: each predictor's E on the population, the theory's E
  against log(2) / 4, censoring counts of the measured crossings. Per-line errors are vectorised through
  claim_a_power.placements; a test holds them equal to score_phase_predictions.crossing and line_error on every resample.
- experiments/claim_a_acc_power.py: the E1a/E1b gate simulation (section below).
- experiments/claim_a_acc_calibration.py: the known-effect bootstrap calibration (section below).
- experiments/claim_a_acc_lattice.py: the E4 draw (section below).
- tests/test_claim_a_acc.py: 21 tests on synthetic fixtures; no file under runs/ is read.

## The design-time world of the gate simulation

- Truth. A line's true contrast curve is the stage-3 closure's C(sigma) on its 7-sigma grid, interpolated linearly in
  log sigma to the E5 grid and extrapolated linearly in log sigma beyond 0.8 from (0.4, 0.8). Why: the only
  kappa-dependent curves that exist are stage 3's; the pinned dev map alone cannot test N1 or N2 (at the base setting both
  equal the carry-over null and the truth). Whether any line changes sign beyond 0.8 is not measured; the extrapolation is
  a design-time stand-in, and the real gate reruns on stage 3 evaluated on the new grid at the drawn settings.
- Variants, from the stage-3 definitions: gain x s keeps C(0) = -G0 and scales the gain, C_s = -G0 + s (C + G0); no-fold's
  world shifts the theory's curve in log sigma so that its crossing equals the table's no-fold placement (the table holds
  that placement, not the no-fold curve).
- Predictions in the world: the theory and its variants are placed by score_phase_predictions.crossing on the E5 grid from
  their own curves, so the theory is exactly right under its own world and the scorer's linear-in-sigma interpolation
  between half-octave points (a bias of up to a few percent in a crossing) is applied identically to prediction and
  measurement. N2 and N1 follow claim_a_acc_nulls' rules on the dev map's measured crossings (19 of 20 base lines cross
  inside [0.1, 0.4]); N1's gap at the new setting is the true C(0) plus the noise of a 40-episode dev column, drawn afresh
  per data set, so the population is fixed per data set as the real test fixes it from predictions.
- Noise, synthetic at the dev map's spreads, as briefed: Gaussian with each (delay, lam) line's cell SD at the map's
  sigmas, interpolated linearly in sigma, and beyond 0.4 either held ("hold") or extrapolated linearly from (0.2, 0.4)
  ("linear"); the gate must pass under both, because more noise lowers power and raises severity, so neither model is
  conservative for both bars. Episodes are shared across cells: each episode carries a common standard normal weighted
  by sqrt(rho) beside its own, rho being the map's mean off-diagonal residual correlation across cells (printed in the
  output file).
- n = 200 episodes, 400 data sets, 2 000 inner resamples (the first 2 000 of the test's 10 000 draws), data stream keyed
  by (seed 0, stream 1), identical across worlds. Bars: power >= 0.80 under the theory; severity >= 0.80 under gain x0.75
  and under gain x1.25 (E1b names those two). The no-fold world is simulated and reported; it enters no gate.
- The gate is applied per setting in the lattice's permutation order (E4: a drawn setting that fails the gate is skipped);
  the draw is the first four that pass; the joint 80-line world of the draw is then simulated.

## Finding: the no-fold variant cannot be a rule comparator

- The first smoke run showed power 0 at every setting with the theory true. Diagnosis: on interior lines the no-fold
  variant's predicted crossing lies a median of 0.02 to 0.04 in |log sigma| from the theory's (field
  median_log_ratio_to_theory in the power file; 0.191 only at (0.4, 0.0125), where few lines are interior), against 0.09
  to 0.36 for the gain variants and 0.12 to 0.82 for N2. A 2 to 4% shift in a crossing is below what 200 episodes resolve,
  so D_no_fold sits at 0 whether or not the theory is true, and the tie clause fails the theory by construction. In the
  design's own terms the gate then fails at every setting and no test can launch.
- Decision: no-fold leaves the intersection-union rule and becomes a reported predictor beside N0. The rule is gain
  x0.75, gain x1.25, N1, N2. The power script still simulates the no-fold world and records, for every world, how often
  the rule would pass with no-fold added (fields passes_with_no_fold_in_rule and gate_with_no_fold_in_rule), so the choice
  is checkable from the file. Consequence stated in the draft: the test cannot distinguish the folded-variance correction
  from its absence; a no-fold-true world passes the unscaled theory almost always.
- This drops a comparator relative to the 2026-11-30 proposal. The proposal is uncommitted and the preregistration is a
  draft, so the change is made in the draft and listed as an owner item; nothing committed changes.

## The lattice draw

- Lattice: claim_a_candidate_lattice's whole-octave lattice (kappa {0.05, 0.1, 0.2, 0.4, 0.8} x delta {0.0125, 0.025,
  0.05, 0.1, 0.2}, horizon 40), reused with its sqrt-2 neighbour rule (the design says it still applies; on this lattice
  it removes nothing beyond the used settings). Spent = named by any file under runs/phase/ (reports: `instance`; launch
  records: `args`, null rates being the environment defaults) or runs/claim_a/ (identifiers only), at any horizon and
  irrespective of class sizes, so the v2 dev maps at class sizes (5, 4, 3, 3, 3, 2, 2, 1, 1) also spend their settings.
  That is the brief's rule; the 2026-11-29 lattice additionally counted settings whose predictions or gate counts had been
  seen, which here would remove every remaining setting, since stage 3 predicted all 18 candidates.
- Result (runs/claim_a_acc_design/lattice_seed20261205.json): 11 lattice settings excluded, 14 unspent. Seed 20261205,
  the date, chosen before any simulation; the owner may replace it before committing, and the power file records the
  lattice file's SHA-256 so a changed seed means a rerun.
- Output refuses to overwrite (open "x"); scripts only add files under runs/.

## Known-effect calibration

- The theory-true world of the joint draw; P = truth shifted up by log 1.25, Q = down by log 1.25; population = lines
  where T, P and Q are interior. Reported: coverage of log 1.25 by E_P's 95% percentile interval (nominal 0.95); one-sided
  coverage of D = E_T - E_P's true value -log 1.25 by the 97.5th percentile (nominal 0.975); size, P against Q (true D 0,
  nominal <= 0.025), both orders; the known-effect rejection rate T against P; the bias of the point E_P. Both spread
  models, 400 data sets, 2 000 resamples.

## Code correction and a superseded output file

- clopper_pearson's bisection ran in the wrong direction in the first full run; runs/claim_a_acc_design/
  power_20261206T004036Z.json therefore has wrong clopper_pearson_95 fields (its counts, shares and Monte Carlo standard
  errors are right; the verdicts do not use the interval). Nothing under runs/ is edited: the fix is in the script, a test
  pins the closed forms at 0 of 400 and 400 of 400, and the simulation was rerun to a new file. The 004036Z file stays as
  the record of the first run and is not cited.

## Owner items (also in the draft)

1. Whether the bar on a third Claim A attempt (preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml,
   episode_seeds) covers A-acc, which is a new claim about accuracy and is never pooled with tests 1 and 2.
2. A new seeds.yaml evaluation-episode range: the test tier [1000, 1299] is exhausted by Claim A.
3. Platform (hpc-a as for test 2, or another), and the Slurm limit for 280 cells x 6 policies x 200 episodes.
4. No-fold out of the rule (above).
5. The permutation seed.
6. Whether sigma beyond 0.8 belongs in the instance family (E5 is a severity device).

## Results read from the files (2026-12-06)

- Power file: runs/claim_a_acc_design/power_20261206T233411Z.json (rho = 0.1306). Per-setting gate: 4 of 14 unspent settings pass, (0.1, 0.0125), (0.05, 0.0125), (0.05, 0.05), (0.05, 0.025); every other setting fails on power at 20 lines (severity against both gain variants is 1.0000 at every setting under both spread models). Per-setting theory-true pass shares at the failing settings run from 0.0000 to 0.5275 (hold) and 0.0000 to 0.2850 (linear). With no-fold in the rule the gate fails at every setting and for the joint draw.
- Design-time draw (first four passing in permutation order): (0.1, 0.0125), (0.05, 0.0125), (0.05, 0.05), (0.05, 0.025). Joint world: 80 lines, 76 interior for the fixed predictors.
  - spread hold: power 1.0000 (400 of 400; exact 95% [0.9908, 1]); severity x0.75 1.0000 and x1.25 1.0000 (0 of 400 pass each; exact 95% of the pass share [0, 0.0092]); no-fold world: the theory passes 0.9925 (397 of 400), so a no-fold-true closure is not failed; theory-true pass share with no-fold in the rule 0.1775. Median |log ratio| to the theory on the joint interior lines: gain_x0.75 0.197, gain_x1.25 0.140, N2 0.237, no_fold 0.031.
  - spread linear: power 1.0000 (400 of 400; exact 95% [0.9908, 1]); severity x0.75 1.0000 and x1.25 1.0000 (0 of 400 pass each; exact 95% of the pass share [0, 0.0092]); no-fold world: the theory passes 0.9850 (394 of 400), so a no-fold-true closure is not failed; theory-true pass share with no-fold in the rule 0.1700. Median |log ratio| to the theory on the joint interior lines: gain_x0.75 0.197, gain_x1.25 0.140, N2 0.237, no_fold 0.031.
- Calibration file: runs/claim_a_acc_design/calibration_20261206T233521Z.json (population 76 of 80 lines, both models).
  - spread hold: E_P's 95% interval covers log 1.25 in 0.9600 (384 of 400; exact 95% [0.9359, 0.9770]; nominal 0.95); the one-sided bound of D covers its true value in 1.0000 (nominal 0.975, so the one-sided interval is conservative here); size P against Q 0.0275 (11 of 400; exact 95% [0.0138, 0.0487]) and Q against P 0.0125 (5 of 400), against nominal 0.025, whose two-standard-error band over 400 data sets is [0, 0.0406]; known-effect rejection T against P 1.0000; bias of the point E_P -0.0007 (SD 0.0145).
  - spread linear: E_P's 95% interval covers log 1.25 in 0.9600 (384 of 400; exact 95% [0.9359, 0.9770]; nominal 0.95); the one-sided bound of D covers its true value in 1.0000 (nominal 0.975, so the one-sided interval is conservative here); size P against Q 0.0300 (12 of 400; exact 95% [0.0156, 0.0518]) and Q against P 0.0125 (5 of 400), against nominal 0.025, whose two-standard-error band over 400 data sets is [0, 0.0406]; known-effect rejection T against P 1.0000; bias of the point E_P -0.0006 (SD 0.0144).
- Reading: at these settings and spreads the percentile bootstrap of the paired median is close to nominal for coverage and size and conservative for the one-sided bound; a quarter-octave-plus error (log 1.25) is detected on every data set. This is a design-time calibration on synthetic noise, not a property of the test data.

## Tests

- tests/test_claim_a_acc.py: 21 passed. Full suite with -x: 414 passed, 1 skipped, then one failure in tests/test_per_agent_overrides.py (bit-identity of OC-SAC checkpoint bytes against a worktree of the commit before; parameter hashes equal, checkpoint SHA-256 differs). That test exercises ocmdp/agents/oc_sac.py and experiments/train_agent.py, both carrying the OC-SAC method agent's uncommitted edits from 2026-12-05, and nothing from this work; it is reported, not touched. The tests after it in -x order were run separately with that test deselected (result in the hand-back).

## Draft

- pending/2026-12-05-claim-a-acc-prereg-draft.yaml, marked DRAFT, in the format of the frozen 2026-11-29 file: rule, population, comparators, sigma grid, settings draw, the gate and calibration numbers read from the two files above, licensing sentences for pass and for each failure mode, the new-claim statement, and eight OPEN owner items. Its numeric blocks were generated from the files by script, not typed.
