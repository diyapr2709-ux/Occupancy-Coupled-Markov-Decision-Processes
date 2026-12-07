<!-- Filed verbatim from the proposer's report. The only change: personal names in citations and link texts are replaced by [author] or [authors], and two URLs on personal pages are omitted (repository rule: no names of people). -->

# Proposal: changes that strengthen A-acc before it is frozen

## 0. Scope, blindness and what I read

I read only allowed material: CLAUDE.md; arena/2026-12-07-claim-a-next-criteria.md; decisions/2026-12-05-claim-a-acc.md; pending/2026-12-05-claim-a-acc-prereg-draft.yaml; pending/2026-11-30-claim-a-next-test-design.md; the R-13, R-19, R-43 and R-44 lines of pending/2026-12-06-remediation-tracker.md; experiments/claim_a_acc_power.py, claim_a_acc_score.py and claim_a_acc_lattice.py; the crossing and line_error functions of experiments/score_phase_predictions.py; predictions/claim-a-2026-11-28/stage3/stage3_compute.py, stage3_predict.py and stage3.md; predictions/claim-a-2026-11-29/README.md and SHA256SUMS; the file listing of runs/claim_a_acc_design/; preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml (read-only, lines 140-159 and 215-229); the two inbox files; and the web.

I opened nothing under runs/claim_a/ and no values from runs/phase/. I did not open any per-line prediction output. Every number below is quoted from the draft, the decision log, the design file or the 2026-11-29 README, or is labelled as a proposed parameter or an estimate.

Disclosure: this proposal was written knowing the 2026-12-06 per-setting gate outcomes under seed 20261205 (draft, power_gate). Those outcomes show that all four passing settings have kappa ≤ 0.1 and delta ≤ 0.05, and that every setting with kappa ≥ 0.2 or delta ≥ 0.1 fails. The proposal also knows the exploratory scores of test 2 (design file, section 2).

## 1. Recommended option, concretely

The recommendation is one package: a joint gate on a prefix of a publicly seeded permutation, with rules fixed now. In order:

**(a) Q3. Replace the seed mechanism, not just the seed.** Recommendation; the owner decides.
- The permutation seed becomes the first 64 bits of SHA-256("A-acc lattice" || outputValue). The outputValue is the NIST Randomness Beacon pulse at a time T stated in the owner's commit of the rule.
- T must fall after the commit that pins the E5-grid stage-3 predictions (step (c)).
- The permuted list is unspent_ascending, read from the pinned runs/claim_a_acc_design/lattice_seed20261205.json and verified by its SHA-256. claim_a_acc_lattice.py gets a `--unspent-from <lattice file> --seed <int>` mode. In that mode it re-permutes and writes a new file under runs/claim_a_acc_design/.
- That mode does not re-scan runs/claim_a/. The current spent() opens those files, which hard constraint 1 forbids for any agent.
- Seed 20261205 is retired. Its gate outcomes are disclosed in the draft as "seen at design time; not used for the draw".

**(b) Q6. Replace the per-setting gate with a joint gate on a permutation prefix.**
- The draw is the first k settings of the beacon permutation, with none skipped.
- k is the smallest value in {4, 5, ..., K_max} for which the joint gate passes every bar under every noise model in the set M (point (e)).
- Bars stay as drafted: power ≥ 0.80 with the theory true. Severity ≥ 0.80 against gain x0.75 and gain x1.25.
- Severity is also required against two new worlds, N1-true and N2-true. Each is the theory curve shifted in log sigma so that its crossing equals that null's prediction, built as the draft builds its no-fold world. N1-true uses the noise-free gap G0.
- Episodes stay at 200. No bar is lowered.
- If no k ≤ K_max passes, A-acc does not launch. That is reported as a design-time finding about the test's resolution, not about the closure.
- K_max is the owner's; I recommend it be set from the planning simulation in (f), before the beacon pulse.
- Code: claim_a_acc_power.py gets a `joint-prefix` mode and new worlds. It also records per-comparator marginal pass shares, so the comparator that binds power is visible. It takes the grid from the table instead of TABLE_GRID.

**(c) Q5. Extend stage 3 by a hash-verified wrapper, never by editing.**
- A new directory, predictions/claim-a-acc-e5-<date>/, holds stage3_e5.py.
- stage3_e5.py loads the committed predictions/claim-a-2026-11-28/stage3/stage3_compute.py and stage3_predict.py with importlib. It refuses to run unless their SHA-256 equal the pins in predictions/claim-a-2026-11-29/README.md (b977fb33… and 09163207…).
- It calls greedy_det, plan and greedy_closure unchanged with SIG = the 13 positive E5 sigmas. It calls the no-fold closure on the same 13 sigmas.
- So the no-fold curve is pure. In the old table, contrast(nofold=True) mixed folded values at every sigma except 0.2, 0.4 and 0.8.
- It writes records in the existing schema and uses stage3_predict.contrast(rec, scale, nofold, grid=E5) for the theory, gain x0.6/x0.75/x1.25/x1.5 and no-fold. It writes an E5 stage3_table.
- It covers the base and all 14 settings in unspent_ascending, so the predictions do not depend on the permutation.
- Reproduction check, which prints only True or False:
  1. The committed CLI is run unchanged on experiments/claim_a_candidate_settings_2026-11-29.json, index 0, into a scratch path. Its SHA-256 must equal the pinned parts/results_0.json hash (c1fd4bcc…).
  2. The wrapper's base values at the shared sigmas must equal those bit for bit.
- Who runs it: the owner, or a fresh session given only this rule. Stage 3 reads no map and makes no draw, so blindness is structural. Per-line outputs go to files and are not viewed, as in 2026-11-29.
- Records: a README with commands, the commit, and the Python and numpy versions; a SHA256SUMS file; the owner's commit.
- How a third party verifies the predictions came first:
  1. They are deterministic. Anyone re-running from the commit gets the same SHA256SUMS. This proves they are a function of committed code and settings only.
  2. The beacon pulse is signed and timestamped after that commit, so the draw was unknowable when the predictions were made.
  3. The frozen preregistration pins the predictions, comparator, N1 and population hashes. The run_order check refuses a launch whose pins differ.
  4. Optional: an external timestamp (OSF registration or OpenTimestamps) of SHA256SUMS. This leaves the machine, so it is the owner's action.

**(d) Q1. No-fold enters the rule under a resolution rule fixed now.**
- After k is fixed by the four-comparator ladder, the joint gate runs once more at that k with the rule {gain_x0.75, gain_x1.25, N1, N2, no_fold}. The no-fold-true world uses the pure E5 no-fold curve.
- No-fold enters the rule only if two conditions hold under every model in M:
  - power with the theory true is at least 0.80 with no-fold in the rule;
  - severity is at least 0.80 with the no-fold curve true.
- Otherwise no-fold stays reported. The draft's sentence "cannot tell the folded-variance correction from its absence" is kept.
- k never grows to accommodate no-fold.
- Why the rule applies to no-fold only: no-fold is a sub-component of the closure. A comparator the test cannot resolve fails a true theory by construction, which C1 excludes. N1 and N2 are the core alternatives and are never dropped for being hard to beat.

**(e) Q7. Base map and noise models.**
- Design-time planning rerun, now: the base map is runs/phase/phase_20261128_225704_2057779.json. It is dev tier, at the base setting, on 7 sigmas to 0.8 with 40 episodes, and was pinned by test 2 (SHA-256 e21a49c7… in the 2026-11-29 README).
  - The script reads it and prints only probabilities and counts.
  - It is outside this arena's read list, so the owner confirms that a script may open it.
  - It is never runs/phase/phase_20261126_*.
- Freeze-time deciding gate: the new E5-grid dev base map, after its run-1 bitwise reproduction. N0, N1 and N2 use the same map.
- M, the gate's noise models, is fixed now (proposed parameters):
  1. empirical residual resampling from the E5 map: whole episodes resampled jointly across cells, which keeps the full cross-cell correlation and the non-Gaussian shape, as claim_a_power.py did for test 2;
  2. Gaussian at the E5 map's spreads with the measured rho;
  3. the same with rho doubled, capped at 1;
  4. model 1 with every spread × 1.5, standing in for unmeasured kappa-dependence of spreads at new settings;
  5. and 6. the 1128 map's residuals, held and linearly extrapolated above 0.8.
- The gate must pass under all six models. Deciding gate: 1 000 data sets. Planning gate: 400 data sets.

**(f) Planning simulation, run before the beacon.**
- Over 200 random permutations drawn from a fixed planning seed of 0 (proposed), report:
  - the distribution of the smallest passing k;
  - the no-fold rule's outcome;
  - per-comparator binding shares.
- The owner sets K_max from this distribution and the budget. My recommendation: the smallest K_max for which the ladder succeeds in at least 0.9 of the planning permutations, capped by the budget.
- This is ordinary power analysis. It cannot steer which settings are drawn, because the real permutation comes later from the beacon.

**(g) Q2. Sigma above 0.8 is measured as a censoring device only.** The scope decision is the owner's; this is a recommendation.
- The grid stays the full E5 grid to 1.6.
- Population (E3): lines that the theory and every rule predictor place strictly inside (0.025, 0.8).
- Two-stage placement, applied identically to measured and predicted curves:
  - a curve positive at 0.8 is placed by the last-crossing rule on the grid truncated at 0.8;
  - only a curve that is not positive at 0.8 uses 1.131 and 1.6, and is censored at 1.6.
- Reason: score_phase_predictions.crossing places "the last change into beyond". A noise-driven or reflection-driven flip at 1.131 or 1.6 would otherwise move a line that crossed at 0.3 to the upper bound. That would hand the win to whichever predictor guessed highest.
- stage3.md (section 6b) already says the closure "at sigma 0.8 is used only for the sign of C(0.8)". The claim should not lean on the closure above 0.8.
- Code: a placement function in claim_a_acc_score.py and claim_a_power.placements, with tests. The pinned scorers are not edited.

**(h) Q4. A-acc is its own family at one-sided 0.025, intersection-union, no split.** Recommendation.
- The intersection-union rule needs no split ([author] 1982).
- Claim A's family is closed. As run it is reported at 0.0375 (R-13) against a frozen 0.025. R-43 records a wording inconsistency, "Bonferroni 0.0125 + 0.0125" against "0.0375 as run", which the owner resolves. No alpha is left in that family to spend.
- The draft also reports, descriptively, the smallest one-sided level at which the rule would pass: max over c of the bootstrap share of D_c ≥ 0. A reader who counts A-acc as a third test on the same closure can apply their own bar.

**(i) Severity read-outs, reported and not gated.**
- An operating-characteristic curve: pass probability against true gain s in {0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.2} (proposed).
- Near-truth worlds: the theory crossing shifted per line by iid N(0, tau²) in log sigma, tau in {0.05, 0.1, 0.2} (proposed).
- The known-effect calibration rerun under every model in M. If size P against Q exceeds 0.025 by more than two Monte Carlo standard errors under any model, work stops for the owner (R-19).
- Optional owner item (adding a comparator is the owner's): N3, a fitted kappa-aware regression from design E2. It would be fitted only on dev maps at spent settings, in a session that decides nothing, and would start as reported only.

## 2. Criterion by criterion

- **C1, severity.**
  - Gated crude alternatives grow from two worlds to four: the two gains plus N1-true and N2-true. No-fold joins if it can be resolved.
  - The operating-characteristic curve states the size of gain error the test catches, rather than leaving severity at the uninformative 1.0000 the draft reports at every setting.
  - No tie fails a true theory by construction, because of the no-fold resolution rule.
- **C2, robust power.**
  - Power must hold under six noise models: empirical residuals, Gaussian with rho and with 2·rho, spreads × 1.5, and a second base map.
  - The models cover the base map, spreads beyond measured sigma (none to extrapolate on the E5 map; × 1.5 for new settings) and cross-cell correlation.
  - The near-truth worlds report power when the closure is not exact.
- **C3, no selection for disagreement.**
  - The per-setting gate selected the low-rate corner, per the draft's list. A prefix has a random composition; only its size k depends on predictions.
  - Scope sentence: "the lines predicted interior in (0.025, 0.8) by every rule predictor, at the first k settings of a publicly seeded random permutation of the 14 unspent settings of the committed lattice (horizon 40, delays {0, 1, 2, 4, 8}, lams {0, 0.5, 0.8, 0.95}); k fixed from predictions and simulation by the preregistered ladder."
  - The E3 exclusion removes lines where a comparator sits at a bound. That removes some disagreement lines, which works against the closure, and is disclosed.
- **C4, blindness and audit.** (c) gives the deterministic hash chain, the beacon ordering and the launch-time pin check. No deciding session opens runs/claim_a/: the lattice re-permutation reuses the pinned unspent list, and gate scripts print only probabilities.
- **C5, outcome independence.**
  - Every rule here is fixed before the E5 predictions, the planning run, the beacon and any held-out value.
  - The draft discloses: the seed-20261205 per-setting outcomes, test 2's exploratory scores, and that this arena knew both.
- **C6, licensing.**
  - Pass: the draft's sentence, with three changes. It says "k settings drawn by a public random permutation". It bounds sigma at 0.8. It adds "in simulation the test passes a closure with true gain error s with probability OC(s)", so a pass bounds the gain error and does not claim it is zero.
  - The failure sentences are as drafted, plus a "not testable at the stated power for any k ≤ K_max" sentence that says nothing about the closure.
  - Nothing is licensed about sigma > 0.8, realistic sigma, other horizons or other class sizes.
- **C7, positioning.** See section 5. A-acc adds a blind, preregistered quantitative placement of the process-noise crossing between a once-made open-loop plan and a myopic feedback rule under a delayed-occupancy kernel. It is scored on randomly drawn unseen settings against the closure's own perturbed variants and kappa-aware nulls.
  - N1 is the small-noise form of the classical literature, so the most obvious published reduced theory is already inside the rule as a null.
  - Novelty wording is the owner's. Inbox items are unpromoted.
- **C8, cost.** All figures are estimates from the design file, not measurements.
  - About 4.7 node-hours per E5 setting at 200 episodes: k = 4 gives about 19, k = 6 about 28, k = 8 about 38, by arithmetic on that estimate.
  - Plus about 0.9 for the E5 base map, about 0.9 for its rerun, and about 4 node-minutes per sigma = 0 column.
  - Stage 3 on E5 runs 26 closure evaluations per line instead of 12. Mac time is not measured; at a guess, tens of minutes.
  - The gate with six models, extra worlds and 1 000 data sets takes Mac hours, not measured.
  - Doable now with no held-out value: the wrapper and tests, the placement code, the power-script modes, the lattice re-permutation mode, the E5 stage-3 run once the owner commits the wrapper, and the planning simulation on the 1128 map once the owner allows that read.
- **C9, authority.** Owner-reserved and recommended only: sigma > 0.8 scope; the seed mechanism and T; the alpha family; K_max and budget; the episode range; the platform; the third-attempt bar (R-44); N3; script access to the 1128 map; the external timestamp; freezing. Every commit is the owner's.

## 3. The strongest objection to this proposal

**The objection.** The ladder still makes the test's size k depend on predicted closure–comparator separation. If the random prefix holds settings where, in the closure's own world, the closure barely separates from N1 or N2, the paired median is pulled toward 0. Then either k grows, raising cost, or no k ≤ K_max passes and A-acc never runs. The honest design may simply be unaffordable.

There is a related point. Any power gate conditions on predicted disagreement somewhere. C3 ("not chosen for disagreement") and C2 (power ≥ 0.80) pull against each other, and only cost reconciles them.

**Not fatal.** Selection acts on size, not composition. Severity is checked at the same k. "Not testable at the stated power" is a legitimate, reportable outcome. The planning simulation tells the owner in advance how likely that is, before anything is committed to the beacon.

**Secondary objection.** The two-stage placement is a new scoring rule written after design-time results were seen, though no outcome was seen. It is fixed before E5 predictions exist and applies identically to every predictor. A reviewer may still ask for the standard last-crossing scores; they can be reported descriptively.

## 4. What would show this proposal wrong

- **Planning distribution of k.** If the ladder rarely succeeds within an affordable K_max, joint prefix gating is infeasible. The owner then chooses between more episodes, a smaller lattice scope, or no test.
- **Per-comparator binding shares.** If N1 binds everywhere, the closure and the small-noise quadratic law may be structurally close. The test would then be about N1 alone, which is worth knowing before spending node-hours.
- **Gate flips across M at the chosen k.** If pass or fail changes between noise models, robustness is fragile, and requiring every model may be too strict or the models too far apart.
- **No-fold on the pure E5 curves.** If its median |log ratio| to the theory is now comparable to the gain variants' (the draft quotes 0.02 to 0.04 for no-fold against 0.09 to 0.36 for the gains on the old table), the resolution rule matters. If it stays near 0, the rule simply confirms the draft.
- **Two-stage against standard placement** in the design world. If they never differ on population lines, (g) is unnecessary complexity.
- **Calibration under residual resampling.** If size inflates, the percentile bootstrap is anti-conservative and a studentized or BCa interval is needed before freezing.
- **The OC curve.** If the pass probability is high at s = 0.85 or 1.15, the pass sentence must say the gain is identified only to that width.

## 5. Prior work

**Design devices:**
- Intersection-union tests: level α holds without splitting when each component test is at level α ([author] 1973; [author] 1982, Technometrics 24(4):295-300).
- Verifiable random selection by a public beacon committed in advance: NIST Interoperable Randomness Beacons. Its documented procedure is to publish the deterministic operation first, then use a future pulse. The reference document, NIST IR 8213, is still a draft.
- A paired per-line loss differential against a simple null (Diebold-Mariano type), and fitted model-free predictors beating correct mechanistic ones (PNAS 2013). Both come via inbox/2026-11-29 and inbox/2026-11-30, unpromoted.

**C7, the closest work on when open-loop stops beating feedback:**
- [authors], "Performance Gaps Between Open-Loop, Certainty-Equivalent, and Optimal Control Under Action-Dependent Observations", arXiv 2610.33412 (October 2026).
  - Linear-quadratic dynamics with bilinear observations, and three regimes in an information-strength parameter q: no policy beats open-loop by more than O(1) at small q; certainty-equivalent control gains Ω(T) over open-loop at large q.
  - The threshold is in q, not in process noise or delay. The abstract shows no empirical test against a null.
  - It is the closest theory of regimes. Promoting it is the owner's call.
- [author], Dynamic Programming and Optimal Control, Prop. 6.2.1: open-loop-feedback control is never worse than the optimal open-loop policy. A-acc's greedy is myopic feedback, not open-loop-feedback control, so a crossing is not implied by that bound.
- [authors] 1974, IEEE TAC 19(5):494-500, on dual effect and certainty equivalence, corrected by [authors], IEEE TAC 68(2), 2023.
- arXiv 2004.01041: replanning is O(ε⁴)-optimal at small noise. arXiv 1909.08585: open-loop plus linear feedback is near-optimal to second order.
- [author] 2005 (PRL 95, 200201; physics/0505066): a critical noise of the optimal controller.
- [author] 1971 (SIAM J. Control 9): small-noise expansions, the source of N1's quadratic form.
- PLoS Comput Biol 2025 (PMC12478939): an empirical crossing in observation delay, not process noise.
- [authors], PNAS 2024: RL drug cycling robust to measurement noise, with no crossing predicted.

**Check that would show A-acc's addition false:** a published reduced theory that predicts the process-noise crossing between an open-loop plan and myopic or certainty-equivalent feedback, scored against a null on held-out settings. Specific checks:
- whether arXiv 2610.33412's full text maps q onto process noise and tests the prediction empirically (not checked; only the abstract was read);
- whether SIAM J. Control 9 (1971) or SIAM J. Control 12 (0312030) give the open-loop/feedback gap order. N1 already tests that form empirically.

The coverage of this search is partial and found no PRE-EMPTS hit.

## Q1–Q7, answered explicitly
- **Q1.** No-fold is put back under a resolution rule ((d)), using pure E5 no-fold curves. It enters only if, at the k fixed without it, both power with it in the rule and severity with no-fold true reach 0.80 under every model in M. The rule is fixed now.
- **Q2.** Keep 1.131 and 1.6 only as a censoring device: population bound (0.025, 0.8) and two-stage placement ((g)). Recommend to the owner that sigma > 0.8 not enter the instance family.
- **Q3.** Replace the mechanism: a NIST beacon pulse at a committed future time T, after the predictions commit, re-permuting the pinned unspent list without opening runs/claim_a/.
- **Q4.** Its own family at one-sided 0.025, intersection-union, no split. Report the smallest passing level descriptively. Owner to settle the R-43 wording.
- **Q5.** A hash-verified import wrapper with a bitwise base reproduction, run on all 14 unspent settings plus the base, recorded in README and SHA256SUMS and committed by the owner. Verification is by deterministic recomputation, the beacon ordering, the launch-time pin check and an optional external timestamp.
- **Q6.** Yes, the per-setting gate re-introduces selection; the passing set is the low-rate corner. Replace it with a joint gate on the first k settings of the permutation, with k the smallest in [4, K_max] that passes. Same episodes, bars not lowered, severity worlds extended.
- **Q7.** Planning rerun now on the 1128 dev map (the script reads it; the owner confirms access). Deciding gate on the E5 dev base map. The gate must pass under all six models of M.

**On the criteria:** they are not contradictory. C2 and C3 are in tension, and only cost (C8) resolves it. Parts of Q1, Q6 and Q7 are empirical; the criteria file says so, and the rules above are how those computations will be read.

Sources:
- [arXiv 2610.33412, Performance Gaps Between Open-Loop, Certainty-Equivalent, and Optimal Control](https://arxiv.org/abs/2610.33412)
- [arXiv 2004.01041](https://arxiv.org/pdf/2004.01041)
- [OLFC bound, lecture notes citing the DP textbook's Prop. 6.2.1] (URL on a personal page omitted)
- [IEEE TAC 1974 record, dual effect and certainty equivalence](https://scilit.com/publications/1be88491b6b466a1d95b5d101bd17199)
- [Dual effect revisited, IEEE TAC 2023] (URL on a personal page omitted)
- [PNAS 2024, RL drug cycling](https://pmc.ncbi.nlm.nih.gov/articles/PMC11032439)
- [NIST Interoperable Randomness Beacons](https://csrc.nist.gov/projects/interoperable-randomness-beacons)
- [Technometrics 1982 record, intersection-union tests](https://scilit.com/publications/d4301c6161f128a1c2f1609c25490645)
- [Delay-to-timescale ratio for delayed measurements, arXiv 2509.09269](https://arxiv.org/pdf/2509.09269)
