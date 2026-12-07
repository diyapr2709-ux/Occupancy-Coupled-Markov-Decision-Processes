<!-- Filed verbatim from the proposer's report. The only change: personal names in citations and link texts are replaced by [author] or [authors], and one URL on a personal page is omitted (repository rule: no names of people). -->

# Proposal: what to change in A-acc before it is frozen

## The main finding

The per-setting gate already used up the random draw. The draft (power_gate block) lists four settings that passed among the 14 unspent ones: (0.05, 0.0125), (0.05, 0.025), (0.05, 0.05) and (0.1, 0.0125). Their kappa + delta sums are 0.0625, 0.075, 0.1 and 0.1125. Those are exactly the four smallest sums on the lattice. The next smallest setting, (0.05, 0.1), has the highest power among the failures (hold 0.5275).

Exactly four settings passed and the draw takes four. So any permutation seed would have drawn the same four, and seed 20261205 had no effect on the draw.

That makes the draft's inference_scope sentence wrong as written. It says the seeded draw "drops 'chosen for theory-null disagreement'". It does not drop it: the gate picked the slow-relaxation corner, which is where the closure's crossings are best resolved under the noise model of the 2026-11-26 map.

Most of what follows comes from that observation.

---

## 1. The recommended option

Each item is concrete enough to implement. Items marked **[OWNER]** are recommendations only.

### Q6. The gate: drop the per-setting skip and use a joint gate on a random prefix whose size is fixed before the seed exists

1. Replace "the first four settings that pass the gate on their own" with "the first k settings of a random permutation, with no skipping".
2. Fix k, and the episode count n, before any seed exists. Use a permutation-averaged joint gate:
   - n ∈ {200, 400}; k rises from 4 to 14.
   - For each (k, n), simulate the joint gate (all bars below, under every noise model of the Q7 envelope) on S = 20 random k-subsets. The subsets come from a fixed sampler stream, seed 1, which is not the draw seed.
   - Use 200 data sets and 1 000 inner resamples per subset.
   - Choose the cheapest (k, n), measured as k × n, for which at least 0.9 of the subsets pass. On a tie, take the larger k.
   - These constants are design choices made now. They are not results.
3. Draw the prefix with the Q3 seed, then rerun the freeze-time gate (Q7) on that prefix.
   - If it fails, extend the prefix by the next setting in permutation order. Never skip and never shrink.
   - Stop at k_max, the owner's cost cap **[OWNER]**.
   - If no prefix up to k_max passes, A-acc is not launched. That is reported as a design result: "at the affordable budget the test cannot reach 0.80 power under the noise envelope".
4. If k reaches 14, the draw becomes a census of the unspent lattice: no seed is needed and nothing is selected.
5. Add instrumentation to experiments/claim_a_acc_power.py:
   - Record each comparator's beat share per world, not only the rule's pass share. The binding comparator in the 2026-12-06 failures is unknown from the file.
   - Record N1's median |log ratio| to the theory, taken over data sets. N1 is placed per data set, so distance_to_theory leaves it out today.
6. Fix the world-consistency of the nulls. In each simulated world, N1 and N2 should come from a simulated base map: that world's base-setting curve, from stage 3's base row (index 0), plus noise. Today they come from the measured dev map's crossings, which mixes the closure's world at the new settings with the measured world at the base.
7. Add severity worlds and an operating-characteristic (OC) curve:
   - N2-true and N1-true worlds, built the same way as the no-fold world: shift the theory's curve in log sigma to the null's placement. Severity ≥ 0.80 is required there too. As built, severity against "the closure adds nothing over N1/N2" is never simulated.
   - A preregistered OC curve: the theory's pass share when the truth is gain × s, for s ∈ {0.75, 0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25}. This is descriptive, not a bar. It states what "identified to within 25%" means for this test.

### Q3. The permutation seed: replace the mechanism and the seed, and don't rerun the lattice script

1. New script experiments/claim_a_acc_draw.py.
   - It reads only `unspent_ascending` from the committed runs/claim_a_acc_design/lattice_seed20261205.json.
   - It permutes those settings with `numpy.random.default_rng(seed)`.
   - It must not re-derive the spent set. experiments/claim_a_acc_lattice.py opens files under runs/claim_a/, which a deciding session may not do.
2. **[OWNER]** The seed comes from a public randomness beacon, the NIST Randomness Beacon or drand:
   - the pulse or round is named in a committed file before it is published, and after k and n are committed;
   - seed = int(first 16 hex characters of the pulse output, 16).
   - Fallback without network: the SHA-256 over the concatenated bytes of the deterministic E5 stage-3 prediction files (not the README), which committed code fixes and nobody can steer after the commit.
3. Disclose in the draft:
   - the 2026-12-06 per-setting outcomes under seed 20261205;
   - the kappa + delta observation above;
   - that seed 20261205 is retired.

### Q1. No-fold: put it back under a rule fixed now

1. Code fact: on the 7-sigma table, the no-fold "variant" is a hybrid. stage3_compute.py computes the unfolded closure only at NOFOLD = (0.2, 0.4, 0.8), and stage3_predict.contrast falls back to the folded F_greedy at 0.025, 0.05 and 0.1.
   - On the E5 grid, compute no-fold with `fold=False` at every positive sigma.
   - The same code shows that fold_ratio departs from 1 only as t = sigma·sqrt(m(1−m)) / min(m, 1−m) grows. The folding correction therefore bites mainly at large sigma, which links Q1 to Q2.
2. The rule: once the prefix is fixed, run the freeze-time gate twice.
   - R4 = {gain_x0.75, gain_x1.25, N1, N2}.
   - R5 = R4 + no_fold, using the real E5 no-fold curve (not a shifted theory curve), with a no-fold-true world added to the severity worlds.
   - No-fold enters the primary rule if and only if R5 meets power ≥ 0.80 (theory true) and severity ≥ 0.80 (no-fold true) under every noise model of the freeze envelope.
   - Otherwise it stays reported, and the drafted "cannot tell the folded-variance correction from its absence" sentence stands.
3. Constraints on that rule:
   - The population is defined by the theory plus R4 in both cases, so the inclusion decision cannot move the population.
   - The prefix is never extended for no-fold's sake.
   - The decision is recorded before freezing and is not revisited.
   - **[OWNER]** Optionally choose (k, n) under R5 instead of R4, buying the power to resolve no-fold.
4. A non-inferiority margin against no-fold is rejected: any margin would be chosen after the design-time numbers were seen.

### Q2. Sigma above 0.8 [OWNER, scope]

Keep 1.131 and 1.6 measured and in the primary population, which stays interior to (0.025, 1.6), under three conditions fixed now:

1. The owner records the scope decision before the E5 stage-3 predictions are computed, so no population choice can be informed by where the predictions fall.
2. The freeze-time gate uses measured spreads through 1.6, from the E5 base map, and never extrapolated ones. The 2026-12-06 world extrapolated C linearly in log sigma beyond 0.8, which ignores the folded saturation that stage 3 models.
3. The pass sentence states how many population lines the theory places above 0.8. A ≤ 0.8 versus > 0.8 split is reported descriptively.

If the owner rules sigma > 0.8 outside the family, use it only for censoring:

- still measure to 1.6;
- the population becomes the lines every rule predictor places inside (0.025, 0.8);
- measured crossings are still placed on the full grid, so the 0.8 cap never scores a free hit.

Dropping 1.131 and 1.6 outright is rejected: it brings back the cap weakness the review named.

Recrossing guard: the pinned crossing rule keys on the last sign. A line that recrosses above 0.8 would be read as "above". Report the number of measured lines with more than one sign change; the scorer is not edited.

### Q4. The alpha family [OWNER]

1. A-acc is its own family at one-sided 0.025, intersection-union, with no split. It tests a different hypothesis from Claim A, and Claim A's family already exceeded its nominal 0.025 as run (0.0375, per the draft).
2. No sentence joins Claim A and A-acc. A joint sentence would need its own account.
3. Before the draft quotes Claim A's spending, reconcile the R-43 inconsistency ("Bonferroni 0.0125 + 0.0125" against "0.0375 as run"). I did not open the arena file that holds it.
4. Rule fixed now: if the freeze-time calibration shows size above nominal, with its exact 95% lower bound above 0.025 under any noise model, the rule's percentile moves to 98.75.
   - Today's figures, from the draft: P against Q 0.0275, exact 95% [0.0138, 0.0487]; 0.0300, exact 95% [0.0156, 0.0518]. That is within Monte Carlo error.
   - Run the freeze-time calibration with 2 000 data sets so the size estimate can actually detect such an excess.

### Q5. Extending stage 3 to the E5 grid while staying blind

1. New directory predictions/claim-a-acc-<date>/ with two wrappers.
   - stage3e5_compute.py:
     - asserts the SHA-256 of predictions/claim-a-2026-11-28/stage3/stage3_compute.py equals b977fb33… (as pinned in predictions/claim-a-2026-11-29/README.md);
     - loads it with importlib and reuses starts, greedy_det, plan, greedy_closure and check_closure_quadratic unchanged;
     - copies only the `__main__` loop, with SIG and NOFOLD set to the 13 positive E5 sigmas.
   - stage3e5_predict.py:
     - asserts the hash of stage3_predict.py (09163207…) and imports `crossing` and `contrast` from it;
     - must **not** import `place`, whose module constants clamp at 0.8;
     - writes theory, gain ×0.6/×0.75/×1.25/×1.5 and no-fold prediction files in score_phase_predictions format, plus a stage3e5_table.json holding every variant's full C(sigma) curve. The gate needs real curves.
   - Settings file: the 14 settings in `unspent_ascending` order plus the base at index 0. That makes the prediction files independent of any seed.
2. Blind regression test. The wrapper, run on the old 9-point SIG at the base setting, must reproduce parts/results_0.json byte for byte. The test compares SHA-256 against SHA256SUMS (c1fd4bcc…) and prints only pass or fail.
3. Who runs what, in order:
   1. An agent writes the code and tests.
   2. The owner commits them (commit 1).
   3. An operator session that takes no A-acc decision runs the commands with `python -I`. Output goes straight to files and is not viewed. It writes a README (commands, commit 1's hash, Python and numpy versions, UTC start and end times) and a SHA256SUMS.
   4. The owner commits the outputs (commit 2).
   5. The preregistration pins SHA256SUMS' hash.
4. How a third party verifies it later:
   - Stage 3 makes no random draw, so recomputing from commit 1 must reproduce commit 2's bytes.
   - Commit 2 comes before the preregistration commit, which comes before the approvals file, which comes before the test launch records' timestamps.
   - The episode range is new.
   - **[OWNER]** Get an external timestamp of commit 2's hash (OpenTimestamps, a push to a remote, or a sent hash), because local git dates can be forged. This leaves the machine.

### Q7. Noise model and base map

**Design-time rerun now:**

- Use runs/phase/phase_20261128_225704_2057779.json: dev tier, base setting, 7 sigmas to 0.8, 40 episodes, pinned by test 2 with SHA-256 e21a49c7….
- Run it on the committed E5 stage-3 curves, never on the interpolated 7-sigma ones.
- Only scripts open the map, and they print shares, counts and hashes.
- The 2026-11-26 map is used by no session from now on.

**Freeze-time gate:**

- Use the E5-grid dev base map at (0.1, 0.05, 40).
- **[OWNER]** Run it at 200 dev episodes rather than 40, and the σ = 0 columns at 200 as well. N1 and N2 inherit the base map's noise, and the strongest honest null should not be handicapped by a 40-episode crossing.

**Robustness envelope.** Every bar must hold under all of these:

1. A Gaussian two-factor model: a common per-episode factor plus a within-line factor, both estimated from the pinned map. Beyond its largest sigma, spreads are held or extrapolated linearly; at freeze there is no extrapolation.
2. An empirical-residual model: whole-episode residual vectors resampled from the pinned map, interpolated in log sigma to half-octave points at design time. It keeps the map's full correlation and its tails.
3. Model 1 with every spread multiplied by 1.25, a stress factor chosen now as a design choice. It covers spreads at new settings differing from the base.
4. rho at twice its estimate.

Power is reported as a function of the spread multiplier {1, 1.25, 1.5}; the bar applies at 1.25.

**No dev map at a drawn setting beyond the σ = 0 column.** A dev crossing at a drawn setting is a noisy copy of the held-out outcome.

### Revised run order

1. **Owner:** decide Q2, Q4, k_max, the beacon, the episode range and the platform.
2. **Mac:** write the code and tests.
3. **Owner:** commit the code.
4. **Operator:** run E5 stage 3.
5. **Owner:** commit its outputs.
6. **Mac:** compute (k, n) on the 2026-11-28 map; commit k and n and the beacon round.
7. **Beacon:** gives the seed and the prefix.
8. **Dev (owner submits):** the E5 base map at 200 episodes, its run-1 rerun, and the σ = 0 columns at the prefix.
9. **Mac:**
   - compute N1 and N2;
   - run the freeze gate with prefix extension;
   - apply the no-fold rule;
   - compute and pin the population hash;
   - run the calibration.
10. **Owner:** freeze and create the approvals files.
11. **Test.**
12. **Score;** run-auditor and adversarial-reviewer before any sentence is written.

---

## 2. Criterion by criterion

- **C1 Severity.** Stronger than the draft in five ways:
  - simulated severity against N1-true and N2-true worlds, which the draft never simulates;
  - no-fold enters whenever it can be resolved, and a tie by construction can never fail a true theory;
  - nulls built on a 200-episode base map;
  - fast-relaxation settings, where the closure is more likely to be wrong, can be drawn;
  - an OC curve showing the smallest gain error the test can fail.

  The draft's severity bar against ×0.75 and ×1.25 is 1.0000 at every setting, so it never binds. The new worlds give the severity check something to do.
- **C2 Robust power.** The bars hold across four noise models (two of them non-Gaussian or structural), measured spreads through 1.6 at freeze, world-consistent nulls, and an averaged-over-draws joint power. Power is no longer computed only under the closure's own curves with one noise model.
- **C3 No selection for disagreement.** k is fixed before the seed. The prefix is a simple random sample, and a census if k reaches 14. Extension only adds settings in permutation order. The scope sentence becomes: "population lines at k settings drawn uniformly without replacement from the 14 unspent settings of the committed lattice", plus any extension that happened.
- **C4 Blindness and audit trail.**
  - The hash-checked import of the committed equations, plus deterministic recompute.
  - A two-commit chain ordered before the preregistration, the approvals file and the launch records.
  - An external timestamp.
  - The operator does not view outputs, and no deciding session reads the 2026-11-26 map or runs/claim_a/.
- **C5 Outcome independence and disclosure.**
  - Every rule (Q1, the scope timing, k and n, the size fallback, the extension) is fixed now, before the computation it governs.
  - Disclosed: the 2026-12-06 outcomes, the kappa + delta observation, and test 2's post hoc exploratory scores.
- **C6 Honest licensing.**
  - The scope sentence is corrected.
  - The OC curve quantifies what a pass means.
  - A new outcome, "not launched: power unreachable at budget", is a reported design result.
  - A no-fold loss licenses only "the folded correction did not improve placement at these settings".
- **C7 Prior work.** See section 5.
- **C8 Cost.** All figures below are estimates: the design's planning numbers, assumed linear in episodes, not measured.
  - Test: about 4.7 node-hours per setting at n = 200, so about 19 at k = 4, 38 at k = 8 and 66 for the census.
  - E5 base map at 200 episodes: about 4.5 node-hours, plus about 0.9 for the run-1 rerun.
  - σ = 0 columns: about 0.4 node-hours per setting at 200 episodes.
  - Mac time for stage 3 and the (k, n) search: not measured.
  - Possible now without any held-out value or test seed: all code and tests, E5 stage 3 once committed, and the (k, n) computation.
- **C9 Authority.** Scope, alpha family, comparator rule, seed or beacon, k_max, episodes, base-map size, platform, commits and the freeze are all flagged **[OWNER]** or left to the owner.

### Tension in the criteria

C2 together with C3 can conflict with C8. If honest random draws need large k to reach robust power, cost explodes. The criteria are not contradictory in principle. My rule settles the conflict by allowing a declared no-launch, never by relaxing C3.

---

## 3. Strongest objection to this proposal

The pooled median D may still be carried by the slow-relaxation lines. In that case randomisation mostly adds cost (perhaps 2 to 3 times) and settings that contribute ties, while the verdict is the same as the per-setting draw would give.

It is not fatal, for two reasons:

- Fast-setting lines can make the closure fail when it is wrong there. That is real added severity.
- The scope sentence becomes true.

Per-setting D and the two-level bootstrap stay descriptive.

The cost risk, and the possibility that A-acc is never launched, are real, and the owner should weigh them.

---

## 4. What would show me wrong

1. The per-comparator beat shares, with per-setting power recomputed under the 2026-11-28 map and the measured E5 spreads, and the 2026-11-26 file left out.
   - If fast settings reach power 0.80, the kappa + delta pattern was an artifact of extrapolated noise, and the selection worry shrinks.
   - If they stay near 0 under every model, k gets large.
2. The permutation-averaged k. Above about 8, the cost case weakens.
3. Gaussian against empirical-residual power differing by more than 0.1. That would show the noise model matters as much as I claim.
4. No-fold separation on the E5 grid. Whether R5 passes decides Q1 empirically.
5. Recrossing counts in the E5 base map.
6. World-consistent nulls changing per-setting power materially.

---

## 5. Prior work (C7)

The inbox entries are unpromoted, so none of this can be cited in the draft.

- **Closest empirical result.** PLoS Comput Biol 2025 (PMC12478939, inbox 2026-11-29): predefined cyclic schedules beat MPC feedback beyond a delay threshold. That is observation delay, not process noise, with no reduced theory and no null.
- **Closest theory.**
  - [author], PRL 2005 (inbox 2026-11-30): a critical noise level for qualitative change in the optimal controller.
  - [authors], arXiv 2610.33412 (submitted 24 Oct 2026, read from the abstract page only and not in the inbox). It finds regimes in an information-strength parameter where open-loop, certainty-equivalent and optimal-control gaps change order (O(1) against Ω(T)). These are asymptotic regimes, not a located crossing scored against nulls. It should be filed by lit-scout as RELATED.
- **Certainty equivalence and the dual effect.** IEEE TAC 1974, corrected in 2023.
- **Small-noise expansions.** SIAM J. Control 9 (1971) and SIAM J. Control 12 on small-noise open-loop control; N1's quadratic form comes from these.
- **Replanning near-optimality.** arXiv 2004.01041.
- **Plan-once against re-solving.** arXiv 1802.06192 (2020): static loss of order sqrt(horizon) against bounded loss for re-solving.
- **Value of adaptivity.** The 1982 value of the stochastic solution; its 2007 multistage extension.

**What A-acc would add:** a blind, preregistered, quantitative location of the noise level at which a fixed plan stops beating a myopic feedback rule, under a delayed, exponentially weighted occupancy kernel. It is scored per line against its own perturbed variants and kappa-aware nulls on randomly drawn, unseen settings.

**What would show that addition false:**

- a published reduced theory (moment closure, small-noise expansion or an LQ regime analysis) that locates such a crossing and scores it against a null; or
- full texts of 2610.33412, SIAM J. Control 9 (1971) or SIAM J. Control 12 that give an explicit, tested open-loop/feedback crossing.

None was found here, and the search was partial. Any novelty sentence is the owner's.

---

## Files

Already in the repository:
- pending/2026-12-05-claim-a-acc-prereg-draft.yaml
- decisions/2026-12-05-claim-a-acc.md
- experiments/claim_a_acc_power.py
- experiments/claim_a_acc_lattice.py
- experiments/claim_a_acc_score.py
- predictions/claim-a-2026-11-28/stage3/stage3_compute.py
- predictions/claim-a-2026-11-28/stage3/stage3_predict.py
- predictions/claim-a-2026-11-29/README.md
- predictions/claim-a-2026-11-29/SHA256SUMS
- runs/claim_a_acc_design/lattice_seed20261205.json

Proposed new files (not written):
- experiments/claim_a_acc_draw.py
- predictions/claim-a-acc-<date>/

Not opened: anything under runs/claim_a/, runs/phase/, or the per-line prediction outputs.

Sources:
- [PMC12478939](https://pmc.ncbi.nlm.nih.gov/articles/PMC12478939/)
- [arXiv 2610.33412](https://arxiv.org/abs/2610.33412)
- [IEEE TAC 1974 record, dual effect and certainty equivalence](https://scilit.com/publications/1be88491b6b466a1d95b5d101bd17199)
- [The 2023 correction to the 1974 dual-effect result] (URL on a personal page omitted)
- [SIAM J. Control 9 (1971) record](https://scilit.com/publications/48bb82a46f33b16d7981d29cbe0fd7b6)
- [Small Noise Open Loop Control, SIAM J. Control 12](https://epubs.siam.org/doi/10.1137/0312030)
- [arXiv 2004.01041](https://arxiv.org/abs/2004.01041v9)
- [arXiv 1802.06192, plan-once against re-solving](https://arxiv.org/abs/1802.06192v3)
- [The 1982 value of the stochastic solution](https://deepblue.lib.umich.edu/handle/2027.42/47912?show=full)
- [The 2007 multistage extension](https://ekoizpen-zientifikoa.ehu.eus/documentos/5eccf66529995207b7dbc4ce)
- [Path integrals and symmetry breaking, 2005](https://arxiv.org/abs/physics/0505066)
