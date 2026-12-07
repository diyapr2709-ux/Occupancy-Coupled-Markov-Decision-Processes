<!-- Filed verbatim from the proposer's report. The only change: personal names in citations and link texts are replaced by [author] or [authors], and two URLs on personal pages are omitted (repository rule: no names of people). -->

# A-acc before freeze: one proposal from the arena (Q1-Q7, C1-C9)

Files read: `CLAUDE.md`, `arena/2026-12-07-claim-a-next-criteria.md`, `decisions/2026-12-05-claim-a-acc.md`, `pending/2026-12-05-claim-a-acc-prereg-draft.yaml`, `pending/2026-11-30-claim-a-next-test-design.md`, the tracker items R-13, R-19, R-43 and R-44, `predictions/claim-a-2026-11-28/stage3/stage3_compute.py`, `stage3_predict.py` (grep only) and `stage3.md`, `predictions/claim-a-2026-11-29/README.md` and `SHA256SUMS`, `experiments/claim_a_acc_power.py`, `claim_a_acc_lattice.py` and `claim_a_acc_grid.py` (grep only), the key names of `runs/claim_a_acc_design/power_20261206T233411Z.json`, grep lines from `preregistrations/*claim-a*`, and both inbox files.

I opened nothing under `runs/claim_a/` or `runs/phase/`, and no per-line prediction output. Every number below is quoted from those files unless it is marked as an estimate. Every owner-reserved item is a **recommendation**.

## 1. What I recommend

The core change: **replace the per-setting gate with a joint, pre-committed gate on a publicly randomised prefix of the lattice, with nothing skipped.** Compute everything the gate needs at all 14 unspent settings before the draw exists. Five smaller changes go with it, all decided now under rules stated below.

### Two code facts the proposal relies on (read from committed code, not from results)

- **The committed no-fold variant is a hybrid.**
  - `stage3_compute.py` computes `F_greedy_nofold` only at `NOFOLD = (0.2, 0.4, 0.8)`.
  - `stage3_predict.contrast(..., nofold=True)` falls back to the folded value at every other sigma.
  - So "no-fold" equals the theory's own curve at 0.025 to 0.15.
  - The measured separation of 0.02 to 0.04 (power file, `median_log_ratio_to_theory`) is therefore partly a property of this hybrid. How much of it is due to the hybrid is not measured.
- **Above 0.8, the closure itself saturates.**
  - The added variance is capped (`er = max(mu - mu^2 - S_jj, 0)`).
  - stage3.md 6b says the 0.6 and 0.8 closure values differ "by under 0.01 on every line".
  - On the high-crossing lines |C(0.8)| is 0.001 to 0.007, and a placement there is "a statement that the crossing is high, not where it is".

### Q1. No-fold: in the rule only if the gate can resolve it (rule fixed now)

- **Evaluate the pure variant.** The extended stage-3 driver computes `fold=False` at every grid sigma. Disclose that this replaces the committed hybrid definition.
- **Entry rule.** No-fold enters the intersection-union rule only if both hold in the pre-draw gate (Q6), averaged over random prefixes, in every required noise world:
  - (a) with the theory true and no-fold in the rule, the theory passes on at least 0.80 of data sets;
  - (b) with the pure no-fold curve true, the theory fails on at least 0.80.
- **Otherwise** no-fold stays a reported predictor, and the pass sentence keeps "cannot tell the folded-variance correction from its absence".
- **The rule is asymmetric on purpose.** N1 and N2 are never removed for being close to the theory: a null the test cannot separate from the closure is a substantive alternative, and the gate's verdict on it stands (Q6).
- **The decision is made before the beacon round**, so it cannot interact with which settings are drawn.

### Q2. Sigma above 0.8: test grid to 0.8, population inside (0.025, 0.8); 1.131 and 1.6 on the dev base map only (recommendation; scope is the owner's)

- **Grid.** The test grid is 0 plus 0.025 × 2^(k/2) for k = 0..10 (12 sigmas, 240 cells per setting).
- **Population (E3).** It becomes the lines every rule predictor places strictly inside (0.025, 0.8).
- **Why the cap no longer decides anything.** Under the paired statistic, a cap at 0.8 cannot move D_c on a population line.
  - If the measured crossing m is at least both predictions t and c, then |log(m/t)| − |log(m/c)| = log(c/t), whatever m is. The same holds below the floor.
  - So 1.131 and 1.6 change D only by admitting lines the closure itself calls unresolved (stage3.md 6b), at extra test cost.
  - E3 alone already removes the "cap sets D's size" problem that E5's extension was built to remove.
- **Dev base map.** Keep 1.131 and 1.6 on the E5 dev base map as a descriptive check on whether lines change sign beyond 0.8. It plays no part in the verdict.
- **Unit test.** Add one: on population lines, D is identical with censoring at 0.8 and at 1.6.
- **If the owner puts sigma above 0.8 in scope instead:** use the draft's grid and population to 1.6, and report the (0.025, 0.8) sub-population as a pre-specified descriptive figure.

### Q3. Seed: replace the mechanism with a public randomness beacon (recommendation)

- **Why not keep 20261205.** The per-setting outcomes under it are known. Under any changed mechanism its prefix is predictable to this session.
- **Why not have the owner pick a new seed.** A reviewer can say seeds were tried.
- **Mechanism.**
  - Seed = SHA-256 of (the drand round-R randomness ‖ the SHA-256 of the committed pre-draw SHA256SUMS).
  - R is the first round at or after a UTC time at least 24 h after the owner's pre-draw commit, written into that commit.
  - The NIST beacon pulse at the same time is the fallback if drand is down.
  - The permutation applies `numpy.random.default_rng(seed).permutation` to the 14 settings of `runs/claim_a_acc_design/lattice_seed20261205.json`. That file is pinned by hash, so no rescan of `runs/claim_a` is needed.
- **Who.** The beacon value is fetched by the owner.
- **Disclosure.** The draft discloses 20261205, all 14 per-setting outcomes, and the fact that the four passing settings have kappa ≤ 0.1 and delta ≤ 0.05.

### Q4. Alpha: A-acc as its own family at one-sided 0.025 (recommendation)

- **The criteria's second option is not available as stated.**
  - The frozen file sets Claim A's family at "familywise one-sided alpha 0.025 split Bonferroni 0.0125 + 0.0125" (`preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml`, line 221).
  - As run it is 0.0375 (R-13), so that budget is already overspent.
  - "Inside Claim A's family with explicit alpha spending" therefore needs a larger budget declared now, after the fact. That is less defensible than a separate family.
- **Recommended account.**
  - A-acc is its own family at 0.025, intersection-union with no split ([author] 1982).
  - The draft states the programme ledger: Claim A test 1 at 0.025, test 2 at 0.0125, A-acc at 0.025; never pooled.
  - The gate also reports power at 0.0125, so the owner sees the cost of the stricter account before freezing.
- **Third-attempt bar (R-44).** Whether it covers A-acc stays the owner's decision.

### Q5. Extending stage 3 to the E5 grid without breaking blindness

- **Code.** A new directory, `predictions/claim-a-acc-<date>/`, holds two drivers.
  - They do not copy the equations. They import `stage3_compute.py` and `stage3_predict.py` by path after checking each file's SHA-256 against the README hashes (b977fb33..., 09163207...).
  - They pass the grid explicitly (`contrast(..., grid=)`) and set `stage3_predict` module constants (`GRID`, `LOW`, `HIGH`) at runtime. The 2026-11-28 files are never edited.
  - They evaluate `F_greedy` and `F_greedy_nofold` at every positive E5 sigma up to 1.6, so either Q2 option can be placed later. Placements use the grid the owner fixes.
  - They write curves for theory, gain ×0.6/0.75/1.25/1.5 and pure no-fold for the base setting plus all 14 unspent settings, as prediction files and a table. All writes use open "x" (no overwrite).
- **Proof the equations are unchanged, by hash only.** Before any new output, the new driver runs with the old `SIG`/`NOFOLD` on `experiments/claim_a_candidate_settings_2026-11-29.json`, indices 0..18. Each output's SHA-256 must equal the matching `parts/results_i.json` line in `predictions/claim-a-2026-11-29/SHA256SUMS`. Nobody reads a value.
- **Who computes.** A session in a sparse checkout containing only `predictions/`, the grid module, the new settings file and the drivers. It has no `runs/` tree, so blindness is mechanical. It runs with `python -I`; outputs go straight to files and are not viewed (as in the 2026-11-29 README).
- **Logging.** `SHA256SUMS` covers code, inputs, outputs and logs. The README records commands, the commit, the Python/numpy versions and wall times.
- **Owner actions.**
  - Commit it.
  - Recommendation: timestamp the SHA256SUMS externally (OpenTimestamps or an OSF registration). That leaves the machine, so it is the owner's call.
- **How a third party verifies the order:**
  1. predictions commit, plus its external timestamp;
  2. pre-draw commit;
  3. beacon round R (public time);
  4. seeds.yaml range commit and approvals;
  5. Slurm records.
  - The predictions cover all 14 settings before the draw, so they cannot have been tailored to the drawn ones.

### Q6. The gate: per-setting gating selects for disagreement; replace it with a joint prefix gate and a fixed escalation ladder

- **Yes, the per-setting gate re-introduces selection.**
  - Severity was 1.0000 at every setting, so all the gate's discrimination came from theory-true power.
  - At fixed noise, that power is a function of the predicted separation between theory and comparators.
  - The draft's scope line, "drops 'chosen for theory-null disagreement'", is therefore false as drafted.
  - The per-setting unit (20 lines) is also the wrong one: the test is a single median over the joint population.
- **Pre-draw stage, all 14 settings.**
  - Compute E5 predictions, N2, N1 (from dev σ = 0 columns run at all 14 settings) and N0.
  - Compute unconditional gate figures over 50 random k-prefixes (fixed design seed 0, not the beacon). These fix the no-fold entry (Q1) and report expected power. Bars are as in Q7.
- **After the beacon.** The realized prefix is gated jointly, never skipping a setting. The ladder, fixed now:
  1. (n 200, k 4)
  2. (300, 4)
  3. (400, 4)
  4. (400, 5)
  5. (400, 6)
  - Stop at the first rung that passes. If none passes: no launch, reported with its own sentence (C6).
  - Episodes come first because they improve every line. Added settings come in permutation order.
  - Recommendation: the owner reserves a 400-episode seeds.yaml range before the draw, so no seeds edit follows sight of the draw.
- **Code change.** Log, per world, the share of data sets in which each comparator is individually beaten, so any failure can be attributed. The current power file has no such field.

### Q7. Noise model and base map

- **Never read in a deciding session:** `phase_20261126_*`.
- **Freeze-time gate inputs:**
  - the new E5 dev base map (40 episodes): spreads measured at every test sigma, so no hold/linear extrapolation, and its rho;
  - the 14 dev σ = 0 columns, for per-setting SD rescaling and the cross-setting residual correlation at σ = 0 (they share episodes).
- **Step-2 rerun now.**
  - The prediction-space quantities need no map: population sizes, no-fold separation, comparator distances.
  - Power numbers wait for the E5 base map, unless the owner confirms a script may read `runs/phase/phase_20261128_225704_2057779.json` (dev, test 2's pin). That file is not on the criteria's allowed list, so I did not use it.
- **Two anchoring worlds, both required.**
  - (i) Coherent: N1/N2 anchored on the closure's own base curve plus simulated 40-episode dev noise. "Closure true" then means true at the base setting too.
  - (ii) Measured-anchor, as now: N1/N2 anchored on the measured E5 base map.
  - Today's script mixes the two: the truth at new settings is the closure, while N1/N2 are anchored on measured base crossings (`design_lines`, `n2_prediction`).
- **Robustness set (fixed now):**
  - Power ≥ 0.80 at the base model and at an adverse corner. The corner uses spreads × 1.5 or the setting-rescaled spreads, whichever is larger per cell, and rho × 2.
  - Spreads × 1.5 is the same as a true curve 1/1.5 as steep at its crossing, so it also covers "not the closure's curve shape".
  - Severity ≥ 0.80 at the base model and the corner, in gain ×0.75-true, gain ×1.25-true, N1-true and N2-true worlds (each a log-shift of the theory curve to that comparator's crossing), plus no-fold-true if no-fold enters the rule.
- **Calibration rule (fixed now).** Rerun the known-effect calibration at the corner with 1 000 data sets. If the exact 95% lower bound of the P-vs-Q size exceeds 0.025, tighten the one-sided percentile until the calibrated size is ≤ 0.025. At design time the size was 0.0275 and 0.0300 against nominal 0.025.

## 2. Criterion by criterion

- **C1, severity.**
  - Two severity worlds are added (N1-true, N2-true), and no-fold becomes a real comparator whenever it can be resolved.
  - Reported severity curves (not bars):
    - gain s ∈ {0.6, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.5};
    - a common shift of 2^(±1/8) and 2^(±1/4);
    - per-line random log errors with SD τ ∈ {0.05, 0.1, 0.2}.
  - The pass sentence then states the smallest gain error the test fails at ≥ 0.80, not just "25%". No tie is used to fail a true theory.
- **C2, power.** Required at the adverse corner, in both anchoring worlds, on the realized prefix. Unconditional power over prefixes is reported. Measured spreads replace extrapolated ones.
- **C3, no selection for disagreement.** No setting is skipped, the beacon draws, and k and n come from a ladder fixed now. Scope sentence: "the population lines, every rule prediction strictly inside (0.025, 0.8), of the first k settings of a publicly randomised permutation of the 14 unspent settings of the committed whole-octave lattice, k and n set by the pre-committed ladder; inference over episodes, not settings."
- **C4, blindness and audit.**
  - Q5's hash-only regression check and sparse-checkout blind computation.
  - Predictions exist for every candidate setting before the beacon. External timestamp (owner).
  - No deciding session reads `phase_20261126_*`, and the lattice is never rescanned.
- **C5, outcome independence and disclosure.**
  - All rules are fixed in this arena, before the step-2 computations.
  - Disclosed: 20261205 and its 14 per-setting outcomes; test 2's exploratory scores; the no-fold diagnosis and the hybrid finding; the fact that 7-sigma stage-3 predictions at the 14 settings were read by gate scripts on 2026-12-06.
- **C6, honest licensing.**
  - Pass and failure sentences as drafted, with the simulated resolution added.
  - Add "not tested against a fitted kappa-aware regression (N3)".
  - New no-launch sentence: "A-acc was not launched: no design on the pre-committed ladder reached power 0.80 under the adverse noise model; [comparators] lie within the test's resolution of the closure on the drawn settings." This is a design-time finding, not an accuracy result.
  - A fail is a result. No sentence is worded as the owner's claim.
- **C7, prior work.** Section 5.
- **C8, cost (all node-hours are estimates from the design's table, assuming cost linear in cells and independent of sigma; not measured):**
  - E5 dev base map 0.9, plus its run-1 rerun 0.9;
  - 14 σ = 0 columns at about 4 node-minutes each, about 0.9 in total;
  - test at 240 cells: about 4.0 per setting at n = 200, about 16 for k = 4, up to about 48 at the top rung (n 400, k 6).
  - Mac (estimates): stage 3 for 15 settings on the E5 grid, roughly twice the 6-minute 2026-11-29 window; the regression check about 6 minutes. Gate time is not measured.
  - Owner actions: commits, external timestamp, beacon fetch, seeds.yaml range, approvals, cluster submissions.
  - Doable now without any held-out value: both drivers, the regression check, the beacon and ladder code, per-comparator logging, the invariance unit test, prediction-only step-2 quantities.
- **C9, authority.** Q2's scope, Q3's seed, Q4's family, the 400-episode range, the cost cap and top ladder rung, N3, the third-attempt bar, reading `phase_20261128`, freezing, and anything leaving the machine are all recommendations for the owner.

## 3. Strongest objection to this proposal

**Objection:** whether A-acc is run at all still depends on predicted disagreement. A closure that predicts crossings far from its comparators gets tested; one that predicts close crossings yields "no launch". The robust corner and the ladder make no-launch likelier, and pay roughly 3× cost at the top rung to avoid it.

**Not fatal:**
- The gate uses only predictions and simulation. The intersection-union level holds conditional on the design.
- No setting is chosen for its disagreement.
- A no-launch is reported with its attribution, as a finding, not hidden.

A second objection: limiting the population to ≤ 0.8 drops high-kappa lines where the closure is least reliable. It equally drops lines where N2 predicts far above 0.8, which favour the closure, so the net bias is not one-sided. It matches the closure's own stated range.

## 4. What would show me wrong

- **Pure no-fold:** if its median |log ratio| to the theory on the E5 grid is still at most 0.04, the hybrid explanation fails.
- **Anchoring:** if coherent and measured-anchor power hardly differ, that concern was immaterial.
- **The 0.8 cap:** if the invariance unit test fails, the Q2 argument is wrong.
- **Saturation:** if the dev base map shows many lines changing sign between 0.8 and 1.6, dropping that range discards structure.
- **Feasibility:** if unconditional power at the corner stays below 0.80 even at (400, 6), the robustness set may be too strict, or A-acc may be unpowerable.
- **Attribution:** if N1 drives the failures, the "noise-free gap suffices" alternative is near the closure in prediction space.
- **Calibration:** if the calibrated size at the corner exceeds nominal, the calibration rule is needed.

## 5. Prior work (C7)

Inbox entries are unpromoted, so they cannot be cited in the draft. Any novelty sentence is the owner's.

- **[author], DP and Optimal Control Vol. I, Prop. 6.2.1:** open-loop feedback control is never worse than the optimal open-loop policy. It is a dominance result, not a crossing. Here neither policy dominates, because greedy carries a noise-free gap G0.
- **[authors] 1974 (IEEE TAC 19(5)) and its 2023 correction:** conditions for certainty equivalence, not the location of a policy crossover.
- **[author] 2005, PRL 95 200201 (inbox):** the closest "predicted critical noise", but about the structure of the optimal controller, with no null.
- **Small-noise expansions:**
  - SIAM J. Control 9(3) 1971 (inbox) is the basis of N1.
  - arXiv 2004.01041 (replanning is O(ε⁴) from the stochastic optimum) and 1909.08585 state orders, not crossing locations.
- **PLoS Comput Biol 2025 (PMC12478939, inbox):** an empirical crossing in observation delay, with no reduced theory.
- **[authors], PNAS 2024:** RL drug cycling under noisy measurement; no crossing.
- **[authors], PNAS 2013 and its replies (inbox):** precedent for scoring a mechanistic model against a fitted model-free null.
- **[author] 1982:** level-α intersection-union test with no adjustment.

**What A-acc adds:** a blind, preregistered prediction of where σ* lies in a delayed, occupancy-coupled MDP. It is scored per line against the closure's own perturbed variants and against kappa-aware nulls, on settings drawn at random.

**Check that would show the addition false:** a published reduced theory (moment closure, small-noise or path-integral) that predicts the noise level at which an open-loop plan loses to myopic or certainty-equivalent feedback, and was scored against held-out simulation or a null. Targeted search: follow-ups of the 2005 path-integral line and the sequential-decision literature's deterministic-lookahead-versus-myopic comparisons. Under CLAUDE.md, a hit there is a PRE-EMPTS: it stops the work and goes to the owner.

## Contradictions in the criteria

- **Q4's "inside Claim A's family" option** cannot be met under the frozen 0.025 budget, which is already overspent at 0.0375 as run (above).
- **C1 versus C2 at fixed cost** (more comparators against robust power) may be jointly infeasible. If so, the honest outcome is a reported no-launch, not a relaxed bar.

Sources:
- [DP textbook Prop. 6.2.1, via ADP lecture notes] (URL on a personal page omitted)
- [arXiv 2004.01041](https://arxiv.org/abs/2004.01041v6)
- [IEEE TAC 1974 record, dual effect and certainty equivalence](https://scilit.com/publications/1be88491b6b466a1d95b5d101bd17199)
- [The 2023 correction to the 1974 dual-effect result] (URL on a personal page omitted)
- [arXiv 2002.10505](https://arxiv.org/abs/2002.10505v2)
- [PNAS 2024, RL drug cycling](https://pmc.ncbi.nlm.nih.gov/articles/PMC11032439)
- [drand / League of Entropy](https://drand.cloudflare.com)
- [Technometrics 1982 intersection-union test, as cited in a BMC Bioinformatics paper](https://bmcbioinformatics.biomedcentral.com/track/pdf/10.1186/1471-2105-9-S6-S14)
- [Optimal stochastic feedforward-feedback control (arXiv 2603.04994)](https://arxiv.org/pdf/2603.04994)
