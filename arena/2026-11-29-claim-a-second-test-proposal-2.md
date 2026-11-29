# Proposal 2: the design of a second held-out test of Claim A

No file under runs/ was opened and no stage-3 script was run. Reading decisions/2026-11-28.md as instructed showed the six recorded gate counts (14, 15, 14, 14, 11, 14); nothing below changes a threshold because of them.

**D1. Candidates.** A full log-2 lattice: kappa in {0.05, 0.1, 0.2, 0.4, 0.8} times delta in {0.0125, 0.025, 0.05, 0.1, 0.2}, at horizon 40 with class sizes [2, 2]. Remove every excluded setting that falls on the lattice: (0.1, 0.05), (0.2, 0.05), (0.1, 0.1), (0.2, 0.1), (0.2, 0.025), (0.4, 0.05) and (0.4, 0.025). That leaves 18 settings, listed in ascending (kappa, delta) order, which is the tie-break order. Every one satisfies kappa + delta <= 1 (ocmdp/core/selection.py:27). File: experiments/claim_a_candidate_settings_2026-11-29.json; stage3_compute.py runs once per setting as cluster CPU jobs.
- Why: the lattice is symmetric around the base and not aimed at settings expected to pass, so no person picks a setting.
- Cost: 18 deterministic numpy jobs in parallel; runtime per setting not measured.
- Review question: "You chose settings where you expected a win."

**D2. Gate.** Keep experiments/claim_a_family_gate.py byte for byte: the same statistic, margin log sqrt 2, FAMILY_SIZE 2, PER_SETTING 15, ties by file order. If the gate fails, no third gate is written and Claim A rests on the first test; that rule goes into the same dated file as D1.
- Why: lowering 15 after a 15/14 near miss is the second bite in its plainest form. More candidates raise the pass probability without moving the bar.
- Selecting on disagreement does not inflate false passes: the null's vector is the same at every setting, so when the null is true its test error is distributed alike everywhere; selection only picks settings where the theory sits far from the dev crossings, which is conservative against the theory.
- Cost: seconds. Review question: "You moved the threshold."

**D3. Lines and base map.** Keep the 20 lines and the pinned base map phase_20261128_225704_2057779.json (SHA-256 e21a49c7...). Extending the grid adds free choices (which delays and lams) right after a gate failure, and costs a new map. The base map stays unread.
- Cost: zero. Review question: "You changed the lines to pass."

**D4. Sigma grid.** Keep {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}. The gate needs the base map to contain this grid. Above 0.8 the shock is of the order of r itself and the closure is crude (stage3.md §6b); below 0.025 the (0, 0) line's contrast magnitude is under 0.0005, too small to resolve.

**D5. Decision rule.** The primary is E - E_null against 0; E against log sqrt 2 is secondary, because a null censored alike with the measurement can also land inside the margin.
- Bonferroni across the two Claim A tests: the second test passes only if its 97.5% percentile interval (percentiles 1.25 and 98.75, 10 000 resamples, seed 0) lies wholly below 0; a tie fails, as before.
- Applied to the first test, Bonferroni also yields "inconclusive": its 95% interval contained 0, so its wider 97.5% interval does too. The pair therefore spends exactly the original one-sided 2.5%.
- Joint reading, fixed now: "upheld at the second family; first family inconclusive" if test 2 passes; "not better than the null" if test 2 fails; inconclusive otherwise. Both verdicts are printed side by side, with the 95% interval descriptive.
- Code: a `--percentiles` option in score_phase_predictions.py. Review question: "Two bites at 5%."

**D6. Tier, seeds and episodes.** Test tier, with fresh episodes eval_seed(1100 + e) for e in 0..199, so n = 200: the whole unused rest of test tier [1000, 1299], so there is no choice of which episodes to use.
- Needs a `--first-episode` argument in sweep_phase_diagram.py, which currently always starts at tier.start.
- Power: the cell half-width scales as 1/sqrt(n); 100 to 200 episodes gains a factor 1.41, more than offsetting the roughly 14% widening from Bonferroni. Achieved Delta_min, SD* and the resolution r are reported as in the first test.
- Cost, derived and not measured: the base map (140 cells, 40 episodes) took about 1 hour on one node, so each held-out setting (140 cells, 200 episodes) takes about 5 hours; two settings on two nodes in parallel plus a 1-hour rerun of the base map come to about 6 hours.
- Review question: "Test episodes reused, tests dependent." The episodes are disjoint, and Bonferroni holds under dependence anyway.

**Strongest objection.** The gate favours the extremes: kappa 0.8 is where the theory is least reliable and carrying the base crossings over is weakest. A pass could show only that "crossings rise with kappa", which any monotone heuristic would also predict, or be a win by shared censoring with both theory and measurement at the 0.8 clamp. Not fatal: Claim A is defined against the carry-over null, and the sentence is limited to that null.

How this proposal would be found wrong: (a) the count of lines whose error is 0 only because both are censored alike; if it reaches 21 of 40, the median is 0 by construction and must be stated; (b) the share of the chosen family's lines the theory places at the 0.8 clamp; (c) the gate failing again: stage3.md §7 says the lam-0.95 lines shift little with kappa and the (0, 0) line's sign is not a prediction, so 15 of 20 may be structurally hard to reach for any setting on these lines. Whether the gate passes is empirical and cannot be estimated before the predictions exist.

**Prior work** (from memory, not searched): discrimination among mechanistic models by designing where rival models disagree (Technometrics 9:57-71, 1967); alpha spending across looks (Biometrika 70:659-663, 1983); the regulatory two-trial paradigm, which reads one pass with one inconclusive trial as less than confirmation.

**Files to change:** experiments/claim_a_candidate_settings_2026-11-29.json (new), experiments/sweep_phase_diagram.py (`--first-episode`), experiments/score_phase_predictions.py (`--percentiles`).
