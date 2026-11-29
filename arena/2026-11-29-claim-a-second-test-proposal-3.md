# Proposal 3: the design of a second held-out test of Claim A

**A second test of Claim A on the lines where the theory and the null disagree, at half the first test's alpha.**

No file under runs/ was opened and no stage-3 script was run. Caveat: decisions/2026-11-28.md lists the six failed candidates' gate counts, and an earlier entry says the first test's ties sat at the 0.1 floor. The line-count argument below uses only stage3.md §7, which says the theory predicts lam 0.95 lines do not move with kappa and that the (0, 0) line stays at the clamp. That caps a kappa move at about 14 of 20 moving lines, so a 15-of-20 gate on the full median would likely fail again by design. The redesign still came after the first test's outcome, and that must be disclosed.

**D1. Candidates.** The lattice kappa {0.3, 0.4, 0.6} x delta {0.025, 0.05, 0.1}, horizon 40, minus every setting constraint 2 lists, leaving six in this order: (0.3, 0.025), (0.3, 0.1), (0.4, 0.1), (0.6, 0.025), (0.6, 0.05), (0.6, 0.1). File: a new experiments/claim_a_candidate_settings_2026-11-29.json. Predictions from stage3_compute.py unchanged, in the sanitised export, hashed on delivery.
- Why: kappa is the only large, consistent effect the theory derives (stage3.md §7). Kappa 0.8 is left out because §6b says crossings above 0.4 rest on C(0.8) inside the closure's error. The lattice leaves no hand choice.
- Cost: numpy only, minutes per setting (not measured). Review question: "Did you pick settings you expected to win?"

**D2. The gate.** The statistic is unchanged: lines where theory and null differ by more than log sqrt 2 after the scorer's placement. The family is the top two settings, ties by file order. It passes only if both hold: (a) each family setting has at least 10 of 20 discriminating lines; (b) a new script, claim_a_power_sim.py, gives P(pass | theory's C is true) >= 0.8 and P(fail | base dev-map means are true) >= 0.8, from 1000 simulated data sets at n = 100, noise equal to the dev map's per-cell SDs, 2000 resamples, seed 0, and the D5 statistic, printing only the two probabilities and the counts. If the gate fails, there is no test, that fact is reported, and no third candidate set is made.
- Why 15 drops to 10: 15 of 20 existed to beat tie dilution in a median over all lines; D5 removes the ties, so the only job left is that neither setting is a token. Part (b) measures discrimination directly instead of standing in for it.
- Cost: seconds for the counts, tens of minutes for the simulation (derived). Review question: "Was this test able to decide anything?"

**D3. Lines and base map.** Keep the 20 lines and runs/phase/phase_20261128_225704_2057779.json (SHA-256 e21a49c7...). D5 removes the line-count ceiling, so a new dev map buys little and would add a second dev input chosen after a failed gate. Cost: zero.

**D4. Sigma grid.** {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}, the same as the base map and stage 3; the clamps are 0.025 and 0.8; no alternative without a new map.

**D5. Decision rule.**
- Primary: D_disc = E - E_null, the median over only the family's discriminating lines (about 20 to 40), which the gate fixes and hashes before the test; the existing scorer applied to filtered reports, the prediction file and the null; joint episode bootstrap, 10 000 resamples, seed 0; the level is a 97.5% percentile interval (one-sided 0.0125). Pass: upper bound below 0; fail: lower bound at or above 0; inconclusive otherwise.
- Multiplicity: test 1 spent one-sided 0.025; Bonferroni puts Claim A's total at 0.0375 or below under any dependence; nothing is pooled or combined with test 1, which is never re-scored.
- Joint reading: Claim A is "upheld" only if test 2 passes, and the sentence always states test 1's inconclusive verdict and the narrowed estimand ("on lines where the theory and the null disagreed before the test"). A fail is stated as refutation at those settings.
- Secondary, descriptive: the full-40-line D at 95%, and E against the margin.
- Code: a `--ci-level` option for the scorer (default 0.95, so test 1 reproduces bit for bit), and a line filter for reports. Review question: "Is this a second bite at the same alpha?" No: half the alpha, and the combined error is stated.

**D6. Tier, seeds and episodes.** Test tier, eval_seed(1100 + e) for e in 0..99, disjoint from test 1's 1000-1099; needs `--first-episode` in sweep_phase_diagram.py, defaulting to tier.start so every past report reproduces. n = 100, the cap test 1 used. One job per setting, 140 cells x 100 episodes, about 2.5 h each on two cluster nodes in parallel (derived, not measured). Power is D2(b), stated pre-test, with test 1's resolution formula reported beside the verdict. Review question: "Were these episodes used before?"

**Strongest objection.** This would be Claim A's third redesign after an outcome (the fine grid, the candidate set, now the restricted estimand), which a reviewer can call a garden of forking paths; and the scored lines are chosen against a 40-episode, noisy null, so noise in the null decides which lines are scored. Not fatal: every rule is fixed before any new count; the restriction is symmetric, removing ties neither side can win; alpha is halved; and the stop rule bars a fourth attempt. The narrower claim is the price and must be in the sentence.

**How this proposal would be found wrong:** before the test, D2(b) below 0.8 means the design is weak; splitting the dev map's 40 episodes in half (0-19 and 20-39), discriminating sets overlapping by less than about 80% mean the restriction selects noise. After the test, an inconclusive verdict with a wide D_disc interval means the design was wrong; check the achieved Delta_min and the share of cells whose SD is above the dev map's SD*.

**Prior work:** the two-trials rule and the harmonic-mean chi-squared test (arXiv:1911.10633); Edgington's sum of p-values, which allows success after a non-significant first study (arXiv:2401.13615); "Beyond the Two-Trials Rule" (arXiv:2307.04548). Each allows a combined test but needs p-values the first preregistration never defined, hence Bonferroni accounting with no pooling. No comparable RL redesign found.

**Criteria:** not contradictory; "least code" pulls against "high discrimination", and this proposal spends four small additions (the power-simulation script, the scorer's `--ci-level`, the report line filter, the sweep's `--first-episode`) to buy D2(b) and D5.
