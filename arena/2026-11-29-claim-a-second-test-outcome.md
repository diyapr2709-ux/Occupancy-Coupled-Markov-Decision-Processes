# Arena outcome: the design of a second held-out test of Claim A

2026-11-29, about 14:00. Criteria: arena/2026-11-29-claim-a-second-test-criteria.md. Three proposers with identical
briefs (arena/2026-11-29-claim-a-second-test-proposal-1.md to -3.md, numbered blind), one blind judge. No prediction or
count existed for any new candidate. Ranking: proposal 2, then 1, then 3. Proposal 3 breaks constraint 4 twice (it
lowers the gate's threshold after seen counts and narrows the primary statistic after the first test's outcome) and
contributes nothing. The adopted composite takes each field's winner, with the judge's consistency fix.

## Adopted composite

- **D1, candidates (proposal 2).** The whole-octave lattice kappa in {0.05, 0.1, 0.2, 0.4, 0.8} x delta in
  {0.0125, 0.025, 0.05, 0.1, 0.2}, horizon 40, class sizes [2, 2], minus every spent setting on it ((0.1, 0.05), (0.2,
  0.05), (0.1, 0.1), (0.2, 0.1), (0.2, 0.025), (0.4, 0.05), (0.4, 0.025)): 18 candidates in ascending (kappa, delta)
  order, which is the tie-break order, each with kappa + delta <= 1. Added rule, missed by all three: a lattice setting
  within a factor sqrt 2 in both kappa and delta of any spent setting (including the off-lattice (0.3, 0.05)) is also
  excluded; it is applied by script, and on this lattice it removes nothing beyond the spent settings themselves.
- **D2, the gate (proposal 1, on proposal 2's lattice).** (a) Eligibility by experiments/claim_a_family_gate.py's
  `discriminating_counts`, unchanged: at least 15 of 20 lines differing by more than log sqrt 2. (b) A new script,
  experiments/claim_a_power.py, simulates each eligible setting's pass probability under the theory at n = 200 (the
  stage-3 contrast as the true curve; the base map's per-episode residuals of the same cell as noise; 400 data sets,
  2 000 inner resamples, seed 0), and the family is the top two by that probability, ties by count, then file order.
  (c) The family launches only if its joint 40-line simulated power at n = 200 is at least 0.80 and the null calibration
  holds (false-pass share at most 0.0125 and E_null coverage at least 0.95 when the null is true); otherwise there is no
  test. Fewer than two eligible settings, or a failed (c), means no test, reported as such; there is never a third
  candidate round. The script prints only probabilities, their Monte Carlo errors and counts.
- **D3, lines and base map (all equivalent).** The 20 (delay, lam) lines and the pinned base map
  runs/phase/phase_20261128_225704_2057779.json (SHA-256 e21a49c7...).
- **D4, sigma grid (all equivalent).** {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}, censored to [0.025, 0.8] by the scorer's rule.
- **D5, decision rule (proposal 1; fail kept apart).** Primary: D = E - E_null over all 40 lines, one-sided at 0.0125:
  pass if the upper bound of D's [1.25, 98.75] percentile interval is below 0, fail if the lower bound is at or above 0,
  otherwise inconclusive; 10 000 resamples, seed 0; computed by a new experiments/claim_a2_score.py that reuses
  score_phase_predictions' draws and functions unchanged (the pinned scorer's bytes, and test 1's reproduction, stay
  as they are), with a test that its 95% fields equal the scorer's bit for bit. E against the margin: secondary,
  descriptive. Multiplicity: the two Claim A tests form one family, Bonferroni 0.0125 + 0.0125; this is a new reading of
  test 1, disclosed as such (its preregistration said no correction); its verdict cannot change, because its 95%
  interval already contains 0. Joint reading, fixed now: test 2 passes, "the second of two preregistered held-out tests
  passed; the first was inconclusive"; test 2 fails, "refuted at the second family"; test 2 inconclusive, "not upheld in
  two preregistered tests". The sentence always states that the family was chosen from 18 candidates for theory-null
  disagreement. The tests are never pooled.
- **D6, tier, seeds and episodes (proposal 2; n fixed at 200).** Test tier on platform hpc-a, fresh evaluation episodes
  eval_seed(1100 + e) for e in 0..199, disjoint from test 1's; a `--first-episode` option in sweep_phase_diagram.py,
  defaulting to the tier's start so every past report reproduces; the base-setting rerun the first test's protocol
  requires (read its preregistration for the exact form); two twin preregistrations, one launch each, one node each.

## Missed by all three, resolved here

- **Proof of "before":** the dated rule file (the candidate list, the gate and power rules, D5, D6) is committed by the
  owner before any prediction or count for a new candidate is computed; predictions are then computed by
  stage3_compute.py, a deterministic script, run by no one who reads a measured map.
- **Test-tier budget:** Claim A uses test-tier numbers as evaluation-episode seeds on the (2, 2) instance; line B uses them as
  training seeds on (8, 5, 4, 2, 1). train_agent.py's reuse check covers earlier training launches only, so neither
  blocks the other, and the uses are statistically unrelated; disclosed in both preregistrations.
- **Calendar:** past the 29 November morning deadline; the design is for after it.

## Items for the owner

The commit of the rule file before predictions; the two preregistrations' freeze and approval files; the claim wording.

## Convergence, treated as weak evidence

All three kept the base map, its lines and grid, used a regular lattice of unseen settings, made E - E_null primary at
half the alpha, and barred a third attempt. Identical briefs produce correlated answers.
