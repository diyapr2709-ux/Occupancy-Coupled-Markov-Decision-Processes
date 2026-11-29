# Proposal 1: the design of a second held-out test of Claim A

**A blind lattice of settings, the 15-of-20 count kept as an eligibility screen, a simulated-power ranking and launch condition, and a Bonferroni split across the two tests.** No file under runs/ was opened and the stage-3 scripts were not run. The criteria do not contradict each other; "least code" pulls against "high probability of discriminating", and this proposal spends one small new script on the second.

**D1. Candidates.** A half-octave log lattice: kappa = 0.1·2^(i/2) for i in −2..4, and delta = 0.05·2^(j/2) for j in −2..2; horizon 40; values rounded to 4 significant figures; the base and every spent setting removed: (0.1, 0.05), (0.2, 0.05), (0.1, 0.1), (0.2, 0.025), (0.2, 0.1), (0.4, 0.05), (0.4, 0.025). That leaves 28 candidates, listed in order of i²+j², then i, then j, in experiments/claim_a_candidate_settings_2026-11-29.json, which keeps the 2026-11-28 schema, base, lines and sigma grid.
- Why it beats a hand-picked set: the rule is regular, symmetric, includes kappa below the base, and uses no seen count. A larger pool raises the chance that two settings clear an unchanged threshold.
- Why selection cannot favour the theory: the null vector is the same for every candidate, so choosing among candidates only changes the theory's side; the gate's inputs are independent of test-tier noise, so the held-out test stays valid after selection (constraint 5).
- Cost: 28 single-core stage3_compute.py jobs in parallel, then one stage3_predict.py; wall time is one setting's stage-3 time, not measured.
- Reviewer question: "Did you pick settings you knew the theory would win?"

**D2. Gate.**
- (a) Eligibility uses claim_a_family_gate.discriminating_counts unchanged: at least 15 of 20 lines must differ by more than log √2. The threshold stays where it is; lowering it after seeing counts of 14 is the goalpost move, even with the old candidates excluded.
- (b) A new script, experiments/claim_a_power.py, ranks the eligible settings by simulated pass probability at n = 100, assuming the theory is true. The family is the top two; ties go to the higher count, then file order. With fewer than two eligible settings the gate fails, there is no test, and there is never a third candidate round.
- (c) The family launches only if its joint 40-line simulated power is at least 0.80 at the smallest n in {100, 200, 300}; otherwise there is no test.
- The simulation: the true curve per line is the stage-3 contrast C(σ) from stage3_table.json, with C(0) = −G0; noise is the base map's per-episode residuals for the same (delay, lam, σ) cell, resampled to n; 400 datasets, 2 000 inner resamples, seed 0; it prints only the power, its Monte Carlo SE, and the false-pass share and E_null coverage when the null is true.
- Why: the count alone rewards flat, high-σ curves that the measurement cannot resolve; power accounts for that resolution.
- Cost: under an hour on one node (derived, not measured). Reviewer question: "What was your power, and is the bootstrap calibrated?" The first test's power statement was vacuous (r = 4.12, above the margin itself).

**D3. Lines and base map.** Keep the 20 lines and runs/phase/phase_20261128_225704_2057779.json (SHA-256 e21a49c7...). Test 1's floor pile-up came from the σ grid, not the line count; adding lines would cost a new map, new predictions and re-expressed thresholds. Cost: none. Reviewer question: "Are the gate and the null fitted on different maps?" No, the same one.

**D4. Sigma grid.** {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}, censored to [0.025, 0.8] by the scorer's own rule; the gate requires the base map's grid, and anything else needs a new map. Cost: none. Reviewer question: "Is this test inconclusive by construction, like test 1?" The simulation measures that before launch, and the count of lines zero by censoring is reported afterwards.

**D5. Decision rule.**
- Primary: D = E − E_null, one-sided at α = 0.0125: pass if the upper bound of D's [1.25, 98.75] percentile interval is below 0; fail if the lower bound is at or above 0; otherwise inconclusive; 10 000 resamples, seed 0.
- E against the margin: secondary and descriptive only, reported beside the null scored as if it were the theory.
- Multiplicity: the two tests form one Claim A family, Bonferroni-split 0.0125 + 0.0125, totalling 0.025 one-sided, the level the first preregistration set for itself. Test 1's 95% interval contains 0, so its wider 97.5% interval does too, and its recorded verdict cannot change (constraint 1).
- Joint reading, fixed now: if test 2 passes, "the second of two preregistered held-out tests passed; the first was inconclusive"; otherwise "not upheld in two preregistered tests". The tests are never pooled, and there is no third test.
- Code: a new experiments/claim_a2_score.py reusing score_phase_predictions' draws and functions unchanged; a test asserts its 95% fields match the scorer's bit for bit. Reviewer question: "Isn't this a second bite?"

**D6. Tier, seeds, episodes.**
- Test tier on platform hpc-a, the base map's platform; two twin preregistrations, one launch each, one node each.
- Episodes eval_seed(1000 + e) for e in 0..n−1, the sweep's fixed first-n rule, so the sweep needs no change. These reuse test 1's 100 episodes, disclosed: Bonferroni holds under any dependence, and nothing was tuned on those episodes.
- Cost: the base map's 140 cells × 40 episodes took at most about 36 minutes at 70 workers (derived from the timestamps in decisions/2026-11-28.md, not measured), giving about 1.5 h per setting at n = 100 and about 4.5 h at n = 300, the two settings in parallel; per-cell cost at higher kappa not measured. Power is the D2(c) figure, reported with its SE.

**Strongest objection.** The power simulation assumes the base map's per-episode spread carries over to the held-out settings; if held-out cells are noisier, power is overstated and the test spends its seeds on a second inconclusive result. Not fatal: a null is reported as a null. A weaker objection is that the lattice was drawn by someone who had read stage 3's predictions and the six counts; the regular lattice, the constant null vector and the scripted selection answer it.

**How this proposal would be found wrong:** before launch, a false-pass share above 0.0125, or E_null coverage below 0.95 when the null is true, flags a non-regular bootstrap; after the test, the share of held-out cells whose SD exceeds their base cell's SD, and where the achieved interval width falls among the simulated widths.

**Prior work:** choosing conditions where rival models disagree most is the model-discrimination design of Technometrics 9:57-71 (1967) and the T-optimality of Biometrika 62:57-70 (1975); robust T-optimal discriminating designs (arXiv:1309.4652); Annals of Statistics 2012 (projecteuclid aos/1331830779). Splitting α across an inconclusive first test and an unplanned second is ordinary Bonferroni. No prior second confirmatory test of a phase-boundary theory found.
