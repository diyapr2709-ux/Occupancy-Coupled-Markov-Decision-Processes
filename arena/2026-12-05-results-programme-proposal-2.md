# Proposal: results programme, 2026-12-05

Filed verbatim by the session from the proposer's report (the proposer role has no file-writing tool).

Two things the owner should see before anything else:

- **Seed collision in the B1 draft.** pending/2026-11-30-b1-matched-temperature-draft.yaml says seeds 1010-1019 have been used by "no other run". But runs/val_selection/selection_48000.txt (line 85 and the "arms" record) shows line B's matched-oc-sac arm was launched on test seeds 1010-1019. The draft needs fresh test seeds before it is frozen.
- **B1 at alpha 3 compares agents that did not learn.** On the val curve, at fixed alpha 3, noise 0, structure (8,5,4,2,1), OC-SAC learned 0 of 10 and SAC learned 0 of 10 (selection_48000.txt). B1 can show that the soft-optimum identity is right, but it cannot show that OC-SAC is useful.

---

## 0. Two places where the criteria contradict themselves, stated rather than resolved

- **C1, beating the planners.** Criterion 1 asks OC-SAC to beat "every comparator above", and that list includes the full-information planner and its replanning variants. At sigma = 0 the planner is an upper bound by definition (CLAUDE.md), and under privileged information it is an oracle. No learned agent can beat it on its own ground. This proposal treats the planners as references that the other scores are normalised against, not as comparators to beat.
- **C2, Hybrid SAC.** Hybrid SAC (two temperatures, alpha_class·H(class) + alpha_within·E[H(drug|class)]; Delalleau et al., arXiv 1912.11077, filed in inbox/2026-11-29-baselines-arxiv.md) contains OC-SAC as the point alpha_within = 0. Tuned at parity, it can never be beaten by OC-SAC except by noise. Two things follow:
  - Against Hybrid SAC the honest claim is "OC-SAC matches the tuned two-temperature envelope with one temperature". It is never "beats".
  - The mechanism-level SAC (pick a class with entropy, then a drug uniformly inside it) is identical to OC-SAC when drugs within a class are interchangeable. It is a tie check, not a competitor.

## 1. OC-SAC: the design where mechanism entropy is predicted to win

### 1.1 The structural fact the design must respect

- With interchangeable drugs and tied networks, SAC is exactly OC-SAC plus a reward bonus alpha·log n_class(a). This is the identity behind experiments/predict_entropy_gap.py and decisions/2026-11-23.md.
- Any OC-SAC advantage therefore needs both of these:
  - (a) the metric rewards keeping some entropy over mechanisms, so the tuned alpha stays above zero;
  - (b) the drug-entropy bonus does damage: it pulls mass toward large classes, or onto drugs within a class that differ in cost.
- On the toy with full observation, (a) fails. A deterministic optimum exists, line B is "equivalent" with OC-SAC's entropy "against effectively none" (runs/line_b/score_line_b_20261130_142814.txt), and OC-SAC fails less only at fixed alpha of 1 or above (runs/val_selection/selection_48000.txt). Re-running line B with more seeds cannot change this.

### 1.2 The design: hedging against mechanism-level shocks under lagged surveillance

**Environment.** This assumes the v3 arena delivers three features: hidden per-mechanism kernel scenarios, a surveillance lag with sampling noise on the resistance block, and a treatment-cost term.
- **Scenario set S.** One scenario per mechanism class j. In scenario j, mechanism j's selection rate kappa_j is multiplied by a preregistered factor, or j receives an importation pulse at a quarter drawn at episode start.
  - The set is symmetric across mechanisms and fixed from the v3 grounding sources before any agent exists.
  - The scenario is never in the observation.
- **Surveillance lag and noise.** The resistance block is reported L quarters late with binomial noise. The repo already has diagnostic versions of this in experiments/observation_wrappers.py (DelayedResistance, NoisyResistance).
- **Pending occupancy.** It stays in the observation and is asserted, as CLAUDE.md requires.

**Class structures.** The three measured structures in references/2026-11-29-ocmdp-v2-data.md, taken whole: (5,4,3,3,3,2,2,1,1), (5,3,2,1,1,1,1,1,1,1) and (3,3,2,1,1,1,1,1,1,1).
- C is one-hot (one mechanism per class), so Claim S's harmful-sign case cannot occur in the primary analysis. See objection 5.
- (8,5,4,2,1) has been seen and is excluded from anything confirmatory.

**Primary metric.** Per training seed, the worst-scenario expected failure rate: the maximum over the scenarios in S of the stochastic policy's expected failure rate on that scenario's evaluation episodes. Lower is better.
- This is the robust objective that, by the Eysenbach and Levine result, maximum-entropy RL bounds from below (arXiv 2103.06257, ICLR 2022; accessed 2026-12-05 through search results; the exact form of their disturbance set is "source not reached" and must be read before the preregistration).
- Secondary metrics:
  - the expected failure rate averaged over scenarios (the Bayes mean);
  - treatment cost per agent;
  - the full-observation nominal failure rate, to check that line B's tie comes back where it should.
- "At equal treatment cost": every agent's mean cost is reported beside its failure rate. If v3 does not model cost, the claim sentence drops that phrase, which is the owner's decision.

### 1.3 The argument, checkable before training

1. **Within-class randomisation hedges nothing.** All drugs in class j share mechanism j, so a shock to mechanism j hits every drug in the class equally. Only randomising mass across mechanisms hedges.
2. **Drug entropy concentrates mass in the large class.** The bonus alpha·Σ_j q_j log n_j pushes mass toward the largest class, which concentrates selection pressure on the mechanism an adversarial scenario would pick. At any alpha > 0, drug-entropy SAC buys entropy that gives no hedge and pays for it in worst-case exposure. OC-SAC buys only the entropy that hedges.
3. **Why the effect survives the lag.** A deterministic closed-loop policy can react to a shock only after it is detected, L + delay quarters later. A policy whose mass is spread across mechanisms beforehand is exposed less during that window. So randomisation has value under the worst-case metric even for an agent with memory. Under the Bayes-mean metric it has value only for memoryless agents, by the classic result that stochastic memoryless policies can beat deterministic ones in POMDPs (Singh, Jaakkola and Jordan, ICML 1994, https://mlanthology.org/icml/1994/singh1994icml-learning, accessed 2026-12-05, abstract level only).
4. **The numeric check, before any training.** Extend predict_entropy_gap.py as a new script under experiments/; nothing in ocmdp/theory changes. Scenarios enter as per-mechanism kappa, which the Claim S design already uses (RH2/RH3), though the extension's code is not checked. For each structure, each scenario, and each alpha in the CLAUDE.md grid {0, 0.01, 0.03, 0.1, 0.3, 1, 3}:
   - solve the class-entropy and drug-entropy soft-optimal schedules on the mean-field model;
   - evaluate each schedule's worst-scenario failure;
   - also solve the robust open-loop optimum and record its mechanism entropy.
5. **What the check predicts.** It predicts an OC-SAC advantage only if all three hold:
   - (P1) the robust optimum has mechanism entropy above zero;
   - (P2) class entropy's best alpha beats alpha = 0 on the worst-scenario metric by more than m = 0.01;
   - (P3) class entropy's best-over-alpha beats drug entropy's best-over-alpha by more than m.
6. **Freezing.** The predictions are written, hashed and frozen before any agent is trained on v3. If P1 or P2 fails on every structure, the training programme for this claim does not start, and "entropy buys no robustness on this family" is recorded as the result.
7. **Known gaps in the check.** It is open loop, so it describes the no-information end; closed loop with a lag lies between that end and the full-information end, where the optimum is deterministic. It uses a mixed schedule, while the agents sample one drug per quarter (Claim S). It uses one alpha, while the agents' alpha can depend on the state. Each gap is a way the prediction can miss, and each is disclosed.

### 1.4 Comparators, their published configurations, and parity

**Parity rule.**
- Every entropy-regularised agent is tuned over the CLAUDE.md candidate set: fixed {0, ..., 3} and learned c ∈ {0.77, 0.89} in its own entropy space, 10 val seeds, every run counted.
- Agents without a temperature get the same number of val configurations (17), drawn from a grid centred on their published configuration and fixed in the preregistration.
- All agents share the same val seeds, scenarios, evaluation episodes and training length L*.
- Every configuration below is "reported by" its authors, from the inbox files (not promoted). Promotion is the owner's.

**The comparators.**
1. **SAC with drug entropy**, the identical code path (entropy="action"). Already built.
2. **Decoupled discrete SAC**, critic entropy 0 (Asad, Babanezhad and Vaswani, arXiv 2509.09838; NeurIPS 2025 ARLET workshop). Its hyperparameter table is NOT EXTRACTED, so it is tuned on the CLAUDE.md set. Both critic constructions are already on the val curve.
3. **Hybrid SAC**, two temperatures (arXiv 1912.11077). No tuned configuration is published. It is tuned on the 7×7 grid of alpha_class × alpha_within, which exceeds the 17-run budget, so this is flagged as a parity exception for the owner. Under C2 it is the envelope, not a target to beat.
4. **Mechanism-level SAC** (pick the class with entropy, then a uniform drug): a tie check under exchangeability.
5. **MinRed** (UAI 2021, filed). No tuned discrete configuration was found. It is reimplemented and the weakening is stated.
6. **PPO with entropy bonus**: CleanRL ppo.py defaults (ent_coef 0.01, clip 0.2, GAE 0.95) and the RL Zoo CartPole/MiniGrid tables (inbox/2026-11-16-ppo-and-ppo-lagrangian.md). Rollouts are a whole number of 40-quarter episodes. ent_coef is tuned over the fixed grid.
7. **PPO-Lagrangian**: OmniSafe PPOLag.yaml (lambda_lr 0.035, multiplier init 0.001). The cost limit is restated in this problem's units. No discrete tuned configuration exists, and that is stated.
8. **DQN**:
   - the Weaver et al. 2024 evo_dm code defaults (lr 1e-4, batch 100, replay 10 000, gamma 0.99; code defaults, not a tuned table; inbox/2026-11-26-evodm-dqn-config.md);
   - the Kratz et al. 2025 Double DQN configuration (lr 1e-4, batch 512, buffer 1e6, tau 0.005, reported by; inbox/2026-11-28-next-round-baselines.md).
   - DQN is the deterministic, no-entropy control.
9. **Munchausen DQN or MVI(q)** with the Gym table (tau 0.03, alpha 0.9, lr 1e-3, batch 128; arXiv 2301.11476, reported by), run in both the action-entropy and the pushforward-entropy form.
10. **Planner-guided agents, applied identically to SAC and OC-SAC**:
    - HuRL (Procgen table lambda_0 0.99, alpha 0.5; arXiv 2106.02757);
    - QDagger-style distillation to the nominal-kernel replanner (grid lambda_0 ∈ {1, 3}, tau ∈ {0.1, 1}; arXiv 2206.01626).
    - The teacher sees only the observation and never the scenario. A teacher that saw the scenario would be privileged and illegal.
11. **Domain-randomised SAC at alpha = 0**, trained over S: the obvious robust non-entropy competitor.
12. **Memory variants** of SAC, OC-SAC and PPO: the observation stacked over 4 quarters. This answers "just give it memory".
13. **Non-learning references**: SW-UCB and D-UCB, tuned cycling, myopic greedy, uniform mixing over drugs, **uniform mixing over mechanisms** (the trivial hedge), and the robust open-loop planner.
    - Normalisation is against the replanning variant under noise, per CLAUDE.md.
    - If uniform mixing over mechanisms matches OC-SAC, the claim becomes "hedging, not learning", and that is reported.

### 1.5 Seeds, power, and the decision rule

**The primary contrast.** d = OC-SAC minus SAC in worst-scenario failure, paired by seed, on each of the three structures. Holm correction across structures at family level 0.05, one-sided. Equivalence margin m = 0.01, carried over from line B and not re-chosen.

**Sizing.** n is fixed from a dev pilot by line B's formula: sigma_d inflated by 1.2934, a cap of 63, and 80% power at |d| = m (runs/val_selection/selection_48000.txt, "sizing").
- Line B's noise-0 paired SD (0.0008) is not representative here. At noise 0.2 the val matched-temperature intervals over 10 seeds are several times wider; for example fixed 0.3 has [-0.0089, -0.0012] (same file).
- So set a floor of n = 20 per structure, with the formula able to raise n up to the cap.
- Supporting method: Colas, Sigaud and Oudeyer (arXiv 1806.08295) for the power formula; Agarwal et al. (arXiv 2108.13264) for IQM and probability of improvement. Both accessed 2026-12-05.

**"Beats every comparator".** An intersection-union rule: d against each non-nesting comparator must have its one-sided 0.025 upper bound below 0. Against Hybrid SAC and mechanism-level SAC, equivalence within m is the claim (C2).

**Test seeds.** Fresh test-tier ranges are needed: Claim A has used every test evaluation episode in [1000, 1299] (pending/2026-11-30-claim-a-next-test-design.md). The range is a seeds.yaml edit, which only the owner makes.

### 1.6 The nulls that count against OC-SAC

- **N0, before training.** P1 or P2 fails on the mean-field model. Recorded result: "entropy over mechanisms has no predicted robust value on the measured structures". No training follows.
- **N1, at test.** The interval of d lies inside (-m, m) on all three structures. Recorded result: "mechanism entropy bought no worst-case protection over drug entropy at tuned temperature under mechanism-level shocks". This is a negative result and is reported as one.
- **N2.** Domain-randomised SAC at alpha = 0, or uniform mixing over mechanisms, is not worse than OC-SAC. Recorded result: the gain is a hedge any agent gets, not a property of OC-SAC.
- **N3.** The memory variants erase the gap. Recorded result: the regime is characterised as needing a memoryless policy. This is reported and no other instance is searched for.

## 2. Claim A next step

- **Adopt pending/2026-11-30-claim-a-next-test-design.md, as written, as a new claim (A-acc).** It is not a third attempt at Claim A: the second-family preregistration bars a third attempt, and the owner decides whether that bar also covers A-acc.
- **Hypothesis.** The blind closure places interior crossings better than each crude predictor that already uses kappa: the gain×0.75, gain×1.25 and no-fold variants, plus the kappa-aware nulls N1 (noise-free-gap scaling) and N2 (relaxation time). The rule is intersection-union, one-sided 0.025, per-line paired medians.
- **Instances.** 4 settings drawn by a committed permutation from a lattice of unspent settings. The sigma grid is E5's half-octave grid up to 1.6. The analysis population is the interior lines, fixed from predictions alone.
- **Power.** Mac-side simulation before launch:
  - at least 0.80 power with the theory true;
  - at least 0.80 failure of the unscaled theory when a crude variant is true.
- **One addition** (report section 6 limitation): a known-effect calibration of the percentile-bootstrap coverage, run on a synthetic construction before unblinding.
- **Licensing.**
  - Pass: the E1 sentence.
  - Losing to a gain variant: "the closure's gain is not identified to within 25%".
  - Losing to N1 or N2: "the closure adds nothing over the noise-free gap".
- **Context.** Test 2 passed against the kappa-blind null (runs/claim_a/2026-11-29-claim-a-second-family/primary.json). Test 1 was inconclusive.
- **Cost.** About 21 node-hours on the cluster, or 6.6 for the minimal variant. These are planning estimates from the design file.

## 3. Claim S next step

- **Run pending/2026-11-30-claim-s-extension-design.md on dev seeds 0-99, families A-D, on the local CPU.** Steps: proof draft, then theory-checker, then adversarial review. Then script, cells and tests, which the owner commits. Then predict with the hash logged, then simulate, then score.
- **Hypotheses S-X1 to S-X5 as written:**
  - comonotone C gives a gap ≤ 0;
  - M = 2 at lam = 0 with opposite columns gives a gap ≥ 0;
  - sign(G2) predicts the sign;
  - the lam bound holds.
- **Power.** Per-family Bonferroni over 100 seeds. The detectable effect is "not measured"; an "unresolved" verdict is a reportable outcome.
- **Family E** (measured C) only after the owner promotes the sources.
- **Licensing.** A pass restricts Claim S's "fixed sign" to one-hot or comonotone C. A fail on R1 or R2 stops everything for an audit.
- **Link to OC-SAC.** If S-X2 or S-X3 shows harm under cross-resistance, per-quarter randomisation across mechanisms can raise failure. Any v3 instance with a non-one-hot C would then need the Claim S sign checked before OC-SAC's hedge prediction is trusted. This is why section 1 keeps C one-hot.
- **Then** a test-tier preregistration with fresh seeds.
- **Cost.** Order of 1-10 CPU-node-hours, not measured, local.

## 4. The reproduction rung

- **Proposal.** Replace the dead Weaver 2024 route (experiments/repro/weaver2024/VERDICT.md) with Nichol et al., "Steering Evolution with Sequential Therapy to Prevent the Emergence of Bacterial Antibiotic Resistance", PLoS Comput Biol 11(9): e1004493, 2015 (https://pmc.ncbi.nlm.nih.gov/articles/PMC4567305, accessed 2026-12-05, first 100 000 of 122 097 characters read).
  - It uses the same Mira et al. 2015 landscapes that Weaver used: 15 β-lactams, 16 TEM genotypes.
  - Code: github.com/Daniel-Nichol/EvolutionarySteering, Zenodo 10.5281/zenodo.27481.
- **Exact target** (reported by the authors, Table 3, r = 0, uniform initial distribution):
  - steering sequences that raise the likelihood of resistance: singles 129 of 225, pairs 2162, triples 33200;
  - sequences that lower it: 67, 960 and 13933.
  - Table 1 rows, e.g. AMP 0.62 with no steering → 0.25 (CPR) → 0.0 (AMP→CPR); CTX 0.17 → 0.04 → 0.0.
- **Tolerance, fixed before running.**
  - Counts: an exact integer match on all six. Sequences whose change in probability is within 1e-12 of zero are counted as ties, and if the paper's tie rule is not found ("source not reached"), the tolerance is widened only by the number of tied sequences.
  - Table 1 probabilities: within 0.005 of each two-decimal value.
- **Method.** Reimplement from the paper. Installing their code is a stop item; it may be read in a separate directory, and nothing from it is executed.
- **This changes the ladder.** Nichol's result is a Markov-chain steering result, not an RL result, so the ladder's "published RL drug-cycling result" wording changes. That is the owner's decision.
- **Rung 2 on the same shared ground.** Train DQN, SAC and OC-SAC on the 3-step steering MDP built from Nichol's chain, where the exact optimum is known from Table 1.
  - Target: each agent's learned probability of reaching the fittest peak is within 0.02 absolute of the published optimum, for the drugs Table 1 lists. A tie is the correct result.
  - The mechanism grouping (penicillins, cephalosporins, inhibitor combinations) is fixed from Mira's drug table before any run ("source not reached" for the exact table).
- **Rung 3, the bridge.** Mira landscapes plus occupancy coupling. Its uncoupled limit must reproduce rung 1 exactly.
- **Cost.** Local, minutes to hours.

## 5. Ordered plan

| # | Step | Where | Compute, order of magnitude | Gate |
|---|---|---|---|---|
| 0 | Fix the B1 seed collision; log the decisions/ lines | local | 0 | owner |
| 1 | Pre-training robust check (§1.3), on the frozen v3 parameters | local | under 1 node-hour (minutes per structure) | N0 stops the OC-SAC line |
| 2 | Nichol reproduction (rung 1') | local | under 1 | mismatch means report and stop |
| 3 | Claim S families A-D on dev | local | about 1-10 | proof review first |
| 4 | Finish the running 2026-12-05 lever diagnostics (dev) | local | about 10 | descriptive only |
| 5 | Claim A A-acc: code, nulls and severity simulation (Mac), then test | local, then cluster | 0, then about 21 | owner: seeds.yaml range and approval |
| 6 | v3 environment patch, and comparators implemented with tests | local | 0 (engineering) | owner applies the envs patch |
| 7 | Rung 2 on the Nichol MDP: DQN, SAC, OC-SAC | local | about 1-10 | a tie is expected |
| 8 | Dev pilot on v3: every agent, 20 dev seeds, for sigma_d and learned-rate checks | cluster | about 10^2 | sizing only |
| 9 | Val tuning: about 14 agents × 17 configurations × 10 seeds × 3 structures | cluster | about 10^3 (scaled from line B's 3-4 h per node per arm) | full table into the preregistration |
| 10 | Test: one launch per structure preregistration, n from step 8 | cluster | about 10^2-10^3 | owner approvals/<slug>.ok |

B1, if the owner keeps it, runs after step 0 as a check of the predictor's accuracy (about 10^1 node-hours) and licenses only its own fixed-temperature sentence.

## 6. The hostile reviewer's five strongest objections, with answers

1. **"Self-built benchmark; you added stochasticity so OC-SAC can win."**
   - The scenarios are mechanism-level because resistance is mechanism-level, and they are symmetric across mechanisms.
   - The pre-training check can fail (N0), and its verdict is frozen before training.
   - The full-observation tie (line B) is reported beside the result.
   - Shared ground comes through the Nichol rungs.
2. **"The adversary is tuned to punish class concentration, so the result is circular."**
   - The reward has no entropy or diversity term.
   - SAC loses only through the alpha·log n_c bias that the identity predicts in closed form.
   - The uniform-mechanism-mixing reference and the domain-randomised alpha = 0 agent test whether OC-SAC adds anything beyond the hedge (N2).
   - A heterogeneity-index stewardship cost is deliberately not used, because it would be circular. ICU antibiotic-heterogeneity studies exist as context only: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12729597/ and the ICHE study, accessed 2026-12-05.
3. **"Under-tuned baselines; and Hybrid SAC contains your method."**
   - Every comparator gets the same budget and seeds, starting from its published configuration, and every weakening is named (MinRed, PPO-Lagrangian, decoupled discrete SAC).
   - Under C2, the claim against Hybrid SAC is equivalence at one temperature instead of two. It is never "beats".
4. **"The instances were chosen after you saw outcomes."**
   - The three structures are the only measured ones promoted, taken whole, and (8,5,4,2,1) is excluded.
   - S and L come from the v3 grounding.
   - The go/no-go gate reads predictions only, never measurements, and is disclosed.
   - Every test is one launch.
5. **"Memory removes the need for a stochastic policy, and Claim S shows randomisation can harm."**
   - Frame-stacked memory variants are comparators, and N3 makes a memory win a reported characterisation.
   - The worst-case metric values randomisation before detection, even with memory.
   - C is one-hot in the primary analysis. Cross-resistant C waits on the Claim S sign results.

## 7. The cheapest dev-tier check that would falsify the central bet

Step 1: the mean-field robust soft-optimum check (§1.3, P1-P3). It is local, takes minutes, and trains no agent. The bet is falsified if, on all three structures, either of these holds:
- the best alpha > 0 class-entropy schedule does not beat alpha = 0 on worst-scenario failure by more than 0.01;
- it does not beat the best drug-entropy schedule by more than 0.01.

The second cheapest check is already running: lever (ii) of decisions/2026-12-05-oc-sac-vs-sac.md, which evaluates line-B-style checkpoints on perturbed kernels.
- If OC-SAC minus SAC contains 0 on every perturbed kernel at the val-selected temperatures, the robustness route is weakened.
- It is not killed, because those agents were trained at temperatures tuned for the nominal kernel.

## Prior work

- **Nearest prior work on the robustness bet:** Eysenbach and Levine, ICLR 2022. It covers maximum-entropy RL in general, not entropy over action classes.
- **Prior work on class-level entropy:** MinRed (UAI 2021) and the one-shot class-size identity (cited in the B1 draft) cover class-level entropy without the robust sequential claim.
- **PRE-EMPTS:** none found in this pass. Searching stopped early at the coordinator's instruction.

## Sources

- Eysenbach and Levine 2022, arXiv 2103.06257: https://www.arxiv.org/abs/2103.06257 and ICLR poster https://iclr.cc/virtual/2022/poster/6782, accessed 2026-12-05
- Nichol et al. 2015, PMC4567305: https://pmc.ncbi.nlm.nih.gov/articles/PMC4567305, accessed 2026-12-05
- Singh, Jaakkola and Jordan 1994: https://mlanthology.org/icml/1994/singh1994icml-learning, accessed 2026-12-05
- Colas et al., arXiv 1806.08295: https://arxiv.org/abs/1806.08295v2, accessed 2026-12-05
- Agarwal et al., arXiv 2108.13264: https://arxiv.org/abs/2108.13264v4, accessed 2026-12-05
- AHI and entropy in a German ICU, PMC12729597: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12729597/ and the ICHE antibiotic heterogeneity study: https://resolve.cambridge.org/core/journals/infection-control-and-hospital-epidemiology/article/impact-of-antibiotic-heterogeneity-by-periodic-antibiotic-monitoring-and-supervision-strategy-at-two-units-with-different-prevalences-of-multidrugresistant-organisms/3246F4BA0515570255706054A140B2D1, accessed 2026-12-05

Repository files this rests on: runs/line_b/score_line_b_20261130_142814.txt; runs/val_selection/selection_48000.txt; pending/2026-11-30-b1-matched-temperature-draft.yaml; pending/2026-11-30-claim-a-next-test-design.md; pending/2026-11-30-claim-s-extension-design.md; experiments/predict_entropy_gap.py; experiments/observation_wrappers.py; experiments/repro/weaver2024/VERDICT.md; decisions/2026-12-05-oc-sac-vs-sac.md; the inbox files cited above (not promoted).
