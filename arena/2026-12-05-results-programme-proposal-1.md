# Proposal: results programme, 2026-12-05

Filed verbatim by the session from the proposer's report (the proposer role has no file-writing tool). Numbers marked "runs/" were read from the named file in the proposer's session. Everything else is a planning estimate or "reported by" a cited source, and "source not reached" marks claims the proposer did not verify.

## Recommendation in one paragraph

Stop trying to make mechanism entropy pay in a fully observed MDP. There a deterministic optimal policy exists, and line B shows the tie that follows (runs/line_b/score_line_b_20261130_142814.txt: mean d -0.0001, 95% interval [-0.0007, +0.0006], equivalent within m = 0.01).

Move the OC-SAC question to a regime where theory says the optimal policy must be randomised, and where the payoff depends on the policy only through its mechanism marginal. That regime is a robust MDP whose uncertainty acts per mechanism and per state: a worst-case importation of resistance into one mechanism class each quarter, chosen against the prescribing distribution but not against the drug actually drawn.

The bet, stated so it can lose: entropy should sit on the statistic the payoff actually depends on, which here is the mechanism marginal. Three predictions follow:
- mechanism entropy beats drug entropy under a mechanism-level adversary;
- drug entropy does at least as well under a drug-level adversary;
- the two tie under stochastic, non-adversarial importation.

All three are frozen before any training, and they are checked first by a pre-training predictor.

In parallel:
- Claim A gets the pending intersection-union severity test.
- Claim S runs its committed dev-only cross-resistance simulation.
- Rung 1 is replaced by an exact, deterministic reproduction of Nichol et al. 2015. It is a published planning result, not RL. That changes a ladder definition, so it is the owner's decision.

## (1) OC-SAC

### 1.1 The design (B2: "robust stewardship under mechanism-level importation")

**Environment.** A v3 environment with one added kernel component; I assume the v3 arena allows it. The patch goes to ocmdp/envs/ and is applied by the owner. After each quarter's drug is drawn, an importation of size eta raises the resistance of one mechanism j_t.
- j_t is chosen by an evaluation adversary that sees the state s_t and the agent's action distribution pi(.|s_t), but not the sampled drug.
- The preregistered primary adversary is myopic. It maximises the next-quarter expected failure given s_t and pi(.|s_t). That is exact and cheap per step.
- A planning adversary, which best-responds to the frozen agent policy using the repository's replanner over adversary actions, is a secondary.
- The environment receives pi(.|s) beside the sample. A deterministic policy passes a one-hot distribution.
- eta = 0 recovers ToyOCMDPEnv bitwise; this is tested.

**Three crossed arms, all preregistered together:**
- (M) mechanism-level adversary, as above;
- (D) drug-level adversary: the importation hits a single drug's specific resistance, as with a drug-specific enzyme or supply disruption, so drugs in the same class are no longer interchangeable for the payoff;
- (S) stochastic importation: j_t uniform and independent of pi, so a deterministic optimum exists again.

**Instances.** The three measured class structures already fixed in pending/2026-11-30-b1-matched-temperature-draft.yaml: (5,4,3,3,3,2,2,1,1), (5,3,2,1,1,1,1,1,1,1) and (3,3,2,1,1,1,1,1,1,1). C is one-hot, which keeps the case Claim S signs (sampling does not hurt; see section 3). Every other parameter is as in line B. (8,5,4,2,1) is dev-only, because its val curve has been seen.

**eta.** Fixed by a rule read from predictions alone, as B1 fixed alpha: the smallest eta in a preregistered grid at which the robust planner's value of randomisation (section 7a) is at least 2m on every structure.

### 1.2 The pre-training argument (checkable before any agent trains)

1. **Randomisation is necessary under (M).** The adversary responds to pi(.|s), so this is an s-rectangular robust MDP. For such sets an optimal robust policy can be stationary and Markov but need not be deterministic (Wiesemann, Kuhn and Rustem 2013, as reported by Goyal and Grand-Clément, arXiv 1811.00215; the theorem statement in the original was "source not reached"). Under (S) the uncertainty does not depend on pi, so a deterministic optimum exists and a tie is predicted, as in line B.
2. **The mechanism marginal is a sufficient statistic of the payoff under (M).** Importation into mechanism j costs the same whichever drug of class j was drawn. Expected failure therefore depends on pi only through psi#pi. This parallels security games, where the defender's coverage marginal over targets, not the distribution over schedules, determines payoff (Kiekintveld et al. 2009; the compact-representation detail was "source not reached" in full text).
3. **Drug entropy adds a payoff-irrelevant tilt.** H(drug) = H(class) + E_c[H(drug | class)]. The soft-optimal drug-entropy policy has mechanism marginal proportional to n_c exp(Q_c / alpha). The OC-SAC policy has marginal proportional to exp(Q_c / alpha). Drug-entropy SAC is OC-SAC plus a bonus of alpha log n_c (the identity is already in decisions/2026-11-23.md and in Wright 2026, eq. 22). In a game this is the logit response's well-known failure of clone invariance, the Debreu duplicate-alternative problem.
4. **Why tuning does not erase the tilt.** Against a policy-aware adversary, alpha cannot go to 0: a greedy actor becomes deterministic and is exploited, so some entropy is needed for stability and for the hedge. Each agent's achievable marginals form a one-parameter curve in alpha:
   - OC-SAC: exp(Q_c / alpha), which reaches mechanism-uniform hedging at large alpha;
   - SAC: n_c exp(Q_c / alpha), which is pulled toward large classes at every alpha > 0.

   If the robust-optimal marginal lies nearer the OC-SAC curve than the SAC curve, the gap survives per-agent tuning.

   **Checkable.** Extend experiments/predict_entropy_gap.py with the adversary in the loop. For each structure, arm and fixed-grid alpha, compute the soft fixed point and its exploitability, then min over alpha per agent.

   **Frozen prediction.** Under (M), min_alpha(OC-SAC) − min_alpha(SAC) ≤ −m. Under (D), the sign is reversed or the gap is within m. Under (S), the gap is within m. If the predictor does not say this, the bet stops before any training (section 7).

### 1.3 Comparator set, each tuned at parity

**Parity protocol for every agent.** The same val seeds (10), the same structures, the same evaluation episodes and adversary, and the same training length. The length is fixed by a new dev step 1 at temperatures above 0, as report section 7 already requires. Every agent also gets the same number of val runs: 17 configurations × 10 seeds, the CLAUDE.md count.
- Entropy-regularised agents use the CLAUDE.md fixed and learned candidate set in their own entropy space.
- Agents without an entropy temperature get their published configuration plus a 17-point grid around their one or two most sensitive parameters, fixed in the preregistration.

| Comparator | Configuration source (reported by) | Parity tuning |
|---|---|---|
| Drug-entropy discrete SAC, coupled and decoupled critic | Christodoulou 2019 via inbox/2026-11-16-discrete-sac.md; decoupled with critic entropy 0 (Asad et al., arXiv 2509.09838, appendix table not extracted; inbox/2026-11-28) | CLAUDE.md set, both critics; already in the val machinery |
| Mechanism-level SAC (pick a class with action entropy, then a drug uniformly within it) | none published; construction from Growing Action Spaces' parent map (ICML 2020, inbox/2026-11-29-baselines-icml.md) | CLAUDE.md set. Predicted to tie OC-SAC under (M) and to lose under (D); a tie under (M) is reported as "parametrisation, not objective" |
| Hybrid / two-level SAC, alpha_class H(class) + alpha_within E[H(drug \| class)] | Delalleau et al. arXiv 1912.11077, eq. 2; no tuned table (inbox/2026-11-29-baselines-arxiv.md) | Nests both agents. 17 grid points drawn from the CLAUDE.md product grid, fixed in the preregistration. Under (M) its selected alpha_within is predicted near 0. If it wins with alpha_within > 0, the sentence becomes "two-level entropy", and that is reported. |
| SD-SAC (stable discrete SAC) | inbox/2026-11-26-sd-sac.md (configuration not re-read this session; source not reached) | CLAUDE.md set |
| MinRed SAC (UAI 2021) | no tuned discrete configuration found (inbox/2026-11-28) | CLAUDE.md set plus its redundancy weight. Disclosed as untuned at source. |
| PPO with drug-entropy bonus | SB3/CleanRL defaults (source not reached this session); CEE's table gives entropy coefficient 0.2 on Maze/MiniGrid (arXiv 2501.14543, inbox/2026-11-28) | 17-point grid over the entropy coefficient and learning rate |
| PPO-Lagrangian (only if v3 has a treatment-cost constraint) | Safety-Gym configuration (Ray et al. 2019; source not reached) | the same grid as PPO, with the same cost budget as OC-SAC's reserve constraint |
| CEE (PPO-based, MIT code) | Table 4 of arXiv 2501.14543 | its published table plus a grid on threshold tau. Code reviewed in a separate clone before use (CLAUDE.md). |
| DQN | evo_dm defaults (Weaver et al. PNAS 2024; code defaults, not a tuned table, inbox/2026-11-26-evodm-dqn-config.md); Kratz and Adamczyk ICLR 2025 Double-DQN Table 2 as a second source | grid over learning rate and epsilon schedule. Evaluated greedy, hence one-hot and exploitable under (M), which is reported as such. Also evaluated Boltzmann at a tuned temperature, so it is not a strawman. |
| EXP3 over mechanisms and EXP3 over drugs (adversarial bandits, Auer et al. 2002) | standard learning rate from the bound (source not reached this session) | 17-point grid over the learning rate. The natural non-RL hedge against an adversary. |
| SW-UCB and D-UCB (Garivier and Moulines 2011, filed) | window and discount from the paper (source not reached) | 17-point grid |
| Robust planner: per-quarter stage-game LP (maximin over the mechanism marginal) inside the replanner | none; it is a reference, not tuned | none. It is the normaliser under (M) and (D), in the role the every-quarter replanner plays in line B. Under noise it is called "replanning" and is not described as an upper bound. |
| Tuned cycling, myopic greedy, uniform over drugs, uniform over mechanisms | existing heuristics | tuned cycling as already tuned in line B's references |

I omit QDagger, HuRL, RLPD, JSRL, TD3+BC, BPQL and MAMBA from the primary set. They are planner-guidance methods and orthogonal to the entropy-space question. If the owner wants them, they are applied identically to SAC and OC-SAC as a wrapper arm. Adding or dropping any comparator is the owner's decision.

### 1.4 Primary metric, margin, seeds and power

**Primary metric.** The expected failure rate per decision of the stochastic policy under the arm's evaluation adversary, on the tier's evaluation episodes. It is reported as the share of the robust replanner's gain over uniform-over-drugs. At equal treatment cost: if v3 models drug cost, every agent runs under the same Lagrangian cost budget and realised cost is reported beside the metric. If it does not, "equal cost" means one drug per quarter, as in line B, and the sentence says so.

**Margin.** m is fixed on dev baselines before any agent runs, as the same fraction of (uniform − robust replanner) that line B used (0.079, runs/line_b/score_line_b_20261130_142814.txt line 4), with line B's floor rule: the gap must be at least 2m.

**Primary contrast.** Per structure, paired OC-SAC − SAC, each at its own val selection, under arm (M). One-sided paired t-test at 0.05, Holm across the three structures. Secondary contrasts, preregistered with predicted signs:
- (D): OC-SAC − SAC ≥ −m;
- (S): equivalence within m;
- (M): OC-SAC against every other comparator, as an intersection-union rule. "Beats every comparator" needs all of them to reject.

**Seeds.** n is sized as line B did, from the val selections' SDs with the 1.2934 inflation: n = ceil(((z_0.975 + z_0.8) σ_d / m)^2), minimum 10, cap 63. The toy's paired SD at noise 0 was 0.0008 (runs/val_selection/selection_48000.txt, sizing line). Under the adversary the SD is not measured, and n comes from val.

**Seed ranges.** Training seeds are new test-range seeds not used by line B or B1 (both used 1000–1029). Evaluation episodes need an owner-made range in seeds.yaml, because Claim A has consumed test episodes 1000–1299.

### 1.5 The null that counts against it

- **Refuted:** under (M), at each agent's tuned temperature, OC-SAC is not lower than SAC on at least 2 of 3 structures (Holm).
- **Mechanism is wrong even if (M) passes:** OC-SAC also wins under (D) by more than m. Then "entropy on the sufficient statistic" is not why it wins, and the (M) win is reported without that explanation.
- **Contribution is a parametrisation, not an objective:** mechanism-level SAC or Hybrid SAC ties or beats OC-SAC.
- **Not useful as a method:** EXP3-over-mechanisms or the robust planner beats every learned agent. That is reported as such.

Each outcome is reported as a result.

## (2) Claim A next step

Adopt pending/2026-11-30-claim-a-next-test-design.md section 5 as written. Its most important element is E1: an intersection-union rule in which the closure must beat its own variants (gain ×0.75, gain ×1.25, no-fold) and two kappa-aware nulls (N1, noise-free-gap scaling; N2, relaxation time), paired per line, one-sided at 0.025. It adds:
- E3: interior lines fixed from predictions alone;
- E4: a random draw of 4 settings from a committed lattice;
- E5: a half-octave sigma grid up to 1.6;
- the pre-launch power and severity gate.

**One addition: calibrate the bootstrap on a known effect before launch.** Report section 6 lists this as missing. Plant a closure with a known error, for example the theory shifted by log 1.25. The rule must fail it in at least 80% of simulations and pass the true curve in at least 80%. Cost is 0 cluster hours; it runs on the Mac.

**Hypothesis and population.** The blind closure places interior crossings closer than every kappa-aware crude predictor, on drawn settings.

**Seeds and power.** 200 episodes per cell, with the line count set by the E1a/E1b simulation gate.

**Prerequisites and status.** The design notes that a third Claim A attempt is barred, so this is a new claim (A-acc), and whether to run it is the owner's decision. It needs fresh test episodes, which means an owner edit to seeds.yaml.

**Licensing.**
- Pass: the E1 sentence, "closer than the same closure with its gain off by 25%, or without folding, and than two kappa-aware nulls".
- Fail against V1 or V2: "gain not identified to within 25%".
- Fail against N1 or N2: "the closure adds nothing over the noise-free gap".

**State of the earlier tests.** The first held-out test was inconclusive (report 3.1). The second family is reported in pending/ as a pass on runs/claim_a/2026-11-29-claim-a-second-family/primary.json; I did not re-read that file, so its numbers are not restated here.

**Cost** (pending/ planning estimate): about 21 node-hours, or about 6.6 in the minimal variant.

## (3) Claim S next step

Run pending/2026-11-30-claim-s-extension-design.md in its stated order:
1. proof draft;
2. theory-checker;
3. adversarial review;
4. committed script, cell file and tests;
5. predict, with its hash logged before simulate;
6. simulate on dev seeds 0–99, local CPU, 58 cells in families A–D;
7. score;
8. run-auditor and adversarial reviewer.

**Hypotheses.**
- S-X1: comonotone C gives a gap ≤ 0.
- S-X2: M = 2, lam = 0, opposite monotone columns give a gap ≥ 0.
- S-X3: sign(G2).
- S-X4: the lam bound.

**Power.** None is set in advance. All 100 dev seeds are used from the start, with Bonferroni within each family, so there is no optional stopping.

**Licensing.**
- Pass: Claim S's fixed sign extends to comonotone C, and the harmful sign is located (S-X2/X3).
- Fail: R1–R6 as written. R6 ("the harmful sign was not observed") is a reportable negative.

**Link to OC-SAC.** Claim S prices the cost of drawing a random drug each quarter. B2's primary instances therefore use one-hot C, where the frozen preregistration's sign makes sampling harmless. A cross-resistant B2 instance would inherit Claim S's sign question, and is secondary at most.

**Family E (measured C).** Waits for the owner to promote the data.

**Then.** A test-tier preregistration on the cells that resolved, with a new dated file and approval.

**Cost.** Local; not measured beforehand, plausibly about 1 CPU-node-hour or less (estimate).

## (4) The reproduction rung

Weaver et al. 2024 stays "not reproduced" (experiments/repro/weaver2024/VERDICT.md).

**Proposed substitute for rung 1, which is the owner's ladder decision: Nichol et al. 2015, PLoS Comput Biol 11(9): e1004493 (PMC4567305, accessed 2026-12-05).**

The model is an SSWM biased random walk on the 15 empirical E. coli β-lactam landscapes of Mira et al. 2015 (16 genotypes, N = 4). Transitions to fitter neighbours are proportional to (Δf)^r, with r = 0 for the main results. The computation is deterministic: no seeds and no training.

**Exact targets (reported by the authors, Table 3).** The number of steering sequences that increase the probability of the most-resistant genotype under the final drug:
- singles: 129 of 225;
- pairs: 2162 of 3375;
- triples: 33,200 of 50,625.

**Secondary targets (Table 1).** No-steering probabilities, for example AMP 0.62 and CTX 0.17; the best single-steering values, for example CPR before AMP gives 0.25; and AMP→CPR gives 0.0.

**Tolerance, fixed now.**
- The integer counts must match exactly at r = 0, with "increase" meaning a strict inequality beyond 1e-12, stated before running.
- Table 1 values must match to the printed 2 decimals.
- At r = 1 the authors report changes under 2%; that is the r = 1 tolerance.

**Data and code.** The Mira 2015 landscape data (doi 10.1371/journal.pone.0122283) is a DATA item to promote; whether its values are tabulated in machine-readable form was "source not reached". The model is reimplemented from the equations. The authors' GitHub code is not run, per CLAUDE.md.

**Shared ground: rungs 2 and 3 on the same landscapes.**
- **Rung 2 (control).** An MDP choosing one of the 15 drugs per step on the Nichol chain. Classes are fixed before any run by the drugs' published pharmacological classification; that classification was not checked this session (source not reached). OC-SAC against SAC, with a tie predicted, since a deterministic optimum exists.
- **Rung 3 (bridge).** The same chain with an occupancy-weighted landscape f_t = Σ_a μ_t(a) f_a, plus the delay. Test that lam = 0 and delay = 0 reproduce the rung-1 counts bitwise. That makes "published setup plus occupancy coupling" literal.

**What this licenses.** This rung reproduces a published planning result, not an RL result. If the owner keeps "RL" in rung 1, then no RL drug-cycling result with a fixable target was found: Weaver is blocked, and Engelhardt JMLR 2020 is a dosing problem with no landscape-cycling target. The ladder then stays at "not reproduced", and only the Nichol rung is claimed, worded as a planning reproduction.

**Cost.** Seconds to minutes, local.

## (5) Ordered plan with compute

| # | Step | Where | CPU-node-hours (order of magnitude) | Gate |
|---|---|---|---|---|
| 0 | Nichol 2015 reimplementation and exact-count check | local | ~0.01 | owner promotes the Mira data |
| 1 | Claim S proof, script, tests, predict, simulate (dev) | local | ~1 (not measured) | proof review, owner commit |
| 2 | B2 pre-training predictor: robust-planner value of randomisation, and soft fixed points for both entropy spaces in arms M, D and S (section 7a) | local | ~0.1–1 | owner applies the v3 adversary patch to ocmdp/envs/ |
| 3 | B2 cheapest training falsifier on dev (section 7b) | local or 1 node | ~1–10 | step 2 predicted a gap |
| 4 | Claim A-acc scorer, nulls, power/severity simulation, bootstrap calibration | local | ~0.1 | owner says yes to A-acc |
| 5 | B1 as drafted, if the owner freezes it (3 launches × 2 agents × 10 seeds at 48k) | cluster | ~10 (the draft's estimate of 3–4 h per launch) | freeze and approval |
| 6 | Comparator implementation, then a dev step-1 length check at temperatures above 0 (report section 7) | local, then cluster | ~10 | tests pass |
| 7 | B2 val tuning: about 13 agents × 17 configurations × 10 seeds, on one val structure per arm | cluster | ~10^2–10^3; tune on one structure and freeze, rather than per structure | step 6 |
| 8 | Claim A-acc test-tier runs | cluster | ~21 (minimal ~6.6) | new preregistration, seeds.yaml range, approval |
| 9 | Rungs 2–3 on the Nichol bridge | cluster | ~10 | step 0 matched |
| 10 | B2 test: one launch per preregistration, 3 structures × 3 arms | cluster | ~10^1–10^2 | val table in a committed preregistration, approval |

Planning note: line B's arm took about 3–4 node-hours for 2 agents × 10 seeds × 2 noises at 48k (draft compute line), which is roughly 0.1 node-hour per training run. Nothing in this table is measured. No test launch precedes its dev and val steps. Steps 0–4 need no cluster.

## (6) The hostile reviewer's five strongest objections

1. **"You built an adversary that rewards mechanism-level randomisation."** Answered by the crossed design. The same frozen theory predicts a reversal or tie under a drug-level adversary (D) and a tie under stochastic importation (S). A method tuned to win would not predict its own loss. The claim is the interaction, "entropy on the payoff's sufficient statistic", with OC-SAC as one case. eta comes from a rule on predictions alone, and the structures are the three measured ones, taken whole.
2. **"A deterministic optimal policy exists, so entropy is decoration."** True for line B, and reported there as a tie. Under s-rectangular, policy-aware uncertainty, deterministic policies can be strictly suboptimal (Wiesemann et al. 2013, per Goyal and Grand-Clément). Step 7a measures this value of randomisation with the planner before training. If it is below 2m, B2 is not run.
3. **"Self-built benchmark, no shared ground."** Rung 1 becomes an exact integer reproduction of Nichol 2015, and the bridge recovers those integers bitwise when the coupling is switched off. Until rung 1 is stood on, the wording stays "outperforms the strongest baselines that could be constructed, tuned at parity".
4. **"Under-tuned baselines; and OC-SAC is just mechanism-level SAC, a known identity."**
   - Every comparator gets 17 configurations × 10 val seeds with its published configuration cited. Where none exists (MinRed, Hybrid SAC, mechanism-level SAC) the preregistration says so.
   - Hybrid SAC nests both agents and is the strongest honest form.
   - The identity and the large-class bias are prior art: Wright 2026, MinRed, and logit-response clone dependence (Debreu 1960; Liu et al. ICLR 2025). They are cited and not claimed.
   - What is claimed is the predicted task-performance consequence in a sequential robust problem.
   - A tie with mechanism-level SAC is reported as "parametrisation, not objective".
5. **"A policy-aware adversary is unrealistic for bacteria."** The design is a worst-case guarantee in the robust-MDP and security-game sense (Nguyen et al. AAAI 2013 for quantal-response attackers). It is reported as "failure rate guaranteed against any importation sequence in the set", never as average-case superiority. Arm (S) carries the realistic average case and is predicted to tie.

   The reviewer's next point: "it only shows entropy helps against the adversary, which EXP3 also does." EXP3 and the robust planner are in the comparator set, and losing to them is a reportable outcome.

## (7) The cheapest dev-tier check that falsifies the central bet

**(a) Before any training, on the Mac, after the owner applies the adversary patch.**
- On (8,5,4,2,1) at dev and on the three structures' predictions, compute two quantities:
  - V_rand − V_det: the robust replanner with the stage-game LP, against the best deterministic replanner under arm (M), at the eta grid;
  - min_alpha of predicted exploitability for each entropy space, over {0, 0.01, 0.03, 0.1, 0.3, 1, 3}, in arms M, D and S.
- The bet is falsified if either:
  - V_rand − V_det < 2m at every eta; or
  - the predicted min_alpha gap (OC-SAC − SAC) under (M) is not ≤ −m.
- Cost: minutes to an hour.

**(b) First training check, if (a) passes.**
- Dev seeds 0–4, structure (8,5,4,2,1), arms (M) and (D).
- Both agents at fixed alpha {0.1, 0.3, 1}, 12k decisions: 2 agents × 3 alpha × 5 seeds × 2 arms = 60 runs, local.
- The bet is falsified if, under (M), no alpha gives a paired 95% interval below 0 for OC-SAC − SAC, or the best-alpha OC-SAC is not below the best-alpha SAC.
- It is also falsified if (D) shows OC-SAC below SAC by more than m, because that means the predicted mechanism is not the cause.
- Everything here is a dev diagnostic and is logged in decisions/ before it runs.

## Prior work

**Read in this session:**
- Nichol et al. 2015, PLoS Comput Biol, PMC4567305 (accessed 2026-12-05).
- Eysenbach and Levine, "Maximum Entropy RL (Provably) Solves Some Robust RL Problems", ICLR 2022, arXiv 2103.06257 (abstract-level, accessed 2026-12-05). It is the closest precedent for "entropy as robustness". Its disturbance set is defined by the entropy itself, so it does not pre-empt the choice of entropy space.
- Liu, Gemp, Marris, Piliouras, Heess and Lanctot, ICLR 2025, arXiv 2502.20170: redundancy-robust solution concepts. Tagged RELATED; its definitions were "source not reached".
- Nguyen et al., AAAI 2013 (SUQR).
- Kiekintveld et al., AAMAS 2009 (compact security games).

**Cited from earlier inbox files or reports:** Wright 2026 (eq. 22, eq. 28), MinRed UAI 2021, Hybrid SAC, Growing Action Spaces, decoupled discrete SAC, CEE, evo_dm, and Wiesemann, Kuhn and Rustem 2013 via Goyal and Grand-Clément (arXiv 1811.00215).

**Not found:** a PRE-EMPTS hit for a mechanism-level entropy space evaluated under mechanism-level robust uncertainty. I spent only a few searches on this, so a lit-scout pass should confirm it before any preregistration.

## Caveats for the coordinator

- The B1 draft fixes alpha = 3. In the val file, on (8,5,4,2,1) at noise 0, both agents learned 0 of 10 at fixed 3 (runs/val_selection/selection_48000.txt). Read with the B1 draft's own disclosure that alpha 3 is where both agents fail far more than at their best, any B1 sentence describes agents that did not learn. That weakens what B1 licenses, and the owner should weigh it before freezing.
- Adding comparators, changing rung 1, the v3 adversary patch, seeds.yaml ranges, and every freeze and approval are owner decisions.

Sources:
- Nichol et al. 2015, PMC4567305: https://pmc.ncbi.nlm.nih.gov/articles/PMC4567305
- Eysenbach and Levine, arXiv 2103.06257: https://www.arxiv.org/abs/2103.06257
- Goyal and Grand-Clément, arXiv 1811.00215: https://arxiv.org/pdf/1811.00215v3
- Wiesemann, Kuhn and Rustem 2013, EPFL record: https://infoscience.epfl.ch/handle/20.500.14299/100036
- Liu et al., arXiv 2502.20170: https://arxiv.org/abs/2502.20170
- Nguyen et al., AAAI 2013: https://ojs.aaai.org/index.php/AAAI/article/view/8599
- Kiekintveld et al. 2009: https://www.cs.utep.edu/kiekintveld/papers/2009/kjtpot-massive-security-games.htm
- Engelhardt, JMLR 2020: https://jmlr.org/papers/v21/19-546.html
