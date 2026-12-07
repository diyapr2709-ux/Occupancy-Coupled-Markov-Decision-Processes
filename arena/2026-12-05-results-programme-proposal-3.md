# Results programme proposal: mechanism entropy as a hedge, tested as a dissociation and gated by a prediction made before training

Filed verbatim by the session from the proposer's report (the proposer role has no file-writing tool). Every number is quoted from a named file under runs/ or marked as a planning estimate. Anything the proposer could not verify is marked "source not reached".

## 0. Problems found in the inputs and the criteria

- **B1 seed collision, which blocks the B1 draft as written.** `pending/2026-11-30-b1-matched-temperature-draft.yaml` assigns test seeds 1010–1019 and says "no other run has used these". `runs/val_selection/selection_48000.txt` (arms block) records that the line-B matched-oc-sac arm was launched on seeds 1010–1019 and matched-sac on 1020–1029. B1 needs new seeds before anyone freezes it.
- **No fresh test evaluation episodes.** `pending/2026-11-30-claim-a-next-test-design.md` §1 says Claim A has used every test-tier evaluation episode in [1000, 1299]. Every new test below therefore needs a new seeds.yaml range, which only the owner can add.
- **Criterion 1 contradicts the protocol.** It asks for OC-SAC to beat "every comparator above", which includes the full-information planner and its replanning variants. Under CLAUDE.md the planner is an upper bound at sigma = 0, and under noise the replanner is the normaliser. Nothing can be predicted to beat an upper bound. I therefore read "every comparator" as every learned and heuristic comparator, with the planners kept as references. The one exception is the nominal (misspecified-model) planner in the robustness arm, which is a fair competitor; I do not predict a win over it.
- **"At equal treatment cost" cannot be tested yet.** No drug cost is modelled, and every policy gives one drug per quarter. That clause waits for the v3 cost term.

## 1. OC-SAC: where mechanism entropy is predicted to win

### Why line B tied
When drugs within a class are exchangeable, SAC equals OC-SAC plus a reward bonus of alpha·log n_class(a). This identity was recorded in decisions/2026-11-23.md and is published in one-shot form (Wright 2026, eq. 22 and 28, per `inbox/2026-11-30-b1-preempts-recheck.md`).

So the gap at tuned temperatures is min over alpha of J_SAC minus min over alpha of J_OC. It can be non-zero only if both of these hold:
- (a) each agent's tuned alpha is materially above 0;
- (b) at the optimum the mechanisms are close to indifferent, so the log n bonus actually moves the policy.

Neither held on line B. The realised entropy shares were 0.0001 for OC-SAC and 0.0123 for SAC, and B was 0.0048 for OC-SAC against m = 0.01 (`runs/val_selection/selection_48000.txt`, bias-bound lines). The outcome was "equivalent": mean d −0.0001, 95% [−0.0007, +0.0006] (`runs/line_b/score_line_b_20261130_142814.txt`, line 15).

In a known-model, expected-cost problem where the policy has the memory it needs, no entropy regulariser can beat the unregularised optimum. Both (a) and (b) can hold only when the world the agent is evaluated in differs from the one it was trained in, or under an adversary. I propose a test of that case, built so that it can fail in either direction.

### Design B-R: robustness dissociation
- **Training world.** The nominal model: the textbook class map (one-hot C), the line-B parameters, and noise 0.
- **Evaluation world.** Two families of kernels, each fixed and hashed before any training on its cells:
  - **E_mech (mechanism-level misspecification):**
    - importation shocks, where a resistant strain carrying one mechanism arrives and raises r_m;
    - cross-class spillover taken from measured cross-resistance matrices (Maltas & Wood 2019, Podnecky 2018, pending the owner's promotion of the data entries), using the M1/M2 mappings from the Claim S extension design.
  - **E_drug (within-class heterogeneity):** drugs in the same class get different on-mechanism coefficients, with the spread taken from the same measured panels.
  - These are evaluation wrappers. If the owner applies the v3 patch they live there; that arena decides the environment.
- **Prediction (two-sided):**
  - On E_mech, OC-SAC fails less than SAC at each agent's tuned temperature.
  - On E_drug, SAC fails no more than OC-SAC, because drug entropy spreads within classes and that hedges within-class heterogeneity, while OC-SAC's within-class choice is unregularised.
  - Predicting a crossover is a much more severe test than predicting a win.

### The argument checkable before training
1. **Extend the mean-field predictor.** `experiments/predict_entropy_gap.py` is the frozen B1 predictor. A new script under experiments/ would, for every alpha in the protocol grid {0, 0.01, 0.03, 0.1, 0.3, 1, 3}:
   - compute the soft-optimal policy under the nominal model in each entropy space;
   - evaluate it on every kernel in E_mech and E_drug;
   - report the predicted tuned gap, min over alpha of J_SAC minus min over alpha of J_OC, for each family.
2. **Gate, written down before any agent is trained on the B-R cells.** B-R goes ahead only if, on E_mech, both of these hold:
   - OC-SAC's predicted argmin alpha is greater than 0;
   - the predicted tuned gap magnitude is at least m = 0.01. This is line B's margin, fixed before any outcome.

   The E_drug prediction is recorded whatever its sign. If the gate fails, the result is reported as "mechanism entropy has no robustness value here, so action entropy suffices". It is not tuned around.
3. **Interaction with Claim S.** The Claim S extension (S-X2) says that under cross-resistant C, iid sampling can raise failure. The predictor has to carry that sign, because a stochastic hedge can be harmful under measured C. This is a real way for the bet to fail.
4. **Theory note (optional).** Eysenbach & Levine (ICLR 2022), "Maximum Entropy RL (Provably) Solves Some Robust RL Problems", show that a MaxEnt policy optimises a robust objective over a reward-perturbation set that its entropy term defines. Carried over to pushforward entropy, that would make OC-SAC robust to reward perturbations that depend only on the mechanism. I recalled this paper but did not fetch it (source not reached). Its extension is a proof note for the adversarial reviewer, not a premise of the design.

### Validate the predictor first (B1, after the seed fix)
B1 checks, at fixed alpha = 3, whether the predictor's sign and size hold for trained agents on the three held-out measured structures. If B1's size check (H2) fails, B-R's gate is not trustworthy, and B-R is reported as gated by an unvalidated predictor or not run.

### Comparator set and parity
Shared parity rule: the same val seeds (10), the same val cells, the same evaluation episodes and the same number of tuning runs. Each learned comparator gets a 9-point grid over its main exploration or entropy hyperparameter. Agents with a coupled/decoupled critic choice get the protocol's 17. All grids are fixed in the preregistration. Published configurations are reported-by values from the inbox files.

| Comparator | Published configuration or source | How it is tuned |
|---|---|---|
| SAC with drug entropy, coupled and decoupled critic (critic entropy 0) | Asad et al., arXiv 2509.09838; hyperparameter table not extracted | The current 17-candidate protocol grid |
| Mechanism-level SAC (choose a mechanism, then a drug uniformly within it) | Built from the Hybrid SAC eq. 2 construction (arXiv 1912.11077) and the GAS parent map (ICML 2020); no published config exists | Same 17-candidate grid. It separates "objective" from "parametrisation" |
| Hybrid SAC with two temperatures | Same source; its endpoints are OC-SAC and SAC | Ratio alpha_within/alpha_class in {0, 0.5, 1}. Secondary arm; its extra budget is disclosed |
| M-DQN | tau 0.03, alpha 0.9, l0 −1 (Atari); cartpole.gin: gamma 0.99, lr 1e-3, replay 50 000, batch 128 | tau over the 7-value grid |
| Double DQN | Kratz & Adamczyk ICLR 2025, Table 2: batch 32, exploration 0.05, lr 3.6e-4, target update 1k, buffer 1e5 | Exploration over 9 points |
| PPO with drug entropy | CEE Table 4: lr 3e-4, clip 0.2, GAE 0.95, 10 epochs, 2048 steps, entropy coefficient 0.2 (Maze) / 0.01 (Atari) | Entropy coefficient over the 7-value grid |
| CEE (redundancy pruning on PPO) | MIT code, Table 4 | Its threshold tau on a 9-point grid |
| SW-UCB and D-UCB bandits | — | Window or discount over 9 points |
| Tuned cycling, myopic greedy, uniform-over-drugs mixing | Existing heuristics | Cycling tuned on val |
| **Uniform-over-mechanisms mixing** (new) | The zero-learning version of OC-SAC's hedge | None. If it matches OC-SAC, the learned agent adds nothing |
| References, not competitors: nominal committed planner; nominal replanner every 1 and every 4 quarters; a robust planner over the E family; domain-randomised SAC and OC-SAC trained on the E family | — | Reported beside the table. The last two use information the other agents do not get |

Notes on the table:
- The Weaver et al. PNAS 2024 DQN configuration is not used: its update budget cannot be identified (`experiments/repro/weaver2024/VERDICT.md`, blocker 3).
- Some candidates are absent rather than stubbed:
  - SD-SAC: no configuration was in the files read (source not reached).
  - PPO-Lagrangian: waits for the v3 cost or constraint term.
  - MinRed: in its known-class form it reduces to class entropy, i.e. OC-SAC under the nominal model, so it is cited as prior art rather than run as a separate arm.
  - Planner-guided wrappers (QDagger, HuRL, RLPD): applied identically to both entropy spaces, so they do not test the entropy space.

### Primary metric, seeds and power
- **Primary metric.** The stochastic policy's expected failure rate, averaged over the hashed E_mech kernels, at noise 0. The same metric selects temperatures on val.
- **Test cells.** The three measured class structures under the new kernel family (dev and val use (8,5,4,2,1) and (2,2)).
- **Primary test.** A one-sided paired t-test of OC-SAC minus SAC below 0 on E_mech, Holm-corrected across the three structures.
- **"Best of the constructed baselines".** An intersection-union rule: every pairwise one-sided 0.025 bound must lie below 0. That rule needs no multiplicity correction.
- **Dissociation.** E_drug is a second preregistered test with the opposite predicted sign.
- **Seed count.** Computed with line B's sizing formula from the paired SD measured on dev for the E_mech metric, with a cap. For scale:
  - line B's noise-0 sigma_d was 0.0012 (`runs/val_selection/selection_48000.txt`, sizing line);
  - under perturbed kernels the spread is not measured;
  - planning arithmetic: sigma_d of 0.005 to 0.02 gives roughly n = 10 to 30.

### Nulls that count against the bet
Any of these counts against it:
- The gate fails: predicted argmin alpha = 0, or the predicted gap is below m.
- The test interval on E_mech contains 0 or lies above it.
- Uniform-over-mechanisms mixing ties or beats OC-SAC.
- The E_drug sign does not come out as predicted.

Each is reported as a result. If they fail, the defensible sentence is: "a mechanism-level hedge bought nothing over action entropy when trained on the nominal model".

## 2. Claim A next step
- **State.** Test 1 was inconclusive. Test 2 passed: verdict "pass", D −1.165 (`runs/claim_a/2026-11-29-claim-a-second-family/primary.json`). The adversarial review showed that test 2's rule separates "knows kappa" from "ignores kappa", not an accurate closure from a crude one.
- **Next.** Adopt pending design E1–E5 as a new claim, A-acc, not a third attempt at Claim A's sentence. The theory must beat the closure's own variants (gain ×0.75, ×1.25, no-fold) and the kappa-aware nulls N1 and N2, paired per line, with an intersection-union rule at one-sided 0.025.
  - The interior population is fixed from predictions alone.
  - Four settings are drawn at random from a committed lattice.
  - The sigma grid is 14 half-octave points.
- **Power.** A pre-launch simulation gate: at least 0.80 power with the theory true, and at least 0.80 probability of failing the unscaled theory when V1 or V2 is true.
- **What each outcome licenses.**
  - Pass: "the closure places the crossing better than its own ±25% gain variants and two kappa-aware nulls".
  - Fail: "the gain is not identified to within 25%", or "the closure adds nothing over the noise-free gap".
- **Cost.** About 21 node-hours, the planning estimate in that file, plus Mac-side work. It needs the new seeds.yaml range.

## 3. Claim S next step
- **State.** The frozen one-hot test passed, as recorded in decisions/2026-11-30.md (FREEZE reading accepted). No number is quoted here because the score file read empty.
- **Next.** Run the adversarially reduced dev diagnostic of `pending/2026-11-30-claim-s-extension-design.md`:
  - families A (comonotone sign), C (second-order sign and root) and D (the bound), on dev seeds 0–99, local CPU;
  - predictions hashed before simulation; Bonferroni within each family.
  - S-X2 is exact and needs no run.
- **Hypothesis.** sign(G2) predicts the sign of the exact gap in every resolved cell, and the mild cells are accurate within ±0.15.
- **Licenses.** Pass: "the sign of the sampling effect under cross-resistance follows the covariance of C's rows". Fail: the harmful-sign wording is withdrawn (R3/R6).
- **Next test.** A test-tier preregistration only for family E (measured C), after the owner promotes the data. Family E is also B-R's E_mech input, which links the two claims.
- **Compute.** Local; run time not measured.

## 4. Reproduction rung
- **Alternative route.** Fix a seed-free, exactly computable target. Nichol et al. 2015, PLoS Comput Biol, "Steering evolution with sequential therapy", uses the measured 15-drug × 16-genotype E. coli landscapes that Weaver 2024 also uses.
  - Target: their published counts or probabilities for 2- to 4-drug sequences under their random-walk model.
  - Tolerance: exact agreement to the printed precision.
  - I did not extract the exact numbers (source not reached). Fixing them is the first step, and if they cannot be fixed, this route stops as Weaver's did.
- **If it reproduces.** The reimplemented landscape environment becomes the setting for rung 2: OC-SAC against SAC unmodified, where a tie is the expected result.
- **Caveat.** All 15 drugs are β-lactams, so any mechanism map there would be a subclass grouping. That limits it as shared ground for the entropy question.
- **Otherwise.** Keep the self-built wording ("outperforms the strongest baselines that could be constructed, tuned at parity") and invest in measured grounding instead. Changing the rung-1 target is the owner's scope decision.

## 5. Ordered plan and compute
Node-hours are planning estimates. One line-B arm (2 agents × 10 seeds × 2 sigmas at 48k) took about 3–4 node-hours per the B1 draft, so I use about 3.5 core-hours per run.

1. **Owner decisions.** Fix B1's seeds and add a new seeds.yaml range. 0 node-hours.
2. **Mac.** Build the predictor extension and the E families as hashed files, then run the falsification check in section 7. About 0, in minutes.
3. **Cluster.** B1 test after owner freeze and approval: 60 runs, about 10 node-hours.
4. **Owner-applied.** v3 patch with the E wrappers, about 1 week of work. In parallel, on the Mac: Claim S dev diagnostic and the Nichol target extraction.
5. **Cluster.** Dev check (section 7, second check), then dev smoke tests for each comparator: about 10–20 node-hours.
6. **Cluster.** Val parity sweep, roughly 10 learned agents × 9–17 configurations × 10 seeds × 2 cells: about 175–300 node-hours.
7. **Owner.** Preregistration, then a single launch: roughly 12 agents × 10–30 seeds × 3 structures, about 30–100 node-hours.
8. **Cluster.** Claim A-acc, about 21 node-hours, independent of 3–7.

No test launch runs before its dev and val steps.

## 6. The hostile reviewer's five strongest objections
1. **"The mechanism-level uncertainty set was rigged."** Answer: the E_drug arm is predicted to favour SAC; both families are fixed from measured panels and hashed before training; both outcomes are reported.
2. **"A deterministic optimum exists, so entropy is only a cost; a domain-randomised or robust planner dominates."** Answer: agreed. Those are reported as references with an information advantage. The claim is limited to agents trained on the nominal model, and line B's tie stands as the nominal-world result.
3. **"The baselines are under-tuned."** Answer: equal run counts, seeds, cells and episodes; published configurations cited; every weakening disclosed (the Weaver DQN budget cannot be identified, so the Kratz & Adamczyk configuration is used).
4. **"Self-built benchmark, no shared ground."** Answer: the Nichol route, plus measured class structures and matrices. If those fail, the restricted wording.
5. **"Not novel: MinRed and Wright 2026 already give the identity and the class-size bias."** Answer: conceded. The claim is only the predicted, measured task-level consequence in a sequential occupancy-coupled problem, and the robustness dissociation, not a new regulariser.

A sixth objection is post-hoc instance choice. Answer: B1's structures were fixed before any training on them, and B-R's gate reads predictions only.

## 7. Cheapest dev-tier check that would falsify the central bet
- **First check: the predictor alone, minutes on the Mac, no training.** On (8,5,4,2,1) with E_mech, if OC-SAC's predicted argmin alpha is 0, or the predicted tuned gap is below m, B-R stops.
- **Cheapest training check (a few node-hours).** Dev seeds 0–9; both agents at fixed alpha {0, 0.1, 0.3}; trained 24k on the nominal model; evaluated on E_mech. The bet is falsified if neither J_OC(0.1) − J_OC(0) nor J_OC(0.3) − J_OC(0) has a 95% interval below 0: entropy then buys no robustness, the tuned alpha goes to 0, and a tie is forced.
  - This rule must be written in decisions/ before the run.
  - It can reuse the lever-(ii) checkpoints already planned in decisions/2026-12-05-oc-sac-vs-sac.md.

Sources (accessed 2026-12-05):
- JMLR, Engelhardt 2020: https://jmlr.org/papers/v21/19-546.html, a dosing controller with no code found, so not a rung-1 candidate.
- PMC4567305, Nichol et al. 2015: https://pmc.ncbi.nlm.nih.gov/articles/PMC4567305/, redirect only, content not reached.
- bioRxiv, Weaver et al.: https://www.biorxiv.org/content/10.1101/2023.01.12.523765.full.pdf, seen in search results only.

Files read for this proposal: arena/2026-12-05-results-programme-criteria.md; pending/2026-11-30-b1-matched-temperature-draft.yaml (the seed collision); runs/val_selection/selection_48000.txt; runs/line_b/score_line_b_20261130_142814.txt; pending/2026-11-30-claim-a-next-test-design.md; pending/2026-11-30-claim-s-extension-design.md; experiments/repro/weaver2024/VERDICT.md.
