# Arena proposal: v3 environment ("open catchment, uncertain imports, priced formulary")

Filed verbatim by the session from the proposer's report (the proposer role has no file-writing tool). Access date for every source: 2026-12-05. Every number from a source is "reported by" that source. Nothing is fitted, and nothing is read from runs/.

Preface from the proposer. Two points matter most. First, the check in the criteria file's last paragraph (does the planner's optimal quarterly share have positive entropy over mechanisms?) is necessary but not sufficient. The toy oracle already plans over mixed shares, and an agent that gives one drug per quarter can realise a mixed share with a deterministic cycle. So a mixed share does not predict that the two entropy methods will differ. Second, the default line B instance has equal class sizes, (2,2). With equal classes, drug entropy is mechanism entropy plus a constant, so the two agents optimise the same objective and a tie is expected by construction. That is a design argument and uses no run number.

## 0. Recommendation in one paragraph

Build `ocmdp/envs/stewardship.py`, a subclass of ToyOCMDPEnv with four switches that are all off by default:
- **M1, persistent importation.** The catchment is open and exchanges resistance with an outside reservoir.
- **M2, a one-clone import surge with a budget per quarter.** It acts on failures within the quarter only. In training it is stochastic. In evaluation it is chosen adversarially against the policy's declared quarterly distribution. This is an s-rectangular robust MDP.
- **M3, unequal class sizes and a priced formulary.** Each drug has a cost, and drugs in the same class have different costs.
- **M4, a binomial antibiogram observation of resistance.** The pending occupancy stays exact.

M2 is the only switch that creates a regime where randomising over mechanisms is optimal. The other switches add realism and make "at equal treatment cost" testable. They also give drug entropy a structural handicap: it spends probability inside classes, where it buys nothing.

## 1. Mechanisms

The notation follows ocmdp/core/selection.py: mechanisms j = 1..M, drugs a, cross-resistance C, pressure pi = mu @ C, and the step r <- r + kappa pi (1 - r) - delta r.

**M1. Persistent importation (open catchment).**
- State: unchanged.
- Parameters: eta in [0, 1) is the fraction of carriage replaced from outside per quarter. r_imp (shape M) is the resistant fraction among importations.
- Update at quarter close, after resistance_step and before noise: r <- (1 - eta) * resistance_step(r, pi, kappa, delta) + eta * r_imp. This is a convex combination, so r stays in [0, 1] and kappa + delta <= 1 still suffices.
- Fixed point: r* = ((1 - eta) kappa pi + eta r_imp) / ((1 - eta)(kappa pi + delta) + eta).
- Source for r_imp: Bergstrom, Lo and Lipsitch 2004, PNAS 101(36):13285-90, https://pmc.ncbi.nlm.nih.gov/articles/PMC516561. They report a baseline fraction of admissions colonised with resistant strains of m1 = m2 = 0.05, an asymmetric case of m1 = 0.19 and m2 = 0.01, and turnover of 0.1 per day.
- Second source for r_imp: Tepekule et al. 2017, PLoS Comput Biol 13(9):e1005745, https://pmc.ncbi.nlm.nih.gov/articles/PMC5600366. They report admission fractions m1 and m2 sampled from [1e-3, 1e-1].
- Caveat: these are ward-level admission fractions with stays of about 10 days. Mapping them to quarterly carriage in the catchment is our own reading.
- eta: source not reached. A quarterly exchange rate is not measured in any promoted source. Sweep eta in {0, 0.05, 0.2}, fixed before any run, which follows the promotion note in references/2026-11-29-ocmdp-v2-data.md.

**M2. Transient one-clone import surge with budget B.**
- Per-quarter variable: iota, which is either 0 or B e_j for one mechanism j. Biologically this is an imported outbreak of a single clone.
- It does not persist in r. It changes the failure probability for that quarter only: F_a uses r + iota ⊙ (1 - r).
- Because the uncertainty is in reward only, equivalence with a policy regulariser holds exactly. This is the Derman, Geist and Mannor (NeurIPS 2021) and Kumar et al. (2022) setting described in section 5 of the structured answer below.
- Mode "stochastic", used in training: at quarter start, with probability p_surge, j is drawn uniformly and is not observed.
- Mode "adversarial", used in evaluation and by the robust planner: the agent calls env.declare_quarter_policy(probs) at the quarter boundary. Nature then picks j to maximise sum_a probs_a F_a(r + B e_j (1 - r)), by enumerating the M + 1 options, before the drug is sampled.
- Robust quarterly loss: L_rob(p, r) = max over j in {none, 1..M} of sum_a p_a F_a(r + B e_j ⊙ (1 - r)). It is a maximum of functions that are linear in p, so it is convex in p.
- Source for B: the spread of reported admission fractions. Bergstrom 2004 reports 0.19 against 0.05. Tepekule 2017 reports an upper end of 0.1.
- Sweep B in {0, 0.05, 0.1, 0.2}, fixed before any run.
- p_surge: source not reached. Sweep it with a range fixed in advance.

**M3. Unequal classes and a priced formulary.**
- Class sizes come from promoted references. Podnecky et al. 2018 gives (5,3,2,1,1,1,1,1,1,1). Lazar et al. 2013 gives (5,4,3,3,3,2,2,1,1).
- Drugs in the same class share a row of C, as in the toy, but each carries its own cost c_a, normalised to [0, 1] by the formulary maximum.
- Costs are from Elhajji et al. 2023, Antibiotics 12(11):1576, CC BY 4.0, https://pmc.ncbi.nlm.nih.gov/articles/PMC10668667. They report mean JOD per DDD of 3.03 for Access, 13.11 for Watch and 153.03 for Reserve. Within classes, injectable cephalosporins run from 5.76 (cefazolin) to 268.38 (ceftazidime/avibactam), and injectable carbapenems from 24.18 to 31.91.
- This source is from 2023, not 2025-2026. A Tunisia ISPOR 2026 poster reports about €0.52 per DDD for Access and €40.1 for Reserve, but I saw it only in a search summary, so it is source not reached.
- First version: assign costs by AWaRe category. Matching individual drugs to Podnecky's drug list is source not reached.

**M4. Antibiogram observation.**
- The observed resistance is r_hat_j = Binomial(n_iso, r_j) / n_iso per quarter. Pending occupancy, current-quarter counts and elapsed time stay exact, because they are the agent's own record.
- Set n_iso in {30, None}. None means r is observed exactly.
- Source: Tran et al. 2023, Microbiol Spectrum 11(1):e03939-22, https://pmc.ncbi.nlm.nih.gov/articles/PMC9927543. They report the CLSI M39 threshold of 30 isolates, that binomial predictions "correlated well" with resampled error, and a mean error of about ±7% near 50% susceptibility at n = 30.
- An optional reporting lag is source not reached and is not in this patch.

**Deferred, not in the patch.** Time-varying collateral profiles from Maltas, Huynh and Wood 2025, PLoS Biol 23(1):e3002970, https://pmc.ncbi.nlm.nih.gov/articles/PMC11709278. They report that collateral resistance dominates early and collateral sensitivity later. I reached this only through a search summary, so it is source not reached for parameters.

## 2. Toy as a bitwise special case

- V3Config wraps an unmodified ToyConfig. The defaults are eta = 0, r_imp = None, surge_budget = 0, surge_mode = "off", drug_cost = None, cost_weight = 0 and n_iso = None.
- Every new operation, and every new random draw, sits behind a guard that tests whether its feature is on. With everything off, the env runs no extra floating-point operations and no extra draws, and the observation layout is unchanged. Cost is a static vector per drug and is never put in the observation.
- Test: for every ToyConfig used in the existing tests and seeds 0-9, run both envs for a full episode. Assert np.array_equal on observations, rewards and every info entry, and assert the np_random bit-generator state is equal at the end.
- The same test is applied to the extended mean-field model against the current MeanFieldModel, with the order of operations kept.

## 3. Predicted mixing regime and the numerical check

**Closed form.** Take one-hot rows (independent mechanisms), K classes, mechanism marginal q, and s_k = 1 - r_k. The robust quarterly loss is:

f(q) = sum_k q_k r_k + B max_k q_k s_k.

- The minimiser equalises q_k s_k across its support (water-filling). This matches the threshold, top-k policies that Kumar et al. 2022 report for s-rectangular robust MDPs.
- A one-hot share on the least-resistant class is optimal if and only if r_(2) - r_(1) >= B (1 - r_(1)). Otherwise the optimal share has positive entropy over mechanisms.
- With symmetric r, the uniform q beats every one-hot share by B (1 - r)(1 - 1/K). This is arithmetic, not a result.
- Deterministic cycling cannot close this gap. The adversary sees the state and the policy every quarter, so a deterministic policy is one-hot every quarter and pays B s_k every quarter. This is what separates M2 from the toy, where cycling approximates a mixed share.

**Why randomising over drugs inside a class buys nothing.**
- f depends only on q, so how mass is split inside a class has no effect on robustness.
- Drug entropy is H(q) + sum_k q_k H(within class k), which is at most H(q) + sum_k q_k log n_k. Drug entropy therefore tilts the soft-optimal q toward large classes.
- Arithmetic on Podnecky's class sizes: max_k q_k is 5/17 under a uniform policy over drugs, against 1/10 under a uniform policy over mechanisms. The adversary exploits exactly that maximum.
- With equal class sizes, such as the (2,2) instance, the tilt is a constant, so a tie is expected by construction.
- Under M3, drug entropy also moves mass onto expensive drugs inside a class, which raises cost and gains nothing.

**Prediction for the criteria check.**
- Robust planner, adversarial mode, B >= 0.05, symmetric r0: the optimal quarterly share has positive entropy over mechanisms in every quarter where B (1 - r_min) > r_(2) - r_min. Its support should match the water-filling set to within the tolerance of the planner's optimiser.
- At B = 0 I make no prediction. Whether the nominal toy planner's share is already mixed is not measured.
- I propose adding a discriminating quantity to the check:
  - G = V_rob(best one-hot-per-quarter schedule) - V_rob(best mixed schedule). Predicted G > 0 for B > 0 and G = 0 at B = 0.
  - The robust value of the share that is uniform over mechanisms, minus that of the share that is uniform over drugs. Predicted positive when class sizes are unequal, and exactly 0 for (2,2).
- These are computed on the mean-field model at dev cells, with no agent.

## 4. References that stay definable

- **Planner:** the existing Adam-on-logits optimiser over shares per quarter, run on the extended mean-field model. The objective is the sum of L_rob, using a subgradient through the max over M + 1 options. M1 is deterministic in mean field. For one-hot rows, an exact linear program per quarter checks the inner step.
- **Replanner:** re-plans every quarter from env.state(). The surge is transient, so it does not change the state.
- **In stochastic mode:** the nominal planner uses the expected-surge objective, which is linear.
- **Tuned cycling:** the same rotation bank, defined over classes, giving the cheapest drug in the class.
- **Myopic greedy:** the argmin of observed failure, which is one-hot.
- **Optional:** a "robust myopic" water-filling heuristic. Adding it adds a comparator, so it needs the owner's decision.

## 5. Treatment cost

- Per-drug cost c_a and reward -(F_a + w_c c_a), with w_c = 0 by default.
- Comparison at equal cost: both agents carry the same cap on expected cost per quarter through the existing Lagrangian (ocmdp/agents/lagrangian.py), with the cap fixed in the preregistration.
- Also report robust failure against cost across the full temperature set.
- Report the Access share as a secondary metric, against the UN 2024 target of at least 70% Access use (https://www.who.int/news/item/26-09-2024-world-leaders-commit-to-decisive-action-on-antimicrobial-resistance). I found this target through a search summary.

## 6. Implementation plan (one patch, about 6 days)

**Files:**
- New: ocmdp/envs/stewardship.py, containing V3Config, StewardshipEnv and declare_quarter_policy. In adversarial mode, stepping without a declared policy raises an error.
- ocmdp/envs/wrappers.py: MechanismObservation works on the subclass with the same layout.
- ocmdp/theory/mean_field.py: add eta, r_imp and the robust term. This is a gated edit.
- ocmdp/baselines/oracle.py: add the robust objective. This is a gated edit.
- ocmdp/agents/oc_sac.py and the SAC path: call declare_quarter_policy at the quarter boundary.
- experiments/train_agent.py: make_env accepts V3Config and keeps calling assert_pending_occupancy.

**Tests (tests/test_stewardship.py):**
- Bitwise equivalence with the toy.
- The pending-occupancy assertion with each feature on.
- The M1 fixed point in closed form.
- The water-filling threshold and the robust loss in closed form.
- The extended mean field reproducing env trajectories to floating-point precision.
- Binomial observation mean and variance.
- Cost accounting.
- An adversarial step without a declared policy raises an error.

**Days:** env 1.5; mean field and planner 1.5; wrapper and agent hook 1; tests 1.5; mean-field pre-check of G 0.5.

## 7. Null result that counts against the hypothesis

On cells and B values fixed before any outcome, with the robust metric as primary and set by a new preregistration:
- OC-SAC and SAC, tuned at parity and at equal cost, are within m. Or both tuned temperatures are about 0 again.
- Or OC-SAC's advantage is no larger with unequal class sizes than with (2,2).
- Or the gain appears where G is about 0, which contradicts the mechanism.
- Or an explicit robust agent (a pushforward L-infinity regulariser) beats both, which would mean entropy is not the operative ingredient. Adding that agent is the owner's decision.

## 8. Risks and uncertainty

- The timing of the adversary, which sees the declared policy but not the sampled drug, is a modelling choice. M2 is less grounded than M1, M3 and M4. Under an expected-value objective with exogenous surges, the loss is linear in q and mixing gains nothing.
- Making the robust metric primary needs a new dated preregistration, which is the owner's decision.
- The agent interface changes, through the declare hook.
- Reading ward admission fractions as quarterly catchment parameters is an interpretation, not a measurement.
- The cost source is from 2023.
- The regime is built so that mixing wins. Defence: it is derived from theory before any outcome, and the claim is comparative between two entropies.
- At tuned temperature, the tilt toward large classes may be small.

---

# Structured answer

1. **Recommendation:** the M1-M4 environment above. Its mixing regime comes from M2's s-rectangular, one-clone adversary, and M3's unequal classes separate drug entropy from mechanism entropy.

2. **Criteria:**
   - Grounding: section 1 cites a source for every parameter it can and marks the rest source not reached.
   - Bitwise toy: section 2.
   - A checkable regime with a stated prediction: section 3.
   - References: section 4.
   - Cost and about one week: sections 5 and 6.
   - Honest evaluation: section 7.

3. **Strongest objection:** the regime is partly true by design, and the strongest comparator is an explicit robust agent rather than SAC, so entropy may be a surrogate that a direct method beats. It is not fatal if that agent is added at parity and the claim is worded as comparative. That decision belongs to the owner.

4. **What would show this is wrong:**
   - G is about 0 on the mean field at B > 0.
   - The planner's share is one-hot where the threshold predicts mixing.
   - Temperatures tuned on val under the robust metric are near 0 for both agents.
   - There is no gap that grows with unequal class sizes.

5. **Prior work:**
   - Bergstrom et al. 2004 PNAS: mixing beats cycling in a hospital model, through heterogeneity, not robustness.
   - Tepekule et al. 2017: hospital model of cycling, mixing and combination therapy with importation.
   - Weaver, King, Maltas and Scott, PNAS 2024: RL drug cycling. I saw this through a search summary.
   - Kumar, Levy, Wang and Mannor, arXiv 2205.14327 (https://arxiv.org/abs/2205.14327): s-rectangular L_p robust MDPs are equivalent to policy-regularised MDPs, and the optimal policy "can be stochastic".
   - Derman, Geist and Mannor, NeurIPS 2021 (https://arxiv.org/abs/2110.06267), and the extended version arXiv 2303.06654: regularised MDPs are robust MDPs with uncertain reward.
   - Eysenbach and Levine, ICLR 2022 (https://arxiv.org/abs/2103.06257): MaxEnt RL lower-bounds a robust objective.
   - Wiesemann, Kuhn and Rustem 2013: randomised optimal policies under s-rectangular sets. I saw this only through secondary sources.
   - Ho, Petrik and Wiesemann 2026, arXiv 2602.05591: fast solvers for s-rectangular robust MDPs.

   I found no work that combines robustness in mechanism space with an occupancy-coupled kernel. The closest is Kumar et al. plus Bergstrom 2004.

**Criteria contradiction:** none fatal. As noted at the top, the check in the criteria file's last paragraph is necessary but not sufficient, so I added G.

**Sources:**
- Bergstrom et al. 2004: https://pmc.ncbi.nlm.nih.gov/articles/PMC516561
- Tepekule et al. 2017: https://pmc.ncbi.nlm.nih.gov/articles/PMC5600366/
- Elhajji et al. 2023: https://pmc.ncbi.nlm.nih.gov/articles/PMC10668667
- Tran et al. 2023: https://pmc.ncbi.nlm.nih.gov/articles/PMC9927543/
- Maltas, Huynh and Wood 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11709278/
- Kumar et al. 2022: https://arxiv.org/abs/2205.14327
- Derman et al. 2021: https://arxiv.org/abs/2110.06267
- Derman et al. 2023, extended version: https://arxiv.org/abs/2303.06654
- Eysenbach and Levine 2022: https://arxiv.org/abs/2103.06257
- Ho, Petrik and Wiesemann 2026: https://arxiv.org/abs/2602.05591
- WHO, UN 2024 declaration: https://www.who.int/news/item/26-09-2024-world-leaders-commit-to-decisive-action-on-antimicrobial-resistance
