# Proposal: v3 "ward and catchment" OC-MDP (proposal 1)

Filed verbatim by the session from the proposer's report (the proposer role has no file-writing tool). Status: design only. No run informed it, and it contains no measured result. Paper numbers are "reported by"; every source was accessed 2026-12-05. Sources marked "search-summary only" must be checked against the page before promotion.

Preface from the proposer. Three things matter most:
- **Equal class sizes alone guarantee a tie.** Line B's instance has two classes of two drugs each (`PAIRED_DRUGS = (2, 2)` in experiments/train_agent.py). With equal class sizes, uniform over drugs is uniform over mechanisms, so the two entropies cannot pull the policy in different directions. Any v3 needs unequal class sizes, taken from measured data.
- **The agents can't mix within a quarter.** They give one drug to every patient in a quarter (ocmdp/agents/oc_sac.py docstring), so their quarterly share is always one-hot. The planner and heuristics already sample a share patient by patient. Unless the agents' execution changes too, I predict line B's tie comes back on v3. That change is a separate decision for the owner.
- **The criteria's check is necessary, not sufficient.** I can't tell whether it already passes on the toy. A positive-entropy planner share therefore does not by itself show that entropy-regularised agents can differ.

## 1. Mechanisms to add

Notation follows the toy: mechanisms j, drugs a, cross-resistance C (drugs × mechanisms), N = decisions_per_quarter, and r the catchment carriage that moves once a quarter through the delayed occupancy μ. Every new parameter defaults to "off".

**M0. Unequal, measured class structure (instance parameter, not new dynamics).**
- Class sizes (5, 3, 2, 1) from Podnecky et al. 2018, Nat Commun 9:3673 (clinical urinary E. coli; already promoted in references/2026-11-29-ocmdp-v2-data.md).
- Control cell: (2, 2), the toy's instance.
- Nominal C is block-diagonal, one mechanism per class. This is supported by Lazar et al. 2013: collateral sensitivity "never occurred between antibiotics targeting the same cellular subsystem" (promoted).

**M1. Within-quarter ward selection (fast channel). This is the mechanism that makes mixing pay.**
- State: the counts already kept within the quarter, n(k), meaning drugs given to patients 0..k-1 of the quarter.
- Patient k sees r̃_j(k) = r_j + ε_j (1 − r_j) · (Cᵀ n(k))_j / N.
- The failure of drug a for patient k is 1 − Π_j (1 − C_aj r̃_j(k)), and info["fail_prob"] is recomputed every step.
- At quarter close the fast increment is cleared (patient turnover); an optional persistence φ defaults to 0. The slow step, `resistance_step` through the delayed μ, is unchanged.
- Closed form for diagonal C and large N: the expected per-patient failure in a quarter with mechanism share p is

  Σ_j [ p_j r_j + ε_j (1 − r_j) p_j² (N − 1)/(2N) ]  (per-patient random sampling)

  This is strictly convex in p. With a deterministic quota the p² term becomes p_j (p_j − 1/N)/2. Random sampling minus quota is ε_j(1 − r_j) p_j(1 − p_j)/(2N) ≥ 0, which is small for N = 25.
- Sources:
  - Bergstrom, Lo, Lipsitch 2004, PNAS 101:13285 (https://pmc.ncbi.nlm.nih.gov/articles/PMC516561). "At the scale relevant to bacterial populations, mixing imposes greater heterogeneity than does cycling"; reported by: turnover μ = 0.1/day (mean stay 10 days); resistant admission fractions m1 = m2 = 0.05. This is the structural justification and fixes "cleared at quarter close": about 9 stays per quarter.
  - Carmeli et al. 1999, AAC 43:1379 (https://pmc.ncbi.nlm.nih.gov/articles/PMC89282). Reported by: resistance emerged in 28 of 271 treated patients (10.2%), 7.4 per 1,000 patient-days. Same-agent hazard ratios: ceftazidime 0.8, ciprofloxacin 9.2, piperacillin 5.2, imipenem 44. This anchors the scale of ε (0.1) and, in a secondary asymmetric cell only, the ranking of ε across classes.
  - Sulis et al. 2022, Clin Microbiol Infect 28:1193 (https://pubmed.ncbi.nlm.nih.gov/35339675/, search-summary only). Reported by: carbapenems OR 2.3 (95% CI 2.1–2.5; 237 studies) for MDRO isolation; Watch and Reserve ORs higher than Access. This supports class-dependent ε.
- No source measures ε on our quarterly scale. ε is a swept axis fixed in advance, {0, 0.05, 0.1, 0.2}, with 0.1 anchored on the 10.2% per-patient incidence.

**M2. Importation of carriage at admission.**
- After the slow step: r ← r + ω (a − r), where a_j is carriage among admissions.
- a_j = 0.05 at baseline (Bergstrom 2004 baseline, fetched).
- The surge shift is a_j + Δ with Δ ∈ {0.10, 0.25}. That spans reported admission prevalences of ESBL-E carriage: 4.8% (51/1072, Swiss internal medicine, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3711782/), 10% (Kenyan neonates, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6695508/), 61% (Ugandan orthopaedic ward, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10068153/). All three are search-summary only.
- ω is not measured anywhere I found. It is swept over {0, 0.05, 0.1}, fixed in advance.

**M3. Hidden co-selection (kernel misspecification at the mechanism level).**
- Per episode, with probability q_shift, a hidden scenario s is drawn from a fixed list S and changes the kernel from an onset quarter onward: C^(s) = C + L^(s).
- A "link" L adds ρ_co to column k′ of every row of class k. Use of class k then co-selects mechanism k′, as plasmid co-carriage does.
- ρ_co ∈ {0.25, 0.5}.
- Sources:
  - Frequency of links: Podnecky 2018, 141 cross-resistance instances among 590 (promoted); Sakenova et al. 2024, 404 inferred cross-resistance cases (promoted).
  - Uncertainty and timing: Maltas, Huynh, Wood 2025, PLoS Biol 23:e3002970 (https://pmc.ncbi.nlm.nih.gov/articles/PMC11709278/, CC BY 4.0). "collateral resistance dominates during early phases of adaptation"; reported by: 91.25% of collateral effects were resistance in the first two days. Profiles are "idiosyncratic" across populations.
- Control family inside S (deliberately adverse to OC-SAC): one drug-specific link, where only one drug of the largest class co-selects a second mechanism. Here drug-level entropy should help and mechanism-level entropy should not.

**M4. Lagged, sampled surveillance (partial observability; optional, on only in the robust regime).**
- The observation's resistance slot shows r̂_j = X_j / n_iso, with X_j ~ Binomial(n_iso, r_j at quarter t − L), refreshed every R quarters.
- n_iso = 30: the CLSI M39 minimum isolates per species for a reasonable %S estimate (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9927543/, search-summary only).
- R = 4 (M39: analysed at least annually); L ∈ {0, 2, 4}.
- The pending-occupancy block is unchanged.

**M5. Treatment cost (accounting, not dynamics).**
- c_a is the drug's cost per DDD divided by the Reserve-group mean, from Elhajji et al. 2023, Antibiotics 12:1576 (https://pmc.ncbi.nlm.nih.gov/articles/PMC10668667, CC BY 4.0).
  - Reported by (JOD per DDD): Access 3.03, Watch 13.11, Reserve 153.03.
  - Per drug, e.g. amoxicillin oral 0.46, cefalexin 0.78, ceftriaxone 11.31, piperacillin/tazobactam 30.75, meropenem 31.33, ciprofloxacin oral 1.15.
- Failure cost c_f = 1 (an escalation course at the Reserve mean).
- Assumption: equal course length, so only cost ratios are used.
- Per step, info["treatment_cost"] = c_a + c_f·failed.
- Reward is unchanged unless cost_weight w > 0, in which case reward = −(fail + w·cost).
- Policy relevance: the UN 2024 political declaration sets a target of at least 70% of human antibiotic use from the WHO Access group by 2030 (https://www.who.int/news/item/26-09-2024-world-leaders-commit-to-decisive-action-on-antimicrobial-resistance).

## 2. How the toy stays a bitwise special case

- New module ocmdp/envs/stewardship.py.
- `StewardshipConfig` holds a `ToyConfig`, which stays untouched, plus the fields above. Defaults: ε = 0, ω = 0, S = (), q_shift = 0, surveillance None, costs None, w = 0.
- `StewardshipOCMDPEnv(ToyOCMDPEnv)` keeps `self.config` as the ToyConfig, so `assert_pending_occupancy` and `MechanismObservation` work unchanged.
- Every new computation and every new RNG draw runs only when its feature is on, as the toy already does for noise and the spreads. No new info keys appear when costs are None. The observation layout is identical, with M4 overwriting only the resistance slot.
- Test: parametrise over the toy configurations in the existing tests (default, paired, two_drug with ρ, noise, both spreads, contraindications, markov_observation, expected_reward). For 2 episodes with a fixed random action sequence, assert equality of obs, reward, terminated, truncated, info, state() and `np_random.bit_generator.state` after every step. Then run tests/test_toy_env.py through a fixture over both classes.

## 3. Predicted regime, checkable argument, and the prediction for the criteria's check

**Myopic argument (closed form, diagonal C).**
- Minimising the M1 quarter cost over the simplex gives water-filling: p_j = max(0, (ν − r_j) / (ε_j (1 − r_j))).
- The share has positive entropy over mechanisms if and only if r_(2) − r_(1) < ε_(1) (1 − r_(1)), where r_(1) is the lowest and r_(2) the second-lowest resistance.
- The quantity depends on p only through Cᵀp, so every within-class split is exactly payoff-neutral for resistance. With M5 costs, the cheapest drug in each class strictly wins, so drug-level randomisation inside a class has zero resistance value and positive cost.
- The fast term cannot be smoothed by the occupancy filter: it has no memory and is cleared each quarter. Rotating one-hot quarters therefore pays the full penalty every quarter.
- Formula arithmetic, not a result: with M = 4 symmetric classes, r = 0.1 and ε = 0.1, one-hot pays ε(1 − r)/2 = 0.045 per patient per quarter against 0.011 for the uniform mechanism share. Per-patient sampling loses at most ε(1 − r)·0.1875/(2N) = 3.4e-4 against a quota.

**Why SAC and OC-SAC should come apart.**
- Drug entropy equals mechanism entropy plus Σ_j p_j H(uniform within class j). Its soft-optimal share solves r_j + ε(1 − r_j) p_j + α log p_j − α log n_j = ν.
- On symmetric mechanisms with class sizes (5, 3, 2, 1), OC-SAC's soft share stays at the hard optimum for every α, while SAC's tilts toward the 5-drug class as α grows.
- Prediction: the matched-temperature curves separate. If tuning drives SAC's α to near zero, a tie at tuned temperature is still possible on the nominal kernel. That is the strongest objection below.

**Robust regime (M2 + M3 + M4 with L ≥ 2).**
- Train on the nominal kernel; evaluate on the fixed shift set S.
- Eysenbach & Levine 2022 (ICLR; https://arxiv.org/abs/2103.06257) show that MaxEnt RL optimises a lower bound on a robust objective over a set of reward and dynamics perturbations that widens with the entropy weight.
- Applied to the pushforward MDP whose action is the class (valid for the resistance part because within-class drugs are kernel-equivalent), mechanism entropy buys robustness exactly against mechanism-level shifts.
- Drug entropy spends part of that budget on within-class directions that no mechanism-level shift touches.
- Robust MDPs with s-rectangular or non-rectangular uncertainty can have only randomised optimal policies: Wiesemann, Kuhn, Rustem 2013, Math Oper Res, as stated by Goyal and Grand-Clément, https://arxiv.org/pdf/1811.00215 (secondary source).
- The drug-specific link in S is the counter-control, where SAC should gain.

**Prediction for the check** (dev seeds; planner's per-quarter share, mechanism marginal; cells fixed in advance: class sizes (5, 3, 2, 1), toy defaults otherwise, r0 = 0.05 ± 0.04, N = 25, H = 40):

| ε | Predicted planner share entropy over mechanisms |
|---|---|
| 0.1 and 0.2 | Positive in every quarter of the first plan on every dev seed. Median quarterly entropy at least 0.5·log 4 at ε = 0.2. Lower than that means the argument underrates the dynamic incentive to concentrate. |
| 0.05 | Borderline. Initial gaps of up to 0.08 exceed ε(1 − r) ≈ 0.0475, so some seeds start one-hot and then mix. |
| 0 (toy and toy + M2) | No prediction from this argument. Not measured. This is the control: if the toy planner's shares are already interior, the check does not discriminate, and line B's tie is explained by one-drug-per-quarter execution and equal class sizes rather than by the kernel. |

- In the robust regime: the minimax planner's share entropy is at least the nominal planner's, and the nominal plan loses more than m = 0.01 under worst-case S.

## 4. Planner, replanner and heuristics

- **Mean field:** new ocmdp/theory/stewardship_mean_field.py (an owner gate, since it touches theory).
  - Subclasses MeanFieldModel and adds the M1 quarter cost. For diagonal C this is the exact closed form above. For general C the model sums over k with E[n(k)] = k·p, an O(ε²/N) approximation that the docstring must state.
  - M2 is linear and differentiable.
  - Scenarios ride a batch axis, and `simulate` reduces over it: the mean for the nominal and Bayes planners, a log-sum-exp smooth max annealed toward the max for the robust planner.
  - The reduction lives inside the model, so `plan_schedule`, `starting_logits` and `best_rotation` are reused as they are. `FullInformationOracle` needs a one-line change to pick the model class from the env (an owner gate, baselines).
- **Replanner:** every quarter from the privileged state(), including the true scenario. This is the full-information reference. Under M4 or noise, gaps are normalised against it, per CLAUDE.md, and the robust open-loop planner is reported beside it.
- **V&V:** env and model agree to floating point when fed the same quota sequence (diagonal C is order-free).
- **Tuned cycling:** unchanged rotation bank over classes, with the cheapest drug per class when costs are on.
- **Myopic greedy:** definition unchanged. Because fail_prob now updates per patient, it becomes within-quarter water-filling, a deliberately strong heuristic. A quarter-start one-hot greedy would be a new comparator (an owner gate) and is not proposed.

## 5. Treatment cost and "at equal treatment cost"

- Every policy reports cost per patient with an interval.
- Primary test: both agents run under the same budget E[cost] ≤ B, using the existing Lagrangian (ocmdp/agents/lagrangian.py).
- B is computed from the config, not from any run: the uniform mechanism mix using the cheapest drug in each class.
- A policy counts as "at equal cost" if its val cost lies within a tolerance fixed in the preregistration.
- Secondary: the failure-versus-cost frontier over w ∈ {0, fixed grid}.
- The structural prediction is that SAC at positive α spreads onto expensive within-class drugs. It is reported as a mechanism, not as the claim.

## 6. Implementation plan (one patch, about 6 days)

| Item | Files | Days |
|---|---|---|
| Env | ocmdp/envs/stewardship.py (config, env, Shift dataclass, presets `podnecky_classes`, `toy_control`) | 1.5 |
| Execution wrapper | ocmdp/envs/wrappers.py: `QuarterlyShare`; action is a simplex vector, patients sampled from a dedicated stream seeded at reset, quarter-aggregated reward. Agents adopting it is a separate owner decision. | 0.5 |
| Mean field and planner hook | ocmdp/theory/stewardship_mean_field.py; one-line factory in ocmdp/baselines/oracle.py | 1.5 |
| Tests | tests/test_stewardship_env.py (below) | 1.5 |
| Check script | experiments/check_v3_share_entropy.py; dev seeds only, writes a new file under runs/v3_check/ | 0.5 |
| Parameter mapping | Podnecky drug names to Elhajji per-drug costs, by a gatherer into inbox/ | 0.5 |

Tests in tests/test_stewardship_env.py:
- bitwise toy equivalence (section 2);
- pending occupancy asserted for every preset through `assert_pending_occupancy`;
- M1 closed form against env Monte Carlo: exact for quota, within 4 standard errors for random sampling;
- water-filling KKT;
- M2 fixed point against iteration;
- M4 binomial mean and lag;
- cost accounting;
- mean field against env;
- on a tiny symmetric instance, the planner's share entropy > 0 when ε > 0.

Owner gates: envs, theory and baselines edits; the wrapper's use by agents; any new comparator.

## 7. Null results that count against the hypothesis

All cells are fixed in advance:
- ε ∈ {0, 0.05, 0.1, 0.2}
- class sizes (5, 3, 2, 1) and (2, 2)
- ω ∈ {0, 0.05}
- L ∈ {0, 2}
- S as listed in M3

Any of the following counts against the hypothesis:
- **N1.** At ε ≥ 0.1, the planner's mechanism share is one-hot in most quarters. The M1 argument is wrong and v3 fails its purpose.
- **N2.** With per-patient execution, OC-SAC and SAC are equivalent within m at tuned temperature on both the nominal kernel and the mechanism-level shifts. Reported as a null; characterise when action entropy suffices.
- **N3.** Tuned SAC's mechanism marginal is as close to the planner's as OC-SAC's.
- **N4.** The nominal policy loses less than m under S. Robustness then has no value, and the robust regime does not exist.
- **N5.** Under the common budget B, the failure difference lies within m.
- **N6.** SAC does not gain on the drug-specific control link. The test then lacks severity, and that must be reported.

No cell, seed or threshold may be added after outcomes are seen.

## 8. Risks and what I am unsure of

- **ε is not measured on our scale.** The mixing regime is generated by M1, so every conclusion is conditional on ε exceeding the gap threshold. Results must be stated as a function of ε.
- **The mixing incentive is engineered.** A reviewer will say mixing is built in. It is grounded in Bergstrom 2004's heterogeneity mechanism, and the OC-SAC versus SAC contrast is not built in except through measured unequal class sizes. The cost channel within classes is close to built in and must be labelled as such.
- **"Stochastic optimal" is true only for quarter-level policies executed patient by patient.** A fully observed agent that conditions on within-quarter counts can realise the share deterministically (quota).
- **Tuning may drive α toward zero for both agents** on the nominal kernel. Then the claim rests on the robust regime.
- **Within-class equivalence of shifts is a modelling choice.** Maltas 2025 and Podnecky 2018 show idiosyncratic collateral effects. The drug-specific control in S tests this.
- **Remaining technical limits:** the general-C fast-channel mean field is approximate; the robust planner is the best schedule found, not a proven optimum; costs come from one country, so only ratios are used; ω has no source.

---

**Answers to the structured questions:**

1. **Recommendation.** The v3 described above. The kernel's cross-quarter action-history dependence stays the delayed occupancy alone. The within-quarter channel M1 is an added, memoryless action-history term, and that must be disclosed.
2. **Criteria.**
   - Grounding: each mechanism cites a source above. ε, ω and ρ_co magnitudes are swept ranges because nothing measures them on our scale.
   - Bitwise toy: guaranteed by defaults that switch everything off and by RNG draws that happen only when a feature is on.
   - Checkable regime: the gap inequality and the table in section 3.
   - Reference policies: the planner and heuristics are reused through the reduction inside the model.
   - Cost: about 6 days.
   - Honesty: nulls N1 to N6 and a drug-specific control family in S.
3. **Strongest objection.** On a fully observed, known kernel, M1 makes an interior share optimal but not a stochastic policy: a quota realises it deterministically, and tuning can still drive both agents to α ≈ 0. It is not fatal for the design, because the robust regime (M2 + M3 + M4) is where randomisation has value. It is fatal for any claim drawn from the nominal kernel alone.
4. **What I would measure to find out I was wrong.**
   - The planner-share entropy check at ε ∈ {0, 0.05, 0.1, 0.2}. Most important is the ε = 0 control: if toy shares are already interior, the check does not discriminate.
   - The worst-case loss of the nominal plan under S.
   - Tuned α for each agent on val.
5. **Prior work.**
   - Bergstrom et al. 2004 PNAS (mixing beats cycling, through heterogeneity).
   - Beardmore et al. 2017, Mol Biol Evol, "neither cycling or mixing is a priori better" (search-summary only; not opened).
   - Weaver et al. 2024 PNAS (https://pmc.ncbi.nlm.nih.gov/articles/PMC11032439): RL drug cycling under noisy and delayed information. Its DQN selects actions greedily from Q-values; it does not discuss mixing.
   - Maltas & Wood 2019 and Maltas et al. 2025: MDP cycling under dynamic collateral profiles.
   - Eysenbach & Levine 2022: MaxEnt RL as robust RL.
   - Wiesemann et al. 2013 via arXiv 1811.00215: robust MDPs may require randomised policies.
   - Cited from memory, not fetched: Singh, Jaakkola & Jordan 1994 (memoryless POMDPs can need stochastic policies) and Altman's constrained-MDP result that optimal policies randomise in at most as many states as there are constraints.

   Nothing found that combines an occupancy-coupled kernel with mechanism-level entropy, so no PRE-EMPTS. The search was limited, not exhaustive.

**One criteria problem:** criterion (c) asks for a "stochastic policy optimal". On a fully observed, known kernel that can only hold within a restricted policy class or under a robust or adversarial objective. As written, the criteria file's final check tests whether the share is interior, which is necessary but not sufficient for that.
