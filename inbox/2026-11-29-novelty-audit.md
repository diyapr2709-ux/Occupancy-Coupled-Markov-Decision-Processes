# Novelty and baseline audit across five angles (area-chair view)

Access date for every entry: 2026-11-29. Gatherer: novelty audit. Pages were opened through a fetch tool that returns
a model-written extraction and limits verbatim quotes to short fragments; quotes below are as returned. Nothing was
downloaded, cloned or run. No file under runs/ was opened and no outcome is used here. Numbers are "reported by" the
cited authors, never results of this project. Nothing here is imported or cited until the owner promotes it.

Not refiled: every item in inbox/2026-11-16 to 2026-11-29 files and references/ (DCMDP, performative RL, MinRed, the
Wright 2026 reformulation report, MNSE, MIRACLE, CEE, NPM, SD-SAC, decoupled DSAC, Munchausen, PAE-POMDP, delayed-Q,
Maynard-Zhang, Mohamed et al., Fischer et al., Kouyos et al., Weaver et al., Maltas and Wood, Engelhardt, Kratz et al.,
Dimitrov and Spigler, abx_amr_simulator, the memory-driven prostate SAC preprint, Agarwal, Patterson, Jordan, Colas,
Hofman, the hospital heterogeneity papers PMC7470328 and PMC12729597, and the rest).

## PRE-EMPTS

None new in this pass. The standing PRE-EMPTS items (DCMDP and Rank et al. for the model; MinRed for the class-entropy
method; Wright 2026, partial, for the B1 theory; abx_amr_simulator for a "first benchmark" claim) are unchanged. Entry
A5.1 below extends the abx_amr_simulator item: RL results on that simulator now exist.

## Angle 1: the model (kernel driven by a delayed, exponentially weighted occupancy of own past actions)

### A1.1 Non-Stationary Bandits with Habituation and Recovery Dynamics (ROGUE bandits)
- URL: https://arxiv.org/abs/1707.08423 (abstract page; journal version per search: Operations Research,
  DOI 10.1287/opre.2019.1918, not opened)
- Exact claim: "frequent selection of a specific action may reduce its expected reward", while "abstaining from
  choosing an action may cause its expected reward to increase"; ROGUE-UCB and epsilon-ROGUE with logarithmic regret.
- Tag: RELATED. An operations-research bandit in which efficacy is a state driven by the learner's own pull history.
  It has one state, no stated delay and no planning-versus-feedback question. It sits beside the rotting, recovering
  and rebounding bandits already filed.

### A1.2 Dynamic Pricing and Learning with Long-term Reference Effects (Agrawal and Tang, arXiv 2402.12562; EC'24 abstract)
- URL: https://arxiv.org/abs/2402.12562
- Exact claim: the reference price is "the average of the past prices offered by the seller", in contrast to "the more
  commonly studied exponential smoothing mechanism"; learning amounts to "learning a non-stationary optimal policy in a
  time-variant Markov Decision Process (MDP)"; a markdown policy is near-optimal; regret of order sqrt(T) for linear demand.
- Tag: RELATED. Reference-price pricing is an established OR/ML line in which the response depends on an exponentially
  smoothed memory of the decision maker's own past actions. A reviewer from operations research will name it as prior
  structure for the occupancy coupling.

### A1.3 No-regret Learning in Price Competitions under Consumer Reference Effects (Golrezaei, Jaillet, Liang; NeurIPS 2020 per the page)
- URL: https://arxiv.org/abs/2011.03653
- Exact claim: reference prices "vary over time according to a memory-based dynamic, which is a weighted average of all
  historical prices"; online mirror descent converges to a stable Nash equilibrium.
- Tag: RELATED. An ML-venue instance of memory-based response to past actions. It is multi-firm and has no kernel,
  delay or feedback question.

### A1.4 Dynamics of Drug Resistance: Optimal Control of an Infectious Disease (Chehrazi, Cipriano, Enns; Operations Research 67(3):619-650, 2019)
- URL: https://ideas.repec.org/a/inm/oropre/v67y2019i3p619-650.html
- Exact claim (abstract as extracted): a two-state (prevalence, drug "quality") SIS control problem; with constant
  transmission it is optimal to treat everyone until resistance makes treatment uneconomical; with nonconstant
  transmission it may be optimal to save the drug or treat only some.
- Tag: RELATED. It treats drug efficacy as a depletable state in a control venue, with a single drug, no delay, and no
  noise or open-loop/feedback comparison in the abstract.

### A1.5 Economics of Antibiotic Resistance: A Theory of Optimal Use (Laxminarayan, RFF working paper, 2000; before the 2015 window)
- URL: https://www.rff.org/publications/working-papers/economics-of-antibiotic-resistance-a-theory-of-optimal-use/
- Exact claim: antibiotic effectiveness is "a nonrenewable resource"; with two antibiotics the optimal proportion and
  timing of use depend on the difference in resistance rates and costs.
- Tag: RELATED. The economic ancestor of "efficacy depleted by own use". Cite it as a predecessor, not as a competitor.

### A1.6 Cellular hysteresis as a principle to maximize the efficacy of antibiotic therapy (Roemhild et al., PNAS 115(39):9767-9772, 2018)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6166819/
- Exact claim: hysteresis is "induced by one antibiotic and sensitizes bacteria to another subsequently administered
  antibiotic"; it is "most effective in fast sequential protocols, in which antibiotics are changed within 12 h or 24 h";
  the effect depends on drug order.
- Tag: RELATED. Measured evidence that efficacy depends on the order of recent exposures. An order-free exponentially
  weighted occupancy cannot represent that. A reviewer from mathematical biology can use it against the kernel's realism.

## Angle 2: Claim A (reduced theory predicting where committed open-loop planning stops beating myopic feedback)

### A2.1 Optimal, near-optimal, and robust epidemic control (Morris, Rossine, Plotkin, Levin; arXiv 2004.02209; Communications Physics 2021 per search)
- URL: https://arxiv.org/abs/2004.02209
- Exact claim: "neither the optimal strategy nor any of these near-optimal strategies is robust to implementation
  error"; small timing errors produce large increases in peak prevalence; an intervention should be strong, early and
  ideally sustained.
- Tag: RELATED. A committed plan's fragility under perturbation in a mathematical-biology venue. It gives no noise
  crossing, no feedback arm and no reduced-theory prediction.

### A2.2 Revisiting Open-Loop Execution in Robotics: Toward Reactive, Higher-Performing Policies (Zeng et al., arXiv 2608.15938, Aug 2026)
- URL: https://arxiv.org/abs/2608.15938
- Exact claim: long open-loop execution "primarily helps short-context policies imitate 'non-Markovian
  demonstrations'"; with "a sufficiently long context, open-loop execution is no longer beneficial and the most reactive,
  closed-loop policies perform best."
- Tag: RELATED. A 2026 empirical characterisation of when open-loop execution helps, on a history/context axis rather
  than a noise axis. There is no theory predicting the boundary.

### A2.3 Optimal evolutionary control for artificial selection on molecular phenotypes (Nourmohammad and Eksin, Phys Rev X 11:011044, 2021; arXiv 1912.13433)
- URL: https://arxiv.org/abs/1912.13433
- Exact claim: "propose a feedback control formalism to devise globally optimal artificial selection protocol";
  "Control by artificial selection is challenged by our ability to predict molecular evolution"; timescales "can inform
  how to monitor a population".
- Tag: RELATED. Stochastic feedback control of evolution with a value-of-monitoring argument. No committed-schedule arm
  and no crossing.

### A2.4 Optimizing adaptive cancer therapy: dynamic programming and evolutionary game theory (Gluzman, Scott, Vladimirsky; Proc R Soc B 287:20192454, 2020)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC7211445/
- Exact claim: optimal policies come from solving "a Hamilton-Jacobi-Bellman equation", yield "a policy in
  feedback-form", are bang-bang and are compared with MTD. The model is deterministic, and stochastic and partially
  observed extensions are left as future work.
- Tag: RELATED. An adaptive-therapy DP feedback controller. There is no noise, and open-loop is discussed only
  qualitatively (Pontryagin, local optima).

## Angle 3: Claim B (entropy over resistance-mechanism classes against entropy over drugs)

### A3.1 Correlation between Antimicrobial Resistance and the Hospital-Wide Diverse Use of Broad-Spectrum Antibiotics by the Antimicrobial Stewardship Program in Japan (Ueda et al., Pharmaceutics 15(2):518, 2023)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9964530/
- Exact claim: the antibiotic heterogeneity index (AHI) is computed over four antibiotic classes against an equal-use
  target of 25% days of therapy per class; "Antibiotic diversity is more important in preventing AMR than overall
  antibiotic use."
  - Design, as reported by the authors: single centre, retrospective, 28 quarterly terms (2015-2022).
  - The cut-off AUCs are low, and the authors say the indices cannot reliably discriminate resistance risk.
- Tag: BASELINE. Equal use across classes is already a working stewardship target. A class-uniform allocation, or an
  AHI-maximising one, is the clinical heuristic a reviewer will name against class entropy. If that heuristic matches
  OC-SAC, the learned agent adds nothing. Observational evidence only.

### A3.2 On the implications of endogenous resistance to medications (Laxminarayan and Weitzman, J Health Econ 21(4):709-718, 2002; before the 2015 window)
- URL: https://collaborate.princeton.edu/en/publications/on-the-implications-of-endogenous-resistance-to-medications/
- Exact claim: "a policy of uniform treatment based on the standard cost-effectiveness criterion may be inappropriate"
  when resistance is endogenous; a mixed multi-drug policy is generally desirable, and the conditions for its
  optimality are characterised analytically.
- Tag: RELATED. The analytic economic case for heterogeneity of use under endogenous resistance. A reviewer can ask
  whether the class-versus-drug distinction follows from it once the cross-resistance groups the drugs.

## Angle 4: evaluation method (preregistration, parity tuning, provenance)

### A4.1 Hyperparameters in Reinforcement Learning and How To Tune Them (Eimer, Lindauer, Raileanu; ICML 2023, PMLR 202:9104-9149)
- URL: https://proceedings.mlr.press/v202/eimer23a.html
- Exact claim: it recommends AutoML practice, including "the separation of tuning and testing seeds", and principled
  HPO over a broad search space.
- Tag: RELATED. The published precedent for tuning and test seed tiers in RL. Equal tuning budgets are not stated on
  the page.

### A4.2 NeurIPS 2020 Workshop on Pre-registration in Machine Learning (PMLR volume 148; editors Bertinetto, Henriques, Albanie, Paganini, Varol)
- URLs: https://proceedings.mlr.press/v148/ and https://proceedings.mlr.press/v148/bertinetto21a.html (preface)
- Exact claim: the volume is the proceedings of "Pre-registration in Machine Learning". By title, it includes two RL
  papers: "Context-Adaptive Reinforcement Learning using Unsupervised Learning of Context Variables" and "Playing Atari
  with Hybrid Quantum-Classical Reinforcement Learning". The preface page describes no protocol.
- Tag: RELATED. Preregistered ML papers, including RL ones, have existed since 2020, so preregistration is not new. A
  preregistered head-to-head of tuned RL agents was not found.

### A4.3 Deterministic Implementations for Reproducibility in Deep Reinforcement Learning (Nagarajan, Warnell, Stone; arXiv 1809.05676)
- URL: https://arxiv.org/abs/1809.05676
- Exact claim: a deterministic DQN built by "identifying and controlling all sources of nondeterminism in the training
  process"; "individual sources of nondeterminism can substantially impact the performance of agent".
- Tag: RELATED. The precedent for bit-identical RL training as a reproducibility tool.

### A4.4 Deep Reinforcement Learning that Matters (Henderson et al.; AAAI 2018; arXiv 1709.06560)
- URL: https://arxiv.org/abs/1709.06560
- Exact claim: "reproducing results for state-of-the-art deep RL methods is seldom straightforward"; "Without
  significance metrics and tighter standardization of experimental reporting, it is difficult to determine whether
  improvements..."
- Tag: RELATED. The standard citation for baseline variability and the case for parity tuning.

## Angle 5: the application (RL for antibiotic stewardship and drug cycling)

### A5.1 Reinforcement Learning for Antibiotic Stewardship: Optimizing Prescribing Policies Under Antimicrobial Resistance Dynamics (6 May 2026; authors given by initials J.L. and S.B., companion to abx_amr_simulator by Lee and Blumberg)
- URL: https://019dad20-3915-9e7c-382c-36ba60262202.share.connect.posit.cloud/ (opened). A ResearchGate record of the
  same title (https://www.researchgate.net/publication/402464641) was seen in search only.
- Exact claims, reported by the authors:
  - Agents and baseline: PPO (stable-baselines3) in four variants, flat or hierarchical, each memoryless or LSTM. The
    hierarchical manager "selects from a library of 9 heuristic workers" (15 with two antibiotics), and "the workers
    themselves remain fixed throughout training". The baseline is a fixed "Expected reward - greedy" rule.
  - Setting: two-antibiotic scenarios with "moderate asymmetric cross-resistance". Under combined degradation (AMR
    delay 90, noise 0.2, noisy patient observations) the hierarchical agents "converged to conservative low-AMR
    equilibria".
  - Gaps: degradation is tested at one level, with no graded sweep. No open-loop, cycling or planner comparator.
  - Tuning and reporting: Optuna tuning with 5 seeds per trial; 20 trained agents per experiment; medians and IQR only,
    with no intervals or tests. No entropy study.
- Tag: BASELINE. This is the nearest published RL result in stewardship, on own-prescribing-driven leaky resistance with
  cross-resistance. It supersedes the filed line "RL results: none reported" for that simulator. Its agent family
  (flat, recurrent and option-hierarchical PPO, Optuna-tuned) is the domain comparator a reviewer will cite. Not peer
  reviewed. Per-architecture search spaces and budgets are not reported, so its tuning parity cannot be checked.

### A5.2 Antibiotics Time Machine is NP-hard (Tran and Yang, arXiv 1505.02694, 2015)
- URL: https://arxiv.org/abs/1505.02694
- Exact claim: "The problem is a variation of the Markov decision process"; "we show that this problem is NP-hard in
  general."
- Tag: RELATED. The complexity result for drug sequencing on fitness landscapes. It bears on any claim that exact
  planning is the upper bound beyond small instances.

## Opened, no bearing, no tag
- https://arxiv.org/abs/2511.22417 (impulsive feedback dosing design): no open-loop comparison, noise or resistance in
  the abstract.
- https://arxiv.org/abs/2002.10505 (feedback in robotic planning over noise regimes): the abstract states no crossing and
  no greedy limit. The same group's 1909.08585 is already filed.

## Not opened
- https://www.biorxiv.org/content/10.64898/2026.03.12.711398v2.full (abx_amr_simulator, bioRxiv v2): HTTP 429. It may
  carry the A5.1 results in reviewed form.

## Null queries
- Web, exact phrase "occupancy-coupled" Markov decision process: no use of the term found.
- arXiv API, abstract: entropy AND "reinforcement learning" AND (action classes, equivalence classes, action partition,
  pushforward, coarse-grained actions): one irrelevant hit (2603.02576).
- arXiv API, abstract: (antibiotic OR antimicrobial) AND (reinforcement learning OR Markov decision): the only
  prescribing-control items are 2603.11369 (filed) and 1505.02694 (A5.2).
- Web, extended: entropy over mechanism-of-action classes in RL for resistance: no hit.
- Web: a moment-closure criterion for when feedback beats open-loop control: no hit.
- Web, extended: a value-of-feedback phase boundary in noise, memory and delay with a theory prediction: no hit.
