# Realism and entropy literature pass: RL for stewardship, AMR simulators, abstraction entropy, occupancy-dependent MDPs

PARTIAL PASS, STOPPED AT TURN LIMIT.

- Access date for every entry: 2026-12-05. Gatherer: lit-scout.
- Coverage:
  - Question (a), RL and optimal control for antibiotic cycling and stewardship: covered.
  - Question (b), realistic AMR simulators: partial. The parameter values for most models were not extracted.
  - Question (c), abstraction entropy and robustness theory: partial.
  - Question (d), occupancy entropy and action-history MDPs: partial. Only abstracts from the arXiv API feed were read.
  - Question (e), open consumption-resistance datasets (EARS-Net, ESAC-Net, ResistanceMap, ATLAS/Vivli, NHSN AR, MIMIC-IV, GLASS): NOT REACHED. No DATA items are filed here.
- Duplicate check:
  - The inbox directory could not be listed with the available tool.
  - Items named in the brief as already filed were not refiled: Weaver 2024, EvoDM, Kratz 2025, Dimitrov and Spigler 2026, MinRed, SD-SAC, arXiv 2509.09838, arXiv 2501.14543, Wright 2026, and the matrix sources.
  - Also read for the duplicate check: inbox/2026-11-26-claimA-B1-B2-prior-art-2.md, inbox/2026-11-27-arxiv-claim-a-and-strategies.md, inbox/2026-11-30-b1-preempts-recheck.md.
  - MNSE (RA-L 2025) is already filed and is not refiled.
- What "claim" means below: a paraphrase of the abstract or page as fetched. Short quotes are marked. Numbers are reported by the source, not measured here.

---

## (a) RL and optimal control for antibiotic cycling and stewardship

### Lee and Blumberg, abx_amr_simulator, arXiv 2603.11369 (SoftwareX 35, 102872, 2026)

- URLs:
  - https://arxiv.org/abs/2603.11369
  - https://arxiv.org/html/2603.11369v1
  - https://github.com/jl56923/abx_amr_simulator (README only; no code was run or cloned)
- Claim:
  - A Gymnasium-compatible simulator for antibiotic prescribing under AMR.
  - The resistance model is a "leaky balloon": latent resistance pressure "increases with prescribing frequency and decays over time in the absence of selection pressure". It is mapped through a sigmoid to observable resistance.
  - Each antibiotic has its own leak and flatness parameters.
  - User-specified cross-resistance matrices are supported.
  - Partial observability through observation noise, bias and delay ("infrequently updated antibiograms").
  - Reward: R = (1 - lambda) * individual + lambda * community.
  - Optuna tuning is integrated, and the package includes a hierarchical PPO agent.
  - Software licence: BSD-3-Clause in the repository sidebar, but the README licence line still reads "[Specify your license here]".
  - Zenodo DOI 10.5281/zenodo.18969700.
- Not established from the pages opened:
  - The exact update equation: whether the decay is exponential.
  - Whether any delay sits inside the resistance dynamics. The paper names only an observation delay.
- Tag: PRE-EMPTS (partial; the environment formulation and the rung-6 release only, not the entropy claim).
- Reason:
  - It is already a public Gymnasium prescribing environment whose resistance depends on the agent's own prescribing history through an accumulate-and-decay state, with cross-resistance and delayed observation.
  - The project's OC-MDP framing and its planned Gymnasium release have to be positioned against it, and it should be cited as prior work.
- What would still be novel if it stands:
  - Entropy over resistance-mechanism classes compared with entropy over drugs, tuned at parity. Nothing in the pages opened does any entropy comparison.
  - A pending-occupancy delay inside the kernel, as opposed to an observation delay, unless the ENVIRONMENT_SPEC (not opened) shows one.
  - The planner bound and the Claim A feedback boundary.
- Also a candidate shared-ground environment for rung 3 (Bridge).

### Lee and Blumberg, "Reinforcement Learning for Antibiotic Stewardship: Optimizing Prescribing Policies Under Antimicrobial Resistance Dynamics", hosted report, 6 May 2026

- URL: https://019dad20-3915-9e7c-382c-36ba60262202.share.connect.posit.cloud/ (hosted page; not peer reviewed)
- Agents:
  - Four PPO variants from stable-baselines3: flat or hierarchical, each memoryless or LSTM.
  - The hierarchical manager picks among 9 rule-based workers in the one-drug setting and 15 in the two-drug setting.
- Comparator: an "Expected reward - greedy" fixed rule.
- Settings:
  - Scenarios: one drug; two drugs without cross-resistance; two drugs with cross-resistance.
  - Reward: lambda = 0.
- Reported by the source:
  - Hierarchical PPO beats flat PPO.
  - Hierarchical PPO and the fixed rule perform similarly under perfect observation.
  - Hierarchical PPO degrades only modestly under delayed, noisy or biased AMR data.
  - At 10 patients per step, the fixed rule saturates AMR.
- Tuning and evaluation:
  - Optuna, 5 seeds per trial, with a mean-minus-variance objective.
  - 20 seeds per agent and 3 evaluation rollouts per agent.
  - The tuned values are not reported in the text.
- Tag: BASELINE.
- Reason:
  - Hierarchical PPO over heuristic workers, and the expected-reward greedy rule, are published stewardship comparators that could run on our instance family.
  - The tuning procedure is published, but the tuned values are not; they would have to come from the repository configs, which were not opened.

### Lee and Liu, "Reinforcement Learning for Antibiotic Stewardship in a Simulated Hospital Ward with Coupled Within-Host and Transmission Dynamics", arXiv 2611.38426, 28 Nov 2026

- URLs:
  - https://arxiv.org/abs/2611.38426
  - https://arxiv.org/html/2611.38426v1
- Simulator:
  - A closed 200-patient ward over 30 days, with no admissions.
  - Within-host competition between susceptible and resistant bacteria. Fitness cost: rS 0.6/day against rR 0.55/day.
  - Environmental and contact transmission.
  - Three hypothetical drugs, differing in kill rate, cost and residual activity.
  - Lagged, noisy observation of local resistance.
- Agent:
  - PPO with lr 5e-5, entropy coefficient 0.02, clip 0.1, 64x64 tanh MLP, and 4M or 6M steps.
  - No fixed global seed.
  - Evaluation uses deterministic argmax over 50 episodes.
- Reported by the source:
  - Terminal resistant fraction: 48.24% for PPO against 62.63% for random prescribing.
  - The only comparator is random prescribing.
- Parameter tables (Appendix A) cite no sources; the authors call the values heuristic.
- Code: https://github.com/dukee1213/amr (not opened). Article licence CC BY 4.0.
- Tag: BASELINE.
- Reason:
  - A published PPO configuration exists for a stewardship task. It is untuned for our setting, so the strongest version would need re-tuning at parity.
  - It is weak as a realism source, because its parameters are unsourced and it has no admissions or importation.

### Molina-Hernandez, Cuesta, Pascual-Escudero, Ares, Catalan, arXiv 2510.01808 (Phys Rev E 113, 054404, 2026)

- URL: https://arxiv.org/abs/2510.01808
- Claim:
  - Uses a four-genotype stochastic birth-death model with two bacteriostatic drugs.
  - Finds the switching periods that maximise extinction. Strong reciprocal collateral sensitivity is required.
  - Longer therapies give more extinction but more resistance, producing a Pareto front.
- Tag: RELATED.
- Reason: it sweeps a single switching parameter, with no RL, MDP, entropy or occupancy kernel.

### Magalang et al., "Optimal switching strategies in multi-drug therapies for chronic diseases", arXiv 2411.16362 (Phys Rev E, 2025 per search)

- URL: https://arxiv.org/abs/2411.16362 (abstract seen via the arXiv API feed only)
- Claim: stochastic-model switching schedules that delay resistance under constraints on therapy count or cost.
- Tag: RELATED.
- Reason: it optimises schedules, with no learned agent and no entropy.

### arXiv 2507.10625, "Strategic Control of Drug-Resistant HIV: Multi-Strain Modeling with Diagnosis, Adherence, and Treatment Switching", 2025

- URL: https://arxiv.org/abs/2507.10625 (API feed abstract)
- Claim: a compartmental two-strain HIV model under optimal control. Adherence-focused measures are key.
- Tag: RELATED.
- Reason: optimal control of resistance, but not antibiotics and with no history-dependent kernel.

### arXiv 2607.04204, "A loser in both environments can survive by switching between them", 2026

- URL: https://arxiv.org/abs/2607.04204 (API feed abstract)
- Claim: a predator that goes extinct in each static environment persists under fast alternation. Offered as a possible reason some drug cycling fails.
- Tag: RELATED.
- Reason: a cycling-failure mechanism, with no control or learning.

### Shibai, Kotani, Furusawa, "Closed-loop steering locates an evolutionary barrier to multidrug resistance in Escherichia coli", bioRxiv 10.64898/2026.09.17.752270, 18 Sep 2026

- URL: https://api.biorxiv.org/details/biorxiv/10.64898/2026.09.17.752270 (the biorxiv.org page itself returned HTTP 403)
- Claim:
  - A daily closed-loop rule adjusts each lineage's drug environment by its distance from a target resistance vector.
  - 52 E. coli lineages ran for 70 days on chloramphenicol, norfloxacin and kanamycin.
  - A slow region appeared just before the target, linked to cmr efflux upstream mutations.
  - Quote: "Progression toward multidrug resistance was therefore constrained without being prevented."
- Tag: RELATED.
- Reason:
  - It resolves the untagged flag in inbox/2026-11-27. It is experimental feedback steering.
  - The abstract states no comparison against fixed sequences and no delay or noise axis, and it uses no RL.

### Shuaibu et al., "Precision evolutionary medicine: a computational graph-theoretical framework for pathogen-specific antibiotic cycling in multi-drug-resistant Gram-negative infections", bioRxiv 10.64898/2026.01.18.700135, 18 Jan 2026

- URL: https://api.biorxiv.org/details/biorxiv/10.64898/2026.01.18.700135
- Claim:
  - Collateral-sensitivity graphs are built from published data for E. coli, K. pneumoniae and P. aeruginosa.
  - Simulated 18-month trials of the resulting sequences suppressed resistance where reactive prescribing did not.
- Tag: RELATED.
- Reason: graph cycling heuristics, with no RL. Its compiled edge lists might later inform matrices, but they were not opened.

### SHEPHERD (APS 2026)

- Searched again: no preprint was found, and the meeting page was not reopened. It is already filed in inbox/2026-11-27, so it is not refiled here.

## (b) Realistic AMR simulators with prescribing feedback (partial)

### Pagani, Gloor, Brugger, Bonhoeffer, Kouyos, "Cross-scale effect of microbiota dynamics on resistance", bioRxiv 10.64898/2025.12.04.692100, 4 Dec 2025

- URL: https://api.biorxiv.org/details/biorxiv/10.64898/2025.12.04.692100
- Mechanisms:
  - Within-host gut dynamics of ESBL and non-ESBL bacteria, including antibiotic effects and plasmid exchange.
  - Transmission in both hospital and community.
  - Host heterogeneity.
  - Screening and isolation.
- Data: integrates microbiota data, community antibiotic-consumption data and university-hospital surveillance data, "complemented by literature estimates".
- Claim:
  - Host heterogeneity drives the persistence of resistance.
  - Colonisation forms a continuum.
  - Realistic detection thresholds may underestimate prevalence.
- Tag: RELATED.
- Reason:
  - The closest 2025-26 within-host plus between-host model with consumption data and HGT. It is a v3 grounding candidate.
  - Fitness cost and admission dynamics are not stated in the abstract, and the parameter table was not opened.

### Allel, Garcia, Peters, Munita, Undurraga, Yakob, Lancet Reg Health Am 43:101019, 15 Feb 2025

- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11872075/
- Model:
  - A sex-stratified compartmental model of CRE and MRSA in Chilean hospitals.
  - Admissions balance discharges and deaths.
  - Risk-group length of stay; colonised, infected (ward or ICU) and recovered states.
  - Decolonisation, screening and isolation. Transmission is fitted to national prevalence.
- Antibiotic consumption is not a transmission driver.
- Parameters: in Supplementary Tables A1-A4 (not opened).
- Licence CC BY 4.0. Code at https://bit.ly/3sgnmrU (GitHub, R; not opened).
- Tag: RELATED.
- Reason: realistic admission, length-of-stay and colonisation structure with sourced costs, but no prescribing feedback.

### Maurin, Delory, Le Bel, Guillemot, Sofonea, Temime, Opatowski, medRxiv 10.1101/2025.04.15.25325803, 17 Apr 2025

- URL: https://api.biorxiv.org/details/medrxiv/10.1101/2025.04.15.25325803
- Model: paediatric S. pneumoniae colonisation and transmission, with beta-lactam and macrolide exposure.
- Shortages: a one-year beta-lactam shortage, under four strategies (frequency, duration, dose, substitution to macrolides).
- Reported by the source:
  - Reducing frequency controlled resistance best: up to -21.4% in Spain at a 50% shortage.
  - Substitution raised macrolide resistance by up to 26.2% in Denmark.
- Tag: RELATED.
- Reason: the only opened model with drug stockouts and substitution feeding back into resistance. It grounds a stockout mechanism for v3.

### Soma et al., "Optimal One Health control of antimicrobial resistance: a household mean-field model with community feedback and parameters from Burkina Faso", arXiv 2611.16617, 12 Nov 2026

- URL: https://arxiv.org/abs/2611.16617
- Model: household Markov chains (people, animals, soil) coupled through community prevalence, with a mean-field limit.
- Controls:
  - Prescription-only dispensing.
  - Veterinary access.
  - Sludge and manure treatment.
- Reported by the source:
  - Turnpike result.
  - About 17% of human carriage averted over three years (range 11-28%).
- Parameters come from a Tenkodogo survey.
- Tag: RELATED.
- Reason: optimal control of AMR with community feedback and survey-sourced parameters. Not prescribing-level and not RL.

### Vernet, "Procela: Epistemic Governance in Mechanistic Simulations Under Structural Uncertainty", arXiv 2604.00675, 1 Apr 2026

- URL: https://arxiv.org/abs/2604.00675
- Claim:
  - A framework applied to AMR spread in a hospital network, with competing contact, environmental and selection ontologies.
  - Reported by the source: 20.4% error reduction.
- Tag: RELATED.
- Reason: simulator structure only. No parameter sources or code link were given.

### Not read

- Dubois and Gokkoca, TSE working paper 1457 (https://publications.ut-capitole.fr/id/eprint/48132/1/wp_tse_1457.pdf): the PDF was fetched but no text could be extracted. No tag.

## (c) Abstraction entropy and robustness theory (partial)

### Ashlag, Koren, Mutti, Derman, Bacon, Mannor, "State Entropy Regularization for Robust Reinforcement Learning", arXiv 2506.07085 (v3, 29 Nov 2025)

- URL: https://arxiv.org/abs/2506.07085 (abstract only)
- Claim:
  - State-entropy regularisation "improves robustness to structured and spatially correlated perturbations".
  - Formal guarantees under reward and transition uncertainty, contrasted with policy entropy.
  - It is more sensitive than policy entropy to the number of evaluation rollouts.
- A search-engine extract states that no entropy regularisation (policy, state or both) solves any kernel-robust problem. That sentence was NOT seen on the abstract page and must be checked in the full text.
- Tag: BASELINE.
- Reason:
  - It regularises entropy over a non-action space (states) and is the closest 2025 theory successor to Eysenbach and Levine 2022. A state-entropy agent is the natural third comparator beside action-entropy and class-entropy SAC.
  - No code or tuned configuration was found on the page.
  - Adding it as a comparator needs the owner.

### Zhang, Chang, Gao, "When Maximum Entropy Misleads Policy Optimization", arXiv 2506.05615 (ICML 2025)

- URL: https://arxiv.org/abs/2506.05615
- Claim: entropy maximisation can mislead optimisation on tasks that need precise, low-entropy policies, which is a robustness-optimality trade-off.
- Tag: RELATED.
- Reason: it bears directly on the line B tie, where both agents were tuned to near-zero entropy. It explains when entropy-space choice cannot matter. It is not a pre-emption.

### arXiv 2501.17115, "Evidence on the Regularisation Properties of Maximum-Entropy RL", Jan 2025

- URL: https://arxiv.org/abs/2501.17115 (API feed abstract)
- Claim: entropy-regularised policies resist observation noise on chaotic systems, explained through complexity measures.
- Tag: RELATED.
- Reason: empirical robustness of action entropy only.

### Shen, "On Entropy Control in LLM-RL Algorithms", arXiv 2509.03493 (v3, Feb 2026)

- URL: https://arxiv.org/abs/2509.03493
- Claim: AEnt, a clamped entropy over a renormalised, smaller token set with an adaptive coefficient.
- Tag: RELATED.
- Reason: entropy over a reduced action subset, not over classes, in a static-kernel LLM setting.

### arXiv 2611.15493, "The Illusion of Diversity: Aligning LLM Exploration via Effective Entropy", Nov 2026

- URL: https://arxiv.org/abs/2611.15493 (API feed abstract)
- Claim: entropy restricted to the valid-trajectory subspace (VEPO), outperforming token-level entropy.
- Tag: RELATED.
- Reason: an abstraction-entropy-beats-action-entropy result in LLM RL. There is no action-history kernel.

### arXiv 2603.02576, "Wasserstein Proximal Policy Gradient", Mar 2026

- URL: https://arxiv.org/abs/2603.02576 (API feed abstract)
- Claim: entropy-regularised policy gradient for policies given as pushforward maps.
- Tag: RELATED.
- Reason: "pushforward" refers to how the policy is parameterised. The abstract does not say the entropy is taken over a pushforward.

### Yang, "Lossless First-Action Menus for Linear-Reward Planning", arXiv 2611.19795

- URL: https://arxiv.org/abs/2611.19795
- Tag: RELATED.
- Reason: found as an OpenAlex citer of MinRed; it involves no entropy.

### OpenAlex citers of MinRed

- URL: https://api.openalex.org/works?filter=cites:W3131496890
- 12 works. None opened here does class or pushforward entropy in an action-history kernel.
- Not opened: 2606.00151 and 2605.24071.

### Semantic-entropy LLM-RL papers

- arXiv 2509.03646, 2512.04359, 2601.05053: seen as search snippets only, not opened, no tag.

## (d) Occupancy entropy and action-history-dependent MDPs (partial; API feed abstracts only)

- https://arxiv.org/abs/2609.06467 "Local and Global Stability in Performative Reinforcement Learning" (2026)
  - Claim: stability of policies whose deployment changes the environment.
  - Tag: RELATED.
  - Reason: dynamics depend on the deployed policy, not on an action-history occupancy. This is the nearest formal frame and should be cited for positioning.
- https://arxiv.org/abs/2611.00438 "Statistical Inference under Performativity" (2026)
  - Tag: RELATED.
  - Reason: policy-dependent data, but it is an inference paper.
- https://arxiv.org/abs/2604.28144 "Global Optimality for Constrained Exploration via Penalty Regularization" (2026)
  - Claim: constrained state-action occupancy entropy.
  - Tag: RELATED.
  - Reason: static kernel.
- https://arxiv.org/abs/2606.21271 "Reward-free Pretraining via Occupancy Coverage Maximization (ROVER)" (2026)
  - Tag: RELATED.
  - Reason: occupancy entropy for exploration, with a static kernel.
- https://arxiv.org/abs/2609.04005 "The Dually Flat Geometry of Planning as Inference" (2026)
  - Tag: RELATED.
  - Reason: duality between visitation entropy and policy, with a static kernel.
- https://arxiv.org/abs/2602.06769 "Soft Forward-Backward Representations for Zero-shot RL with General Utilities" (2026)
  - Tag: RELATED.
  - Reason: occupancy utilities, with a static kernel.
- https://arxiv.org/abs/2510.14315 "Active Measuring in RL With Delayed Negative Effects" (2025)
  - Tag: RELATED.
  - Reason: the agent's own actions have delayed effects on the environment. Accumulation is not stated.
- https://arxiv.org/abs/2604.03641 "Delayed Homomorphic RL for Environments with Delayed Feedback" (2026)
  - Tag: RELATED.
  - Reason: action-history augmentation for delay. The full text was not opened.

## (e) Open consumption-resistance datasets

NOT REACHED. No entries.
