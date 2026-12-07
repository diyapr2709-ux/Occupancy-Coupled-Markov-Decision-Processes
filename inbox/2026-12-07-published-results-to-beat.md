# Published quantitative results on antibiotic cycling and stewardship control: what could be reproduced, and beaten on its own ground

Consolidated inventory, gatherer format. Access date: 2026-12-07 unless an entry gives an earlier one (the date the
source was opened by the gatherer file cited). Status: gathered, not promoted. Nothing here is imported by code or
cited in a draft until the owner promotes it. Every number below is "reported by" the cited source; none is a result of
this project, and none was recomputed.

Sources of this consolidation (each holds the verbatim fragments, URLs opened and caveats):
- G1 inbox/2026-12-05-nichol-2015-reproduction-targets.md (2015 steering Tables 1 and 3; 2015 landscape data)
- G2 inbox/2026-12-07-cycling-results-named-papers.md (exact numbers for papers named earlier)
- G3 inbox/2026-12-07-cycling-results-2024-2026.md (new 2024-2026 items)
- G4 inbox/2026-12-05-abx-amr-simulator-recheck.md and inbox/2026-12-05-realism-and-entropy-lit.md
- G5 experiments/repro/weaver2024/VERDICT.md and SPEC.md (rung 1 not reproduced for the 2024 DQN result)
- R1 pending/2026-12-07-external-code-review.md (read-only review of two cloned repositories, written today)

Fetch caveat inherited from G1-G4: pages were read through a tool that returns quoted fragments of at most about 125
characters and rebuilds tables itself. Cells marked "tool transcription" in G2 must be checked against the source
before promotion.

Short labels used below (people's names are kept out of this file; the DOI identifies each source):
- STEER15: "Steering Evolution with Sequential Therapy to Prevent the Emergence of Bacterial Antibiotic Resistance",
  PLoS Comput Biol 11(9): e1004493 (2015), doi:10.1371/journal.pcbi.1004493.
- PLAN15: "Rational Design of Antibiotic Treatment Plans", PLoS ONE 10(5): e0122283 (2015),
  doi:10.1371/journal.pone.0122283; correction PLoS ONE 10(9): e0139387.
- DQN24: "Reinforcement learning informs optimal treatment strategies to limit antibiotic resistance", PNAS 121(16):
  e2303165121 (2024), doi:10.1073/pnas.2303165121.
- MDP19: "Pervasive and diverse collateral sensitivity profiles inform optimal strategies to limit antibiotic
  resistance", PLoS Biol 17(10): e3000515 (2019), doi:10.1371/journal.pbio.3000515.
- MDP25: "Dynamic collateral sensitivity profiles highlight opportunities and challenges for optimizing antibiotic
  treatments", PLoS Biol 23(1): e3002970 (2025), doi:10.1371/journal.pbio.3002970.
- RATM25: "Risk-Averse Antibiotics Time Machine Problem", arXiv 2501.10769 (2025); journal version Computers & OR
  (2026), doi:10.1016/j.cor.2026.107629 (not opened).
- SPTM24: "A stochastic programming approach to the antibiotics time machine problem", Math Biosci 372: 109191 (2024),
  doi:10.1016/j.mbs.2024.109191; preprint doi:10.1101/2023.08.31.555704.
- ISW11: "Informed switching strongly decreases the prevalence of antibiotic resistance in hospital wards", PLoS
  Comput Biol 7(3): e1001094 (2011), doi:10.1371/journal.pcbi.1001094.
- CYC04: "Ecological theory suggests that antimicrobial cycling will not reduce antimicrobial resistance in hospitals",
  PNAS 101(36): 13285 (2004).
- PPOW26: "Reinforcement Learning for Antibiotic Stewardship in a Simulated Hospital Ward with Coupled Within-Host and
  Transmission Dynamics", arXiv 2611.38426 (2026).
- ABX26: abx_amr_simulator, SoftwareX 35: 102872 (2026), arXiv 2603.11369; and the hosted report "Reinforcement
  Learning for Antibiotic Stewardship: Optimizing Prescribing Policies Under Antimicrobial Resistance Dynamics"
  (6 May 2026).
- CELL20: "Dynamic Control of Stochastic Evolution: A Deep Reinforcement Learning Approach to Adaptively Targeting
  Emergent Drug Resistance", JMLR 21(203) (2020), arXiv 1903.11373.

---

## 1. Summary table

"Exact" means the published number is a deterministic function of tabulated inputs (no seeds). "Room on their ground"
says whether any policy could do better than the published number without changing the authors' model, objective or
information; where only a changed information structure (for example observing the genotype between drugs) gives room,
the entry says so.

| Source | Headline number (reported by) | Tabulated? | Exact or stochastic | Code (licence) | Data (licence) | Cost to reproduce | Room on their ground |
|---|---|---|---|---|---|---|---|
| STEER15 | Table 1: P(fittest peak) per final drug, unsteered and under best single, pair, triple steering (e.g. CPD 0.81 / 0.74 / 0.57 / 0.50). Table 3: 129 of 225 single steerers worse, 67 better; 2162 / 960 of 3375 pairs; 33200 / 13933 of 50625 triples. Table 2: lowest-peak probabilities | Yes (Tables 1-3; Table 2 is a tool transcription) | Exact (r = 0, uniform prior, limit matrices) | Yes, Python 2 (MIT), commit b87a5cf | Landscape from PLAN15 Table 4 (CC BY 4.0); article CC0 | Seconds of CPU; 15^3 x 15 matrix products | None for open-loop sequences (the tables are exhaustive optima). Closed-loop steering that observes the genotype between drugs can only be equal or better; size of the gap unknown (not measured) |
| PLAN15 | CPM optima 0.6-1.0, EPM 0.38-1.0; 1111 to 0000 via CEC-CAZ-TZP-AM 0.62; 1010 via ZOX-TZP 0.71; 0000 cycles 0.70 / 0.62 / 0.62 at 2 / 4 / 6 steps (Tables 6, 7, 12) | Yes (Tables 6, 7, 12; partly transcribed; one EPM cell 0.33 sits below the abstract's 0.38) | Exact (one substitution per drug, product of one-step matrices, k <= 6) | Maple files in the supplement (article licence CC BY 4.0) | Table 4 growth rates (CC BY 4.0) | Seconds of CPU; 15^6 sequences per start | Same as STEER15: closed-loop only |
| DQN24 | 1.88 (random) and 1.41 (RL-fit) at noise modifier 40; 100/100 and 98/100 replicate comparisons | Text only; scale and budget not identifiable | Stochastic (DQN) | evo_dm GPL-3.0; figure code no licence | PLAN15 landscapes hard-coded | Not reproducible from the released material (G5, blockers 1-5) | Not assessed (no fixed target) |
| MDP19 | MDP beats random cycling "for the first 10–20 time steps"; gamma 0.99 policy below every collateral-sensitivity cycle; 10/23 permutations (0.43) beat the lab cycle | Figure only for every MDP-versus-cycle value | Stochastic rollouts of an exact value-iteration policy | None released | S1 Data (CC BY 4.0); already promoted for the v2 instance family (references/2026-11-29-ocmdp-v2-data.md) | Low compute; targets would have to be digitised from Fig 5 | None at full observation (value iteration is exact); the paper already compares closed-loop with fixed cycles |
| MDP25 | Time-dependent MDP gives "50% lower total resistance" than static MDP policies (Fig 5B) | Figure only apart from the 50% | Stochastic rollouts of exact MDP policies | Python (MIT), github.com/jamaltas/Temporal_Collateral_Sensitivity | Zenodo 10.5281/zenodo.14064963 (CC BY 4.0) | Low; replicate count and gamma not found in the text read | None at full observation; room only under partial or noisy observation |
| RATM25 | Risk-averse plan "has a 17.2% better worst 10% performance" with "only 1.8% loss from the average performance" (dynamic, N = 8 by the tool's summary) | Differences in text; absolute probabilities figure only | SAA over 2000 + 2000 scenarios, MILP (Gurobi) | None stated | 2017 23-drug growth-rate data (licence not checked) | High: commercial solver, scenario generation not released, 2 h per instance | Planner is optimal for its risk measure; room only with information it lacks |
| SPTM24 | No number in the abstract; full text not reached | Not read | SAA + DP | None seen | As RATM25 | Not assessed | As RATM25 |
| ISW11 | Informed switching (ISS_Last, ISS_7, ISS_14) "clearly outperforms both mixing and periodic cycling"; negligible above 500 beds | Figure only (10^4 simulations, bootstrap CIs); parameters fully tabulated (Tables 1-3) | Stochastic (Gillespie) | None | None (simulation) | Moderate; targets would have to be digitised | A learned policy has room against a hand-set rule, but the published targets are figure only |
| CYC04 | Cycling adds "from negligible to an additional 30%" resistant colonisation; "only 4 of these 100 parameter sets" favour 2-week-or-longer cycles | Text numbers only; trajectories figure only; parameters in captions | Deterministic ODE (random parameter draws not released) | None | None; article copyright NAS, no CC licence | Low for the Fig 2 default set | Closed-loop not considered; mixing is the comparator to match |
| PPOW26 | Terminal resistant fraction 48.24±5.27% (95% CI [46.74, 49.73]) PPO against 62.63±6.29% ([60.84, 64.41]) random, 50 evaluation episodes of one unseeded training run (Table 1) | Yes (Table 1) | Stochastic; one training run | github.com/dukee1213/amr, no licence (no reuse rights) | Simulation; parameters in Appendix A, called heuristic by the authors | Reimplementation from Appendix A, or running unlicensed code (owner decision) | Large against the only comparator (random); unknown against tuned heuristics |
| ABX26 | Hosted report, Table 3/4 medians over 60 evaluation runs: hierarchical PPO -209.4 / -95.5 / -126.4 (or -126.3) against greedy rule -218.5 / -123.8 / -154.4 (single drug / two drugs / two drugs with cross-resistance) | Yes, medians only, no intervals | Stochastic, 20 seeds x 3 rollouts | BSD-3-Clause, v0.2.0, commit 2f580c0 (reviewed, R1) | Simulation; parameters unsourced | Needs the authors' scenario configurations and tuned PPO hyperparameters, which are not in the repository (R1); running their code is the owner's decision | Some: the greedy rule and PPO are the only arms |
| CELL20 | 100% success over 1000 test episodes (single and dual drug); dual drug 47% at mutation rate 1e-2 | Text | Stochastic SDE, DDPG | None | Simulation | Moderate; no comparator in the paper | Not shared ground with cycling (continuous single-patient dosing) |

Items with no reproducible number (RELATED, one line each, details in G2, G3, G4):
- Phenotypic-heterogeneity RL, bioRxiv doi:10.1101/2025.11.21.689767: extinction "in all 100 realisations" with
  nutrient control (reported by); code github.com/quantumyeasthacker/RL-for-bacterial-control, licence not stated.
- Non-Markovian population control, ICLR 2025, arXiv 2410.08439: RL "is able to recover exact solutions"; no
  number extracted.
- Two-drug switching periods, Phys Rev E 113: 054404 (2026), arXiv 2510.01808: no number in the abstract.
- Optimal switching under therapy constraints, Phys Rev E 112: 034408 (2025), arXiv 2411.16362: no number.
- Multi-drug optimal control with horizontal transfer, J Optim Theory Appl 209(3) (2026),
  doi:10.1007/s10957-026-03025-y: final cost 1.29e8 (single patient ODE; RELATED).
- Offline DQN for H. pylori treatment choice, Nat Commun 16: 6472 (2025): 94.1% (95% CI 93.2-95.0%) against
  88.1% for non-aligned clinician choices; registry data by application only; no resistance dynamics (RELATED).
- Sepsis antibiotic dosing DQN, Artif Intell Med 150: 102811 (2024): "79.07%" model-predicted favourable prognosis
  (RELATED; not open access).
- Copper-exposure Q-learning, bioRxiv doi:10.64898/2025.12.18.695270: no number reached (RELATED).
- Closed-loop laboratory steering, bioRxiv doi:10.64898/2026.09.17.752270: 52 lineages, 70 days; qualitative.
- Collateral-sensitivity graph cycling, bioRxiv doi:10.64898/2026.01.18.700135: qualitative.
- Fitness seascapes, Sci Adv 11(24): eadv1268 (2025): a dose-dependent version of the 16-genotype data; data
  licence not checked (possible DATA).
- Two-drug collateral-sensitivity scheduling, Bull Math Biol 80(7): 1776 (2018): full text not readable; no numbers.

Not reached (from G3): full text of SPTM24; the journal version of RATM25; the arXiv fitness-landscape query (HTTP
429); phage, adaptive-therapy and Gymnasium-benchmark arXiv queries; OpenReview; TB, HIV and malaria sequencing. No
PRE-EMPTS hit was found in any pass: no source compares entropy over resistance mechanisms with entropy over drugs, and
none couples the transition kernel to a delayed occupancy of past prescribing in this project's sense (ABX26 has an
accumulate-and-leak pressure without a kernel delay; G4).

---

## 2. Entries

### STEER15: equilibrium steering on the 15-drug, 16-genotype TEM landscapes

- URLs (opened 2026-12-05 and 2026-12-07): https://pmc.ncbi.nlm.nih.gov/articles/PMC4567305 ;
  https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4567305/fullTextXML ; https://zenodo.org/records/27481 ;
  https://github.com/Daniel-Nichol/EvolutionarySteering (cloned for review only, R1).
- Exact claims (G1, G2): "We found that steering with a single drug increased the likelihood of the most resistant
  genotype emerging in 57.3% of cases and decreased the likelihood in 29.8% of cases." Pairs 64.1% / 28.4%, triples
  65.6% / 27.5%. Table 1 ("Steering sequences which minimize the probability of evolution to the highest peak of the
  landscape."), Table 2 (lowest peak, tool transcription) and Table 3 (counts of better and worse steering sequences)
  as quoted in G1 and G2. r -> infinity: 56.0%, 68.1%, 71.2% increase; 22.2%, 20.0%, 19.2% decrease.
- Model: SSWM Markov chain, Eq 3 with r = 0 (uniform over strictly fitter one-mutation neighbours), Eq 4 (a local
  optimum stays put), P* = lim P^t (Eq 6), mu* = mu P* (Eq 7), uniform initial distribution over the 16 genotypes,
  drugs composed by applying mu' = mu P*_X repeatedly.
- Known source problems (G1): Table 3 has three internal inconsistencies (CXM triples better "1486 (43.5%)"; TZP
  pairs better "11 (5.9%)"; triples-worse cells sum to 33191 against the printed 33200). The paper gives no tie
  rule; the reference code counts |difference| < 1e-15 as unchanged (R1). Table 1 probabilities are printed to two
  decimals, so no tolerance can be tighter than 0.005 per cell.
- Code: MIT, Python 2 syntax, 645 lines; it hard-codes the landscape values (R1). Data: PLAN15 Table 4, CC BY 4.0.
  Article: CC0.
- Tag: BASELINE.
- To reproduce: promotion of G1 (targets) and of the PLAN15 Table 4 data; a reimplementation from Eqs 3, 4, 6, 7 in
  exact rational arithmetic; a tie rule and per-cell tolerance fixed before running. No seeds, seconds of CPU.
- To compete: every published value is an exhaustive open-loop optimum at its length, so no fixed sequence can beat
  it. The honest beat on this ground keeps the model, landscapes, prior, final drug and number of steering drugs, and
  lets the policy observe the realised genotype after each steering drug (closed loop). That policy is at least as
  good by construction; whether and by how much it is strictly better per final drug is not measured. Prior work has
  already shown closed-loop drug choice beating fixed cycles on related ground (DQN24, MDP19), so the mechanism is
  not new; the contribution would be an exact, per-cell measurement on the published table.

### PLAN15: one-substitution-per-drug treatment plans on the same landscapes

- URLs (opened 2026-12-05, 2026-12-07): https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4422678/fullTextXML ;
  https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4581688/fullTextXML (correction).
- Exact claims (G2): "For the CPM model, the optimized probabilities ranged between 0.6 and 1.0." "For the EPM model,
  the optimized probabilities ranged between 0.38 and 1.0." "When starting at 1111 the probability for ending at 0000
  is 0.62 for the sequence CEC-CAZ-TZP-AM." Tables 6, 7 and 12 (tool transcriptions in G2; rows partly missing).
- Data: Table 4, "Average Growth Rates (x 10–3): the rows are the fitness landscapes.", 15 drugs x 16 genotypes,
  machine-readable as JATS XML cells; values transcribed twice in G1 and agreeing; the correction changes two figure-
  caption concentrations and no Table 4 value. Licence CC BY 4.0.
- Tag: BASELINE (targets) and DATA (Table 4).
- To reproduce: EPM (r = 0) and CPM (r = 1) one-step matrices, exhaustive search over 15^k sequences for k <= 6; tie
  handling and the self-loop at a local optimum are not stated (inference only). One transcribed EPM cell (0.33 for
  1111 at k = 4) is below the abstract's stated EPM minimum, so Table 7 needs a direct read before it can be a target.
- To compete: as STEER15 (closed loop only); the published objective is reversal to the wild type 0000.

### DQN24: DQN drug cycling on the same landscapes

- Status (G5): rung 1 not reproduced, because the target scale, the update budget and the origin of 1.88 and 1.41
  cannot be identified from the released material. Code GPL-3.0; figure code unlicensed; article CC BY-NC-ND 4.0.
- Tag: BASELINE (closed, not reproducible).

### MDP19 and MDP25: exact MDP drug choice on measured E. faecalis collateral profiles

- URLs: https://pmc.ncbi.nlm.nih.gov/articles/PMC6834293/ (G2) ; https://pmc.ncbi.nlm.nih.gov/articles/PMC11709278/ ;
  https://zenodo.org/api/records/14064963 ; https://api.github.com/repos/jamaltas/Temporal_Collateral_Sensitivity (G3).
- Exact claims: MDP19 "All MDP policies perform better than random drug cycling for the first 10–20 time steps";
  MDP25 "and leads to lower total resistance ([Fig 5B], 50% lower total resistance)".
- Code: MDP19 none; MDP25 MIT. Data: CC BY 4.0 for both.
- Tag: BASELINE.
- To reproduce: MDP25 has code and data, but its only number is a ratio read from a figure; MDP19 has no code and no
  numeric targets.
- To compete: both are exact value-iteration policies at full observation, so a learned policy can at best match
  them there. Both papers already compare closed-loop against fixed schedules.

### RATM25 and SPTM24: stochastic programming on the 23-drug, 16-genotype landscapes

- URLs: https://arxiv.org/abs/2501.10769 ; https://arxiv.org/html/2501.10769v1 ;
  https://api.biorxiv.org/details/biorxiv/10.1101/2023.08.31.555704 (G3).
- Exact claims: "The risk-averse solution has a 17.2% better worst 10% performance compared to the risk-neutral
  solution" "with only 1.8% loss from the average performance." (instance attribution from the tool's summary.)
- Tag: BASELINE (strongest published planner under growth-rate uncertainty on this ground).
- To reproduce: Gurobi, the 2017 replicate growth rates (licence not checked), and the unreleased scenario
  generation. Not a candidate for a first reproduction.

### ISW11 and CYC04: ward-level switching, cycling and mixing

- URLs: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3048378/fullTextXML ;
  https://pmc.ncbi.nlm.nih.gov/articles/PMC516561/ (G2).
- Exact claims: ISW11 "the overall best results can be achieved for ISS_Last and for the ISS_K with K = 7 or 14";
  CYC04 "the magnitude of this increase ranged from negligible to an additional 30%" and "For only 4 of these 100
  parameter sets did cycling periods of 2 weeks or longer reduce the rate".
- Tag: BASELINE (comparators: informed switching and 50-50 mixing).
- To reproduce: ISW11 parameters are tabulated, but every target is a figure; CYC04's equations are images and its
  random parameter draws are not released.

### PPOW26: PPO in a 200-bed ward

- URLs: https://arxiv.org/abs/2611.38426 ; https://arxiv.org/html/2611.38426v1 ; https://api.github.com/repos/dukee1213/amr (G2).
- Exact claims: "Across the 50 evaluation episodes, the terminal resistant fraction was 48.24±5.27%" "(95% CI
  [46.74,49.73]) for PPO and 62.63±6.29%" "([60.84,64.41]) for the random baseline". "We did not fix a global random
  seed during training, so the training runs are not exactly reproducible."
- Tag: BASELINE.
- To reproduce: the released checkpoint could be re-evaluated, but the code has no licence and running it is the
  owner's decision; a reimplementation from Appendix A would reproduce the environment, not the trained policy, and a
  retrained PPO is a different single draw from an unseeded process. A tolerance on 48.24% cannot separate
  "reproduced" from "one more draw" without training-run variance, which the paper does not report.
- To compete: random is the only comparator; tuned heuristics would be needed for an honest beat.

### ABX26: Gymnasium prescribing simulator and the hosted hierarchical-PPO report

- URLs: https://arxiv.org/html/2603.11369v1 ; https://github.com/jl56923/abx_amr_simulator (cloned for review only,
  R1) ; https://019dad20-3915-9e7c-382c-36ba60262202.share.connect.posit.cloud/ ; https://zenodo.org/doi/10.5281/zenodo.18969700.
- Exact claims (G2): Table 3 "HRL PPO (perfect observability, baseline)": -209.4 | -95.5 | -126.4; Table 4 fixed rule
  baseline: -218.5 | -123.8 | -154.4 (ensemble medians over 60 evaluation runs; no intervals). The same cell is -126.4
  in Table 3 and -126.3 in Table 4.
- Tag: BASELINE (and the rung-3 shared-ground candidate named on 2026-12-05).
- To reproduce: needs the scenario configurations and tuned PPO hyperparameters of the report, which are not in the
  repository at 2f580c0 (R1), and execution of the authors' code (owner decision). Medians without intervals give no
  tolerance basis.
- To compete: a learned or planned policy run on v0.2.0 against hierarchical PPO and the greedy rule at the same seeds
  and rollouts.

---

## 3. What this inventory implies (for the arena; not a decision)

- Only STEER15 and PLAN15 give exact, tabulated, deterministic targets on openly licensed data, and both share one
  landscape table (PLAN15 Table 4). A reproduction of either needs no seeds and no external code, and can be judged
  against a tolerance set by the printed precision.
- Every learned-policy number on stewardship ground (DQN24, PPOW26, ABX26) is either not reproducible from the
  released material, or a single unseeded draw, or a median without intervals behind unreleased configurations.
- On every exact planning ground (STEER15, PLAN15, MDP19, MDP25, RATM25), the published number is already optimal
  for its stated information, so a beat has to come from added information (closed loop), a changed objective, or a
  changed model, and has to say which.
