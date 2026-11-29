# Claim B literature pass: structured entropy, discrete-SAC baselines, stewardship data, confirmatory statistics

Access date for every entry: 2026-11-29. Gatherer: lit-scout. Works are cited by title and URL only.
Nothing was downloaded, cloned or run. Numbers are "reported by" the cited authors, not results of this project.
Not refiled: the structured-entropy method that reduces to class entropy with one-hot classes (filed 2026-11-16), the report of 26 November, and every item in the earlier inbox files that were read for this pass (2026-11-16 prior-art and discrete-SAC files, the 2026-11-26 comparison, target-entropy, B1 and areas 1-4 files, the 2026-11-27 passes, the 2026-11-28 next-round baselines file).

Claim searched (Claim B): in an occupancy-coupled MDP, whose kernel depends on the agent's own exponentially weighted prescribing history, entropy over resistance-mechanism classes (OC-SAC) preserves drug efficacy better than entropy over drugs (SAC). Both are discrete SAC, with temperature and critic construction tuned at parity on val seeds, followed by one preregistered test.

The search was stopped early on the coordinator's instruction. Topics 1 to 4 were each covered by at least one query; see "Null queries" at the end.

## PRE-EMPTS

None found. No opened source shows class-level entropy beating action-level entropy on a resource-depletion or history-dependent task.

## BASELINE

- **Munchausen Reinforcement Learning (NeurIPS 2020)**
  - URLs: http://export.arxiv.org/api/query?id_list=2007.14430 (abstract); https://ar5iv.labs.arxiv.org/html/2007.14430 (hyperparameters, first 100 000 characters)
  - Exact claim: "adding the scaled log-policy to the immediate reward". M-DQN is competitive with distributional methods on Atari, and M-IQN outperforms Rainbow.
  - Published configuration, reported by the authors: entropy temperature tau 0.03, Munchausen scaling alpha 0.9, log-policy clip l0 -1. "After some tuning on a few Atari games, we found a working zone for these parameters." The same values are used for all 60 games.
  - Reference implementation: https://github.com/google-research/google-research/tree/master/munchausen_rl (not opened, not cloned).
  - Tag: BASELINE. It is an entropy- and KL-regularised discrete value-based agent with a published tuned configuration and code. A reviewer can ask whether the class-versus-drug entropy result holds outside the actor-critic family. Its entropy term could carry either entropy space. The configuration is Atari-tuned and would not transfer unchanged. Adding it is the owner's scope decision.

## DATA

- **Mathematical basis for the assessment of antibiotic resistance and administrative counter-strategies (PLoS One, 2020)**
  - URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC7470328/ (first 100 000 of 165 635 characters read)
  - Exact claim: "In total, 49 active agents have been observed, which are pooled to 12 antibiotic classes."
  - Heterogeneity and diversity indices (Rényi family, plus a separate heterogeneity index) are computed over classes, and repeated at the agent level, where the results are qualitatively similar.
  - A similarity index of consumption is correlated with one of resistant pathogens across two hospital units; the authors call this paradigmatic and say that a causal effect is "still speculative".
  - No class-against-agent comparison is made for predicting resistance, and heterogeneity is not used as a control objective.
  - Tag: DATA. A measured hospital formulary nested as agents within classes (49 into 12) could ground the class-size profile of an instance. Public availability of the counts was not checked in the part read.
- **Association Between Differential Heterogeneity of Antibiotics Consumption and Share of Resistant Pathogens ... German Hospital Intensive Care Unit (Antibiotics, 2025, 14(12):1266)**
  - URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12729597/ (first 100 000 characters read)
  - This supplements the earlier one-line RELATED entry and does not retag it.
  - Exact claim: Shannon entropy is taken over substances ("n is the number of antibiotics ever in use"), not classes.
  - Data: one surgical ICU, January 2016 to March 2023; 7 718 patients; 57 antimicrobials; 155 594 antibiogram exposures; seven antibiotics evaluable for resistance. Patient-level data are not stated as public.
  - Tag: DATA. It is observational, with no class-level entropy and no comparison between class and substance level.

## RELATED

- https://arxiv.org/abs/2607.23726 (Hierarchical Soft Actor-Critic for Sparse-Reward Long-Horizon RL, 2026): entropy-regularised two-level hierarchy with continuous low-level SAC; no entropy over action groups. RELATED.
- https://arxiv.org/abs/2512.15119 (QoS-Aware Hierarchical RL for SAGIN UAV mobility, 2025): maximum entropy only on the continuous level; the discrete level uses DDQN. RELATED.
- https://arxiv.org/abs/2410.06621 (Effective Exploration Based on the Structural Information Principles, SI2E, 2024): structural entropy over an encoding tree of state-action pairs, used as an intrinsic reward, not as a policy regulariser over action classes. RELATED.
- https://arxiv.org/abs/2307.04571 (Alleviating Matthew Effect of Offline RL in Interactive Recommendation, 2023): the entropy of the logging policy relaxes pessimism; no category-against-item entropy comparison stated. RELATED.
- https://arxiv.org/abs/2605.08713 (REAP, autonomous parking, 2026): behaviour cloning of a rule-based planner is used to warm-start SAC, with no head-to-head comparison. RELATED (behaviour-cloning-of-planner evidence; nothing beyond the 2026-11-28 entry).
- https://arxiv.org/abs/2411.07372 (Identifying Differential Patient Care Through Inverse Intent Inference, 2024): imitation on sepsis data, with no RL or planner comparison. RELATED.
- https://arxiv.org/abs/2609.13730 (JumpStart: Lessons from 160,000 Training Runs, 2026): "no algorithm dominates"; tuning often changes perceived rankings, in offline RL and imitation. RELATED; it supports tuning both agents with the same budget.
- https://ar5iv.labs.arxiv.org/html/1904.06979 (A Hitchhiker's Guide to Statistical Comparisons of RL Algorithms, 2019; full text read)
  - Exact claims: "The t-test and the Welch's t-test were found to be more robust than others to violations of their assumptions." Even so, the false positive rate stays at about 0.1 for a nominal 0.05 when one distribution is skewed, whatever N, and is above nominal for bimodal distributions at N < 10.
  - Bootstrap: "α∗ is very large when using bootstrap tests, unless large sample sizes are used (>40)". Permutation "should never be used for sample sizes below N=10". "When in doubt", use α = 0.01.
  - Tag: RELATED. It bears on the t-interval decision rule when pooled-worst imputation makes d bimodal or skewed. The study is two-sample, not paired.
- https://arxiv.org/html/2304.01315v2 (Empirical Design in Reinforcement Learning, JMLR 2024; first 100 000 characters read)
  - Section 3.2: "Maximization bias"; the two-stage approach (rerun the best configuration on new seeds) "is likely to underestimate the maximum performance and is overconfident in its estimate". It proposes "bootstrapped two-stage tuning".
  - "At a minimum, you should ensure all algorithms have the same number of hyperparameter settings that are tested."
  - Section 2.5: check the Gaussian assumption before using t intervals. Section 2.7: "even 30 runs can be insufficient if the distribution is heavily skewed".
  - Tag: RELATED.
- http://export.arxiv.org/api/query?id_list=2108.13264 (Deep RL at the Edge of the Statistical Precipice, NeurIPS 2021): interval estimates, performance profiles, IQM, rliable library. RELATED (the source of the IQM and probability-of-improvement reporting already used).
- http://export.arxiv.org/api/query?id_list=1806.08295 (How Many Random Seeds? Statistical Power Analysis in Deep RL Experiments, 2018): seed-count guidelines, t-test and bootstrap tests. RELATED.
- http://export.arxiv.org/api/query?id_list=2006.16958 (Evaluating the Performance of RL Algorithms, ICML 2020): evaluation methodology for one environment and aggregated across environments. RELATED.
- http://export.arxiv.org/api/query?id_list=2210.08607 (The Impact of Task Underspecification in Evaluating Deep RL, NeurIPS 2022): "evaluating the MDP family often yields a substantially different relative ranking of methods". RELATED; it bears on a single-instance (8, 5, 4, 2, 1) test.

## Null queries (arXiv API, abstract field, sorted by date)

- "hierarchical entropy" AND reinforcement: one hit (2607.23726, above).
- entropy AND "soft actor-critic" AND (hierarchical OR factored OR grouped OR structured) AND discrete: only items above or already filed (Soft Options Critic, DASAC).
- entropy AND ("factored action" OR "factorized action" OR "combinatorial action" OR "multi-discrete") AND policy: three irrelevant hits.
- entropy AND reinforcement AND ("action categories" OR "action clusters" OR "action classes" OR "groups of actions" OR "action groups"): 0 hits.
- "maximum entropy" AND (action similarity, equivalence, abstraction or structure phrases): one irrelevant physics hit.
- redundant AND actions AND entropy AND reinforcement: only the filed redundancy method and SI2E are relevant.
- reinforcement AND (herbicide OR insecticide OR pesticide OR fungicide) AND resistance: 0 hits. A web search on mode-of-action rotation found nothing either.
- RL recommendation with entropy over category or genre and satiation: one hit (2307.04571).
- Behaviour cloning of a planner against SAC, and imitation against RL in treatment tasks: no head-to-head comparison found beyond the filed one.
