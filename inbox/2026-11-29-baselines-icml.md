# ICML proceedings pass (2019-2025): comparators for OC-SAC

Access date for every entry: 2026-11-29. Gatherer: baseline-hunter.
- Nothing was downloaded, cloned or run. Licences and commit hashes come from the GitHub REST API (api.github.com/repos/...), which was opened for each repository named.
- Numbers are "reported by" the cited authors. They are not results of this project.
- Not refiled: everything in inbox/2026-11-28-next-round-baselines.md and inbox/2026-11-29-claim-b-structured-entropy-baselines-stats.md, and the items those files list as already filed. The inbox directory could not be listed, so other earlier files were not checked directly. The ICLR 2025 items at the end may already be filed.
- The search was stopped early on the coordinator's instruction.
- Pages tried but unreadable:
  - https://proceedings.mlr.press/v202/mandal23a/mandal23a.pdf: binary PDF, so the arXiv HTML was used instead.
  - https://openreview.net/forum?id=86w3LbTNI1: browser check; nothing from this page is cited.

## Flag for the owner (formulation priority, not the entropy claim)

- Tennenholtz et al., ICML 2023 (DCMDP, entry F4.2) defines contexts whose distribution depends on an alpha-discounted sum of features of past (state, action, context). That is an exponentially weighted dependence on the agent's own action history.
- It does not address entropy allocation, so it does not pre-empt the claim under test (mechanism entropy versus drug entropy).
- Any wording that presents the occupancy-coupled MDP class as new must cite and distinguish it. The difference found: no delay term is mentioned in the parts read.
- Tagged RELATED here. Whether it counts as PRE-EMPTS for the framing is the owner's call.

## Required comparator: SAC over a mechanism-level action space

- **Published form:** none found in the ICML proceedings, meaning SAC that chooses a mechanism with action entropy, then a drug uniformly within it. It has to be built. The nearest published structure is Growing Action Spaces (entry F2.1): a coarse action level A_0 with a parent map from fine to coarse actions. It uses epsilon-greedy DQN with no entropy term.
- **Whether it matches OC-SAC:** not measured.
- **Reasoning note, not a result and not from a source:** both agents regularise the same marginal over mechanisms.
  - If OC-SAC's entropy covers only the pushforward to mechanisms, its within-mechanism split is set by the critic.
  - The mechanism-level agent fixes that split to uniform.
  - The two coincide only when the critic is flat within each mechanism, or when OC-SAC adds within-class entropy that drives it to uniform.
  - If a run shows they match, the contribution is a parametrisation, not an objective.

## Family 1: entropy or regularisation over induced state or occupancy distributions

### F1.1 Hazan, Kakade, Singh, Van Soest, "Provably Efficient Maximum Entropy Exploration", ICML 2019, PMLR 97:2681-2691
- **URL:** https://proceedings.mlr.press/v97/hazan19a.html
- **Exact claim (abstract opening):** "Suppose an agent is in a (possibly unknown) Markov Decision Process in the absence of a reward signal"
- **Code:** https://github.com/abbyvansoest/maxent, linked from the PMLR page.
  - Licence: MIT (GitHub API).
  - Latest commit: 84a1258efe27e32e41880afcf593ebf9deab78c6 (2019-05-30, "Create LICENSE.txt"). Not archived.
- **Published tuned configuration:** not checked. Only the PMLR page was opened.
- **Code released:** yes. **Data:** simulated environments; not checked.
- **Adaptation:** maximise the entropy of the induced distribution over the occupancy component of the state, for example the mechanism-occupancy vector, rather than the per-step action. This is the most direct "entropy over the induced distribution" alternative to class entropy on the policy.
- **Tag:** BASELINE.

### F1.2 Seo, Chen, Shin, Lee, Abbeel, Lee, "State Entropy Maximization with Random Encoders for Efficient Exploration" (RE3), ICML 2021, PMLR 139:9443-9454
- **URLs:**
  - https://proceedings.mlr.press/v139/seo21a.html
  - https://ar5iv.labs.arxiv.org/html/2102.09430
  - https://sites.google.com/view/re3-rl
- **Exact claim:** "Our experiments show that RE3 significantly improves the sample-efficiency of both model-free and model-based RL methods"
- **Method:**
  - Intrinsic reward r^i = log(||y_i - y_i^(k-NN)||_2 + 1), with y the output of a fixed random encoder.
  - Total reward r^e + beta_t r^i, with beta_t = beta_0 (1 - rho)^t.
- **Published configurations, reported by the authors:**
  - Table 1 (RAD+RE3, DMC): k = 3; beta_0 = 0.05 (0.25 on pendulum swingup); rho = 0.00001 (0.000025 on walker run sparse); actor and critic learning rate 0.0002; alpha learning rate 0.001.
  - Table 3 (A2C+RE3, MiniGrid, discrete): k = 3; beta = 0.1 (Empty-16x16), 0.005 (DoorKey-6x6), 0.01 (DoorKey-8x8); rho = 0; RMSprop.
  - Atari (Rainbow+RE3): beta searched over {0.0001, 0.001, 0.01}; no table.
- **Numbers, reported by the authors:** DoorKey-8x8 return 0.49 for A2C+RE3 against 0.20 for A2C+ICM at 2.4M steps (Section 4.2, Figure 11).
- **Code:** https://github.com/younggyoseo/RE3, linked from the project page.
  - Licence: none (GitHub API returns null), so it must be reimplemented.
  - Latest commit: 66cc4d16b81989b3ebfdbbfb0356612ee77a7670 (2021-07-29).
- **Data:** simulated benchmarks.
- **Adaptation:** add a k-NN state-entropy bonus on the occupancy part of the observation to drug-level discrete SAC. Tune beta over the same budget as the temperature.
- **Tag:** BASELINE.

### F1.3 Mutti, De Santi, Restelli, "The Importance of Non-Markovianity in Maximum State Entropy Exploration", ICML 2022, PMLR 162:16223-16239
- **URL:** https://proceedings.mlr.press/v162/mutti22a.html
- **Exact claim:** "we argue that non-Markovianity is instead paramount for maximum state entropy exploration in a finite-sample regime"
- **Code:** no link on the PMLR page. Not found.
- **Tag:** RELATED. It bears on whether occupancy entropy needs history-dependent policies. In this project the history is in the observation.

### F1.4 Tiapkin et al., "Fast Rates for Maximum Entropy Exploration", ICML 2023, PMLR 202:34161-34221
- **URL:** https://proceedings.mlr.press/v202/tiapkin23a.html
- **Exact claim:** "yielding a statistical separation between maximum entropy exploration and reward-free exploration."
- **Code:** no link on the page. Not found.
- **Tag:** RELATED (theory).

### F1.5 Zamboni, Cirino, Restelli, Mutti, "How to Explore with Belief: State Entropy Maximization in POMDPs", ICML 2024, PMLR 235:58140-58157
- **URL:** https://proceedings.mlr.press/v235/zamboni24a.html
- **Exact claim (on prior work):** "They typically assume full observability of the state of the system"
- **Code:** no link on the page. Not found.
- **Tag:** RELATED. This is state entropy under partial observability, relevant if the pending occupancy is ever not fully observed.

### F1.6 Barakat, Fatkhullin, He, "Reinforcement Learning with General Utilities: Simpler Variance Reduction and Large State-Action Space", ICML 2023, PMLR 202:1753-1800
- **URL:** https://proceedings.mlr.press/v202/barakat23a.html
- **Exact claim:** "we propose a simpler single-loop parameter-free normalized policy gradient algorithm"
- **Code:** no link on the page. Not found.
- **Tag:** RELATED. General utilities are concave functions of the occupancy measure; entropy of an occupancy pushforward is one such function.

## Family 2: improved discrete SAC and entropy-regularised value methods

### F2.1 Farquhar, Gustafson, Lin, Whiteson, Usunier, Synnaeve, "Growing Action Spaces" (GAS), ICML 2020, PMLR 119:3040-3051
- **URLs:**
  - https://proceedings.mlr.press/v119/farquhar20a.html
  - https://ar5iv.labs.arxiv.org/html/1906.12266
- **Exact claims:**
  - "we use a curriculum of progressively growing action spaces to accelerate learning"
  - "Each action space is a subset of the next."
- **Method as extracted:**
  - Each action at level l > 0 has a parent at level l-1.
  - Q_{l+1}(s,a) = Q_l(s, parent_l(a)) + Delta_l(s,a), with a shared encoder.
  - Off-action-space updates: a level is sampled per episode, and that experience updates every finer level.
  - Exploration is epsilon-greedy; GAS itself uses no entropy term.
- **Published configuration, reported by the authors** (DQN, Acrobot and Mountain Car; appendix table, number not recorded):
  - Batch 128; buffer 10000; target update 200.
  - Epsilon 1.0 to 0.1 over 25000 steps; level lead-in 25000 steps; level growth 25000 steps.
  - 4 environment steps per update; Adam learning rate 5e-4, eps 1e-4.
  - gamma 0.998 (Acrobot) and 0.99 (Mountain Car); 10 seeds (Figure 1).
- **StarCraft runs:** n-step Q-learning, learning rate 2.5e-4, 5 seeds (Figure 3). The Mix&Match baseline uses an entropy coefficient of 8e-3, chosen by random search.
- **Numbers:** none in the text; results are in Figures 1 and 3 only.
- **Code:** https://github.com/TorchCraft/TorchCraftAI/tree/gas-micro, linked from the PMLR page.
  - Licence: MIT.
  - The repository is archived.
  - Branch gas-micro head: 33ed69ea5ee80b02b7ab64e0eb8747033c1ae6c8 (2019-07-01, "experimental code for growing the action space in micro scenarios").
- **Released:** StarCraft micro code yes. Code for the discretised-control runs: not found.
- **Adaptation:** the nearest published template for the required mechanism-level comparator. Set A_0 = mechanisms and parent(drug) = mechanism.
  - Run discrete SAC over A_0, with the drug drawn uniformly within the mechanism. This is the required arm.
  - Optionally add the GAS additive critic as a second arm.
- **Tag:** BASELINE.

### F2.2 Chandak, Theocharous, Kostas, Jordan, Thomas, "Learning Action Representations for Reinforcement Learning", ICML 2019, PMLR 97:941-950
- **URL:** https://proceedings.mlr.press/v97/chandak19a.html
- **Exact claim:** "We provide an algorithm to both learn and use action representations and provide conditions for its convergence."
- **Code:** no link on the page. Not found.
- **Tag:** RELATED. A reviewer may ask whether a learned action grouping recovers the given mechanism grouping; that would be the "groups learned, not given" control.

### F2.3 Geist, Scherrer, Pietquin, "A Theory of Regularized Markov Decision Processes", ICML 2019, PMLR 97:2160-2169
- **URL:** https://proceedings.mlr.press/v97/geist19a.html
- **Exact claim:** "We propose a general theory of regularized Markov Decision Processes that generalizes these approaches in two directions"
- **Code:** none on the page.
- **Tag:** RELATED. Pushforward entropy is a regulariser that is convex in the policy, so this theory covers OC-SAC's soft Bellman operator.

### F2.4 Han, Sung, "Diversity Actor-Critic: Sample-Aware Entropy Regularization for Sample-Efficient Exploration", ICML 2021, PMLR 139:4018-4029
- **URL:** https://proceedings.mlr.press/v139/han21a.html
- **Exact claim:** "Numerical results show that DAC significantly outperforms existing recent algorithms for reinforcement learning."
- **Code:** no link on the page. Not found.
- **Tag:** RELATED. Entropy is taken over a mixture of the policy and the replay action distribution, a different entropy space; the experiments are continuous.

### F2.5 Kim, Sung, "An Adaptive Entropy-Regularization Framework for Multi-Agent Reinforcement Learning" (ADER), ICML 2023, PMLR 202:16829-16852
- **URL:** https://proceedings.mlr.press/v202/kim23v.html
- **Exact claim:** "the proposed scheme significantly outperforms current state-of-the-art multi-agent RL algorithms"
- **Code:** no link on the page. Not found.
- **Tag:** RELATED. Entropy is allocated adaptively across factors of a joint action, the nearest ICML precedent for choosing where entropy goes.

### F2.6 Zhang, Chang, Gao, "When Maximum Entropy Misleads Policy Optimization", ICML 2025 (arXiv 2506.05615 journal reference)
- **URL:** https://arxiv.org/abs/2506.05615
- **Exact claim:** "entropy maximization enhances exploration and robustness, it can also mislead policy optimization."
- **Code:** none on the arXiv page.
- **Tag:** RELATED. A reviewer can use it to argue that any entropy, drug or mechanism, harms tasks needing low-entropy policies. That supports reporting the temperature-0 candidate and the matched-temperature curve.

## Family 3: behaviour-cloning-regularised or planner-guided RL

### F3.1 Ball, Smith, Kostrikov, Levine, "Efficient Online Reinforcement Learning with Offline Data" (RLPD), ICML 2023, PMLR 202:1577-1594
- **URLs:**
  - https://proceedings.mlr.press/v202/ball23a.html
  - https://ar5iv.labs.arxiv.org/html/2302.02948
- **Exact claim:** "can we simply apply existing off-policy methods to leverage offline data when learning online?"
- **Design choices:** symmetric sampling (50% online, 50% offline per batch); LayerNorm in the critic; high UTD with a random ensemble.
- **Published configuration, reported by the authors:**
  - Table 1: batch 128 online + 128 offline; gamma 0.99; UTD 20 (state-based); 10 critics; Adam learning rate 3e-4; critic EMA 0.005; width 256; initial alpha 1.0; target entropy -dim(A)/2.
  - Table 2, per domain: entropy backups on for Locomotion only; clipped double Q on for Locomotion and Adroit.
- **Numbers, reported by the authors:** "2.5x" over the best prior result on Sparse Adroit Door (Section 5, Figure 4). All tasks are continuous; no discrete experiment.
- **Code:** https://github.com/ikostrikov/rlpd, named in the paper; the PMLR page has no code link.
  - Licence: MIT.
  - Latest commit: c90fd4baf28c9c9ef40a81460a2e395092844f88 ("Initial commit"; committer date 2023-02-13).
- **Data:** D4RL and V-D4RL (public benchmarks).
- **Adaptation:** discrete SAC (drug or mechanism entropy) with planner trajectories as the offline buffer, 50/50 sampling and a LayerNorm critic. Tune at parity; the continuous table does not transfer.
- **Tag:** BASELINE.

### F3.2 Uchendu et al., "Jump-Start Reinforcement Learning" (JSRL), ICML 2023, PMLR 202:34556-34583
- **URLs:**
  - https://proceedings.mlr.press/v202/uchendu23a.html
  - https://ar5iv.labs.arxiv.org/html/2204.02372 (first 100000 of 108357 characters)
- **Exact claims:**
  - "naively performing such initialization in RL often works poorly, especially for value-based methods"
  - "we roll out pi_g for h steps, then pi_e continues acting"
- **Published configuration, reported by the authors** (Appendix A.4):
  - Hyperparameters H1, number of stages n and threshold beta.
  - Moving-average horizon 5 evaluations (D4RL) or 3 (grasping).
  - The tolerance and stage count for the main runs are not stated. Table 11 ablates n = 10 with tolerances of 0%, 5% and 15%.
- **Numbers, reported by the authors:** Table 1, antmaze-medium-play, 100k offline transitions: IQL 32.8 +/- 32.6 against IQL+JSRL 86.7 +/- 3.7.
- **Code:** no repository in the paper. The paper names a project page, https://jumpstartrl.github.io, which was not opened. Code: not found.
- **Adaptation:** the planner rolls in for h quarters, then the SAC or OC-SAC agent takes over, with h shrinking on a curriculum. Must be reimplemented.
- **Tag:** BASELINE.

### F3.3 Liu, Yoneda, Wang, Walter, Chen, "Active Policy Improvement from Multiple Black-box Oracles" (MAPS), ICML 2023, PMLR 202:22320-22337
- **URL:** https://proceedings.mlr.press/v202/liu23av.html
- **Exact claim:** "These experts do not universally outperform each other across all states"
- **Code:** no link on the page. Not found.
- **Tag:** RELATED. It applies if the planner and the heuristics are offered together as oracles.

## Family 4: performative or self-induced distribution shift, and evolving populations

### F4.1 Mandal, Triantafyllou, Radanovic, "Performative Reinforcement Learning", ICML 2023, PMLR 202:23642-23680
- **URLs:**
  - https://proceedings.mlr.press/v202/mandal23a.html
  - https://ar5iv.labs.arxiv.org/html/2207.00046 (read in full, in two parts)
- **Exact claims:**
  - "We introduce the framework of performative reinforcement learning"
  - "we apply regularization in the occupancy measure space"
  - Objective (Eq. 5): sum_{s,a} d(s,a) r_t(s,a) - (lambda/2) ||d||_2^2.
- **Setup, reported by the authors:** grid world with follower agents responding by Boltzmann softmax (temperature beta).
  - lambda = 1 with beta varied (Figure 1); beta = 10 with lambda varied (Figure 2).
  - gamma 0.9; 1000 iterations; finite-sample runs over 20 seeds.
- **Findings, reported by the authors:** convergence only for large enough lambda (Figure 2). Table 1 gives compute times (767 s repeated policy optimisation, 33,746 s finite-sample).
- **Code:** none on the PMLR page or in the paper. Not found.
- **Adaptation:** the shift there comes from retraining across deployments, not from within-episode action history. That makes it a conceptual neighbour, not a parity comparator.
- **Tag:** RELATED.

### F4.2 Tennenholtz, Merlis, Shani, Mladenov, Boutilier, "Reinforcement Learning with History Dependent Dynamic Contexts" (DCMDP), ICML 2023, PMLR 202:34011-34053
- **URLs:**
  - https://proceedings.mlr.press/v202/tennenholtz23a.html
  - https://ar5iv.labs.arxiv.org/html/2302.02061 (read in full, in two parts; the page ends with a conversion error)
- **Exact claims:**
  - "We introduce Dynamic Contextual Markov Decision Processes (DCMDPs),"
  - "history dependence is structured using an aggregation of state-action-context-dependent features"
  - "The discount α allows for immediate effects to diminish over time (if less than 1)."
- **Methods:** LDC-UCB (regret bounds) and DCZero (MuZero-based).
- **Setup, reported by the authors:** MovieLens AttractionEnv and NoveltyEnv; H = 300, M = 6, A = 6, d = 20, alpha = 0.99. Baselines are MuZero and a 30-step history-stacking variant (Hist-MuZero). "DCZero is able to outperform both baselines" (Figure 2, 95% CIs; no numbers in the text).
- **Code:** not found. **Data:** MovieLens is public.
- **Hyperparameters:** no table; MuZero defaults.
- **Tag:** RELATED. This is the formulation-priority item; see the flag at the top.

### F4.3 Basu, Das, Driss, Mukherjee, "Performative Policy Gradient: Optimality in Performative Reinforcement Learning" (PePG), ICML 2026, PMLR 306:6939-6983
- Outside the 2019-2025 window, included because a reviewer would cite it.
- **URLs:**
  - https://proceedings.mlr.press/v306/basu26a.html
  - https://arxiv.org/html/2512.20576v1 (first 100000 characters)
- **Exact claim:** "PePG is the first policy gradient algorithm designed to account for performativity in RL."
- **Configuration, reported by the authors:**
  - PePG eta = 0.1; regularised PePG entropy lambda = 2.0; RPO-FS and MDRR lambda = 0.1.
  - 8x8 grid; gamma 0.9; 100 trajectories per iteration; 20 seeds (Figure 2).
  - The iteration count is inconsistent within the page (T = 100 against 1000).
- **Code:** PMLR links https://github.com/brahimdriss/PePG.
  - Licence: none (null).
  - Latest commit: 66a400584c5c507b695ba44b35f7016a2839fa4b (2026-05-27).
  - arXiv v1 instead names github.com/udvasdas/PePG_2025, which returns 404 from the GitHub API.
- **Tag:** RELATED.

### F4.4 Mandal, Radanovic, "Performative Reinforcement Learning with Linear Markov Decision Process", AISTATS 2025 (not ICML), PMLR 258:3232-3240
- **URL:** https://proceedings.mlr.press/v258/mandal25a.html
- **Exact claim:** "The main challenge with linear MDP is that the regularized objective is no longer strongly convex"
- **Code:** none on the page.
- **Tag:** RELATED.

## Missing comparators a reviewer would ask for, found outside ICML (venue checked on the arXiv page)

- **Laidlaw, Singhal, Dragan, "Correlated Proxies: A New Definition and Improved Mitigation for Reward Hacking" (ORPO), ICLR 2025 spotlight**
  - URL: https://arxiv.org/abs/2403.03185
  - Exact claim: "we introduce a definition of reward hacking based on the correlation between proxy and true rewards"
  - Code: https://github.com/cassidylaidlaw/orpo. Licence: none (null). Commit: not checked.
  - Why a reviewer asks: it regularises occupancy-measure divergence to a reference policy instead of action divergence. With the planner as the reference, it is the "KL over occupancy, not actions" comparator.
  - Tag: BASELINE.
- **Kratz, Adamczyk, "Reinforcement Learning for Control of Non-Markovian Cellular Population Dynamics", ICLR 2025 (arXiv 2410.08439 v3)**
  - URL: https://arxiv.org/html/2410.08439v3
  - Exact claim: the RL policy "is capable of controlling the cell population better than any other scheme" (Figure 3). PPO and SAC underperform DQN (Figure 4).
  - Configuration, reported by the authors (Table 2, Double DQN): batch 32; exploration 0.05; learning rate 3.60e-4; target update 1k; gamma 0.999; buffer 100000; 5 stacked frames of growth rate and one-hot actions.
  - Code: https://github.com/JacobHA/RL4Dosing (the paper says it reproduces all experiments). Licence: not checked.
  - Tag: RELATED. It is a single drug on/off with memory in the dynamics, and the precedent for history-stacked observations in drug control.
- **Huang, Thoma, Shen, Nax, He, "Learning to Steer Markovian Agents under Model Uncertainty", ICLR 2025**
  - URL: https://arxiv.org/abs/2407.10207
  - Exact claim: "Theoretically, we identify conditions for the existence of steering strategies to guide agents to the desired policies."
  - Code: none on the page.
  - Tag: RELATED.

## Not found in this pass

- A published discrete-SAC tuned configuration from ICML 2019-2025.
- An ICML paper on RL for antibiotic cycling or for steering evolving pathogen populations.
- Official JSRL code.
- Code for Performative RL (ICML 2023) and for DCMDP.
