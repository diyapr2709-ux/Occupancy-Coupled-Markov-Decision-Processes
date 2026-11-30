# NeurIPS proceedings pass (2019-2025): comparators for OC-SAC

- Access date for every entry: 2026-11-29. Gatherer: baseline-hunter.
- Nothing was downloaded, cloned or run. Repository facts come from the GitHub REST API; one source file (CleanRL) was read as text only.
- Every number is "reported by" the cited authors. None is a result of this project.
- Quotes are short, because the extraction tool caps quotes at 125 characters. Where a line says "as extracted", the wording is the tool's paraphrase, not the authors' text.
- Hosts that could not be read: proceedings.neurips.cc, papers.nips.cc and neurips.cc refused connections (ECONNREFUSED) on every attempt, and OpenReview forum and note pages returned a browser challenge. The same papers were read from arXiv or ar5iv, mlanthology and the OpenReview search API instead.
- Duplicates were checked against four files: inbox/2026-11-28-next-round-baselines.md, inbox/2026-11-29-claim-b-structured-entropy-baselines-stats.md, inbox/2026-11-29-baselines-arxiv.md and inbox/2026-11-29-baselines-icml.md. The inbox directory could not be listed, so the 16-27 Nov files were NOT checked.
- Not refiled, because they are already in those files: Munchausen RL, MVI(q), HuRL, TD3+BC, HSD-3, Hybrid SAC, Growing Action Spaces, DCMDP and the performative RL papers.
- The search was stopped early on the coordinator's instruction.

## PRE-EMPTS

None found. No NeurIPS page opened puts entropy over action classes or mechanisms in a history-dependent MDP.

## Required comparator: SAC over a mechanism-level action space

- No NeurIPS 2019-2025 paper opened implements it: choose the mechanism with action entropy, then a drug uniformly within it.
- The nearest NeurIPS structure is the factored-action Q decomposition (RELATED entry R6). That is a product of sub-actions, not the nested mechanism-to-drug map. The chain-rule analysis, with OC-SAC and SAC as special cases of a two-temperature split, is already filed in inbox/2026-11-29-baselines-arxiv.md.
- Whether the mechanism-level agent matches OC-SAC: not measured.

## BASELINE

### B1. QDagger: Agarwal, Schwarzer, Castro, Courville, Bellemare, "Reincarnating Reinforcement Learning: Reusing Prior Computation to Accelerate Progress", NeurIPS 2022
- **URLs:**
  - https://ar5iv.labs.arxiv.org/html/2206.01626 (first 100000 of 114623 characters)
  - https://api.github.com/repos/google-research/reincarnating_rl
  - https://api.github.com/repos/google-research/reincarnating_rl/commits/master
- **Method (as extracted):**
  - A distillation term weighted by lambda_t is added to the n-step TD loss (Eq. 2, Sec. 4.1).
  - That term is the cross-entropy between the teacher's policy and the student's softmax over Q-values.
  - lambda_t is decayed "linearly over training steps", or set by an affine function of the student-to-teacher return ratio (App. A.3).
  - Base agents: DQN, Dopamine Rainbow, Impala-CNN Rainbow.
  - Benchmarks: 10 Atari games with sticky actions, plus DMC humanoid:run and the Balloon Learning Environment.
- **Numbers, reported by the authors (as extracted):**
  - Figure 2: only QDagger surpasses the teacher within 10M frames.
  - Figure 2: the tabula rasa 3-step DQN student reaches an IQM teacher-normalised score of about 0.39.
  - Figure 2: QDagger beats the teacher in 75% of runs.
- **Published configuration, reported by the authors:**
  - Grid (App. A.3): lambda_0 in {1.0, 3.0} and temperature tau in {0.1, 1.0}.
  - Impala-CNN Rainbow (App. A.4, Fig. A.15): distillation coefficient 1.0; tau swept over {0.1, 1.0}.
  - Offline pretraining (Table A.1): 100K gradient steps x 10 iterations.
  - The offline learning rate is inconsistent within the paper: Table A.1 gives 1e-4, while the appendix text says 1e-5.
  - The values finally chosen from the grid: NOT EXTRACTED.
- **Official code:** https://github.com/google-research/reincarnating_rl
  - Licence: Apache-2.0 (GitHub API). Built on Dopamine.
  - The repository is archived.
  - master HEAD: e9df46e9a20bff1ad4df097258b454c72688c196 (2023-07-05).
  - Not cloned.
- **Second implementation:** CleanRL, https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/qdagger_dqn_atari_impalacnn.py
  - Latest commit touching the file: 004f8a086a892a2a180f4dd332b90d83a968aa7a (2025-07-08).
  - Repository licence: "Other" per the API; the licence text was not read.
  - Code defaults:
    - teacher steps 500000, offline steps 500000
    - temperature 1.0, lr 1e-4, buffer 1e6, gamma 0.99
    - target frequency 1000, batch 32, 1e7 timesteps
  - The online phase sets "distill_coeff = max(1 - np.mean(episodic_returns) / np.mean(teacher_episodic_returns), 0)".
  - These are code defaults, not a published tuned table.
- **Adaptation:**
  - Teacher: the planner's policy. At sigma > 0 this must be the replanning variant, not the noise-free planner.
  - Loss: add lambda_t * CE(teacher, pi) to the actor loss of both SAC and OC-SAC, identically, with the same return-ratio decay.
  - This is the discrete BC-to-planner comparator that the filed TD3+BC entry lacks.
  - Adding it is the owner's scope decision.
- **Tag:** BASELINE.

### B2. Decoupled discrete SAC (Asad, Babanezhad, Vaswani): venue and code status only, supplementing the filed 2026-11-28 entry
- **URLs:**
  - https://api2.openreview.net/notes/search?term=Revisiting%20Actor-Critic%20Methods%20in%20Discrete%20Action%20Off-Policy%20Reinforcement%20Learning&type=terms&content=all&source=all&limit=5
  - https://arxiv.org/abs/2509.09838
  - https://arxiv.org/html/2509.09838v2 (read from offsets 60000 and 150000)
- **Venue correction:** OpenReview lists the same authors' "Revisiting Actor-Critic Methods in Discrete Action Off-Policy Reinforcement Learning" in two places:
  - venueid NeurIPS.cc/2025/Workshop/ARLET (forum HEYNgFHl2d)
  - ICLR.cc/2026/Conference/Rejected_Submission (forum LOuMDqWxNN)
  - It is therefore a NeurIPS 2025 workshop paper, not main track.
  - A search snippet that called it "NeurIPS 2025" points to neurips.cc/virtual/2025/136130. That page could not be opened.
- **Code:** not found. There is none on the arXiv page (v2, 2026-05-11) and no code field in the OpenReview search results.
- **Hyperparameter table:** still NOT EXTRACTED.
  - The v2 HTML (198538 characters) ends inside Appendix C, so Appendix E is not in the HTML.
  - The PDF exceeds the 10 MB fetch limit.
- **Tag:** BASELINE (unchanged).

### B3. MAMBA: Cheng, Kolobov, Agarwal, "Policy Improvement via Imitation of Multiple Oracles", NeurIPS 2020 (spotlight)
- **URLs:**
  - https://ar5iv.labs.arxiv.org/html/2007.00795 (first 100000 of 140276 characters)
  - https://arxiv.org/abs/2007.00795v2
  - https://api.github.com/repos/microsoft/MAMBA
  - https://api.github.com/repos/microsoft/MAMBA/license
  - https://api.github.com/repos/microsoft/MAMBA/commits/master
- **Exact claim:** MAMBA "greatly outperforms PG-GAE and AggreVaTeD across all the environments, even when just using a single oracle" (Sec. 5).
- **Method:** a GAE-style lambda-weighted advantage built on f^max(s) = max_k V^k(s). lambda = 0 gives AggreVaTeD-style updates and lambda = 1 gives policy gradient.
- **Setup, reported by the authors:**
  - Environments: CartPole, DIP, HalfCheetah and Ant, all described as "continuous Gym" tasks.
  - Oracles: partially trained networks, 8 / 4 / 2 / 2 per environment.
  - Seeds: medians over 8.
- **Published configuration, reported by the authors:**
  - lambda = 0.9 in the main runs; lambda = 0.5 was worst in the sweep (Fig. 2).
  - Rollouts per iteration: 8 (CartPole, DIP) and 256 (HalfCheetah, Ant).
  - Optimiser: Adam for CartPole; natural gradient for the others.
  - Learning rates (App. D): NOT EXTRACTED.
- **Official code:** https://github.com/microsoft/MAMBA
  - Licence: the API reports "Other" (NOASSERTION), but the LICENSE file decodes to MIT text with Microsoft copyright.
  - The repository is archived.
  - master HEAD: efac969a8ce9d81d5ce8781e72ac630f03e58d7b (2021-04-12).
  - Not cloned.
- **Adaptation:**
  - Oracles: the replanner, tuned cycling and myopic greedy, each with a Monte Carlo value estimate.
  - Use the max-oracle value as the advantage baseline.
  - MAMBA is on-policy policy gradient. Within SAC or OC-SAC, the max-oracle value would instead enter as a HuRL heuristic (HuRL is filed). Parity across on-policy and off-policy agents is the owner's scope decision.
- **Tag:** BASELINE (multiple oracles).

### B4. BPQL: Kim, Kim, Kang, Baek, Han, "Belief Projection-Based Reinforcement Learning for Environments with Delayed Feedback", NeurIPS 2023
- **URLs:**
  - https://mlanthology.org/neurips/2023/kim2023neurips-belief
  - https://api.github.com/search/repositories?q=BPQL+belief+projection
  - https://api.github.com/repos/jangwonkim-cocel/BPQL/commits?per_page=1
- **Claims (as extracted):** it targets "the state-space explosion problem" of augmented-state delay methods. The critic is evaluated on inputs of the original state size, and it "significantly outperforms other algorithms" on continuous control.
- **Published configuration:** NOT EXTRACTED. The proceedings PDF was unreachable.
- **Official code:** https://github.com/jangwonkim-cocel/BPQL
  - The repository describes itself as the paper's source code.
  - Licence: MIT (API search result).
  - HEAD: 5ae799ed9f206fcb475f0c55835acc9051ccbab2 (2025-05-24).
  - Not cloned.
  - Note: the repository URL first given by search (jangwon-kim-cocel/BPQL) returns 404.
- **Adaptation:**
  - The pending-occupancy observation is an augmented-state construction for delayed action effects.
  - A BPQL-style arm keeps the full observation for the actor. Its critic uses the projected belief state instead of the pending window.
  - This is a delay-handling control a reviewer can ask for. Whether the critic may drop the pending window is a design question for the owner.
- **Tag:** BASELINE (delay handling).

## RELATED

### R1. Variational Delayed Policy Optimization (VDPO), Wu et al., NeurIPS 2024 (spotlight)
- **URLs:**
  - https://arxiv.org/html/2405.14226v2
  - https://api.github.com/repos/QingyuanWuNothing/VDPO
  - https://api.github.com/repos/QingyuanWuNothing/VDPO/commits/main
- **Exact claim:** it "reformulates delayed RL as a variational inference problem".
- **Setup:** TD learning with delay-free SAC, then behaviour cloning to a transformer policy.
- **Numbers, reported by the authors (Table 2, normalised return at 5 delays):**
  - Ant-v4: 1.11 +/- 0.04, against AD-SAC 0.72 +/- 0.25.
  - BPQL is higher on Hopper-v4 (1.25 against 1.22).
- **Configuration (Table 5):**
  - buffer 1e6, batch 256, gamma 0.99
  - actor lr 3e-4, critic lr 1e-3
  - [256, 256] networks; transformer with embedding 256, 3 layers, 1 head
- **Code:** https://github.com/QingyuanWuNothing/VDPO
  - Licence: none (null), so it must be reimplemented.
  - HEAD: 6949511139437ba9bc65bc526b426db803e5b587 (2024-12-09).
- **Tag:** RELATED (continuous MuJoCo, observation delay).

### R2. Rebounding Bandits for Modeling Satiation Effects, Leqi, Kilinc-Karzan, Lipton, Montgomery, NeurIPS 2021
- **URLs:**
  - https://arxiv.org/abs/2011.06741v3
  - https://ar5iv.labs.arxiv.org/html/2011.06741 (first 100000 of 187612 characters)
- **Exact model:**
  - Recursion: "s_{k,t} := γ_k(s_{k,t-1}+u_{k,t-1}) + z_{k,t-1}".
  - The expected reward is b_k - lambda_k * s_{k,t}, which is an exponentially weighted history of the agent's own pulls.
- **Claims (as extracted):**
  - With identical deterministic dynamics, a greedy cyclic policy is optimal (equivalent to a Max K-Cut instance).
  - "w-lookahead policy" planning.
  - Explore-Estimate-Plan (EEP) for unknown stochastic dynamics.
- **Numbers, reported by the authors:**
  - Fig. 3b: regret slopes near 2/3, matching the O(T^{2/3}) bound.
  - Setup: 5 arms, sigma_z = 0.1, Gurobi 9.1.
- **Code:** not found (arXiv page, the ar5iv text read, and one web search).
- **Tag:** RELATED.
  - It is the closest NeurIPS precedent for rewards driven by an exponentially weighted history of the agent's own actions. A reviewer may cite its cyclic-optimality result against the tuned-cycling baseline.
  - Its w-lookahead policy is a receding-horizon planner like the replanner.
  - It is a bandit: no state transitions, no mechanism classes and no delay.

### R3. Recovering Bandits, Pike-Burke, Grunewalder, NeurIPS 2019 (spotlight)
- **URL:** https://arxiv.org/abs/1910.14354
- **Claim:** the expected reward depends on "the time since the arm was last played". It uses Gaussian-process estimation with optimistic planning and lookahead regret.
- **Code:** not found.
- **Tag:** RELATED.

### R4. OPEN: Chandak, Shankar, Bastian, da Silva, Brunskill, Thomas, "Off-Policy Evaluation for Action-Dependent Non-Stationary Environments", NeurIPS 2022
- **URLs:**
  - https://ar5iv.labs.arxiv.org/html/2301.10330 (first 100000 characters)
  - https://api.github.com/repos/yashchandak/activeNS
  - https://api.github.com/repos/yashchandak/activeNS/commits/main
- **Exact definition:** "Active: where the changes result due to the agent's past interactions with the system".
- **Setup:** domains include Type-1 Diabetes Management and MEDEVAC; 30 trials per setting (Fig. 5, graphical only).
- **Code:** https://github.com/yashchandak/activeNS
  - Licence: Apache-2.0.
  - HEAD: 46e74eb0d633ca9220f44cfb6a5bff9fef89ee0e (2023-03-12).
- **Tag:** RELATED (evaluation, not control). It is a precedent term, "active non-stationarity", for the occupancy coupling.

### R5. SPIN: Chandak, Jordan, Theocharous, White, Thomas, "Towards Safe Policy Improvement for Non-Stationary MDPs", NeurIPS 2020
- **URL:** https://arxiv.org/abs/2010.12645
- **Claim:** "Safety is ensured using sequential hypothesis testing of a policy's forecasted performance".
- **Code:** not found on the page.
- **Tag:** RELATED.

### R6. Tang, Makar, Sjoding, Doshi-Velez, Wiens, "Leveraging Factored Action Spaces for Efficient Offline Reinforcement Learning in Healthcare", NeurIPS 2022
- **URLs:**
  - https://arxiv.org/abs/2305.01738
  - https://ar5iv.labs.arxiv.org/html/2305.01738 (first 100000 of 186926 characters)
  - https://api.github.com/repos/MLD3/OfflineRL_FactoredActions
  - https://api.github.com/repos/MLD3/OfflineRL_FactoredActions/commits/main
- **Method:** a linear Q decomposition over sub-actions, "unbiased" under Theorem 1. The authors add: "Perhaps surprisingly, none of the conditions are necessary".
- **Setup:** MIMIC-III with a 5x5 factored action space, using discrete BCQ with threshold tau = 0.5. Policies were selected by validation WIS with ESS >= 200.
- **Numbers, reported by the authors (Fig. 7, test WIS):**
  - Factored BCQ: 91.62 +/- 2.12
  - Baseline BCQ: 90.44 +/- 2.44
  - Clinician: 90.29 +/- 0.51
- **Code:** https://github.com/MLD3/OfflineRL_FactoredActions
  - Licence: MIT.
  - HEAD: b3491fa88687e33064a220f598673e353e1c2ffa (2022-11-27).
- **Data:** the authors call MIMIC-III "publicly available through the PhysioNet website".
- **Tag:** RELATED. The action space is a product of sub-actions, not a mechanism-to-drug nesting, and the method is offline.

### R7. Cai, Han, Cao, "Performative Control for Linear Dynamical Systems", NeurIPS 2024
- **URL:** https://arxiv.org/abs/2410.23251
- **Claim:** the controller's policy changes the system dynamics. It defines a performatively stable control solution and proposes "a repeated stochastic gradient descent scheme that converges to the PSC solution".
- **Code:** not found.
- **Tag:** RELATED.

### R8. Kumar, Zhou, Tucker, Levine, "Conservative Q-Learning for Offline RL", NeurIPS 2020: discrete variant
- **URLs:**
  - https://ar5iv.labs.arxiv.org/html/2006.04779 (characters 60000-160000)
  - https://api.github.com/repos/aviralkumar2907/CQL
- **Numbers, reported by the authors (Table 3, 1% data, CQL(H) against QR-DQN):**
  - Breakout: 61.1 against 7.9
  - Qbert: 14012.0 against 383.6
- **Configuration:** the Atari alpha was NOT EXTRACTED.
- **Code:** https://github.com/aviralkumar2907/CQL (atari/ subdirectory). Licence: none (null).
- **Tag:** RELATED. It would fit as a regulariser if planner trajectories become an offline buffer; RLPD, which is filed, covers that role with a licence.

### R9. Vieillard, Kozuno, Scherrer, Pietquin, Munos, Geist, "Leverage the Average: an Analysis of KL Regularization in RL", NeurIPS 2020
- **URL:** https://arxiv.org/abs/2003.14089
- **Claim:** KL regularisation "implicitly averages q-values", with a bound that has "a linear dependency to the horizon".
- **Code:** not found.
- **Tag:** RELATED (theory beside Munchausen and MVI(q), both filed).

## Seen in search only, not opened, no tag

- A Max-Min Entropy Framework for RL (NeurIPS 2021, arXiv 2106.10517)
- Target Entropy Annealing for Discrete SAC (NeurIPS 2021 workshop, arXiv 2112.02852; possibly in the 26 Nov target-entropy file)

## Missing comparators a reviewer would ask for

- Mechanism-level SAC (choose the mechanism, then a drug uniformly within it). No NeurIPS implementation exists; it must be built. Whether it matches OC-SAC: not measured.
- A discrete SAC with distillation to the planner and a published tuned configuration. QDagger is DQN-based, and its tuned values are for Atari.
- A delay-aware discrete SAC. BPQL and VDPO are continuous-action only.
