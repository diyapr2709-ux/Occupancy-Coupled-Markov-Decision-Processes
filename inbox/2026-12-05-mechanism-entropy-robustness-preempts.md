# Mechanism-entropy robustness: PRE-EMPTS pass

PARTIAL PASS, STOPPED AT TURN LIMIT.

- Access date for every entry: 2026-12-05. Gatherer: lit-scout.
- Claim tested (arena/2026-12-05-results-programme-outcome.md, Decision section, as briefed):
  - Setting: an MDP whose kernel depends on the agent's own action history through a delayed, exponentially weighted occupancy.
  - Claim: max-entropy RL with entropy over an abstraction of the action space is more robust than action-level entropy to kernel perturbations at the level of the abstraction (mechanism-level shocks, misspecified cross-resistance), and no more robust to perturbations within a class.
  - Entropy over an abstraction means the pushforward of the policy through a drug-to-mechanism map, or equivalently class-level or similarity-sensitive entropy.
  - PRE-EMPTS criterion, from the coordinator: any work showing that entropy over an action abstraction buys robustness to abstraction-level kernel perturbations, in any setting.
- Result: no PRE-EMPTS found in what was opened. One BASELINE, which narrows the novelty of the dissociation framing. Details below.
- Quote caveat: quotes come through the fetch tool's extraction, which caps each quote at 125 characters. Check them against the PDF before any draft uses them.

## Not reached

- Dedicated OpenReview, PMLR and Google Scholar searches. Only general web search and the arXiv export API were used.
- The ICLR 2022 venue of Eysenbach and Levine is not confirmed from an opened page. ar5iv shows only the arXiv identifier.
- Full text of arXiv 2607.03168. Only the abstract was read.
- The tails of three full texts were not read:
  - Derman et al. (last ~75k characters)
  - Kumar et al. (last ~60k characters)
  - Liu et al. (last ~28k characters)
- Husain et al. 2021 (regularised policies are reward-robust) and Brekelmans et al. 2022 (policy regulariser as adversary): not searched.
- Seen only as search-result snippets, never opened, so not tagged:
  - arXiv 1906.07516 (robust entropy-regularised MPO)
  - arXiv 2506.10871 (entropy regularisation and action-noise safety)
  - arXiv 2201.12434 (entropy reward in practice)
- Domain precedents for diversifying across mechanisms, not searched:
  - mode-of-action rotation in insecticide and herbicide resistance management
  - sector-level diversification in portfolios
- Group-invariant or symmetry-aware entropy: one arXiv query only.

## Cross-references (already filed; not repeated)

- Ashlag et al. arXiv 2506.07085: filed as BASELINE in inbox/2026-12-05-realism-and-entropy-lit.md (abstract only). The full-text findings below add to it.
- MinRed (arXiv 2102.11329, "Action Redundancy in Reinforcement Learning"): already filed. It came up again under the query "maximum entropy" AND "redundant actions".

---

## BASELINE

### Ashlag, Koren, Mutti, Derman, Bacon, Mannor, "State Entropy Regularization for Robust Reinforcement Learning", arXiv 2506.07085 v3 (FULL TEXT read)

- URL: https://arxiv.org/html/2506.07085v3 (read in full, in two parts)
- Code: https://github.com/JonathanAshlag/State_entropy_robust_rl (linked in appendix B; not opened, not cloned)

#### Theorems as read

- Theorem 3.1 (reward robustness, state entropy):
  - An exact duality with uncertainty set "ℛ~π(ϵ,α):={r~∣lse𝒮(...)≤ϵ/α+log(S)}".
  - The adversary's reward is "r~(s,a)=r(s,a)−(1/A)·log(d(s))/π(a∣s)−ϵ".
- Theorem 3.2: "the mapping α↦ℛ~ϵπ(α) is non-increasing".
- Theorem 3.3 (kernel uncertainty): "For any policy π∈Π and α>0, the following weak duality holds", with set "𝒫~π(ϵ,α):={P~∣α log((1/S)Σ(dP/dP~)^(1/α))≤ϵ}".
  - The text states that "state entropy regularization yields a non-trivial lower bound on worst-case performance under transition uncertainty".
- Theorem 4.1: "Let Ω(π,P) ≢ 0 be a regularization function. There does not exist an uncertainty set function P̃:(P,π) such that for every MDP holds: min over P̃∈𝒫̃ of E_{ρ^π_P̃}[r] = E_{ρ^π_P}[r] + Ω(π,P)."
  - Section 4 intro: "entropy regularization—whether over the policy, state distribution, or both—cannot solve any kernel robust RL problems".
  - Section 4.1: "any regularization capable of capturing kernel robustness must depend on the reward, not just on the nominal kernel".
  - Conclusion: "entropy regularization cannot solve general kernel-robust problems and may degrade performance in risk-averse scenarios".
  - This agrees with the standing reviewer's full-text check.
- Theorem 4.2: "For every temperature α>0, constant M∈ℝ, and 0<β<1, there exists an MDP ℳ such that" the CVaR_β gap between the unregularised and the regularised optimum equals M.
  - The proof constructs an MDP "that induces arbitrarily poor risk-sensitive performance under occupancy entropy regularization".
- Corollaries A.1 and A.2: finite-sample versions with an estimated d̂ from n trajectories.

#### Experiments

- Environments: MiniGrid (A2C), MuJoCo Pusher (recurrent PPO) and Ant.
- Transition perturbations:
  - In MiniGrid, a large wall segment blocks a connected region.
  - In Pusher and Ant, obstacles block the optimal trajectories.
  - A separate test scatters small obstacle tiles uniformly.
- Agents: unregularised, policy entropy, and state entropy (plus some policy entropy). In Pusher, also PRMDP and NRMDP.
- Results reported by the source:
  - State entropy beats policy entropy under structured, spatially correlated blocking.
  - Under uniform small obstacles, "policy entropy performs slightly better" and adding state entropy does not hurt.
  - With 4 rollouts, state entropy's confidence bounds overlap the mean of policy entropy.
- State entropy is estimated by k-NN over "selected features" or latent encodings of the state. That is a state abstraction, not an action abstraction.

#### Tag and reason

- Tag: BASELINE.
- It is not PRE-EMPTS: the entropy is over states, not over an action abstraction, and the kernel is static, not action-history dependent.
- It already publishes the shape of this claim. Entropy over a structured space other than actions buys robustness to structured, correlated kernel perturbations, while action entropy is no worse, or slightly better, under unstructured ones.
- The dissociation framing is therefore not new and must be cited and positioned against this paper.
- Theorem 4.1 covers any Ω(π,P), so it covers a mechanism-pushforward entropy too. No mechanism-entropy regulariser can exactly solve a kernel-robust problem. Any theoretical claim has to be a lower bound on a stated set, as in Theorem 3.3, or an empirical claim.
- A state-entropy agent is the natural third comparator. In an OC-MDP the state carries the occupancy, so state entropy over occupancy features is a direct competitor explanation for any mechanism-level robustness. Adding it needs the owner.
- What remains novel if this stands:
  - Entropy over the pushforward of the policy onto action classes.
  - A kernel that depends on the action-history occupancy.
  - Perturbations defined at the level of the abstraction.
  - The paired within-class arm.
  - Tuning at parity.
- No tuned configuration was found for our setting. The paper tunes temperature per variant, and its β values were not seen as numbers.

---

## RELATED

- Eysenbach and Levine, "Maximum Entropy RL (Provably) Solves Some Robust RL Problems", arXiv 2103.06257, full text via https://ar5iv.labs.arxiv.org/html/2103.06257 (main text and appendix; venue not confirmed on an opened page).
  - Objective: J = E[Σ r + α H_π(a|s)], with entropy over actions only and α = 1 in the analysis.
  - Dynamics disturbance set (Eqs. 4-5): d(p,p̃;τ) is a sum over t of the log of the integral of p/p̃ over actions and next states. The robust set requires E_{π,p}[d] ≤ ε. The constraint holds in expectation, so the adversary can concentrate its changes.
  - Theorem 4.1: the reward-robust value equals J_MaxEnt, assuming full support.
  - Theorem 4.2: min over 𝒫̃(π) of J_MaxEnt(π;p̃,r) ≥ exp(J_MaxEnt(π;p,r̄) + log T). It assumes r > 0 and finite dynamics entropy, with pessimistic reward r̄ = (1/T) log r + H[s'|s,a].
  - Lemma 4.3: ε ≥ T times the expected policy entropy, for discrete actions.
  - No entropy over abstractions, and no correlated perturbations. The appendix notes the adversary pays less by perturbing a smaller range of states.
  - Reason: the theory of the action-entropy comparator. Its set has no class structure.
- Derman, Geist, Mannor, "Twice regularized MDPs and the equivalence between robustness and regularization", NeurIPS 2021, https://arxiv.org/abs/2110.06267, full text via https://ar5iv.labs.arxiv.org/html/2110.06267 (first ~100k characters).
  - Theorem 3.1: reward-robust is equivalent to a support-function regulariser σ_{ℛs}(−πs). For balls this is α_s‖πs‖.
  - Theorem 4.1: transition uncertainty adds a value-dependent term σ_{𝒫s}(−γ v·πs).
  - The sets are s-rectangular. There is no quotient or grouped-action regulariser.
  - Reason: no coarsened action space.
- Kumar, Levy, Wang, Mannor, "Efficient Policy Iteration for Robust MDPs via Regularization", arXiv 2205.14327 v2 (no venue on the page), full text via https://ar5iv.labs.arxiv.org/html/2205.14327 (first ~100k characters).
  - s-rectangular L_p robust MDP is equivalent to a q-norm policy regulariser.
  - The optimum is a threshold policy, π ∝ A^(p−1)·1(A ≥ 0).
  - There are no grouped actions. r-rectangular sets are mentioned only as prior work.
  - Reason: no quotient.
- Liu, Gemp, Marris, Piliouras, Heess, Lanctot, "Re-evaluating Open-ended Evaluation of Large Language Models", ICLR 2025, https://arxiv.org/html/2502.20170v2 (first ~100k characters).
  - Clone invariance (P3): with c clone sets, maximisers spread mass 1/c across clone sets. The entropy is "equal to the entropy of the system with clones removed".
  - Affinity entropy is "a generalized Tsallis entropy" with a similarity kernel K in [0,1] and index p in (0,1]. Theorem 1 states it satisfies P1-P4.
  - It is used for NE and CCE selection in normal-form games. There are no MDPs and no transition kernel.
  - Reason: a class or similarity-sensitive entropy as a solution concept, with no robustness to kernel perturbation. It is a candidate formulation for the "similarity-sensitive" variant.
- Goyal and Grand-Clément, "Robust Markov Decision Process: Beyond Rectangularity", https://arxiv.org/abs/1811.00215 (abstract).
  - Uses factor-matrix (r-rectangular) transition uncertainty.
  - States that "an optimal robust policy can be chosen to be deterministic".
  - Reason: a factor-level adversary does not by itself require randomisation. This bears on gate P1 (robust optimum has mechanism entropy > 0). In the OC-MDP, determinism would have to be checked against the occupancy-dependent kernel.
- Cao, Acero, Šiška, Zhang, "Entropy Regularization Improves Policy Robustness in Continuous-Time RL", https://arxiv.org/abs/2607.03168 (abstract).
  - Entropy-regularised continuous-time MDPs lower-bound a joint reward and transition robust problem. The robust sets "expand monotonically with the regularization strength".
  - Reason: action-level entropy, with no class structure stated.
- Evans, Ardon, Ganesh, "Modelling bounded rational decision-making through Wasserstein constraints", RLDM 2025, https://arxiv.org/abs/2504.03743 (abstract).
  - Replaces entropy and KL with a Wasserstein penalty that "accounts for the nearness of ordinal actions".
  - Reason: a similarity-aware regulariser with no robustness claim.
- Keshari, "What Does a ProcGen Generalization Gap Measure?", https://arxiv.org/abs/2609.32532 (abstract).
  - "32-66% of that entropy lies on actions with identical effects".
  - Reason: class-level entropy is used as a diagnostic, not as a regulariser, and there is no robustness claim.
- arXiv 2602.11387, "Provably Efficient Algorithms for S- and Non-Rectangular Robust MDPs with General Parameterization" (API feed abstract only).
  - Reason: entropy regularisation is a computational device for non-rectangular sets.
- arXiv 2410.06621, SI2E structural-entropy exploration (API feed abstract only).
  - Reason: structural entropy over a state-action encoding tree, used for exploration, with no robustness claim.
- arXiv 2004.06784, "Extrapolation in Gridworld MDPs" (API feed abstract only).
  - Reason: symmetry-invariant convolutions and a max-entropy term, treated as separate factors.
- arXiv 2410.15184 (action abstractions for amortised sampling) and arXiv 2206.03467 (successor-representation abstraction) (API feed abstracts only).
  - Reason: action abstraction with no entropy-robustness claim.
- Semantic-entropy RL papers (API feed abstracts only): 2505.12346 SEED-GRPO, 2604.10189 FAITH, 2508.09138, 2412.11803 UAlign, 2601.05053, 2512.04359, 2609.28570, 2608.02867.
  - Reason: entropy over meaning clusters is used as a reward, an update scale or a curriculum. None makes a transition-kernel robustness claim.
- arXiv 2510.01808 (collateral-sensitivity switching), already filed. It came up again here.

## Queries run (arXiv export API unless marked)

- "maximum entropy" AND "redundant actions"
- entropy AND "action abstraction"
- "entropy regularization" AND robust AND (action groups | action classes | grouped actions | equivalence classes): 0 results
- entropy AND reinforcement AND (similarity-sensitive | affinity entropy | Leinster | similarity-aware entropy): 0 results
- "similarity-sensitive entropy" OR "similarity-sensitive diversity" OR "affinity entropy": no RL hits
- entropy AND policy AND (symmetry | group-invariant | quotient) AND regulariz*: 0 results
- entropy AND reinforcement AND (symmetry | quotient | invariant) AND actions
- entropy AND (antibiotic | antimicrobial | drug resistance) AND (policy | reinforcement | decision process)
- (antibiotic | antimicrobial) AND (cross-resistance | collateral) AND (robust | misspecif | uncertainty) AND (policy | reinforcement | control): 0 results
- (collateral sensitivity | cross-resistance) AND (uncertainty | robust | stochastic)
- "semantic entropy" AND (reinforcement | policy)
- entropy AND robust AND (non-rectangular | r-rectangular | coupled uncertainty | low-rank | factor matrix) AND MDP
- "maximum entropy" AND robust AND (hierarchical | options | abstraction | high-level) AND reinforcement
- entropy AND policy AND misspecified AND (action space | similar actions | action similarity | action embedding): 0 results
- entropy AND reinforcement AND (action similarity | similar actions | structured action | action structure)
- Web search: "entropy regularization over action abstraction robustness to dynamics perturbation reinforcement learning" (extended)
- Web search: entropy over equivalence classes of actions, policy robustness, misspecification, coarse-grained actions
