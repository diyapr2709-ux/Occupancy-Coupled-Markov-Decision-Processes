# Baseline pass, arXiv 2019-2026: structured entropy, discrete entropy-regularised value methods, planner-guided RL, drug-cycling code

- Access date for every entry: 2026-11-29. Gatherer: baseline-hunter.
- Nothing was downloaded, cloned or run. Repository facts come from the GitHub REST API or single raw files read as text.
- Every number is "reported by" the cited authors. None is a result of this project.
- The search was stopped early on the coordinator's instruction.
- Duplicates were checked against three files: inbox/2026-11-28-next-round-baselines.md, inbox/2026-11-29-claim-b-structured-entropy-baselines-stats.md and inbox/2026-11-16-discrete-sac.md. The inbox directory could not be listed with the tools available, so the other earlier inbox files (26-27 Nov) were NOT checked. An entry below may repeat one of them; abx_amr_simulator is the most likely.
- PRE-EMPTS: none found in this pass.

## Required comparator: SAC over a mechanism-level action space (choose the mechanism, then a drug uniformly within it)

- No published implementation of this exact agent was found.
- Its nearest published construction is the chain-rule entropy split of Hybrid SAC (first entry below). Hybrid SAC puts one temperature on the top-level choice and one on the choice within it. In this project's terms:

  alpha_class * H(class) + alpha_within * E_c[H(drug | class)]

  - alpha_class = alpha_within gives drug-entropy SAC, since H(drug) = H(class) + E_c[H(drug | class)].
  - alpha_within = 0 gives class entropy only (OC-SAC's entropy space).
  - Making the within-class choice uniform gives the required mechanism-level agent. Its action entropy over mechanisms is H(class).
- Analysis, not sourced, and not measured: the required agent and OC-SAC put the same entropy term on the same mechanism marginal. They differ only in the within-class choice. The required agent fixes it as uniform; OC-SAC leaves it free and unregularised.
  - If drugs within a mechanism are exchangeable in the instance (same cost, same occupancy effect, same efficacy), the two optimal policies give the same mechanism marginal and the same return. A tie then means the contribution is a parametrisation, not an objective.
  - If drugs within a mechanism differ, OC-SAC can exploit the difference and the required agent cannot.
  - Which case holds on (8, 5, 4, 2, 1) is a property of the instance. It should be checked in ocmdp/envs/, which this pass did not read.

## BASELINE

- **Hybrid SAC: Delalleau, Peter, Alonso, Logut, "Discrete and Continuous Action Representation for Practical RL in Video Games", arXiv 1912.11077 (2019-12-23), AAAI-20 Workshop on RL in Games**
  - URLs:
    - https://arxiv.org/abs/1912.11077
    - https://ar5iv.labs.arxiv.org/html/1912.11077
  - Exact claim: "in some situations it may be beneficial to give different weights to its discrete and continuous parts". The entropy bonus is Eq. (2):

    alpha^d * H(pi(a^d|s)) + alpha^c * sum over a^d of pi(a^d|s) * H(pi(a^c|s,a^d))

    The two temperatures "can be tuned automatically during learning" by setting separate target entropies.
  - Numbers, reported by the authors, from Table 1 (mean with 95% CI over 30 seeds). Hybrid SAC against MP-DQN:
    - Platform return: 0.981 +/- 0.013 against 0.987 +/- 0.039
    - Goal P(goal): 0.728 +/- 0.047 against 0.789 +/- 0.070
    - HFO P(goal): 0.639 +/- 0.141 against 0.913 +/- 0.070
  - Tuned configuration: none published for Hybrid SAC.
    - Table 2 ("SAC hyperparameters used in Roboschool", lr 3e-4, alpha 0.05) is for the baseline SAC and SAC-NF.
    - The target discrete and continuous entropies are named but not given.
  - Code: not found (no code statement in the paper; none on the arXiv page). Data: not applicable (games and benchmarks).
  - Adaptation: replace the continuous part with the within-class drug choice. The agent then nests SAC, OC-SAC and the required mechanism-level agent (see above).
  - Parity issue for the owner: with two temperatures, the CLAUDE.md candidate set becomes a grid. Tuning it at an equal budget is a scope decision.
  - Tag: BASELINE (construction template, no code).

- **Munchausen DQN, official code, supplementing the filed 2026-11-29 entry (code and licence only)**
  - URLs:
    - https://api.github.com/repos/google-research/google-research/commits?path=munchausen_rl&per_page=1
    - https://api.github.com/repos/google-research/google-research/contents/munchausen_rl/configs
    - https://raw.githubusercontent.com/google-research/google-research/master/munchausen_rl/README.md
    - https://raw.githubusercontent.com/google-research/google-research/master/munchausen_rl/configs/cartpole.gin
    - https://raw.githubusercontent.com/google-research/google-research/master/munchausen_rl/agents/m_dqn.py
  - Reference implementation:
    - Location: google-research/google-research, path munchausen_rl. Latest commit touching the path: 222560a989700a4e247e4aa9faadcbdd70188a7b (2026-07-22, "Adding type suppressions for pyrefly").
    - Licence: Apache-2.0, from the repository licence and the file header.
    - Framework: Dopamine. The README says the code is "implemented in tensoflow v1, and does not support eager mode" (sic).
  - Configurations:
    - configs/ holds atari.gin and cartpole.gin.
    - cartpole.gin sets: gamma 0.99, min_replay_history 500, update_period 4, target_update_period 100, Adam lr 0.001, replay 50000, batch 128.
    - cartpole.gin sets no tau or alpha. In m_dqn.py, tau has no default (required), alpha=1, clip_value_min=-10, interact='greedy'. A CartPole run therefore takes tau from outside this file, and the published tuned values (tau 0.03, alpha 0.9, l0 -1, filed earlier) are Atari values.
    - Whether the CartPole config was tuned: not stated.
  - Adaptation: in the soft value and the Munchausen term, replace tau * log pi(a|s) with tau * log p(class(a)|s). This is the pushforward analogue, an analysis, not sourced.
  - Tag: BASELINE.

- **MVI(q): Zhu, Chen, Schlegel, White, "General Munchausen Reinforcement Learning with Tsallis Kullback-Leibler Divergence", arXiv 2301.11476 v4 (2024-03-18), NeurIPS 2023**
  - URL: https://arxiv.org/html/2301.11476v4 (read in full, two parts)
  - Exact claim: "We show that this generalized MVI(q) obtains significant improvements over the standard MVI(q=1) across 35 Atari games."
  - Published configurations, reported by the authors:
    - Table 1 ("Parameters used for Gym", CartPole and Acrobot):
      - Tsallis entropy coefficient tau 0.03, advantage coefficient alpha 0.9
      - epsilon 0.01, gamma 0.99
      - buffer 5e4, batch 128
      - update period 100 (CartPole) / 2500 (Acrobot), interaction period 4
      - FC512-FC512 ReLU, Adam lr 1e-3, 5e5 steps
    - Table 2 (Atari): tau_MVI(q) 10, alpha 0.9; tau_M-VI 0.03; lr 1e-4; batch 32; buffer 1e6; update period 8000.
    - Atari tuning: a grid of alpha in {0.01, 0.1, 0.5, 0.9, 0.99} and tau in {0.01, 0.1, 1, 10, 100}, run on Asterix and Seaquest at 5e7 frames. Only q = 2 was tested on Atari.
  - Results, reported by the authors (Figure 5, as paraphrased by the extraction tool; QR-DQN base, 3 runs, 5e7 frames):
    - Against M-VI at q = 2: about 5 games with large gains, about 5 roughly doubled, 7 comparable, 3 slightly worse (PrivateEye, Chopper, Seaquest).
    - Against Tsallis-VI: more than 100% gain in over half of the 35 games.
  - Code: not found (no URL in the paper; a web search found none).
  - Note: the Gym table is the only small-task, entropy-regularised value-method configuration found so far.
  - Tag: BASELINE (successor to Munchausen; it must be reimplemented).

- **HuRL: Cheng, Kolobov, Swaminathan, "Heuristic-Guided Reinforcement Learning", arXiv 2106.02757, NeurIPS 2021**
  - URLs:
    - https://ar5iv.labs.arxiv.org/html/2106.02757 (read in full, two parts)
    - https://api.github.com/repos/microsoft/HuRL
  - Exact method (Eq. 2):
    - Reshaped reward r~ = r + (1 - lambda_n) * gamma * E[h(s')]
    - Reshaped discount gamma~ = lambda_n * gamma
    - Schedule: lambda_n = lambda_0 + (1 - lambda_0) * c * tanh(alpha (n - 1)). lambda = 1 recovers the original MDP.
  - Published tuned configurations, reported by the authors:
    - Table 3 (SAC, dense MuJoCo; HuRL-MC lambda_0 / alpha):
      - Hopper 0.95 / 1e5
      - HalfCheetah 0.99 / 1e5
      - Swimmer 0.95 / 1.0
      - Humanoid 0.9 / 1.0
    - Table 2 (sparse Reacher): lambda_0 0.5.
    - Table 4 (PPO, Procgen, 16 discrete-action games): lambda_0 0.99, alpha 0.5, shared across games.
    - Tuning budget: 300 base and 120 scheduler configurations sampled at random (MuJoCo); final tests on 30 seeds.
  - Results, reported by the authors: Figure 2 only, as quartiles over 30 seeds. On Sparse-Reacher, "SAC and PBRS struggle" while HuRL converges faster. On Hopper, raising lambda above 0.98 lowers performance.
  - Code: https://github.com/microsoft/HuRL. MIT licence; archived; HEAD 95ed7ffb7147022cf3b3a94692f0018a308bf3eb (2022-01-03). It uses Garage SAC and MuJoCo. Not cloned.
  - Adaptation: set h to the planner's value. At sigma > 0, use the replanning variant's value, not the noise-free planner's. Then train either agent under the reshaped reward and discount. The wrapper is independent of the entropy space, so it can be applied identically to SAC and OC-SAC.
  - Tag: BASELINE (planner-guided).

- **TD3+BC: Fujimoto, Gu, "A Minimalist Approach to Offline Reinforcement Learning", arXiv 2106.06860, NeurIPS 2021**
  - URLs:
    - https://ar5iv.labs.arxiv.org/html/2106.06860
    - https://api.github.com/repos/sfujim/TD3_BC
  - Exact claim: "simply adding a behavior cloning term to the policy update of an online RL algorithm and normalizing the data".
    - Eq. 3: pi = argmax E[lambda Q(s, pi(s)) - (pi(s) - a)^2].
    - Eq. 5: lambda = alpha / mean |Q|.
  - Published configuration, reported by the authors: alpha = 2.5 (Table 4). "only α was tuned in the range (1,2,2.5,3,4) on Hopper-medium-v0 and Hopper-expert-v0 on a single seed".
  - Numbers: NOT RECORDED. The extraction tool returned the Table 2 Hopper rows with medium-expert and expert identical (both 112.2 +/- 0.2), so the table extraction is not trusted.
  - Code: https://github.com/sfujim/TD3_BC. MIT licence; HEAD 8791ad7d7656cb8396f1b3ac8c37f170b2a2dd5f (2021-12-18). Continuous actions, offline. Not cloned.
  - Adaptation to discrete SAC: add lambda * cross-entropy(pi, planner action), or a KL to the planner policy, to the actor loss, with lambda = alpha / mean |Q|. The same term is used for both entropy spaces.
  - Note: arXiv 2609.06667 (filed) reports that "BC-regularized SAC" fails on tumour dosing.
  - Tag: BASELINE (BC to planner).

## RELATED

- **Jump-Start RL: Uchendu et al., arXiv 2204.02372 v2 (2023-07-07), ICML 2023 (PMLR 202)**
  - URLs:
    - https://arxiv.org/abs/2204.02372
    - https://ar5iv.labs.arxiv.org/html/2204.02372v2 (first 100 000 characters)
    - https://jumpstart-rl.github.io
  - Method: a guide policy rolls in for a shrinking prefix of each episode, then the exploration policy takes over.
  - Numbers, reported by the authors (Table 1, D4RL normalised score, IQL against IQL+JSRL curriculum):
    - antmaze-medium-play, 100k transitions: 32.8 +/- 32.6 against 86.7 +/- 3.7
    - antmaze-umaze, 1k transitions: 0.2 +/- 0.5 against 15.6 +/- 19.9
  - Inconsistency: Appendix Table 9 gives 86.85 +/- 3.67 for the first comparison.
  - Configuration: curriculum horizons and tolerances are ablated in Table 11; n = 10 for antmaze-large-diverse.
  - Code: not found (none on the arXiv page or the project page).
  - Tag: RELATED. It is a planner-guided option that would have to be reimplemented.

- **Growing Action Spaces: Farquhar, Gustafson, Lin, Whiteson, Usunier, Synnaeve, arXiv 1906.12266 (2019-06-28)**
  - URL: https://ar5iv.labs.arxiv.org/html/1906.12266
  - Method: nested action spaces with a parent map.
    - Eq. 3: Q_{l+1}(s, a) = Q_l(s, parent(a)) + Delta_l(s, a).
    - Training is off-policy across levels with epsilon-greedy exploration, no entropy.
  - Configuration: Appendix 8.1 (unnumbered) gives batch 128, replay 10 000, target interval 200, epsilon 1.0 to 0.1 over 25 000 steps, level lead-in and growth 25 000 steps each, Adam lr 5e-4.
  - Results, reported by the authors: Figures 1 and 3 (10 seeds for control, 5 for StarCraft) are qualitative only. Training from scratch on the full space "almost never finds the goal".
  - Code: https://github.com/TorchCraft/TorchCraftAI/tree/gas-micro (licence not checked).
  - Tag: RELATED. It is a mechanism-to-drug curriculum (parent = mechanism), not an entropy comparator.

- **abx_amr_simulator: Lee, Blumberg, arXiv 2603.11369 v1 (2026-03-11)**
  - URLs:
    - https://arxiv.org/html/2603.11369v1
    - https://api.github.com/repos/jl56923/abx_amr_simulator
  - Exact claim: "a Python-based simulation package designed to model antibiotic prescribing and AMR dynamics".
    - Gymnasium API.
    - Noisy, biased and delayed observations.
    - Per-antibiotic leaky-balloon resistance, with configurable cross-resistance.
    - No mechanism classes.
  - Numbers: none reported. No agent is trained and no baseline is compared.
  - Code: https://github.com/jl56923/abx_amr_simulator.
    - Licence: BSD-3-Clause.
    - Latest commit on the default branch: 2f580c0bd9bb501b8a83629ea3d0428e229b5f12 (2026-04-19). The repository's pushed_at is 2026-10-22, so a non-default branch is probably newer.
    - Not cloned.
  - Tag: RELATED. It is the only released antibiotic-prescribing RL environment found in this pass. It could serve as an external instance, but it has no published comparator numbers to reproduce. Using it would be a scope decision for the owner.

## Not found in this pass

- A published implementation or tuned configuration of the mechanism-level SAC.
- Code for Hybrid SAC, MVI(q) or JSRL.
- A discrete-action BC-to-planner SAC with a published configuration.
