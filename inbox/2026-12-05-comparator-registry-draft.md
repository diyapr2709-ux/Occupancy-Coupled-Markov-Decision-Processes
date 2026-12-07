# Comparator registry draft: discrete-action, small-state control

Tag: BASELINE
Access date for every row: 2026-12-05 (earlier rows carry their own earlier access
date where the fact was taken from a prior inbox file and not re-queried).
Gatherer: baseline-hunter. Status: gathered, not promoted. Nothing in this file is
imported by code or cited in a draft until the owner promotes it.

Target setting this registry is scoped to: discrete actions, observation of about
10-60 floats, 5-24 actions, 40-step episodes, one decision per step, single
mechanism-level or drug-level choice per step.

Rules observed: nothing was cloned, downloaded, installed or run. Pages were read
through an extraction tool, so values marked "as extracted" are the tool's reading of
the page, not a verbatim transcription. Repository facts come from the GitHub REST API
or from single raw files read as text. Every number attributed to an author is labelled
"reported by" and is never a result of this project. Where a value could not be read,
the row says NOT EXTRACTED or not found, never a guess.

Not repeated here: the full detail already in inbox/2026-11-16-discrete-sac.md,
inbox/2026-11-16-ppo-and-ppo-lagrangian.md, inbox/2026-11-16-sw-ucb-d-ucb.md,
inbox/2026-11-16-missing-comparators.md, inbox/2026-11-26-evodm-dqn-config.md,
inbox/2026-11-26-discrete-sac-small-configs.md,
inbox/2026-11-26-discrete-sac-target-entropy.md, inbox/2026-11-26-minred-sac.md,
inbox/2026-11-26-sd-sac.md, inbox/2026-11-28-next-round-baselines.md,
inbox/2026-11-29-baselines-arxiv.md, inbox/2026-11-29-baselines-icml.md,
inbox/2026-11-29-baselines-neurips.md and
references/2026-11-16-weaver-2024-drug-cycling-dqn.md. This file consolidates them and
adds what was newly read today; new material is marked NEW.

---

## 1. Summary of which rows are usable

Usable tuned configuration for a small discrete task, every hyperparameter readable:

| Comparator | Source of the tuned configuration | Closest task |
|---|---|---|
| DQN | RL Baselines3 Zoo hyperparams/dqn.yml, blocks marked "Tuned" (NEW) | CartPole-v1, MountainCar-v0, LunarLander-v3, Acrobot-v1 |
| PPO | RL Baselines3 Zoo hyperparams/ppo.yml, CartPole "Almost Tuned", LunarLander, MiniGrid | CartPole-v1, LunarLander-v3, MiniGrid |
| Rainbow-lite / Rainbow components (double, dueling, noisy, n-step, distributional) | Revisiting Rainbow, ICML 2021, Table 1 plus per-env gin files (NEW) | CartPole, Acrobot, LunarLander, MountainCar |
| DQN and Rainbow, library defaults for classic control | Dopamine jax configs dqn_cartpole.gin, rainbow_cartpole.gin (NEW) | CartPole-v0 |
| Munchausen DQN / MVI(q) (entropy-regularised value method) | MVI(q) NeurIPS 2023 Table 1 "Parameters used for Gym" | CartPole, Acrobot |
| CEE (redundancy suppression, PPO-based) | arXiv 2501.14543 Table 4, Maze/MiniGrid column | Maze 64/128 actions, MiniGrid |
| SW-UCB and D-UCB | arXiv 0805.3415 recommended tau and gamma, plus SMPyBandits classes | 2-3 arm non-stationary bandit |
| MinRed, discrete form, PPO base only | arXiv 2312.06258 (No Prior Mask) MinRed-PPO settings | four-room 4-35 actions, Maze 16-256 actions |
| Discrete SAC, threshold-passing config (not "tuned") | Tianshou test/discrete/test_discrete_sac.py; p-christ results/Cart_Pole.py | CartPole |

Row still missing a usable tuned configuration for a small discrete task:

| Comparator | What is missing |
|---|---|
| Discrete SAC (Christodoulou 2019) | A tuned small-task configuration. Only Atari (paper, untuned by the author's own statement) and untuned CartPole config files exist. |
| Decoupled discrete SAC (arXiv 2509.09838) | Appendix E.1 table, after a fourth attempt today. Four access routes failed (see section 4). No code found. |
| SD-SAC | Atari only; repository has NO licence, so reimplementation is required. |
| MinRed SAC (the SAC form of Baram 2021) | No tuned discrete SAC configuration anywhere; official code not found. |
| PPO-Lagrangian | No tuned discrete-action configuration in safety-starter-agents or OmniSafe; both are continuous-control tuned, with a 1000-step cost limit of 25. |
| Double DQN and Dueling DQN as named standalone comparators | No single-file classic-control reference with a tuned config for the *double* and *duelling* variants separately; they exist only as Rainbow components (Revisiting Rainbow) or as a flag in Dopamine. |
| Rainbow-lite / DER for small tasks | DER itself is Atari 100K only; no published DER configuration for classic control was found. Revisiting Rainbow is the substitute. |
| Model-based MPC or CEM planning in 2024-2026 evolutionary-steering or drug-cycling work | No paper found that uses CEM, and no paper found that compares RL against MPC on drug choice. The MPC/invariant-set drug work is 2-3 drugs, continuous-time, and has no RL comparator and no hyperparameters. |
| SAC with action entropy over a mechanism-level action space (the required comparator) | No published implementation, in any venue searched. Must be built. |
| EvoDM DQN (the reproduction target) | A citable tuned configuration. Paper reports only the episode count as tuned; the rest is code defaults at an unpinned main with one comment/value inconsistency. |

---

## 2. Consolidated comparator table

Each row gives: reference implementation (URL, licence, last commit touching the named
file or HEAD), the published configuration for the closest small discrete task with
every hyperparameter readable, and what is NOT EXTRACTED.

### 2.1 PPO (entropy bonus)

- Algorithm paper: arXiv 1707.06347, https://arxiv.org/abs/1707.06347 (abstract only,
  access 2026-11-16). Reported numbers: not extracted.
- Reference implementation: CleanRL cleanrl/ppo.py,
  https://github.com/vwxyzjn/cleanrl. Licence MIT (LICENSE file text; the API reports
  NOASSERTION). Last commit touching the file
  e421c2e50b81febf639fced51a69e2602593d50d (2023-11-28).
  - Defaults: lr 2.5e-4 with linear annealing, num_envs 4, num_steps 128, gamma 0.99,
    gae_lambda 0.95, num_minibatches 4, update_epochs 4, advantage normalisation on,
    clip_coef 0.2, clipped value loss on, ent_coef 0.01, vf_coef 0.5,
    max_grad_norm 0.5, target_kl None. Separate actor and critic, 2 tanh layers of 64,
    orthogonal init (policy head std 0.01, value head std 1.0), Adam eps 1e-5.
- Published tuned configuration (closest small discrete): RL Baselines3 Zoo
  hyperparams/ppo.yml, https://github.com/DLR-RM/rl-baselines3-zoo, licence MIT
  (API, re-queried today), default branch master, not archived, pushed_at
  2026-11-14. Last commit touching ppo.yml
  eec15dc22e1ec7167064aae0c1218eefccaf0ff4 (2026-04-01).
  - CartPole-v1: n_envs 8, 1e5 steps, n_steps 32, batch 256, n_epochs 20, gamma 0.98,
    gae_lambda 0.8, ent_coef 0.0, lr linear from 0.001, clip linear from 0.2.
  - LunarLander-v3: n_envs 16, 1e6 steps, n_steps 1024, batch 64, n_epochs 4,
    gamma 0.999, gae_lambda 0.98, ent_coef 0.01.
  - MiniGrid family: n_envs 8, n_steps 128, batch 64, n_epochs 10, gamma 0.99,
    gae_lambda 0.95, ent_coef 0.0, lr 2.5e-4, clip 0.2, normalisation on.
- Numbers reported by the CleanRL maintainers (docs page
  https://docs.cleanrl.dev/rl-algorithms/ppo/, opened today, NEW), average episodic
  return, 3 seeds, benchmark tag pr-424, CleanRL ppo.py against openai/baselines PPO
  as reported in Huang et al. 2022:
  - CartPole-v1 490.04 +/- 6.12 against 497.54 +/- 4.02
  - Acrobot-v1 -86.36 +/- 1.32 against -81.82 +/- 5.58
  - MountainCar-v0 -200.00 +/- 0.00 against -200.00 +/- 0.00
- Numbers reported by the RL Baselines3 Zoo maintainers (benchmark.md, opened today,
  NEW; the file states each row is a single run and is "not a quantitative
  benchmark", deterministic policy):
  - ppo CartPole-v1 500.000 +/- 0.000, 100k steps, 300 eval episodes
  - ppo LunarLander-v2 242.119 +/- 31.823, 1M steps, 369 eval episodes
  - ppo Acrobot-v1 -73.506 +/- 18.201, 1M steps, 2013 eval episodes
  - ppo MountainCar-v0 -110.423 +/- 19.473, 1M steps, 1358 eval episodes
  - Seeds: not stated in the file.
- Released: code yes (both). Data: not applicable (benchmark environments).
- NOT EXTRACTED: a tuned configuration for a discrete problem of about 40 steps per
  episode with delayed credit; the PPO paper's own result tables.

### 2.2 PPO-Lagrangian

- Reference implementation 1: openai/safety-starter-agents,
  https://github.com/openai/safety-starter-agents, HEAD
  4151a283967520ee000f03b3a79bf35262ff3509 (2019-11-21). Licence not stated on the
  README. Archived, TensorFlow 1 era. The README itself states its PPO is "not the
  strongest PPO implementation".
  - run_polopt_agent defaults: steps_per_epoch 4000, epochs 50, max_ep_len 1000,
    gamma 0.99, lam 0.97, cost_gamma 0.99, cost_lam 0.97, ent_reg 0, cost_lim 25
    (CLI default 10), penalty_init 1.0, penalty_lr 5e-2, target_kl 0.01, vf_lr 1e-3,
    vf_iters 80, hidden 64x2. Multiplier: softplus of a free parameter.
  - Seeds used in the companion paper per the README: 0, 10, 20.
- Reference implementation 2: OmniSafe,
  https://github.com/PKU-Alignment/omnisafe, HEAD
  15603dd7a654a991d0a4648216b69d60b81a6366 (2025-03-17),
  omnisafe/configs/on-policy/PPOLag.yaml.
  - Defaults: steps_per_epoch 20000, update_iters 40, batch 64, target_kl 0.02 with KL
    early stop, entropy_coef 0.0, gamma 0.99, cost_gamma 0.99, lam 0.95, lam_c 0.95,
    clip 0.2, max_grad_norm 40, observation normalisation on, reward and cost
    normalisation off, actor and critic 64x64 tanh, lr 3e-4 with linear decay.
    Lagrange block: cost_limit 25.0, lagrangian_multiplier_init 0.001,
    lambda_lr 0.035, Adam.
- Published tuned configuration for a discrete-action task: NOT FOUND. Every
  per-environment override in PPOLag.yaml is continuous control. Safety-Gymnasium
  itself publishes no discrete-action PPO-Lagrangian configuration that was located.
- Reported numbers: not extracted (the 2019 benchmarking paper was not opened).
- Released: code yes for both; the original is archived and unmaintained.
- Conflict a reviewer will see: the two references differ by three orders of magnitude
  on the multiplier's initial value (1.0 against 0.001), and both use cost_limit 25 for
  1000-step episodes. Neither transfers to a 40-step episode.

### 2.3 DQN (plain), classic control

- Reference implementation: CleanRL cleanrl/dqn.py,
  https://github.com/vwxyzjn/cleanrl, licence MIT, last commit touching the file
  004f8a086a892a2a180f4dd332b90d83a968aa7a (2025-07-08, "Remove SB3 as a necessary
  module (#505)"). File read today at master (NEW).
  - Defaults as read: env_id CartPole-v1, total_timesteps 500000, learning_rate 2.5e-4,
    num_envs 1, buffer_size 10000, gamma 0.99, tau 1.0,
    target_network_frequency 500, batch_size 128, start_e 1, end_e 0.05,
    exploration_fraction 0.5, learning_starts 10000, train_frequency 10, seed 1,
    torch_deterministic True.
  - Network: Linear(obs, 120) ReLU, Linear(120, 84) ReLU, Linear(84, n_actions) linear.
    Adam, MSE loss.
  - Target: plain max over the target network (NOT double DQN). Target update is
    tau * online + (1 - tau) * target every target_network_frequency steps, which at
    tau 1.0 is a hard copy.
  - The docs page also lists --max-grad-norm 0.5 in the classic-control command, which
    is not in the Args defaults read; treat the discrepancy as unresolved.
- Numbers reported by the CleanRL maintainers
  (https://docs.cleanrl.dev/rl-algorithms/dqn/, opened today, NEW), average episodic
  return: CartPole-v1 488.69 +/- 16.11; Acrobot-v1 -91.54 +/- 7.20;
  MountainCar-v0 -194.95 +/- 8.48. Seed count for this table: not stated (the page
  states 3 seeds only for the JAX variant). The page states DQN "has no official
  benchmark on classic control environments", so there is no comparison column.
- Published tuned configuration: RL Baselines3 Zoo hyperparams/dqn.yml, read today
  (NEW). Last commit touching the file eec15dc22e1ec7167064aae0c1218eefccaf0ff4
  (2026-04-01). Licence MIT. Comment markers in the file: CartPole "Almost Tuned",
  MountainCar, LunarLander-v3 and Acrobot "Tuned". There is no LunarLander-v2 block.

  | Parameter | CartPole-v1 | MountainCar-v0 | LunarLander-v3 | Acrobot-v1 |
  |---|---|---|---|---|
  | tuning comment | Almost Tuned | Tuned | Tuned | Tuned |
  | n_timesteps | 5e4 | 1.2e5 | 1e5 | 1e5 |
  | policy | MlpPolicy | MlpPolicy | MlpPolicy | MlpPolicy |
  | learning_rate | 2.3e-3 | 4e-3 | 6.3e-4 | 6.3e-4 |
  | batch_size | 64 | 128 | 128 | 128 |
  | buffer_size | 100000 | 10000 | 50000 | 50000 |
  | learning_starts | 1000 | 1000 | 0 | 0 |
  | gamma | 0.99 | 0.98 | 0.99 | 0.99 |
  | target_update_interval | 10 | 600 | 250 | 250 |
  | train_freq | 256 | 16 | 4 | 4 |
  | gradient_steps | 128 | 8 | -1 | -1 |
  | exploration_fraction | 0.16 | 0.2 | 0.12 | 0.12 |
  | exploration_final_eps | 0.04 | 0.07 | 0.1 | 0.1 |
  | net_arch | [256, 256] | [256, 256] | [256, 256] | [256, 256] |

  Atari block in the same file, for contrast: AtariWrapper, frame stack 4, CnnPolicy,
  1e7 steps, buffer 100000, lr 1e-4, batch 32, learning_starts 100000, target update
  1000, train_freq 4, 1 gradient step, exploration 0.1 to 0.01, no tuning comment.
- Numbers reported by the RL Baselines3 Zoo maintainers (benchmark.md, NEW; one run
  per row, deterministic policy, seeds not stated):
  - dqn CartPole-v1 500.000 +/- 0.000, 50k steps, 300 eval episodes
  - dqn LunarLander-v2 154.382 +/- 79.241, 100k steps, 200 eval episodes
  - dqn Acrobot-v1 -76.639 +/- 11.752, 100k steps, 1932 eval episodes
  - dqn MountainCar-v0 -100.849 +/- 9.925, 120k steps, 1487 eval episodes
- Dopamine JAX DQN classic-control config (NEW), as a second library reference:
  https://raw.githubusercontent.com/google/dopamine/master/dopamine/jax/agents/dqn/configs/dqn_cartpole.gin
  Repository https://github.com/google/dopamine, licence Apache-2.0, default branch
  master, not archived, pushed_at 2026-11-12.
  - gamma 0.99, update_horizon 1, min_replay_history 500, update_period 4,
    target_update_period 100, epsilon_fn identity_epsilon (i.e. a constant epsilon,
    no decay schedule), optimizer adam, learning_rate 0.001, eps 3.125e-4,
    ReplayBuffer.max_capacity 50000, batch_size 128, network ClassicControlDQNNetwork
    with CartPole min/max value normalisation, environment CartPole v0,
    num_iterations 100, training_steps 1000, evaluation_steps 1000,
    max_steps_per_episode 200. The file's own header says the values "achieve
    reasonable performance", not that they were tuned.
- Released: code yes for all three. Data: not applicable.
- NOT EXTRACTED for this row: nothing material; this is the best-covered comparator.

### 2.4 Double DQN and Dueling DQN

- There is no single-file classic-control reference implementation with a *tuned*
  configuration for double DQN or duelling DQN as standalone comparators. CleanRL's
  dqn.py is plain DQN (confirmed by reading the file today). RL Baselines3 Zoo's DQN is
  Stable-Baselines3 DQN, which is plain DQN with no duelling option.
- The usable published route is component flags inside a classic-control Rainbow:
  - Revisiting Rainbow (section 2.5) exposes double_dqn, dueling, noisy,
    update_horizon and distributional independently, with a published per-component
    table for four classic-control tasks.
  - Dopamine's JaxDQNAgentNew in the Revisiting Rainbow fork uses
    `target_opt = 0  # 0:DQN 1:Double DQN 2:Munchausen DQN`, so double DQN is a
    one-line switch on the same configuration (read today in dqn_lunarlander.gin, NEW).
- Numbers reported by any author for double or duelling DQN alone on a 5-24 action
  vector task: NOT FOUND.
- Consequence: the honest construction is one DQN implementation with double and
  duelling as switches, tuned at parity, and reported as ablation arms of the same
  agent rather than as separately published baselines. Any wording that implies a
  published tuned double/duelling classic-control configuration exists would be wrong.

### 2.5 Rainbow-lite for small tasks (Revisiting Rainbow) — NEW

- Paper: Obando-Ceron, Castro, "Revisiting Rainbow: Promoting more Insightful and
  Inclusive Deep Reinforcement Learning Research", ICML 2021 (comments field on the
  arXiv page). https://arxiv.org/abs/2011.14826 (v1 2020-11-20, v2 2021-05-21; no code
  link on the arXiv page). Full text read at
  https://ar5iv.labs.arxiv.org/html/2011.14826.
- Code: https://github.com/JohanSamir/revisiting_rainbow, licence Apache-2.0 (sidebar),
  HEAD 7cd2bc6f64d08ebc2233d93210063cc64d2598a7 (2021-06-09, "run_experiments"),
  52 commits, not archived. Contents read via the API:
  revisiting_rainbow/{Agents,Configs}, external_configurations.py, minatar_env.py,
  networks_new.py, test_main.ipynb. Configs/ holds 36 gin files, four agent families
  (dqn, quantile, implicit, rainbow) x nine environments including cartpole, acrobot,
  lunarlander, mountaincar. Not cloned.
- Published configuration, reported by the authors, Table 1 ("classic control", one
  setting applied to all four of CartPole, Acrobot, LunarLander, MountainCar):

  | Hyperparameter | DQN | Rainbow | QR-DQN | IQN | M-DQN | M-IQN |
  |---|---|---|---|---|---|---|
  | gamma | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
  | update horizon (n-step) | 1 | 3 | 1 | 1 | 1 | 1 |
  | min replay history | 500 | 500 | 500 | 500 | 500 | 500 |
  | update period | 4 | 2 | 2 | 2 | 4 | 2 |
  | target update period | 100 | 100 | 100 | 100 | 100 | 100 |
  | normalize obs | True | True | True | True | True | True |
  | hidden layers | 2 | 2 | 2 | 2 | 2 | 2 |
  | neurons per layer | 512 | 512 | 512 | 512 | 512 | 512 |
  | num atoms | - | 51 | 51 | - | - | - |
  | vmax | - | 200 | - | - | - | - |
  | kappa | - | - | 1 | 1 | - | 1 |
  | tau | - | - | - | - | 100 | 0.03 |
  | alpha | - | - | - | - | 1 | 1 |
  | clip value min | - | - | - | - | -1e3 | -1 |
  | num tau / tau' / quantile samples | - | - | - | 32 | - | 32 |
  | quantile embedding dim | - | - | - | 64 | - | 64 |
  | learning rate | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
  | Adam eps | 3.125e-4 | 3.125e-4 | 3.125e-4 | 3.125e-4 | 3.125e-4 | 3.125e-4 |
  | num iterations | 30 | 30 | 30 | 30 | 30 | 30 |
  | replay capacity | 50000 | 50000 | 50000 | 50000 | 50000 | 50000 |
  | batch size | 128 | 128 | 128 | 128 | 128 | 128 |

  MinAtar (Table 2) differs where it matters for transfer: min replay history 1000,
  target update period 1000, lr 0.00025, replay 100000, batch 32, vmax 100,
  M-DQN tau 0.03 alpha 0.9 clip -1, num iterations 10.
- Exploration: the authors state no epsilon-greedy schedule for classic control;
  Rainbow's noisy networks replace epsilon-greedy. The gin files set
  `epsilon_fn = identity_epsilon`.
- Seeds, reported by the authors: classic control results average 100 independent
  runs; MinAtar averages 10. Table 3 gives runtimes of about 10 minutes for CartPole,
  Acrobot, MountainCar and 30 minutes for LunarLander.
- Findings reported by the authors (classic control, qualitative; the paper's results
  are figures): DQN is sensitive to learning rate on CartPole and noisy nets plus MSE
  loss "dramatically" reduce that sensitivity; distributional RL appears necessary for
  good LunarLander performance and DQN, M-DQN and M-Rainbow do poorly there; noisy nets
  help on both sparse-reward tasks Acrobot and MountainCar; adding distributional RL to
  DQN may hurt (Acrobot); Rainbow beat QRainbow and IRainbow underperformed Rainbow;
  neither M-DQN nor M-IQN improved much over their base agents.
- Per-environment gin files read today, LunarLander (4 actions, 8-float observation,
  the closest published task to this project's shape):
  - rainbow_lunarlander.gin: gamma 0.99, update_horizon 3, min_replay_history 500,
    update_period 4, target_update_period 300, optimizer adam, lr 1e-3, eps 3.125e-4,
    noisy True, dueling True, double_dqn True, net_conf 'classic', normalize_obs False,
    hidden_layer 2, neurons 512, num_atoms 51, vmax 300, replay_scheme 'prioritized',
    epsilon_fn identity_epsilon, variance_scaling init (scale 1, fan_avg, uniform),
    replay_capacity 50000, batch_size 128, num_iterations 30, training_steps 4000,
    max_steps_per_episode 1000, LunarLander v2.
  - dqn_lunarlander.gin: same but update_horizon 1, replay_scheme 'uniform',
    target_opt 0 (DQN; 1 is double DQN, 2 is Munchausen), mse_inf True, noisy False,
    dueling False, tau 100, alpha 1, clip_value_min -1e3.
  - Note the gin files disagree with Table 1 on target_update_period for LunarLander
    (300 in the file, 100 in the table) and on normalize_obs (False in the file, True
    in the table). Both are "as extracted". The discrepancy must be resolved by
    reading the pinned files before either is used.
- Dopamine's own Rainbow classic-control config, as a third data point (NEW):
  dopamine/jax/agents/rainbow/configs/rainbow_cartpole.gin, last commit touching it
  9f616b924451cc5c23800c49e8907ebc67f8498b (2024-10-25, Copybara import). As
  extracted: num_atoms 201, vmax 10, gamma 0.99, update_horizon 3,
  min_replay_history 500, update_period 4, target_update_period 100,
  epsilon_fn identity_epsilon, replay_scheme prioritized, optimizer learning_rate 0.09,
  eps 0.0003125, replay max_capacity 50000, batch 128, CartPole v0,
  num_iterations 500, training_steps 1000, evaluation_steps 1000,
  max_steps_per_episode 200. The learning rate of 0.09 is three orders of magnitude
  above the Revisiting Rainbow value of 0.001 for the same task family; it must not be
  carried over without reading the pinned file and understanding why.
- Released: code yes (Apache-2.0 for both repositories). Data: not applicable.
- DER (Data-Efficient Rainbow) for a small discrete vector task: NOT FOUND. One search
  today returned only Atari-oriented DER values and an engrXiv Bayesian-optimisation
  CartPole Rainbow study whose tuned values were not visible in the snippet and whose
  page was not opened. Revisiting Rainbow is the substitute and should be named as
  such, not as DER.

### 2.6 Discrete SAC (Christodoulou 2019)

Already filed in detail; the operative facts for this registry:

- Paper: arXiv 1910.07207. Table 2 / Appendix B, reported by the author: batch 64,
  replay 1e6, gamma 0.99, lr 3e-4, Adam, 4 environment steps per update, hard target
  update every 8000 steps, 20000 initial random steps, reward clipping, entropy target
  0.98 * (-log(1/|A|)). The paper states no tuning was done. Target smoothing
  coefficient, temperature learning rate and initial temperature are not in the table.
- Official code:
  https://github.com/p-christ/Deep-Reinforcement-Learning-Algorithms-with-PyTorch,
  licence MIT (sidebar). SAC_Discrete.py last commit
  c2da672abe6073ff197e8330d585bb70a15081f6 (2020-09-19). HEAD of default branch
  4835bac8557fdacff1735eca004e35ea5a4b7443 (2023-08-23).
  - Its CartPole config file (results/Cart_Pole.py, last commit
    046941770898555b7bea5fc662e7f9707a41056d, 2019-09-16): actor lr 3e-4, critic lr
    3e-4, hidden [64, 64], tau 0.005, buffer 1e6, batch 256, gamma 0.99,
    min_steps_before_learning 400, update_every_n_steps 1,
    learning_updates_per_learning_session 1, automatic entropy tuning True, gradient
    clipping norm 5, Xavier init, 450 episodes, 1 run per agent. Not stated anywhere
    as tuned.
- CleanRL sac_atari.py, commit 004f8a086a892a2a180f4dd332b90d83a968aa7a (2025-07-08):
  total_timesteps 5e6, buffer 1e6, gamma 0.99, tau 1.0, batch 64,
  learning_starts 2e4, policy_lr 3e-4, q_lr 3e-4, update_frequency 4,
  target_network_frequency 8000, alpha 0.2 initial, autotune True,
  target_entropy_scale 0.89, Adam eps 1e-4. CleanRL docs state 0.89 replaces the
  paper's 0.98 for stability beyond 100k steps and that tuning it per environment "is
  advised".
- Tianshou test/discrete/test_discrete_sac.py, licence MIT, last commit
  770334d93b356c06cb925697e9f8df394411c1f4 (2025-10-29, re-queried today): buffer
  20000, actor lr 1e-4, critic lr 1e-3, alpha lr 3e-4, gamma 0.95, tau 0.005, fixed
  alpha 0.05 (auto-alpha off by default; target 0.98*log|A| when on), 5 epochs x 10000
  steps, 10 steps per collect, update-per-step 0.1, batch 64, hidden [64, 64], 10
  training envs, n-step 3, reward threshold 170 on CartPole-v1. This is a
  threshold-passing unit test, not a tuned configuration.
- Numbers reported by the author of arXiv 1910.07207 (Table 1, Figure 1; 20 Atari
  games, 5 seeds, 100k steps): SAC-Discrete beat Rainbow in 10 of 20 games; median
  relative performance -1%, maximum +4330%, minimum -99%.
- Released: code yes. A tuned small-task configuration: NOT FOUND.

### 2.7 Decoupled discrete SAC (arXiv 2509.09838) — Appendix E.1 still NOT EXTRACTED

- Paper: Asad, Babanezhad, Vaswani, "Dissecting Discrete Soft Actor-Critic:
  Limitations and Principled Alternatives". https://arxiv.org/abs/2509.09838, opened
  today: v1 2025-09-11 (21336 KB), v2 2026-05-11 (12947 KB). No comments field, so no
  venue on the arXiv page. No paper-specific code or data link anywhere on the page
  (only generic third-party service toggles).
  - Venue, from the earlier OpenReview pass: the same authors' "Revisiting
    Actor-Critic Methods in Discrete Action Off-Policy Reinforcement Learning" appears
    as NeurIPS.cc/2025/Workshop/ARLET (forum HEYNgFHl2d) and as
    ICLR.cc/2026/Conference/Rejected_Submission (forum LOuMDqWxNN). Workshop paper,
    not main track.
- What is readable: stable-baselines3, five seeds, Atari plus 20 stable-retro games,
  per-game averages with 95% confidence intervals, 10M steps (Figure 2). Actor
  gradient steps n = 1 against n = 10 are compared. Actor step size
  eta_t = 1/(c + tau(t+1)) with c >= 0. The actor entropy coefficient tau is either a
  fixed grid-searched value per environment or the Christodoulou (2019) adaptive
  scheme. The recommended critic entropy coefficient is zeta = 0.
- Appendix E.1 ("Details for Stable Baselines Experiments"): NOT EXTRACTED, after four
  access routes tried today, all failing:
  1. https://arxiv.org/html/2509.09838 characters 0-100000: ends at the appendix
     organisation list; last header reached C.2.1.
  2. Same URL, offset 100000: ends mid-proof in C.3.3 with a truncation marker.
  3. Same URL, offset 180000: still inside Appendix C.3 proofs; last header C.3.3.
     The HTML is 198538 characters and Appendix E is not in it.
  4. https://openreview.net/pdf?id=HEYNgFHl2d: returns a browser-verification page.
  5. https://www.alphaxiv.org/abs/2509.09838: landing page only, no appendix.
  The PDF exceeds the 10 MB fetch limit (earlier pass). Conclusion: the table is not
  reachable with read-only web tools. A reviewer-proof statement is "the paper's
  hyperparameter table could not be obtained"; it must not be filled in by inference
  from the Christodoulou or CleanRL values.
- Code: not found. Released data: not applicable.
- Reported numbers: the only extractable quantitative statement is qualitative
  ("significantly improves"). No table value was read, so nothing is recorded as
  "reported by".

### 2.8 SD-SAC (stable discrete SAC)

- Paper: arXiv 2209.10081 v4 (2024-11-20), TMLR. https://arxiv.org/abs/2209.10081,
  HTML https://arxiv.org/html/2209.10081v4 (final ~1% unread).
- Published configuration, reported by the authors, Table 3 / Appendix A.4: lr 1e-5
  (Adam), batch 64, gamma 0.99, buffer 1e5, two hidden layers of 512, tau 0.005,
  1 learning iteration per round, fixed alpha 0.05, n-step 3, entropy-penalty
  beta 0.5, Q-clip range c 0.5. Atari only; no small discrete task.
  - Internal inconsistency, as extracted: Table 3 lists fixed alpha 0.05, Algorithm 1
    contains an alpha update, Appendix B.2.5 uses alpha 0.5.
- Official code: https://github.com/coldsummerday/SD-SAC, HEAD
  006809db08513fbeea2bfaecea1c03b59c3bb0d5 (pushed 2024-11-23). Licence: NONE
  (API license field null, no licence section in the README). Without a licence the
  code cannot be reused; reimplementation from the paper is required.
  - src/examples/atari/atari_sac.py defaults: actor-lr 1e-5, critic-lr 1e-5,
    alpha-lr 3e-4, gamma 0.99, tau 0.005, alpha 0.05, auto-alpha False, buffer 100000,
    batch 64, n-step 3, hidden 512, step-per-collect 10, update-per-step 0.1,
    training-num 10, entropy-penalty-beta 0.5, clip-q-epsilon 0.5, and
    `target_entropy = 0.98 * np.log(np.prod(args.action_shape))` when auto-alpha is on.
- Numbers reported by the authors, Table 1 (20 Atari games, 3 seeds, 10M steps,
  evaluation every 50k steps over 10 episodes, normalised scores): mean SD-SAC 220.0%
  against discrete SAC 151.4% and Rainbow 187.4%; median 114.1% against 90.8% and
  79.2%.
- Released: code yes but unlicensed. Tuned small-task configuration: NOT FOUND.

### 2.9 MinRed (action-redundancy-corrected maximum entropy)

- Paper: Baram, Tennenholtz, Mannor, "Action redundancy in reinforcement learning",
  UAI 2021, PMLR 161:376-385. https://proceedings.mlr.press/v161/baram21a.html and
  https://ar5iv.labs.arxiv.org/html/2102.11329.
- Published configuration, reported by the authors: Tables 5-7, all MuJoCo
  (continuous): 2 x 256 ReLU, batch 256, lr 3e-4, buffer 1e5, 2M steps, learning
  starts 1e4, train frequency 1000 with 1000 gradient steps, gamma 0.99, tau 0.05,
  per-task alpha and lambda (e.g. HalfCheetah alpha 0.05, lambda 0.05). Inverse-model
  architecture and target entropy: not given.
- Discrete experiment, reported by the authors (Figure 3): four-room with "Right"
  repeated n times, 100-step episodes; "As n increases, the SAC agent fails to reach
  the goal." No hyperparameters given for it. The Atari experiments use MinRed DQN,
  not SAC.
- Official code: NOT FOUND. The PMLR page links a supplementary ZIP
  (https://proceedings.mlr.press/v161/baram21a/baram21a-supp.zip) which was not opened
  (downloading would breach the no-download rule), so whether it contains code is
  unknown. The supplementary PDF could not be text-extracted.
- Third-party discrete implementation: "No Prior Mask", arXiv 2312.06258 (AAAI-24 per
  a search snippet), code https://github.com/zhongdy15/npm, HEAD
  07f38dbc45d0f2899927d84bb053441d2bc993bd (2023-12-11) [hash as filed on 2026-11-26:
  07f38dbc45d0f2899927d84bb053441d2bc993bd]. Licence: NONE, so reimplementation is
  required.
  - MinRed-PPO configuration as extracted: lr 3e-4, N-value update interval 11, Adam,
    gamma 0.99, entropy coefficient 0.15, update rate 2048, hidden [64, 64] Tanh,
    batch 64, buffer 5e4, lambda searched over {0.0005, 0.001, 0.005, 0.01, 0.05, 0.1,
    0.5}. Tasks: four-room with 4/11/19/35 actions, Maze with 16/64/256 actions,
    MiniGrid 7 actions, Atari 18. Whether lambda was tuned per task: not extracted.
    No MinRed SAC configuration.
- Known-class form (the one that matters here): Section 5.1 states the ARR "can be
  replaced by the ARS for deterministic domains", and with a mechanism map the ARS is
  computable without learning. No experiment with that form is reported by the authors.
- Tuned discrete MinRed SAC configuration: NOT FOUND.

### 2.10 CEE (Causal Effect Estimation, redundancy suppression)

- Paper: arXiv 2501.14543 v1 (2025-01-24), https://arxiv.org/html/2501.14543. Venue
  not stated on the arXiv page. All algorithms are PPO-based; five seeds.
- Published configuration, reported by the authors, Table 4 (Maze/MiniGrid column
  first, Atari second): policy lr 3e-4 / 2.5e-4; N-value network lr 3e-4 / 2.5e-4;
  entropy coefficient 0.2 / 0.01; causal-effect threshold tau 0.8 / 0.8; mask
  threshold eps 0.5 / 0.5; softmax temperature 1.0 / 1.0; batch 64 / 256; buffer
  50000 / 100000; gamma 0.99; steps per iteration 2048 / 128; epochs 10 / 4; GAE
  lambda 0.95; clip 0.2 / 0.1; value coefficient 0.5. Whether the Maze/MiniGrid column
  was tuned per task or is one shared setting: not stated in what was extracted.
- Tasks: Maze with 64 and 128 actions; MiniGrid (8 tasks, 7 actions); four Atari games.
- Code: https://github.com/agi-brain/cee, licence MIT (API), latest commit
  d50f8fbaa213392d7d6705d1bda06a28c495c593 (2025-04-08, "readme_cn", re-queried
  today). Not cloned.
- Numbers reported by the authors: not extracted (figures).
- Status: the only structured/redundant-action comparator with both a published table
  for a small discrete task and a reusable licence. It is PPO-based, so running it
  beside SAC-family agents is a scope decision for the owner.

### 2.11 Munchausen DQN and MVI(q) (entropy-regularised value methods)

- Munchausen DQN official code: google-research/google-research, path munchausen_rl,
  licence Apache-2.0, latest commit touching the path
  222560a989700a4e247e4aa9faadcbdd70188a7b (2026-07-22). Dopamine-based, TF1, no eager
  mode. configs/cartpole.gin: gamma 0.99, min_replay_history 500, update_period 4,
  target_update_period 100, Adam lr 0.001, replay 50000, batch 128. cartpole.gin sets
  no tau or alpha; m_dqn.py has tau required (no default), alpha 1,
  clip_value_min -10, interact 'greedy'. The published tau 0.03 / alpha 0.9 / l0 -1 are
  Atari values. Whether the CartPole config was tuned: not stated.
- MVI(q): Zhu, Chen, Schlegel, White, "General Munchausen Reinforcement Learning with
  Tsallis Kullback-Leibler Divergence", arXiv 2301.11476 v4, NeurIPS 2023.
  Published configuration, reported by the authors, Table 1 ("Parameters used for Gym",
  CartPole and Acrobot): Tsallis entropy coefficient tau 0.03, advantage coefficient
  alpha 0.9, epsilon 0.01, gamma 0.99, buffer 5e4, batch 128, update period 100
  (CartPole) / 2500 (Acrobot), interaction period 4, FC512-FC512 ReLU, Adam lr 1e-3,
  5e5 steps. Atari grid (Table 2 and text): alpha in {0.01, 0.1, 0.5, 0.9, 0.99},
  tau in {0.01, 0.1, 1, 10, 100} on Asterix and Seaquest at 5e7 frames.
  Code: NOT FOUND.
- This is the only small-task, entropy-regularised value-method configuration located
  in any pass. It is the natural non-SAC entropy comparator, and the pushforward
  analogue (replacing tau*log pi(a|s) with tau*log p(class(a)|s)) is an adaptation of
  this project's, not a published method.

### 2.12 SW-UCB and D-UCB (non-stationary bandits)

- Paper: arXiv 0805.3415, ALT 2011. https://arxiv.org/abs/0805.3415 and
  https://ar5iv.labs.arxiv.org/html/0805.3415.
- Published settings, reported by the authors: D-UCB index is the discounted empirical
  mean with padding c_t(gamma, i) = 2B sqrt(xi log n_t(gamma) / N_t(gamma, i)); SW-UCB
  index is the mean over the last tau plays with padding
  c_t(tau, i) = B sqrt(xi log(min(t, tau)) / N_t(tau, i)).
  Recommended gamma = 1 - (4B)^-1 sqrt(Upsilon_T / T); recommended
  tau = 2B sqrt(T log T / Upsilon_T). With breakpoint density r:
  gamma = 1 - sqrt(r)/(4B), tau = 2B sqrt(-log r / r). Theory requires xi > 1/2; the
  authors' simulations use xi = 1/2. Simulation settings (Figure 1): K = 3 Bernoulli
  arms, T = 1e4, D-UCB at gamma = 1 - 1/(4 sqrt(T)), SW-UCB at
  tau = 4 sqrt(T log T). Reported outcome: D-UCB and SW-UCB perform similarly and both
  beat UCB-1 and EXP3.S; curves only, no numeric table.
- Reference implementation: SMPyBandits, https://github.com/SMPyBandits/SMPyBandits,
  licence MIT (API, re-queried today), default branch master, not archived, pushed_at
  2026-06-19. HEAD as filed 012fc13a9d82e361930fdf701dfff9a91439d60c (2026-06-19).
  Policies/SlidingWindowUCB.py: SWUCB (tau default 1000, alpha default 1.0), SWUCBPlus
  (tau = int(4 sqrt(T log T))), SWklUCB, SWklUCBPlus. Policies/DiscountedUCB.py:
  DiscountedUCB (alpha 1, gamma 0.99), DiscountedUCBPlus
  (gamma = 1 - sqrt(Upsilon/T)/4), DiscountedklUCB, DiscountedklUCBPlus. The code's
  constants differ from the paper's (alpha and a factor 2 under the root against 2B and
  xi); a reimplementation should follow the paper and state B.
- Released: paper code not found; SMPyBandits yes, MIT.
- A published tuned window or discount for endogenous, lagged non-stationarity:
  NOT FOUND. Here the non-stationarity is caused by the policy's own prescribing
  shares with a lag, so there is no Upsilon_T to substitute.
- Label this arm a deliberately weak-information comparator: a context-free bandit sees
  no state and answers "does state feedback matter", not "is the entropy space right".

### 2.13 Model-based MPC and CEM planning in 2024-2026 evolutionary-steering and drug-cycling work

Four searches today plus the two earlier passes. Findings:

- CEM (cross-entropy method) applied to drug sequencing or fitness-landscape control:
  NOT FOUND. Every CEM hit is generic model-based RL trajectory optimisation
  (e.g. arXiv 2008.06389, 2010.07968), none on drug choice.
- RL compared against MPC on antibiotic cycling: NOT FOUND. The reproduction target
  (Weaver et al., PNAS 2024) benchmarks against backward induction (dynamic
  programming), random cycling and two-drug cycles, not MPC.
- The closest published receding-horizon drug-switching controller remains
  Anderson, Gonzalez, Ferramosca, Hernandez Vargas, "Discrete-time MPC for switched
  systems with applications to biomedical problems", arXiv 2006.12936,
  DOI 10.1016/j.cnsns.2020.105586 (abstract only; set-based MPC solved as a
  mixed-integer receding-horizon problem; reported by the authors to "outperform
  available treatment schedules"; no delay compensation, no noise sweep, no tuned
  configuration, code not checked).
- NEW: Anderson, Kinahan, Gonzalez, Udekwu, Hernandez-Vargas, "Invariant set theory
  for predicting potential failure of antibiotic cycling", Infectious Disease
  Modelling 10(3):897-908, 2025, DOI 10.1016/j.idm.2025.04.001, CC BY-NC-ND 4.0,
  read at https://pmc.ncbi.nlm.nih.gov/articles/PMC12036053/.
  - Method: control invariant sets for a discrete switched system
    x(k+1) = Lambda_sigma(k) x(k), with a switching law keeping the population inside a
    therapeutic window. Algorithm 1 follows Fiacchini and Jungers (2014) with an added
    intersection with the therapeutic window. Explicitly NOT MPC and NOT RL; MPC is
    cited only as background.
  - Action space: a discrete choice of antibiotic per treatment interval tau. Cycling
    examples use 2 or 3 drugs; Table 1 lists 9 antibiotics; the 3-drug mutation network
    yields 2^3 phenotypic states.
  - Horizon: none stated; the objective is to remain in the set indefinitely
    (Eq. 6 sums to infinity). Simulations run 600 h with 50 h dosing blocks.
  - Comparison against fixed cycling: qualitative only. Reported by the authors: under
    50 h cyclic dosing, the set (AZE, AMI, IMI) fails with population escape while
    (AZE, CIP, TOB) produces cyclical fluctuations without escape. No efficacy metric,
    no quantitative outcome comparison, no RL comparator.
  - Parameters reported by the authors: initial population 1e10, carrying capacity
    K = 1e10, mutation rate mu = 1e-4 per hour. Growth and clearance rates
    qualitative.
  - Code: github.com/systemsmedicine/invariant_sets_drug_resistance (named in the
    paper; the repository itself was NOT opened, so licence, HEAD and contents are
    not established). Data adapted from Imamovic et al. 2018; no separate data release
    described.
  - Status for this project: a published drug-switching controller on shared ground,
    but with 2-3 drugs, continuous-time population dynamics, no delay and no
    quantitative baseline. It cannot supply a tuned configuration. It is useful as the
    citation for "the control-theory literature's answer to cycling", and as a source
    a reviewer may raise for a failure mode of cycling.
- Also located today but not usable as a comparator: MPC of cancer cellular dynamics
  (Frontiers in Control Engineering 2022, bioRxiv 10.1101/2022.03.14.484268) is
  continuous signalling control, not drug choice; a November 2025 bioRxiv prostate
  cancer paper (10.1101/2025.11.03.686133) is RL with continuous actions. Neither was
  opened beyond the search snippet, so neither carries a tag here.
- Consequence: the planner and replanning variants this project already defines have
  no published tuned counterpart. They must be described as this project's own
  constructions, normalised as CLAUDE.md requires (planner is an upper bound only at
  sigma = 0; under noise, normalise against the replanning variant and call the other
  the noise-free planner).

### 2.14 EvoDM DQN (the reproduction target)

Already filed in full in references/2026-11-16-weaver-2024-drug-cycling-dqn.md and
inbox/2026-11-26-evodm-dqn-config.md. For this registry:

- Code: https://github.com/DavisWeaver/evo_dm, licence GPL-3.0 (copyleft: review before
  any reuse), HEAD of main d975114b8cd01dad8036a21dba2b086cee149157 (2024-08-23).
  Figure code https://github.com/DavisWeaver/rl_cycling, NO licence, HEAD
  d68cf0773ece598082268faddc3776f9f3a7ed71 (2023-08-20).
- Configuration: the paper reports only the episode count (500) as tuned. The rest is
  code defaults at an unpinned main: REPLAY_MEMORY_SIZE 10000,
  MIN_REPLAY_MEMORY_SIZE 1000, MINIBATCH_SIZE 100, UPDATE_TARGET_EVERY 310 (inline
  comment says 500), DISCOUNT 0.99, epsilon 1, EPSILON_DECAY 0.95, MIN_EPSILON 0.001,
  LEARNING_RATE 0.0001, EPISODES 500; Conv1D(64,3) x2, MaxPooling1D(2), Flatten,
  Dropout(0.2), Dense(28), linear output; Adam, MSE. evol_deepmind overrides with
  minibatch_size 60, min_epsilon 0.005, train_freq 100.
- Numbers reported by the authors: there is no numeric results table; the headline
  comparison is a density plot. The stated numbers are 100/100 and 98/100 replicate
  counts, 1.41 against 1.88 at noise modifier 40, and policy correlations 0.96 and
  0.82.
- Release: code yes (two licences, one absent); per-replicate outputs, seeds and the
  figure-producing commit NOT RELEASED. SI Appendix NOT OPENED, so any hyperparameter
  table there is "not found", not "absent".

---

## 3. Parity protocol this project must fix, per comparator

CLAUDE.md fixes OC-SAC's tuning budget at nine candidates: seven fixed temperatures
{0, 0.01, 0.03, 0.1, 0.3, 1, 3} in scaled reward per nat, plus two learned-temperature
targets H_floor + c(H_max - H_floor) for c in {0.77, 0.89}. Parity therefore means:
exactly nine candidates per comparator, on the same val seeds, the same cells, the same
evaluation episodes, the same number of runs, with the full table and the chosen
candidate written into the preregistration before any test run. Everything below is a
proposal for the owner to fix; a gatherer does not set a protocol, and adding or
dropping any comparator is a stop-and-ask item.

For every comparator, these must be held identical to OC-SAC and are not part of the
nine: network init seed, environment reset sequence, replay sampling order, evaluation
episodes, total environment steps, observation (including the pending occupancy, which
must be asserted), action mask handling, and the primary metric.

| Comparator | The nine candidates should sweep | Fixed at OC-SAC parity, not swept | Published value to start from, with its citation |
|---|---|---|---|
| Drug-level discrete SAC | the same nine temperature candidates, in drug-entropy space (c against log K) | architecture, buffer, batch, gamma, tau, update ratio, warm-up | None for a small task. Start from the p-christ CartPole config (lr 3e-4, [64,64], tau 0.005, batch 256) and state plainly that no tuned small-task configuration exists |
| Mechanism-level SAC (required) | the same nine, in mechanism-entropy space (c against log M) | everything else identical to drug-level SAC | None published anywhere. Built here |
| Decoupled discrete SAC | seven fixed actor entropy values plus two adaptive targets, with critic zeta = 0 | the m-step critic operator, actor gradient steps n | Appendix E.1 NOT EXTRACTED; the published grid cannot be cited. If used, say the configuration is this project's |
| SD-SAC | nine values of the fixed alpha (its published alpha 0.05 inside the set), with beta 0.5 and c 0.5 held | avg-Q target, Q-clip, n-step 3, 2x512 | Paper Table 3 (lr 1e-5, batch 64, buffer 1e5, tau 0.005, n-step 3). Atari-derived; unlicensed code means reimplementation |
| MinRed SAC, known-class form | nine values of lambda (the redundancy coefficient), temperature held at the drug-level SAC winner | ARS computed from the mechanism map, no learned inverse model | No discrete SAC configuration published. MinRed-PPO lambda grid {0.0005 ... 0.5} (arXiv 2312.06258) is the only published range |
| DQN (plain) | nine learning-rate/target-period or epsilon-schedule candidates, chosen as one ordered list, not a product | network 2x512 or [256,256], buffer, batch, gamma | SB3 Zoo "Tuned" LunarLander-v3 / Acrobot block (lr 6.3e-4, batch 128, buffer 50000, target 250, train_freq 4, gradient_steps -1, eps 0.12 to 0.1, [256,256]). Cite it and use it as candidate 1 |
| Double / Dueling DQN | the same nine as DQN, with the switch on | identical to the DQN arm otherwise | No published tuned classic-control configuration for either alone. Report them as switches on this project's DQN, tuned at parity |
| Rainbow-lite | nine candidates over the one or two settings the authors report as most consequential for small tasks (learning rate, and noisy-net on/off) | num_atoms, vmax, n-step 3, prioritised replay, 2x512 | Revisiting Rainbow Table 1 classic control (lr 0.001, Adam eps 3.125e-4, replay 50000, batch 128, target 100, update period 2, n-step 3, atoms 51, vmax 200). Resolve the gin/table disagreement first |
| MVI(q) / Munchausen | nine values of the Tsallis entropy coefficient tau (its published 0.03 inside the set), alpha held at 0.9 | FC512-FC512, lr 1e-3, buffer 5e4, batch 128, update period 100 | MVI(q) Table 1 "Parameters used for Gym" (CartPole, Acrobot). Code not found: reimplement |
| PPO (entropy bonus) | nine values of ent_coef (published values 0.0 and 0.01 inside the set) | rollout length a whole number of episodes, gamma, gae_lambda, epochs, clip | SB3 Zoo LunarLander-v3 block (n_steps 1024, batch 64, n_epochs 4, gamma 0.999, gae_lambda 0.98, ent_coef 0.01) |
| PPO-Lagrangian | nine candidates over the multiplier learning rate and initial value, as one ordered list | cost limit, restated in this problem's own units for a 40-step episode | No discrete tuned configuration. The two references differ by 1000x on the initial multiplier; both use cost_limit 25 for 1000-step episodes. Say which was weakened and why |
| CEE | nine values of the entropy coefficient (its published 0.2 for Maze/MiniGrid inside the set) | tau 0.8, eps 0.5, softmax temperature 1.0, PPO block from its Table 4 | arXiv 2501.14543 Table 4, Maze/MiniGrid column. MIT licence, so it may be used directly |
| SW-UCB | nine window lengths tau, centred on the environment's effective memory and delay in decisions | B = 1 (rewards in [0,1]), xi stated and fixed, index maximised over feasible arms only | Paper's tau = 2B sqrt(T log T / Upsilon_T) cannot be instantiated (no Upsilon_T). Say the grid is this project's |
| D-UCB | nine discount factors gamma, same centring | as above | Same: the published gamma needs a breakpoint count that does not exist here |
| Planner / replanner / MPC arm | no learned hyperparameter; the horizon and the replanning interval are the swept quantities if either is free | the true model, the noise level sigma, the normalisation rule | No published tuned configuration in the drug-cycling or evolutionary-steering literature. Arxiv 2006.12936 is the nearest published receding-horizon drug controller |
| EvoDM DQN (reproduction rung) | no sweep. The reproduction must run the published configuration as published, and report the discrepancy if it does not match | everything, including the 20-step episode and 15-drug action space of the original | evo_dm code defaults; the paper reports only the 500-episode count as tuned. CLAUDE.md forbids tuning the reimplementation until it matches |

Protocol items that must be fixed once, globally, before any comparator is tuned:

1. The nine candidates for a non-temperature comparator must be a single ordered list,
   not a product of two settings, or the budget is not equal to OC-SAC's nine.
2. For every entropy-regularised agent, H_floor and H_max must be computed in that
   agent's own entropy space, on its own policy class, per instance. A learned target
   outside (H_floor, H_max) on any instance, or a gradient stopping at a clamp, is a
   bug, not a result.
3. Entropy, expectations and the alpha loss must be taken over the masked
   distribution, with 0*log 0 handled, or the alpha loss yields NaN. The target must be
   computed against the feasible set, otherwise alpha diverges under a mask.
4. Floor and ceiling exclusions fixed before any gap is inspected.
5. The matched-temperature curve reported beside every tuned comparison.
6. Which published values were weakened, and why, recorded per comparator. Three
   comparators (SD-SAC, No Prior Mask, RE3) have unlicensed code, so they are
   reimplementations and that must be stated.
7. Where a published configuration exists for the closest small task, it enters the
   grid as one of the nine candidates, cited. Where none exists, the row says so in the
   write-up rather than presenting this project's grid as a published one.

---

## 4. Comparators a reviewer would ask for that are still missing

The required one, restated with its current status:

- **SAC with action entropy over a mechanism-level action space: choose the mechanism,
  then a drug uniformly within it.** No published implementation exists in any venue
  searched (arXiv, ICML 2019-2025, NeurIPS 2019-2025, ICLR 2025). It must be built.
  Whether it matches OC-SAC: NOT MEASURED, and it cannot be settled from a paper.
  - The construction template is the chain-rule split of Hybrid SAC (arXiv 1912.11077,
    Eq. 2): alpha_class * H(class) + alpha_within * E_c[H(drug | class)]. Setting
    alpha_class = alpha_within gives drug-entropy SAC, since
    H(drug) = H(class) + E_c[H(drug|class)]. Setting alpha_within = 0 gives class
    entropy only. Making the within-class choice uniform gives the required agent.
  - Analysis, not sourced and not measured: the required agent and OC-SAC put the same
    entropy term on the same mechanism marginal and differ only in the within-class
    choice, which the required agent fixes as uniform and OC-SAC leaves free and
    unregularised. If drugs within a mechanism are exchangeable in the instance (same
    cost, same occupancy effect, same efficacy), the two policies give the same
    mechanism marginal and the same return. **A tie is then the correct result and the
    contribution is a parametrisation, not an objective.** Whether that case holds on
    the instance family is a property of ocmdp/envs/, which this pass did not read.
    This is the single result most likely to decide whether the paper has a
    contribution, so it should be run early, not late.
  - Hybrid SAC has no published tuned configuration (its Table 2 is for the baseline
    SAC and SAC-NF) and no code. With two temperatures the CLAUDE.md candidate set
    becomes a grid, which breaks parity at nine candidates; how to handle that is a
    scope decision for the owner.

Still missing, beyond the required one (the 2026-11-16 list of 17 stands; these are the
ones this pass did not close):

1. **A discrete SAC with a published tuned configuration on a small vector task.**
   Nothing found in six passes. Every discrete-SAC configuration located is Atari or an
   untuned CartPole config file. This is a gap in the literature, not in the search, and
   the write-up should say so.
2. **Decoupled discrete SAC with its published hyperparameters.** Appendix E.1 is
   unreachable with read-only web tools after five routes. Running the variant without
   its table means the configuration is this project's.
3. **DER or a genuine Rainbow-lite for a small discrete vector task.** Not published.
   Revisiting Rainbow substitutes, and must be named as the substitute.
4. **A tuned PPO-Lagrangian for a discrete action space.** Not published.
5. **A delay-aware discrete-action comparator.** BPQL (NeurIPS 2023) and VDPO (NeurIPS
   2024) are continuous-action only; VDPO's code is unlicensed. The pending-occupancy
   observation is itself the augmented-state construction, so a reviewer will ask what
   a delay-specific method adds.
6. **A general-utility / convex-MDP method optimising a concave function of the
   occupancy directly.** The coupling makes the objective a function of the action
   occupancy, which is exactly the convex-MDP setting. A reviewer will ask why an
   entropy bonus rather than the established formulation. No code found for any of the
   candidates (Hazan et al. ICML 2019 has MIT code for maximum-entropy exploration;
   Barakat et al. ICML 2023 has none).
7. **An MPC or CEM planning baseline from the 2024-2026 drug-cycling literature.** Does
   not exist in a form that supplies a configuration; see section 2.13.
8. **Occupancy-measure KL to a reference policy (ORPO, ICLR 2025 spotlight).** This is
   the "KL over occupancy, not actions" comparator, with the planner as reference. Code
   at https://github.com/cassidylaidlaw/orpo, licence none.
9. **Clinical stewardship heuristics named with their literature counterparts**:
   periodic cycling, random mixing (uniform randomisation over drugs, treated in that
   literature as maximal heterogeneity), and a heterogeneity-maximising allocation.
   Mol Biol Evol 2017 (PMC5400377), reported by its authors: "neither cycling or mixing
   is a priori better". These may already exist in this repository's heuristics module;
   they are listed because a reviewer will expect them named, not because they are known
   to be absent.
10. **A class-size-corrected drug-entropy SAC** (action entropy minus expected log
    class size). It removes the trivial explanation that drug entropy is inflated by
    class size. Derivation only; no source.
11. **Learned action groupings rather than given ones** (Chandak et al., ICML 2019).
    A reviewer may ask whether a learned grouping recovers the mechanism grouping.
    No code found.

Precedents a reviewer can raise against a SAC-family result in this domain, which are
not comparators but should be known: arXiv 2609.06667 reports that "SAC fine-tuning of
the cloned policy destroys it across five entropy coefficients" on adaptive tumour
treatment, and that "the post-collapse critic ranks the collapsed-policy action above
the reference action in 96% of states" (reported by its authors). arXiv 2506.05615
(ICML 2025) argues entropy maximisation "can also mislead policy optimization". Both
support reporting the temperature-0 candidate, the matched-temperature curve, the
planner-normalised gap and the number of runs that learned.

---

## 5. Release status, one line per source

Code released: CleanRL (MIT), RL Baselines3 Zoo (MIT), Dopamine (Apache-2.0),
Revisiting Rainbow (Apache-2.0), Tianshou (MIT), SMPyBandits (MIT), CEE (MIT),
p-christ repository (MIT), Munchausen RL (Apache-2.0), HuRL (MIT, archived),
RLPD (MIT), QDagger / reincarnating_rl (Apache-2.0, archived), MAMBA (MIT text,
archived), BPQL (MIT), evo_dm (GPL-3.0), abx_amr_simulator (BSD-3-Clause),
invariant_sets_drug_resistance (named in the paper, repository not opened).

Code released but unlicensed, so reimplementation is required: SD-SAC, No Prior Mask,
RE3, VDPO, PePG, ORPO, CQL, rl_cycling.

Code not found: MinRed (official), Hybrid SAC, MVI(q), TES-SAC, JSRL, Performative RL,
DCMDP, Recovering Bandits, Rebounding Bandits, decoupled discrete SAC.

Data released: Atari and Gym benchmarks are not applicable. The reproduction target's
fitness landscapes are released only as values hardcoded in source, with a known
internal discrepancy (ZOX, second genotype: 0.5 in the dict form against 0.805 in the
list form); per-replicate outputs, seeds and the figure-producing commit are NOT
RELEASED. For every other paper in this registry, data is "not applicable" or
"not found" as stated in its row.
