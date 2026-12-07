# Decisions, 2026-12-06: strengthening OC-SAC and its comparators (dedicated OC-SAC session)

Scope: dev seeds 0-99 only; every outcome in this file is a dev diagnostic, never a result or a claim. Paths this
session edits: ocmdp/agents, ocmdp/objectives, ocmdp/components, experiments/train_comparators.py,
experiments/reference_policies.py, tests, inbox/2026-12-06-oc-sac-strategies-2025-2026.md and this file. Nothing under
runs/ (scripts add files), preregistrations/, approvals/, ocmdp/envs, ocmdp/core, ocmdp/eval, ocmdp/baselines,
ocmdp/theory, seeds.yaml, budget.yaml or .claude is touched. The aim is the strongest honest OC-SAC and the strongest
honest comparators; any comparative claim still needs a fresh preregistration on untouched seeds.

## State taken over (read 18:42-18:59)

- The earlier OC-SAC session stopped editing ocmdp/agents, ocmdp/objectives, ocmdp/components and
  experiments/train_comparators.py after its 18:36 checkpoint fix (its log, 19:02 entry): the bit-identity test against
  commit c6cd08c passes on the current tree. Its L3 (occupancy form) and the mechanism-level SAC tie check are still
  running and are its to read.
- Structural reading carried over (decisions/2026-12-05-oc-sac-vs-sac.md, decisions/2026-12-06.md): with the full
  Markov observation a deterministic optimum exists on the toy, so the tuned temperature goes to the floor and both
  agents converge to the same near-deterministic policy; dev at 24k over 40 seeds shows OC-SAC lower only at large fixed
  alpha. The reserve dual xi stayed at 0 throughout L1 (xi_path maximum 0.0 in
  runs/oc_sac_vs_sac/train_20261205_155023_44580.json), so the reserve constraint is inactive on this instance.
- Item G closed by the session's message (19:0x): runs/v3_check/v3_check_20261206_184911.json shows no headroom for
  share-valued mixing (class rotation minus best plan below 0.02 everywhere on (8,5,4,2,1)), so no share-valued OC-SAC
  is designed on this evidence. Structural fact passed on with it: uniform over drugs minus uniform over mechanisms is
  about +0.047 to +0.051 on (8,5,4,2,1), the price a near-uniform drug-entropy policy pays, which matters only at
  large alpha.

## Literature (item A)

inbox/2026-12-06-oc-sac-strategies-2025-2026.md, four parallel passes, consolidated. No PRE-EMPTS found. One unresolved
possible threat (OpenReview attachment WZ88blgtwX, an inner policy plus a reversible action-mapping layer, motivated by
action redundancy; seen only as a snippet) is reported to the session; it is not a confirmed hit, so the work continues.
BASELINE items: DSAC-C (IJCNN 2025), DR-SAC (ICLR 2026, continuous and offline; owner scope), discrete risk-sensitive SAC
(2024), distributionally robust deep Q-learning (2025). TECHNIQUE items ranked below.

## Ranking of shared improvements (item B), written before any of them is built

Problem shape: 21-float observation on (8,5,4,2,1) under c-given, 20 drugs, 40 quarterly decisions per episode, 6k-48k
decisions of training, one decision per quarter, a one-quarter delay before prescribing becomes selection pressure,
gamma 0.97 per quarter, rewards already scaled and bounded (-10 x mean failure), small pairwise MLPs, CPU only and a
shared 10-core machine. Both agents share every piece of machinery and differ only in the entropy space, so a technique
is worth having only if it strengthens both; it cannot separate them by construction. Gain is judged on sample
efficiency and seed variance at 12k-24k, where neither agent has converged (L1, L2 learning curves).

1. **n-step soft returns, n = 3** (MR.Q, ICLR 2025: 1-step instead of 3 cost -0.33 Gym and -0.70 Atari-1M normalised,
   its largest single design effect; Rainbow and SD-SAC also use 3). Expected gain: high for this problem, because a
   drug's effect on resistance reaches the reward only after the one-quarter delay and the occupancy memory, so 1-step
   targets propagate it slowly. Cost: low. Risk: uncorrected off-policy bias, larger as the policy moves; small at n = 3.
   Built so that the replay's add and sample streams are unchanged (successors are read from the buffer at sample
   time), so a run with it differs from the default only in the critic target.
2. **LayerNorm in the critics' hidden layers** (PQN, ICLR 2025: "regularisation techniques such as LayerNorm can yield
   provably convergent TD algorithms"; MR.Q, SimBa, DroQ). Expected gain: moderate (stabilises TD at small replay
   ratios; the evidence is mostly at larger scale). Cost: trivial; LayerNorm draws no random numbers at construction, so
   the Linear layers' initial weights are unchanged.
3. **More updates per decision (replay ratio 2) on top of LayerNorm** (CrossQ with weight normalisation 2025, BRO).
   Expected gain: moderate on sample efficiency, but it doubles the compute that already bounds local runs. Deferred:
   built only if 1 or 2 is kept.
4. **lambda-return critic on replayed segments** (arXiv 2611.05666, 2026-11). A generalisation of 1 with more machinery;
   deferred until 1 is read.
5. **Categorical (HL-Gauss) critic** (Stop Regressing). Gains shown at scale; needs a support fixed per instance; not
   built this round.
6. **Running observation normalisation** (SimBa). Every observation entry already lies in [0, 1]. Not built.
7. **CrossQ** (batch renormalisation, no target network). Its published warm-up (1e5 steps) exceeds the whole budget and
   its width (2048) is 16x ours, so it cannot run at its published configuration. Not built.
8. **Huber loss and reward-magnitude normalisation** (MR.Q). Rewards are already scaled and bounded. Not built.
9. **Ensembles (REDQ, DroQ) and resets.** Compute x N, and plasticity loss is unlikely in 12k-48k updates; a 2026 result
   (arXiv 2610.42100) warns against stacking resets on LayerNorm. Not built.
10. **Temperature schedules and trajectory-entropy constraints** (AES 2601.19624, DSAC-E 2511.11592). They change the
    temperature protocol CLAUDE.md fixes (seven fixed values and two learned targets per agent): owner decision, not
    built.
11. **Decoupled critic entropy** (arXiv 2509.09838). Already in SACConfig (critic_entropy) and on the val curve.
12. **Lagrangian stabilisers** (PID, augmented, predictive). xi never left 0 in L1; no effect possible on this instance.
    Not built.

Decision: build 1 and 2 as SACConfig options, off by default and bit-identical when off, and bake each off on dev
under the rule below. Both agents always take the same values of these options.

## Comparators (item D), each with its configuration source, written before any is built

- mechanism-level SAC (exists, actor="class"), Hybrid SAC's chain-rule split (exists, entropy="hybrid" with
  hybrid_within_ratio r = alpha_within / alpha_class, which at fixed temperatures is the two-temperature form).
  No published configuration for either (registry draft, section 4): both run at OC-SAC's settings.
- **state-entropy SAC** after arXiv 2506.07085: SAC (action entropy, its own alpha) plus a state-entropy reward
  beta * log(1 + d_k(s')), d_k the distance from the next state's occupancy features (the visible occupancy and pending
  blocks of the observation) to its k-th nearest neighbour in the sampled batch: the k-NN particle estimator of state
  entropy the paper's practical algorithm uses on "selected features". The paper's beta values and k were not seen as
  numbers (inbox/2026-12-05-mechanism-entropy-robustness-preempts.md); k = 3 and log(1 + d) follow the common particle
  form; this configuration is this project's and is said so.
- **Double DQN and Munchausen DQN**: one DQN module with the target as a switch. Optimisation block from RL Baselines3
  Zoo hyperparams/dqn.yml, the "Tuned" Acrobot-v1 / LunarLander-v3 block (identical values; registry draft 2.3): lr
  6.3e-4, batch 128, buffer 50000, learning_starts 0, target_update_interval 250, train_freq 4, gradient_steps -1 (one
  gradient step per decision collected, taken every 4), exploration_fraction 0.12, exploration_final_eps 0.1, Huber loss
  and max_grad_norm 10 (Stable-Baselines3 DQN defaults). Munchausen terms tau 0.03, alpha 0.9, l0 -1 (the Munchausen RL
  paper's values, also MVI(q)'s Gym table, registry draft 2.11). Deviations, stated: gamma is the project's 0.97 per
  quarter for every agent (a property of the task, not of the learner); the Q-network is the project's pairwise scorer at
  width 128, the SAC critic's architecture, in place of a [256, 256] MLP, so the agents differ only in the algorithm and
  every agent sees drugs through the same embeddings; reward scale 10 as for every agent.
- **PPO with an entropy bonus**: RL Baselines3 Zoo hyperparams/ppo.yml CartPole-v1 block (registry draft 2.1), the block
  sized closest to this budget (1e5 steps): n_envs 8, n_steps 32, batch_size 256, n_epochs 20, gae_lambda 0.8, learning
  rate linear from 1e-3, clip range linear from 0.2; vf_coef 0.5, max_grad_norm 0.5, advantage normalisation on
  (Stable-Baselines3 defaults). Deviations, stated: ent_coef 0.01 (CleanRL ppo.py default) in place of the block's 0.0,
  since the comparator is defined by its entropy bonus and ent_coef is the parity-swept hyperparameter; gamma 0.97 as for
  every agent; actor is the project's pairwise policy head and the value network the project's state encoder with a
  linear head, default PyTorch initialisation (not orthogonal), so the networks match the SAC agents'.
- uniform-over-mechanisms (exists, experiments/reference_policies.py), evaluated in every comparator launch.

## Shared options implemented (item C)

- `n_step` (int, default 1) in SACConfig: the reward critics' target sums up to n soft rewards read from the replay,
  r_0 + sum_{k<m} gamma^k (alpha H(s_k) + r_k) + gamma^m (1 - done) V_soft(s_m), with the intermediate entropy bonuses
  under the current policy and the agent's critic_entropy weight; m stops at an episode end or at the newest transition.
  _Replay.sample draws the same indices whatever the horizon, so adding and sampling are unchanged. The reserve critic
  keeps its one-step target (xi is 0 on this instance). Not combinable with the state-entropy reward.
- `critic_norm` (str, default "none"; "layer"): Linear -> LayerNorm -> ReLU in every hidden layer of q1, q2, their
  targets and the reserve critic (ocmdp/components/pairwise.py gains `layer_norm`); the actor is unchanged.
- `state_entropy` (float, default 0) and `state_entropy_k` (int, default 3): the state-entropy comparator's reward
  (ocmdp/objectives/state_entropy.py, occupancy_feature_index in oc_sac.py).
- All four are in LATER_FIELDS, so a default checkpoint is written byte for byte as before. Tests:
  tests/test_shared_machinery.py (25 passed): config checks; default checkpoint carries none of the fields; successors
  stop at a done and at the newest transition, follow a wrapped buffer, and the draw is horizon-independent; the n-step
  target equals the soft return written out by hand and a one-step prefix equals the one-step target; n-step and
  state-entropy training keep the initial weights and change the learned ones; LayerNorm placement, unchanged Linear
  initialisation, critics only, checkpoint round trip; k-NN distance values; occupancy features equal the visible and
  pending blocks for delays 0-2 under both conditions.

## Bake-off E1, rule fixed before either launch (19:2x)

Question: does n-step (E1a, n_step=3) or critic LayerNorm (E1b, critic_norm=layer) strengthen both agents?
- Off arm: L1, runs/oc_sac_vs_sac/train_20261205_155023_44580.json (12k decisions, (8,5,4,2,1), c-given, noise 0, dev
  seeds 0-9, oc-sac fixed 0.03, sac fixed 0.1, 10 dev evaluation episodes). The default path is bit-identical to the
  code L1 ran (the earlier session's bit-identity check; rerun by this session before launch). On arms: the same agents,
  seeds, length and episodes with the option added to --set, output runs/oc_sac_improvement/, through
  experiments/train_comparators.py rather than train_agent.py (changed 19:20, before any launch: the load average on this
  machine is 40-70 on 10 cores, and train_comparators.py skips the counterfactual critic check and the planner baselines
  other than the replanner, which the E1 measures do not use; a run's training and evaluation are the same under either
  driver, checked on the earlier session's tie check, whose five oc-sac runs at 0.1 have the same final weight hashes and
  per-seed failure rates as L2's):
    E1a: .venv/bin/python experiments/train_comparators.py --tier dev --condition c-given --class-sizes 8 5 4 2 1
         --sigmas 0.0 --seeds 0 1 2 3 4 5 6 7 8 9 --quarters 12000 --episodes 10 --workers 4 --reference oc-sac
         --comparator sac --set temperature=fixed alpha=0.03 n_step=3 --set-comparator sac:alpha=0.1
         --out runs/oc_sac_improvement
    E1b: the same with critic_norm=layer in place of n_step=3.
- Validity: the on report's platform_fingerprint must equal L1's; for E1a each agent's initial weight hash must equal
  L1's seed by seed (E1b adds LayerNorm parameters, so its hash differs by construction; the Linear initialisation is
  equal by test). If the fingerprint differs, the comparison is not read and the off arm is rerun first.
- Measures, per agent separately, paired by seed against the same agent in L1:
  final: d_F = expected failure rate (report field expected_failure_rate, mean over the 10 episodes) on minus off;
  sample efficiency: d_S = mean of learning_curve windows 1-6 (training episodes 1-150, the first 6000 decisions) on
  minus off. Each with its 95% t-interval over the 10 seeds.
- Reading per agent: final "better" if the d_F interval lies below 0, "worse" if above, "neutral" otherwise; sample
  efficiency "faster" if the d_S interval lies below 0, "slower" if above.
- Keep the option only if, for BOTH agents, it is not "worse", not "slower", and is "better" or "faster"; a run that
  diverges with the option on and not off drops it. Otherwise drop. "Keep" means the option is recommended, at the same
  value for both agents, for later dev comparisons; code defaults stay off, and any use in a preregistration is the
  owner's decision.
- Reported beside, descriptive only: IQM of the per-seed differences, probability the option-on run fails less, runs
  learned, and the OC-SAC minus SAC paired difference with the option on beside L1's (+0.0007 [-0.0060, +0.0074], from
  its report), to show whether the option moves the comparison. Four agent-measure pairs per option are read without a
  multiplicity correction: this is a screening on dev, and it says so.

## Comparators implemented (item D)

- ocmdp/agents/quarters.py: the quarterly step (play_quarter) and training reset seeds (training_reset_seed) that the
  other families share with oc_sac.train's inline loop.
- ocmdp/agents/dqn.py: DQN, Double DQN and Munchausen DQN as one agent with the target as a switch (td_target), the
  configuration recorded above; epsilon-greedy in training, greedy in evaluation (so its sampled and most-probable
  evaluations coincide); its own checkpoint format (kind "dqn").
- ocmdp/agents/ppo.py: PPO with an entropy bonus over drugs, n_envs environments stepped together, GAE, clipped
  surrogate, linear schedules; whole rollouts only (46 rollouts, 11 776 decisions at 12k: never more than the others);
  its own checkpoint format (kind "ppo").
- state-sac: SACConfig.state_entropy > 0 with action entropy (above).
- experiments/train_comparators.py: --comparator takes several variants, all trained one after the other per seed in one
  process; --set-comparator VARIANT:KEY=VALUE reaches one comparator; DQN and PPO variants run at their published
  configurations, with only their own prefixed fields changeable; the report adds "families", "agent_config" and each
  run's "decisions_trained".
- Tests: tests/test_comparator_agents.py (the quarterly step equals stepping by hand; each DQN target equals its
  published formula; Munchausen without its bonus tends to DQN as tau falls; DQN training from the seed's initial weights,
  greedy action, checkpoint round trip; GAE written out, no bootstrap across an episode end; PPO runs whole rollouts from
  the shared reset seeds in order, checkpoint round trip; the driver trains several comparators per seed with shared
  initial weights across the SAC family and pairs each with the reference; ill-formed settings refused).

## Comparator table E2, rule fixed before the launch

Command (dev seeds 0-9, 12k decisions, noise 0, (8,5,4,2,1), c-given, 10 dev episodes, output runs/oc_sac_improvement/):
    .venv/bin/python experiments/train_comparators.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 --sigmas 0.0
        --seeds 0 1 2 3 4 5 6 7 8 9 --quarters 12000 --episodes 10 --workers 4 --reference oc-sac
        --comparator mech-sac hybrid-sac state-sac double-dqn m-dqn ppo
        --set temperature=fixed alpha=0.03 --set-comparator state-sac:alpha=0.1 --out runs/oc_sac_improvement
SAC at fixed 0.1 is not retrained (19:20, before launch, for load): its row is L1's, paired by seed, licensed by check (a).
Settings, fixed now: oc-sac fixed 0.03 and sac fixed 0.1 (the val selections, runs/val_selection/selection_48000.txt);
mech-sac and hybrid-sac (r = 0.5, so alpha_class 0.03 and alpha_within 0.015) at OC-SAC's 0.03, having no published
configuration; state-sac at SAC's 0.1 for its action entropy and beta 0.1 for the state-entropy reward, this project's
choice (the paper's values were not read); double-dqn, m-dqn and ppo at their published configurations as recorded above.
Shared machinery at its defaults (n_step 1, no LayerNorm): E1 is read separately.
Output read as a descriptive table only, never a result: per agent the mean expected failure rate with its 95%
t-interval, IQM, runs learned (more than half the replanner's gain over uniform) and diverged runs; per comparator the
paired difference comparator minus OC-SAC with its 95% t-interval, IQM and probability of improvement; uniform,
uniform-over-mechanisms and the replanner beside them. Pre-fixed validity checks: (a) oc-sac must reproduce L1's
per-seed expected failure rates and final weight hashes exactly (same code path, seeds and platform); a mismatch is a
determinism defect and the table, SAC's row from L1 included, is not read until it is explained; (b) mech-sac minus oc-sac is predicted to contain 0 (same objective up to a
log n_class reparametrisation of the class logits, decisions/2026-12-05-oc-sac-vs-sac.md); an interval excluding 0 points
to a bug, not a finding. A gap between OC-SAC and a DQN or PPO agent at its published configuration reflects how that
configuration transfers to this task, not the algorithm at parity: parity tuning (17 configurations per learned
comparator, the programme rule) is val-stage work and is not done here.

## Zaratan cells proposed (item F), readings fixed before any of them runs

Only committed code runs on the cluster. The owner commits first: ocmdp/agents/oc_sac.py, ocmdp/agents/dqn.py,
ocmdp/agents/ppo.py, ocmdp/agents/quarters.py, ocmdp/components/pairwise.py, ocmdp/components/reserve_critic.py,
ocmdp/objectives/state_entropy.py, experiments/train_comparators.py and experiments/reference_policies.py (both
untracked), the working copy of experiments/train_agent.py (other sessions' edits, which train_comparators.py imports
from), and tests/test_shared_machinery.py, tests/test_comparator_agents.py, tests/test_train_comparators.py,
tests/test_entropy_forms.py. Every edit under ocmdp/ changes the code behind
pending/2026-11-30-b1-matched-temperature-draft.yaml's val_commit (VAL_CODE_PATHS), as the earlier session flagged.

Timing basis: Z1-Z5 (24k, two agents per job with the critic check) took 2 h 06 to 2 h 17, about an hour per agent at
24k, so about two hours per SAC-family agent at 48k. A job of train_comparators.py trains every variant of its seed in
one process, so the comparator table at L* is split into three launches, each retraining oc-sac (identical by
determinism, which is itself a check), with a 10 h limit. Common arguments, every launch:
    python experiments/train_comparators.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 --sigmas 0.0 0.2
        --seeds 0 1 ... 39 --quarters 48000 --episodes 10 --workers 82 --reference oc-sac --set temperature=fixed alpha=0.03
        --out runs/train
train_comparators.py has no --platform or --backend flag and writes no launch record: the sbatch log is the record, the
ledger lines are added by hand, and the reports are never pooled with this machine's.
- ZC1a  --comparator sac mech-sac --set-comparator sac:alpha=0.1
- ZC1b  --comparator hybrid-sac state-sac --set-comparator state-sac:alpha=0.1
- ZC1c  --comparator double-dqn m-dqn ppo
Reading of ZC1a-c, fixed now: the E2 table at L* over 40 dev seeds and both noise levels, descriptive only. Checks:
(a) oc-sac in all three launches and sac in ZC1a reproduce Z10's per-seed failure rates and final weight hashes (Z10:
the val selections at 48k on hpc-a, seeds 0-39, both noises); a mismatch is a determinism defect and nothing is read
until it is explained; (b) mech-sac minus oc-sac contains 0 at both noises, or a bug is looked for. Beside the table:
every agent's runs learned, diverged runs, and alpha at evaluation. Nothing in it is a result; parity tuning of the
comparators (17 configurations each) is val-stage work under a preregistration.
- ZC2 (submitted only if E1 keeps an option X, decided by E1's own rule before ZC2 is written to a script):
    python experiments/train_agent.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 --sigmas 0.0 0.2
        --quarters 48000 --episodes 10 --seeds 0 1 ... 39 --workers 82 --platform hpc-a --backend local
        --set temperature=fixed X --set-oc-sac alpha=0.03 --set-sac alpha=0.1 --out runs/train
  Off arm: Z10 (same seeds, length, platform and temperatures). Reading: E1's rule at L*, per agent and noise level,
  with the sample-efficiency measure over the first half of training (learning_curve windows 1-24, the first 24 000
  decisions); X is recommended for the val protocol only if E1's keep condition holds for both agents at noise 0 and
  neither agent is "worse" or "slower" at noise 0.2. Any use in a preregistration is the owner's decision.

- 19:3x session instruction (load about 40 on 10 cores): E1a, E1b and E2 run one at a time with at most 4 workers each,
  and only touched test files run while a launch trains. The commands above now read --workers 4; nothing else changes
  (the worker count does not change any run's arithmetic: one torch thread per job, each seed's agents in one process).
- Reading script written before any launch: experiments/summarise_oc_sac_improvement.py (bakeoff: E1's rule exactly as
  fixed above; table: E2's rows and checks (a) and (b)); each reading is a new txt and json under runs/oc_sac_improvement/
  headed by the SHA-256 of the reports read, never rewritten. tests/test_summarise_oc_sac_improvement.py (5 passed:
  keep when both agents gain, drop when one is neutral and not faster, keep when neutral but faster, drop on a
  divergence, table checks (a) and (b), no overwrite). It was smoke-run on the earlier session's reports (L2 and its tie
  check) into a scratch folder outside the repository, printing only the header and check lines: the tie check's oc-sac
  runs reproduce L2's (check (a) True) and its mech-sac minus oc-sac interval contains 0. That tie check and its reading
  are the earlier session's; no number from it is used here.

## Launches

- Before launch: tests/test_entropy_forms.py, test_oc_sac.py, test_policy_components.py, test_agent_objective.py,
  test_shared_machinery.py, test_train_comparators.py, test_per_agent_overrides.py (bit-identity against c6cd08c included)
  and test_pushforward_entropy.py: 157 passed. One failure on the first attempt was fixed first: the n-step change had
  passed a third argument to _Replay.sample on the default path, which a replay-order test traces; the default call is
  now the published two-argument one.
- 19:45 E1a launched (n_step=3; ledger line 2026-12-06T19:45:45), 4 workers, log in the session scratch folder; report to runs/oc_sac_improvement/.
