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
uniform-over-mechanisms and the replanner beside them (check (b) and the evaluation modes superseded 2026-12-07 00:55,
before launch, see "Adversarial review of the comparators"). Pre-fixed validity checks: (a) oc-sac must reproduce L1's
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

## STOP on the occupancy-form line (session message, about 19:55)

- The DAC (ICML 2021) PRE-EMPTS hit filed 2026-11-29 against an occupancy-mixture entropy is unruled
  (pending/2026-12-06-remediation-tracker.md, R-37), and entropy_of="occupancy" is that construction. Under CLAUDE.md the
  hit stops the work it touches: no launch with entropy_of="occupancy" is run and no cell with it is proposed by this
  session. None was: E1a, E1b, E2 and ZC1a-c all use the default policy form (entropy_of is not set in any of their
  commands). Any finished occupancy-form report (the earlier session's L3) is read only as a logged descriptive with the
  DAC hit named beside it; this session reads none.
- R-26 check, the 2026-11-29 review's normalisation defect of occ-sac (entropy of a normalised pressure profile rewards
  broad-spectrum rows when C is not one-hot), against the current code. Finding: the defect class applies, and not only
  to the occupancy form. Both forms take the entropy in the agent's space through Agent.space_entropy, and the pushforward
  space uses toy.coupling.mechanism_assignment(), the row-normalised C (ocmdp/core/coupling.py). For a non-one-hot row the
  pushforward of a point mass is not a point mass: on C = ((1, 0), (0.5, 0.5), (0, 1)) a policy that always gives the
  middle drug has pushforward entropy 0.6931 = log 2 (checked directly, scratch computation), so the bonus pays for a
  single drug's cross-resistance as if it were diversity of prescribing. It therefore touches entropy="pushforward" and
  entropy="hybrid" under both entropy_of forms, i.e. OC-SAC's own objective, on any non-one-hot C. The similarity form
  does not have it: H_Z of a point mass is -log Z_aa = 0 (same check). Scope: every C this project has trained on is
  one-hot ((8,5,4,2,1) and the other block instances built by train_agent.cross_resistance), and no report under runs/
  was trained with --instance (searched: none), so no logged run is affected. It matters before any measured C (the v3
  patch's matrices, data/instances/) is used with the pushforward space. Not fixed here: the right assignment for a
  measured C (a hard class map, the coarsened map of the v3 arena, or the similarity form) is a design choice the
  OC-SAC claim rests on, so it goes to the owner with the DAC ruling; until then no run of this session uses a
  non-one-hot C.
- R-38 (tracker): experiments/train_comparators.py's docstring cited the unpromoted comparator registry in inbox/; replaced by the construction itself and its published source (Hybrid SAC, arXiv 1912.11077). Docstring only.
- 2026-12-07 00:31 status: E1a (launched 19:45) is still training; no report exists yet. Its four workers had about 52
  CPU-minutes each after 4 h 41 min of wall time (the machine's load average was 30-70 through the evening). E1b and E2
  have not been launched; they follow E1a one at a time at 4 workers, as the session asked. ZC1a-c run on Zaratan
  (jobs 24435384-24435386, from ee8dae0, submitted by the session about 20:45); the session reads them.

## E1a read (2026-12-07 00:4x), under the rule fixed 2026-12-06 19:2x

- Report runs/oc_sac_improvement/comparators_20261206_194943_89964.json (launched 19:45, ledger line
  2026-12-06T19:45:45, finished 00:41); reading runs/oc_sac_improvement/bakeoff_n_step-3_20261207_004128.txt and .json
  (experiments/summarise_oc_sac_improvement.py). Validity: platform fingerprints equal to L1's; initial weights equal to
  L1's seed by seed for both agents; no divergence.
- oc-sac: off 0.1428, on 0.2061; d_final +0.0633 [+0.0498, +0.0768] (IQM +0.0594) -> worse; d_early +0.0510
  [+0.0355, +0.0665] -> slower; probability the n-step run fails less 0.00; runs learned off 10/10, on 0/10.
- sac: off 0.1420, on 0.1969; d_final +0.0549 [+0.0445, +0.0652] (IQM +0.0557) -> worse; d_early +0.0721
  [+0.0532, +0.0910] -> slower; probability 0.00; runs learned off 10/10, on 0/10.
- Pre-fixed rule: worse and slower for both agents -> **n_step=3 is dropped.** Descriptive, beside it: OC-SAC minus SAC
  with n-step +0.0091 [-0.0099, +0.0282] (IQM +0.0022), against L1's +0.0007 [-0.0060, +0.0074]; uniform 0.2508,
  uniform-over-mechanisms 0.2051 and the replanner 0.1263 on the same episodes. A dev diagnostic, not a result.
- Implementation checked after the reading, because a collapse to no run learning could be a bug: a brute-force
  computation of the n-step soft target, walking a replay filled the way train() fills it (small capacity so it wraps,
  episode ends inside the window), agrees with _n_step_target to 7.7e-7 over 64 samples (scratch script outside the
  repository). So the code computes the target as specified. Hypothesis, not tested: the targets are uncorrected and
  the buffer holds the whole run (capacity = total decisions), so the two extra rewards come from drug choices of
  policies up to 11 000 decisions old, and every reward here is the failure of the drug given in that quarter, dense
  and strongly action-dependent, unlike the settings where n = 3 was reported to help. A corrected multi-step target
  (tree-backup or Retrace) or a recency-limited buffer would test it; neither is built in this round.
- 00:42 E1b launched (critic_norm=layer; ledger line 2026-12-07T00:42:24), 4 workers, the command fixed above.

## Adversarial review of the comparators (2026-12-07, about 00:55; reviewer report only, no file edited by it)

Findings verified against the code by this session, and what was done (E2 not yet launched; no ZC1 report exists):
- V1, state-sac is not arXiv 2506.07085's method: its reward log(1 + d_k) over a replay batch of the whole run is RE3's
  off-policy novelty form, nearly linear in d_k on these features (d_k <= 2), with an untuned beta, no decay, and, with
  delay 1, a pending block that is the last action mapped through C. Done: relabelled everywhere (train_comparators.py,
  oc_sac.py, ocmdp/objectives/state_entropy.py) as a replay novelty bonus after that paper's regulariser, not its
  estimator; its control (sac at the same action temperature 0.1) is now paired with it in the reading
  (state-sac minus sac). Not done: an on-policy estimator and a beta sweep; the row is read under its new label only.
  The reviewer's falsifier (bonus magnitude against alpha H, and an evaluation-time state-entropy comparison with sac)
  needs per-update logging or a post-hoc script; not built this round, so the row cannot be read as "state entropy
  regularised" at all.
- V2, evaluation mode: the PPO configuration's library evaluates the most probable action, but the driver's paired
  difference used the sampled policy only. Done: train_comparators.py's summary and the table reading now give every
  agent both modes with intervals and pair both; fixed now, before any E2 or ZC1 row is read: the sampled mode stays
  the primary row for the SAC-family agents (their trained objective is stochastic; this project's protocol), the
  most-probable-drug mode is the primary row for PPO (its library's), and DQN's two modes coincide. The cluster reports
  carry per-run argmax data, so experiments/summarise_oc_sac_improvement.py's table reads them in both modes too.
- V3, one fully diverged variant would stop train_comparators.py before it wrote its report, and a one-seed interval
  was written as zero-width. Done for future launches: a fully diverged variant keeps a row of counts, a pair with no
  seed in common is recorded as n 0, and fewer than two values give no interval (None), with a test. ZC1a-c run the
  committed code (ee8dae0), which still has both defects: if a ZC1 job ends in summarise, its per-seed results are lost
  and only the checkpoints remain.
- W1, the session's tracker (experiments/track_oc_sac.py, not this session's file) attaches "lower"/"higher" verdicts to
  comparator rows that are untuned; routed to the session.
- W2, scales: Munchausen's tau is in reward units (rewards here between -10 and 0, typically -1 to -3) and PPO's
  ent_coef weighs entropy against normalised advantages, so neither shares the SAC agents' alpha grid. Stated in
  dqn.py and ppo.py; any parity grid for them is their own, fixed in a preregistration.
- W3, hybrid-sac is an interpolant (one fixed alpha, fixed r), not Hybrid SAC's two learned temperatures, and under tied
  embeddings r only scales SAC's pull toward large classes. Relabelled in train_comparators.py; its r = 1 end (sac at
  0.03) is in no launch.
- W4, check (b) mislabels a real difference as a bug: from equal weights OC-SAC's initial class masses are proportional
  to n_c exp(l_c) and mech-sac's to exp(l_c), so the two share optima but not training paths, and at 12k-48k a gap can
  be a training-path effect. **Check (b) of E2 and of ZC1a is superseded now** (no E2 or ZC1 outcome exists; disclosed:
  the reviewer quoted the earlier session's five-seed tie check, +0.0041 [-0.0145, +0.0226] at alpha 0.1, which this
  session had otherwise not read): mech-sac minus oc-sac is read by two one-sided tests at margin m = 0.01 (line B's),
  90% t-interval inside (-m, m) -> "equivalent within m", otherwise "not shown equivalent", in both evaluation modes'
  numbers beside it; neither outcome is called a bug. The bug check is the unit tests that the class actor is uniform
  within classes and reaches the same entropy range (tests/test_entropy_forms.py).
- W5, budget transfer: both library blocks were tuned at 1e5 steps; stated in dqn.py and ppo.py. W6: means are over
  runs that did not diverge, with the diverged counts beside them (unchanged; stated). P1: dqn.py now says the tuned
  block used the plain max target, the horizon is terminal, and rewards are scaled by 10. P2: the driver's pairing
  statement now says exactly what each family shares.
- The cluster's ZC1 reading follows the same changes: both modes, the superseded check (b), and the state-sac row under
  its new label with sac (ZC1a) as its control.

## Diagnosis plan: why the SAC family under-performs under noise (rules fixed 2026-12-07 about 01:05, before any of it is computed)

Trigger (session, from ZC1c, runs/train/comparators_20261206_205900_94911.json, and the 48k Z reports): at noise 0.2,
(8,5,4,2,1), 48k, 40 dev seeds, OC-SAC at 0.03 fails 0.0911, untuned Double-DQN 0.0773 and Munchausen-DQN 0.0762, the
myopic greedy heuristic 0.0716 and the every-quarter replanner 0.0889 on the same episodes; without noise all learned
agents but PPO are within about 0.001. The noise-regime preregistration (requested 00:5x) is held until this is read,
and when written it carries Double-DQN, Munchausen-DQN and the myopic greedy heuristic as comparators.
Candidate causes named by the session: the critic under stochastic transitions, the entropy bonus, observation scaling
of the noisy resistance block, training length; plus the actor itself (a softmax actor trained on its critic can lag
the critic's own greedy choice, which the reactive agents do not have). Facts that constrain them, from the files:
both families see the same observation through the same pairwise network, so observation scaling alone cannot separate
them; the rewards are expected failure probabilities (expected_reward=True), so the noise is in the transitions only.

Stage 0, existing reports only, no launch (experiments/diagnose_noise_gap.py, written for this; output under
runs/oc_sac_improvement/). Dev seeds 0-39, the same evaluation episodes (10000-10009) and platform fingerprint in all.
- S0a training length: per agent and cell, d_len = (48k rate) minus (24k rate) at noise 0.2, paired by seed: alpha 0
  (Z6 against Z1), both at 0.1 (Z7 against Z2), the val selections (Z10 against Z5). "Degrades with length" if the
  95% t-interval lies above 0, "improves" if below, "no evidence" otherwise; noise 0 printed beside, descriptive.
- S0b entropy: the alpha-0 agent of Z6 (both agents are the same run there) minus Double-DQN of ZC1c at noise 0.2,
  paired by seed. "The gap does not need the entropy bonus" if the 95% interval lies above 0; otherwise the bonus stays
  a candidate. Beside it, descriptive: the same against Munchausen-DQN, and each agent's per-seed mean minus the myopic
  greedy heuristic's mean on the same episodes.
- S0c sampling at evaluation: argmax minus sampled per seed, per agent, at noise 0.2 in Z10 and Z6 (descriptive; the
  session already read OC-SAC's argmax 0.0910 against sampled 0.0911 in ZC1c).
Stage 1, evaluation only, on the cluster's final checkpoints (Z6, Z7, Z10; they stay on the cluster): experiments/
evaluate_critic_greedy.py (to be written and committed by the owner first) rolls out each SAC-family checkpoint three
ways on the report's evaluation episodes: its sampled actor (must reproduce the report's per-episode rates to 1e-9
before anything else is read), its most probable drug, and its critic's greedy drug (argmax of min(q1, q2), one drug per
quarter). Reading per agent and cell at noise 0.2, g = critic-greedy minus sampled actor, paired by seed:
"actor-limited" if g's 95% interval lies below 0 and its mean closes at least half of the agent's gap to Double-DQN
(paired, ZC1c); "critic-limited" if g's interval contains 0 or lies above 0; anything else "partly actor-limited".
Stage 2, training, launched only after stages 0 and 1 are read and reported: one-at-a-time switches applied identically
to both SAC agents, each a SACConfig option off by default, chosen by stage 1's reading and fixed now:
- if actor-limited: (i) actor learning rate x3 (1e-3); (ii) two actor updates per decision.
- if critic-limited: (iii) Huber critic loss (DQN's); (iv) hard target copies every 250 decisions in place of Polyak
  0.01 (DQN's); (v) critic LayerNorm (E1b's option, if E1b keeps it or not, since its reading is at noise 0).
- if length degrades (S0a) whatever stage 1 says: (vi) the same agents read at 24k against 48k is already the
  measurement; no switch, the result is reported as a training-length effect.
Each switch's rule: at noise 0.2, 48k, dev seeds 0-39 on the cluster (or 24k locally with 10 seeds if the 24k gap in
S0 is at least half the 48k gap), per agent d = switch on minus off, paired by seed; "closes the gap" if its 95%
interval lies below 0 and the mean is at least half of the agent's gap to Double-DQN. Noise 0 is run beside it, and
a switch that is "worse" at noise 0 (interval above 0) is not adopted whatever it does under noise.
Observation scaling (running normalisation) is tested only if stages 0-2 leave more than half the gap unexplained.

## Stage 0 read (2026-12-07 01:1x), under the rules above

Output runs/oc_sac_improvement/noise_gap_stage0_20261207_*.txt and .json (experiments/diagnose_noise_gap.py; all seven
reports share the dev seeds 0-39, the evaluation episodes 10000-10009 and the platform fingerprint, checked by the script).
- S0a: at noise 0.2 every SAC agent in every cell fails more at 48k than at 24k, 95% intervals above 0: alpha 0
  +0.00406 [+0.00172, +0.00640]; both at 0.1, oc-sac +0.00342 [+0.00110, +0.00575], sac +0.00453 [+0.00298, +0.00608];
  val selections, oc-sac +0.00339 [+0.00180, +0.00499], sac +0.00453 [+0.00298, +0.00608] -> "degrades with length".
  At noise 0 every one of them improves with length (intervals below 0, -0.00154 to -0.00349).
- S0b: the alpha-0 agent (no entropy term in either the actor or the critic) minus Double-DQN at noise 0.2 is +0.01626
  [+0.01349, +0.01903] -> "the gap does not need the entropy bonus"; minus Munchausen-DQN +0.01727 [+0.01465, +0.01990].
  Against the myopic greedy heuristic's mean on these episodes (0.07164): alpha-0 SAC +0.02188, oc-sac 0.03 +0.01942,
  sac 0.1 +0.02162, Double-DQN +0.00562, Munchausen-DQN +0.00461 (all intervals above 0; the file has them).
- S0c: most probable drug minus sampled is within +/-0.0002 with intervals containing 0 for all three SAC rows, so
  sampling at evaluation is not the cause.
Reading: under noise the SAC family's deficit is in its machinery, not its entropy term or its evaluation mode, and it
grows with training length while every SAC agent still improves with length at noise 0. Next, stage 1 (actor against
its own critic's greedy choice) on the cluster's final checkpoints of Z6, Z7 and Z10. experiments/evaluate_critic_greedy.py
is written and tested (tests/test_evaluate_critic_greedy.py, 2 passed: the rule, and an end-to-end tiny launch at noise
0.2 whose sampled actor is recomputed exactly). It needs the owner's commit before it can run on the cluster.
- 01:2x, session instruction (analyst's audit C-01: the deficit is exact, on common random numbers, and persists at
  alpha 0; Z10's noise-0.2 OC-SAC-over-SAC gap does not survive the crossed seeds-and-episodes interval): from now on
  every rule of this file reads the crossed seeds-and-episodes bootstrap interval (train_agent.two_level_bootstrap_ci95,
  10 000 resamples at seed 0) in place of the t-interval over seeds. Stage 0 was read before this instruction with
  t-intervals; its S0b gap agrees with the analyst's crossed interval. Stage 1's script now reads the crossed interval
  (tests pass). Stage 2's switch list, revised before anything of stage 1 or 2 has run, targets what differs between the
  alpha-0 SAC machinery and Double-DQN (both use the same pairwise network, observation and per-quarter step with the
  constraint filter, so those are held, not switched): (i) actor learning rate x3; (ii) two actor updates per decision;
  (iii) Huber critic loss; (iv) hard target copies every 250 decisions in place of Polyak 0.01; (v) the critic's target
  takes the target critic's value at the online critic's greedy drug (double-Q) in place of the expectation under the
  actor; (vi) one critic in place of the twin minimum; (vii) critic LayerNorm. Which of (i)-(ii) or (iii)-(vii) run is
  decided by stage 1's reading as fixed above; each is read against the default at alpha 0 and at the val selections, noise
  0.2 and noise 0, under the stage-2 rule with crossed intervals. Observation scaling stays last.

## Claim B noise-regime preregistration: draft written, blocked (2026-12-07 01:3x)

pending/2026-12-07-claim-b-noise-regime-draft.yaml (never preregistrations/): hypothesis, primary rule on one quantity
(crossed seeds-and-episodes interval, line B's verdict words, sign-flip test), m = 0.01, 40 test seeds per arm with the
sizing from runs/oc_sac_improvement/power_claim_b_noise_20261207_010346.txt, the instance grid with KL, the CLAUDE.md
candidate set selected on fresh val seeds 110-119 at noise 0.2, the equal-class control at matched temperatures with
the reading that would falsify the class-size explanation, Double-DQN, Munchausen-DQN, the greedy heuristic and the
replanner beside the primary with a licensing rule, the closest prior work with what a pass adds and a fail establishes,
and the open items. Its own prediction, from the files: "equivalent within m" or "inconclusive" at the tuned optimum,
since both agents' best noise-0.2 val candidate is fixed 0.1, where the dev difference is below what 40 seeds detect.
It is blocked by the noise-gap diagnosis and is not freezable (no scorer, no seed block). An arena on the design was
judged not useful before the diagnosis is read (the design's largest open question is the agents' machinery, which
stage 1 answers with a measurement); an adversarial review of the revised draft comes after stage 1.

## Second ranking of shared improvements (2026-12-07 01:4x; session request: both agents' sample efficiency at small budgets)

Facts it rests on: E1a (uncorrected n = 3 targets) collapsed both agents (no run learned); the n-step code is correct
(brute-force check), so the bias of uncorrected multi-step targets over a whole-run buffer is the leading hypothesis; at
noise 0.2 the SAC machinery, even at alpha 0, trails Double-DQN by 0.016 and degrades with training length (stage 0);
the tuned OC-SAC (fixed 0.03) learns more slowly early than SAC (fixed 0.1), which at matched alpha largely disappears
(L2's curves), so part of it is a temperature effect no shared machinery may remove without touching the protocol.
1. Whatever the noise-gap diagnosis adopts (stage 2: Huber loss, hard target copies, double-Q target, single critic,
   actor steps). Expected gain: the largest available (0.016 at noise 0.2), with unknown effect at noise 0, which each
   switch is also read at. Cost: low (options, off by default; prepared, applied after the operator ships stage 1).
2. A corrected multi-step target: tree-backup (cuts the trace by the current policy's probability of the recorded
   drug; needs nothing stored) before Retrace (needs the behaviour probability stored at collection). Expected gain:
   the propagation benefit n-step promised without E1a's bias; with a near-deterministic tuned policy the trace is cut
   quickly, so the gain may be small at the tuned temperatures. Cost: moderate (the intermediate policies are already
   computed by _n_step_target).
3. A recency-limited replay (the most recent 10 000 decisions) with and without n = 3: cheap, and also the direct test of
   E1a's hypothesis; read on noise 0 and 0.2, since a shorter memory may also bear on stage 0's length degradation.
4. Critic LayerNorm: E1b, running.
5. Replay ratio 2 with LayerNorm: only if 4 is kept (compute x2).
6. A temperature warm start (begin at a higher fixed alpha and decay to the tuned one): it would address the tuned
   OC-SAC's early lag, but it changes the temperature protocol, so it is the owner's decision, not a shared option.
Each built item gets an E1-style rule (crossed intervals, both agents, noise 0 and 0.2) written before its launch.

## Pre-outcome rule changes (2026-12-07 01:3x; session relaying the analyst's critique C-02 to C-09)

No stage-1 or stage-2 outcome, no E1b and no E2 outcome exists at this time.
1. Interval: every "crossed interval" in this file's rules is now the method-of-moments crossed seeds-and-episodes
   interval with Satterthwaite df (experiments/crossed_design.py components()["interval"]), not train_agent's two-level
   bootstrap (the analyst's coverage check, runs/results_critique/coverage_20261207_012219.txt: the bootstrap covered
   0.989 on noise-0.2-like arrays and 0.893 on episode-dominated ones, the moments interval 0.950 and 0.940). Applied in
   experiments/summarise_oc_sac_improvement.py: E1b's d_F (seeds x episodes against L1), E2's paired differences in both
   evaluation modes, the mech-sac equivalence (crossed 90% interval inside (-m, m)), and a new "stage1" reading of
   evaluate_critic_greedy.py's output, which is now the official stage-1 reading (that script itself is not edited until
   the operator confirms it shipped; its own printout uses the bootstrap and is not the reading). d_S (learning curves)
   stays a t-interval over seeds: training episodes are per seed, not crossed. E1a was read before this change under its
   t-interval rule and stays as read. tests/test_summarise_oc_sac_improvement.py: 7 passed (stage-1 reading added).
2. The learned target c = 0.89 is not a regime this line aims at (the session withdrew it: both agents fail 0.161-0.186
   there, SAC learned on fewer than half its runs in six rows, and the class-size explanation predicts "OC-SAC lower" there
   too, so it cannot discriminate). The draft preregistration never targeted it; c in {0.77, 0.89} stays only as the
   protocol's tuning candidates.
3. The Claim B noise draft now sizes evaluation episodes with seeds on the crossed components
   (runs/oc_sac_improvement/power_claim_b_noise_20261207_012553.txt, from experiments/power_claim_b_noise.py extended):
   40 seeds x 40 episodes per arm and on val.
4. Wording: E1a's drop of n_step=3 stands under its rule only. Nothing in this file says multi-step returns do not help;
   a collapse from 10 of 10 to 0 of 10 runs learned reads as an implementation fault until a corrected target
   (tree-backup or Retrace, ranked second above) has been tested, and the brute-force check of the target is evidence
   about the code, not about the method.

## Stage 1 read (2026-12-07 01:4x), under the rule fixed 01:05 with the moments crossed interval

Input runs/oc_sac_improvement/noise_gap_stage1_20261207_013510.json (SHA-256 5bc30771..., cluster job 24437811 from ee8dae0
plus patch ee92025e; all 480 sampled-actor recomputations passed). Reading runs/oc_sac_improvement/stage1_20261207_013612.txt
(experiments/summarise_oc_sac_improvement.py stage1, against ZC1c's Double-DQN). At noise 0.2, g = critic-greedy minus
the sampled actor, gap = sampled actor minus Double-DQN, per seed and episode, 40 seeds x 10 episodes:
- alpha 0 (Z6; both agents are the same run): sampled 0.09352, critic-greedy 0.08443; g -0.00909 [-0.0127, -0.0054],
  gap +0.01626 [+0.0110, +0.0215] -> "actor-limited" (g closes more than half the gap).
- both at 0.1 (Z7): oc-sac g -0.00710 [-0.0094, -0.0048] against gap +0.01441; sac g -0.00760 [-0.0103, -0.0049] against
  gap +0.01600 -> "partly actor-limited" for both (g's interval below 0, closing a little under half).
- val selections (Z10): oc-sac g -0.00645 [-0.0090, -0.0039] against gap +0.01380; sac as at 0.1 -> "partly
  actor-limited" for both.
- At noise 0 every g is within 0.0005 of 0 (readings there are about differences of no practical size; no gap to explain).
Reading: under noise the agents' own critics choose better drugs than their actors do, by 0.0065 to 0.0091, about half
of the gap to Double-DQN; the critics' greedy choices (0.0844 to 0.0857) still trail Double-DQN (0.0773), so the critic
machinery carries the rest. The rule mapped "actor-limited" to switches (i)-(ii) and "critic-limited" to (iii)-(vii) and
named no set for "partly"; decided now, before any stage-2 run: since both halves are measured, stage 2 runs both sets.
- Beside this reading, the analyst's re-reading (critique C-12, runs/results_critique/stage1_crossed_20261207_013625.txt,
  experiments/reanalyse_noise_gap_stage1.py): tested directly (h = critic-greedy minus the midpoint of sampled and
  Double-DQN) the half-gap threshold is undetermined in every noise-0.2 cell, and the critic's greedy drug still trails
  Double-DQN in every noise-0.2 cell (+0.0072 to +0.0084, intervals above 0); at noise 0 there is no gap to close. Only
  4 of the 6 noise-0.2 blocks are distinct (Z7 and Z10 share SAC's runs; Z6's two agents are one run). My classification
  read the half-gap test at the point estimate; the analyst's direct test is the stricter one and is the reading this
  file carries forward: actor and critic each account for about half the gap. Stage 2 therefore tests both families,
  as decided above, with the adoption rule unchanged.

## Stage-2 cells, fixed 2026-12-07 01:5x before any stage-2 run

Code: ocmdp/agents/oc_sac.py with the switches (critic_loss, target_copy_every, critic_target, critics, actor_updates;
actor_lr already a field), every one off by default; tests/test_critic_switches.py; default path re-checked by the
bit-identity test before shipping. Cell (one per switch): the val selections (oc-sac fixed 0.03, sac fixed 0.1), (8,5,4,2,1),
c-given, noise 0 and 0.2, 48 000 decisions, dev seeds 0-19, 10 evaluation episodes, hpc-a:
    python experiments/train_agent.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 --sigmas 0.0 0.2
      --quarters 48000 --episodes 10 --seeds 0 1 ... 19 --workers 40 --platform hpc-a --backend local
      --set temperature=fixed <SWITCH> --set-oc-sac alpha=0.03 --set-sac alpha=0.1 --out runs/train
  S2-i actor_lr=0.001; S2-ii actor_updates=2; S2-iii critic_loss=huber; S2-iv target_copy_every=250;
  S2-v critic_target=double_q; S2-vi critics=single; S2-vii critic_norm=layer.
Off arm: Z10 (runs/train/train_20261206_152843_3251627.json), the same agents, seeds 0-19 of its 40, noise levels,
episodes and platform; Double-DQN from ZC1c for the gap. Reading: experiments/summarise_oc_sac_improvement.py stage2
--off <Z10> --on <S2 report> --dqn <ZC1c> --option <SWITCH>, the rule in its docstring (crossed moments intervals; "closes
the gap" at noise 0.2 for both agents and "not worse" at noise 0 for both, no divergence, or not adopted); fingerprints
must be equal or nothing is read. Changed from the 01:05 plan before any run, for cost: the alpha-0 cell is dropped (the
two agents are one run there and stage 1 already measured its gap; the switches are read on the tuned agents), and 20
seeds replace 40 (at noise 0.2 the paired residual variance, about 3.6e-4 per seed-episode cell in the sizing file,
gives a crossed 95% half-width near 0.003 at 20 x 10, against half-gaps of 0.007 to 0.008).
Count and cost: 7 launches x 20 seeds x 2 agents x 2 noise levels = 560 training runs at 48k. Z1-Z5's jobs (two agents,
one seed and noise level each, 24k, with the critic check) took about 2 h on one core, about 1 h per agent, so about 2 h
per agent and 4 h per job at 48k: 40 jobs per launch, about 160 core-hours a launch, about 1.1 thousand core-hours for
the seven, well within a 10 h limit per job. If adopted switches are found, their combination is a separate cell written before it runs.
- 02:0x, pre-outcome rule changes to stage 2 (the analyst's C-13, relayed by the session; no stage-2 run exists):
  (1) half the gap is read with its interval: h = (on - off) + gap / 2, per seed and episode, i.e. on minus the midpoint
  of off and Double-DQN; "closes the gap" only if h's crossed 95% interval lies below 0, for each agent; (2) winner's
  curse over seven switches: a switch adopted on seeds 0-19 is rerun alone on dev seeds 20-39 with the same command and
  rule (one extra cell, proposed when stage 2 is read) and enters a draft only if adopted there too; (3) noise 0 is
  non-inferiority, not absence of evidence: the upper crossed bound of (on - off) must lie below +0.001 for both agents
  ("non-inferior"), otherwise "not shown non-inferior" bars adoption. Implemented in experiments/
  summarise_oc_sac_improvement.py stage2 (NONINFERIORITY_BOUND = 0.001; adoption also needs no divergence at either
  noise); tests/test_summarise_oc_sac_improvement.py 8 passed.
- 02:1x go sent to the session for stage 2: tests/test_per_agent_overrides.py 33 passed (bit-identity against c6cd08c
  ran) and tests/test_critic_switches.py with the shared-machinery, oc_sac and entropy-form tests 92 passed, on
  ocmdp/agents/oc_sac.py SHA-256 daf07fb310529a81f014fd4757a17b1931980d4307f2791b524d1265b36ea6d2. Nothing under ocmdp/
  or experiments/ is edited until the operator confirms submission.
- 01:59 stage 2 submitted by the operator from clone repo-dev-20261207-ee8dae0-wt-d9ef325f (ee8dae0 plus patch d9ef325f;
  oc_sac.py daf07fb3, summarise 2454da5b, test_critic_switches 68db770c confirmed there), 40 CPUs and a 10 h limit each:
  S2-i 24437937, S2-ii 24437938, S2-iii 24437939, S2-iv 24437940, S2-v 24437941, S2-vi 24437942, S2-vii 24437943. Each
  report is read with the stage2 subcommand under the C-13 rule when the session relays it.

## Tree-backup target and bake-off E1c; E2 not launched (2026-12-07 02:1x, before either runs)

- Built: SACConfig.n_step_correction ("none" default; "tree_backup"), _tree_backup_target in ocmdp/agents/oc_sac.py, the
  recorded drugs of the later transitions added to _Replay.sample's multi-step batch (seq_action). The soft tree-backup
  recursion T_k = w H(s_k) + sum_a pi Qbar(s_k, .) - p_k Qbar(s_k, a_k) + p_k (r_k + gamma T_{k+1}) from the bootstrap at
  the last summed transition, p_k the current policy's probability of the recorded drug. Tests (tests/test_shared_machinery.py,
  3 new, passed): with the policy on the recorded drugs it equals the uncorrected target, with the policy never on them it
  equals the one-step expected target at s_1, and training with it keeps the initial weights and changes the learned ones.
  Default path untouched (the option is off; the bit-identity test reruns before any shipment).
- E2 (the local 12k comparator table) is not launched: ZC1a-c ran the same comparators at 48k on 40 dev seeds at both
  noises on the cluster, the machine's load is 40-50, and the local slot is better spent on E1c. Decided before any of
  E2 ran; its rule above stays unused.
- E1c rule, fixed now: the E1 bake-off for n_step=3 with n_step_correction=tree_backup, the same command, seeds, length,
  episodes and agents as E1a, against L1, read by experiments/summarise_oc_sac_improvement.py bakeoff (crossed d_F), keep
  rule unchanged. Beside it, the question E1a left open, fixed now: "the collapse was the missing correction" if E1c's
  runs learned are at least 8 of 10 for both agents and, per agent, E1c minus E1a in expected failure rate, per seed and
  episode, has a crossed 95% interval below 0; otherwise "not explained by the correction". Launched locally at 4 workers
  after E1b finishes.
- 02:2x S2-iii's first job (24437939) failed at start-up (exit 128 after 8 s, a transient file-copy fault in the node-local clone; nothing trained or written); the identical cell is resubmitted as job 24437956. No outcome is involved, so the cell and its rule are unchanged.

## 2026-12-07 09:3x: E1b read; E1c launched; stage 2 and ZC1 re-read by this session

- E1b (critic_norm=layer), report runs/oc_sac_improvement/comparators_20261207_004258_18713.json (launched 00:42, ledger
  2026-12-07T00:42:24), reading runs/oc_sac_improvement/bakeoff_critic_norm-layer_20261207_093521.txt under its rule with the
  crossed d_F (pre-outcome change of 01:3x): fingerprints equal to L1's. oc-sac: 0.1428 -> 0.1332, d_F -0.0096 [-0.0178,
  -0.0014] better, d_S -0.0821 [-0.0951, -0.0690] faster, learned 10/10; sac: 0.1420 -> 0.1326, d_F -0.0095 [-0.0163,
  -0.0027] better, d_S -0.0414 [-0.0468, -0.0360] faster, learned 10/10; no divergence -> **keep** (better and faster for
  both at 12k, noise 0). OC-SAC minus SAC with it on +0.0006 [-0.0003, +0.0015] against +0.0007 off. At 48k the same
  switch (S2-vii) was non-inferior at noise 0 for both and closed no half-gap at noise 0.2, so its gain is in sample
  efficiency at small budgets, not at L* or under noise; this is the one shared improvement kept. ZC2 (its 48k, 40-seed
  confirmation) is partly answered by S2-vii on seeds 0-19 at both noises; the remaining seeds 20-39 are proposed below.
- E1c (n_step=3 with tree-backup) launched 09:38 (ledger 2026-12-07T09:38:01), 4 workers, under the rule fixed 02:1x.
- Stage 2, re-read from the session's files (runs/oc_sac_improvement/stage2_*_20261207_0934*.txt, my stage2 subcommand
  under the C-13 rule): agreed, no switch adopted. h's crossed interval is above 0 for both agents at noise 0.2 for every
  switch (the smallest h: S2-vii sac +0.0055 [+0.0031, +0.0079]); actor_lr 0.001 and actor_updates 2 make OC-SAC worse at
  noise 0.2 (d +0.0069 [+0.0006, +0.0132]; +0.0060 [+0.0002, +0.0118]) and are not shown non-inferior at noise 0; Huber,
  hard targets, double-Q, the single critic and LayerNorm are each non-inferior at noise 0 for both agents except the
  single critic for OC-SAC. No seeds 20-39 confirmation cell is proposed (nothing adopted).
- ZC1a-c re-read with the moments crossed intervals in both evaluation modes (runs/oc_sac_improvement/table_20261207_093717, _093725 (ZC1a, noise 0 and 0.2), _093732, _093739 (ZC1b), _093745, _093752 (ZC1c), .txt and .json;
  --off Z10 for SAC's row and check (a); the row is labelled "from L1" by the script, here it is Z10's SAC): check (a)
  holds in all three launches at both noises (oc-sac reproduces Z10).
  noise 0: SAC minus OC-SAC -0.0005 [-0.0010, -0.0000]; mech-sac +0.0049 [+0.0000, +0.0099] (IQM +0.0000: a few bad
  mech-sac seeds), equivalence at m: 90% [+0.0009, +0.0090] -> "equivalent within m"; hybrid -0.0003 [-0.0007, +0.0001];
  state-sac -0.0005 [-0.0010, +0.0000] (state-sac minus SAC +0.0001 [-0.0002, +0.0003]); Double-DQN +0.0001 [-0.0006,
  +0.0009]; Munchausen-DQN -0.0009 [-0.0014, -0.0003]; PPO +0.0226 sampled, +0.0190 argmax (its primary mode).
  noise 0.2: SAC +0.0022 [-0.0002, +0.0046]; mech-sac -0.0011 [-0.0035, +0.0013], equivalence 90% [-0.0030, +0.0008] ->
  "equivalent within m"; hybrid +0.0010 [-0.0014, +0.0035]; state-sac +0.0017 [-0.0015, +0.0049] (minus SAC -0.0005
  [-0.0032, +0.0022]); Double-DQN -0.0138 [-0.0185, -0.0091]; Munchausen-DQN -0.0148 [-0.0189, -0.0108]; PPO argmax -0.0105
  [-0.0157, -0.0053] (sampled -0.0026 [-0.0107, +0.0055]). Descriptive, untuned comparators: under noise every value-based
  agent and PPO in its library's evaluation mode fail less than every SAC-family agent.

## ZB diagnosis (2026-12-07 09:4x, from ZB's logged signals; no run) and its re-run, rule first

ZB: runs/train/train_20261207_010502_1806361.json, (4,4,4,4,4), both fixed alpha 0.3, 24k, 40 dev seeds. At noise 0 OC-SAC
learned on 20 of 40 runs, SAC on 40 of 40. Read from the report's per-run fields (scratch computation, figures printed from
the file):
- The 20 OC-SAC runs that learned look like SAC's 40: failure 0.1603 against SAC's 0.1601, critic ranks the best class
  first in 0.76 of states (SAC 0.77), critic choice regret 0.074 (SAC 0.064). The 20 that did not: failure 0.1795, critic
  ranks the best class first in 0.44 of states, critic choice regret 0.55, centred value RMSE 0.63 (learners 0.29), and a
  higher evaluation entropy (action entropy 2.68 against 2.38; within-class entropy log 4 in every run, as the tied
  embeddings force). Their training curve is still falling at 24k (0.203 -> 0.182, SAC on the same seeds 0.203 -> 0.163).
- On every seed the two agents' weights already differ after the first update window, and their entropy paths (OC-SAC's
  plus log 4 against SAC's) part within 2-3 windows. With equal classes the actor gradients of the two objectives are
  identical and their critic targets differ only by SAC's bonus alpha log 4 per later quarter, a state-dependent but
  drug-independent offset of the soft value (the theory note's prediction of a tie assumes exact arithmetic and a critic
  that fits the offset without cost). So the observed split is a training-dynamics difference produced by that offset in
  the critic (value scale, gradient clipping at max_grad_norm, the shared pairwise trunk), not a difference in what the
  two objectives reward. Hypothesis, not tested.
Re-run proposed (cluster, hpc-a, the session submits), rule fixed now:
    ZB0: ZB's command with --set temperature=fixed alpha=0.3 critic_entropy=0 (both agents), noise 0 and 0.2, 24k, dev
    seeds 0-39, 10 episodes.
  With critic_entropy 0 neither critic carries an entropy bonus, so on equal classes the two agents' critic targets
  coincide and their actor gradients coincide: the offset is removed and nothing else changes. Reading: "the offset
  explains ZB" if, at noise 0, OC-SAC's runs learned and SAC's differ by at most 4 of 40 and d = OC-SAC minus SAC has a
  crossed 90% interval inside (-m, m); "not explained by the offset" if OC-SAC still learns on at most 28 of 40 while
  SAC learns on at least 36; anything else "undetermined". Noise 0.2 descriptive. Cost: 80 two-agent jobs at 24k, about
  160 core-hours. No other ZB variant is run.
- 09:5x status for the owner written: pending/2026-12-07-claim-b-status.md (what the dev evidence supports and does not, which preregistration is still worth running, open items).

## ZB0 rule tightened before its outcome (2026-12-07 about 09:55; reviewer finding B3; ZB0 is running, no report exists)

The rule of 09:4x could read "the offset explains ZB" while an effect of ZB's own size remained (an interval of
+0.006 [+0.003, +0.009] passes "inside +/- m"), and "not explained" fired only on a split in runs learned. Replaced, before
any ZB0 output exists, by the analyst's ZA0 rule for the same construction (decisions/2026-12-07-results-critique.md):
with critic_entropy 0 on equal classes the two agents' updates agree to rounding (tests/test_shared_machinery.py, new
test: the critic step is bitwise the same and the actor gradients agree to 1e-6; Adam's sign-like first step lets
rounding separate the runs, so they agree in distribution, not seed by seed). Reading at each noise level: both the 95%
t-interval over seeds and the crossed seeds-and-episodes interval of d = OC-SAC minus SAC contain 0 -> "identity holds";
either excludes 0 -> a defect in the equal-class identity (code), not a finding. Joint reading with ZB at noise 0, fixed
now: ZB excludes 0 (it does: +0.00973 +/- 0.00372, t) and ZB0 contains 0 -> ZB's difference is carried by the critic's
entropy term (the offset), not by the actor's entropy space; ZB0 excludes 0 -> nothing from ZB is read until the defect is
explained. Runs learned per agent are reported beside it with a McNemar test. Sent to the session to replace the line in
decisions/2026-12-07.md.

## Stage 3: exploration coverage, rule and cell fixed 2026-12-07 about 10:00 before any run

Hypothesis (from stage 1 and the ZC1c contrast, not tested): at their tuned temperatures the SAC actors become nearly
deterministic, so under noise the replay holds few quarters of the drugs the policy no longer gives and the critic's
values for them go stale; the value-based agents keep a 10% uniform floor to the end (their exploration_final_eps 0.1).
That would explain both halves of stage 1 (the critic trails Double-DQN, and the actor lags a critic that is itself
learned on narrow data) and the degradation with training length at noise 0.2 (the policy narrows as training goes on),
while at noise 0 the deterministic path needs no coverage.
Switch: SACConfig.explore_epsilon (default 0; ocmdp/agents/oc_sac.py behaviour()): a uniformly random drug in place of the
policy's draw with that probability in each training quarter; the update, the evaluation and the policy are unchanged.
Tests: tests/test_critic_switches.py (2 new: the default is the policy's own choose; at 1 the draw is uniform; training
keeps the initial weights and changes the learned ones); the bit-identity test is rerun before shipping.
Cell S3 (hpc-a, from a patched clone, the session submits): stage 2's command with --set temperature=fixed
explore_epsilon=0.1 (Double-DQN's published final epsilon, not tuned), the val selections, (8,5,4,2,1), noise 0 and 0.2,
48k, dev seeds 0-19, 10 episodes, 40 workers. Reading: experiments/summarise_oc_sac_improvement.py stage2 --off Z10
--on <S3 report> --dqn ZC1c --option explore_epsilon=0.1, the C-13 rule unchanged (h's crossed 95% interval below 0 for
both agents at noise 0.2; the upper crossed bound of on minus off below +0.001 for both at noise 0; no divergence); if
adopted, the same cell on dev seeds 20-39 decides whether it enters a draft. Beside it, descriptive: OC-SAC minus SAC
with the switch on. Cost: 80 runs, about 160 core-hours. If S3 is not adopted, the noise deficit is reported as a
limitation of the SAC family on this task and no further switch is screened on dev seeds 0-39 (the stopping rule the
reviewer asked for, finding B9).

## Status note revised (2026-12-07 about 10:05) after an adversarial review (report only)

pending/2026-12-07-claim-b-status.md rewritten in place (it is this session's uncommitted draft). The review's findings,
each acted on: A1 line B's tuned arm is "entropy against effectively none" and m exceeds the rotation-to-replanner band,
so its "equivalent" is restated as a tight null with the matched arms as the entropy-space reading; A2 the noise-0
fixed-0.3 row is moved out of "supports" and all its cells listed (significant in one of five); A3 B1 is described as it
is (alpha 3, noise 0, neither agent learns, H1 near-guaranteed) and recast as a predictor test if run; B1 the sign is
OC-SAC minus the other agent throughout, and the dev noise-0 cells where OC-SAC fails slightly more are reported; B2 ZB
is reported in full with its pre-fixed prediction, and the critic-entropy confound is applied to every coupled-critic
row in either direction; B3 the ZB0 rule is tightened before its outcome (entry above); B4 the noise-0.2 rows carry
their limits (selection at noise 0, L* at noise 0, 24k beside 48k, SAC degrading faster); B5 c = 0.77 is reported beside
c = 0.89, both non-discriminating; B6 LayerNorm's gains are "not shown equal" and its effect on the contrast unresolved;
B7 the two stage-2 switches that worsened only OC-SAC are reported with the unresolved contrast; B8 the decoupled-critic
rows at alpha 0.3, noise 0 (OC-SAC lower at every length, no critic-entropy confound) are reported; B9 the noise-regime
draft's seen regime, reused episodes and missing stopping rule are stated (stage 3's rule now carries the stopping
rule); C1-C7 PPO in both modes, mechanism-level SAC's limits, the untested "equal treatment cost", interval labels, the
DQN length caveat, stale open items, and the identity's one-shot prior form ("entropy space" and "class-size term" are the
same thing with interchangeable drugs). Numbers derived by arithmetic were replaced by values from files.
- About 10:12, run-auditor pass on the revised status note (report only): no numeric mismatch among the values checked (sections 1a-1e, 2, most of 3-4); fixed: two derived figures replaced by file values (fixed 0 against the selections on val; stage 1's actor and critic shares now given as the logged g and gap ranges), ZB's figures cited from its report's summary fields (P 0.246; noise 0.2 P 0.446), the stage-0 interval method named (t over seeds, experiments/diagnose_noise_gap.py) and the greedy figure cited to the stage-0 file, "reaches 0.9 m" reworded. Not reached by the auditor: the hybrid and state-novelty rows (the session's ZC1b reading) and git or preregistration checks.
- 10:14 S3 go sent: 131 tests passed (bit-identity included) on ocmdp/agents/oc_sac.py SHA-256 3f4af1b5d1e4cb5382b7e27e874511f0442f032fa8fb9f651eb0dca138a5405c; nothing under ocmdp/ or experiments/ is edited until the operator confirms submission.

## Design 1, constrained treatment-cost regime: mean-field pre-training check, rule fixed 2026-12-07 before computing

Owner's priority (session message): a regime where the optimal policy must randomise, so the tuned temperature cannot go
to zero. Mechanism under test: with a per-quarter expected treatment-cost budget that binds, the constrained optimum
mixes classes within a quarter (a deterministic one-drug quarter on an expensive class breaks the budget), so an agent
must keep a stochastic policy at its tuned temperature, and then the space its entropy is measured in sets how it mixes:
with tied drugs, drug-entropy SAC's soft class mix carries the factor n_c (its entropy is class entropy plus
sum_c q_c log n_c), mechanism-entropy OC-SAC's does not.
Check (experiments/check_cost_budget_entropy.py, run from the scratch worktree with the v3 patch applied; output under
runs/cost_budget_check/): the v3 mean field (StewardshipMeanField, within-quarter channel off, threshold 0, importation
off), (8,5,4,2,1), 40 quarters, noise 0, the protocol's starting state. Drug costs, fixed by rule now, equal inside every
class (tied drugs stay exchangeable for both agents), the cheapest drug of every class setting equal_cost_budget's B =
mean over classes of the class cost = 1:
  arm L, larger classes cost more: class cost proportional to class size, normalised to mean 1;
  arm S, smaller classes cost more: class cost proportional to 1 / class size, normalised to mean 1;
  control E, every drug costs 1 (the budget cannot bind; a tie is predicted, as in line B).
For each arm a schedule of per-quarter shares (softmax logits, Adam, 1500 steps, 4 starts: uniform and seeds 0-2) minimises
mean failure - (alpha / 10) mean H_space(p_t) + rho sum_t max(0, cost_t - B)^2 (rho 1e3; alpha in scaled reward per nat,
/10 the reward scale), for space in {mechanism (hard class map), drug} and alpha in {0, 0.01, 0.03, 0.1, 0.3, 1}; reported:
failure, largest per-quarter budget excess, mean mechanism and drug entropy of the shares.
Pre-fixed reading: (i) "the constrained optimum randomises" in an arm if at alpha 0 the mean per-quarter mechanism entropy is
at least 0.1 nats and the budget excess at most 1e-3; (ii) "the class-size tilt has a price under the budget" in an arm if
the drug-space failure minus the mechanism-space failure at matched alpha is at least m/2 = 0.005 at alpha 0.1 or 0.3 with
both excesses at most 1e-3; (iii) control E must give (i) false and |difference| below m/4 at every alpha, or the check
itself is in doubt. Design 1 goes forward to an agent cell only if (i) and (ii) hold in arm L or arm S and (iii) holds;
the arm with the opposite tilt is then the arm where the same reasoning predicts the other sign, and both run.
Limit stated now: the planner mixes freely, so it cannot show whether an agent's tuned (alpha, dual) pair compensates the
tilt; that is the agent cell's question. Sampling one drug per quarter, as the agents do, is not modelled (Claim S's
effect). The agents also have no per-quarter cost constraint yet: if the check passes, a state-wise cost multiplier is a
build item (2605.00667's ALaM or a per-quarter dual), stated before the cell.

## Design 2, the measured instance with the hard class map: option built, check rule fixed 2026-12-07 before computing

- Built (session decision relayed 12:4x): SACConfig.class_map ("" default, the row-normalised C; "n1,n2,..." the class
  sizes of a measured instance in row order, giving a hard drug -> class map, hard_class_map in oc_sac.py). It removes
  the normalisation defect (tests/test_shared_machinery.py, 2 new: a broad-spectrum drug's point mass gets entropy 0 under
  the hard map against log 2 under the row-normalised one; training uses the map and round-trips a checkpoint). The
  similarity form (entropy="similarity") stays the sensitivity analysis. Instance: data/instances/maltas-wood-2019-
  efaecalis-15drug only (class sizes 1,3,1,3,1,1,1,2,1,1; the only instance with measured off-block entries); the three
  B1 structures are not used.
- What this design can and cannot close: with full observation a deterministic optimum still exists on this instance, so
  the tuned temperature is again predicted near its floor and the tuned comparison a tie; the design asks whether the
  matched-temperature consequence of the class-size identity carries over to a measured C with non-exchangeable drugs,
  with the defect removed. It does not close L1 by itself.
- Check (experiments/check_measured_instance_entropy.py, main tree, output under runs/cost_budget_check/): the toy mean field
  on the instance's C, entropy-regularised open-loop schedules per space (mechanism through the hard map, drug) at the
  protocol's alphas, as in design 1's solver without costs. Pre-fixed reading: "the tilt has a price on the measured
  instance" if drug-space failure minus mechanism-space failure is at least m/2 = 0.005 at alpha 0.3 or 1; "tie predicted
  at the tuned optimum" if the difference is below m/4 at alpha 0.01, 0.03 and 0.1. The agent cell is sent only if the
  first holds; its tuned arm is then a predicted tie and its matched arms the test.

## Bake-off E1d, wider networks (hidden_dim 256), rule fixed 2026-12-07 before its launch

The owner allows bigger networks as a shared option only if a bake-off keeps it for both agents. E1d: the E1 bake-off
with --set hidden_dim=256 (every network of both agents twice as wide; 128 is the default), same command, seeds,
length, episodes and agents as E1a-E1c, against L1, read by experiments/summarise_oc_sac_improvement.py bakeoff
(crossed d_F, t-interval d_S), keep rule unchanged. The initial weights differ from L1's by construction (other
shapes). Launched locally at 4 workers after E1c finishes.

## E1c read (2026-12-07 13:0x), under the rule fixed 02:1x

Report runs/oc_sac_improvement/comparators_20261207_094225_77136.json (launched 09:38, ledger 2026-12-07T09:38:01);
readings runs/oc_sac_improvement/bakeoff_n_step-3-tree_backup_20261207_125855.txt (against L1) and
bakeoff_tree_backup-vs-uncorrected_20261207_125906.txt (against E1a). Fingerprints equal; initial weights equal; no divergence.
- Against L1 (the keep rule): oc-sac d_F +0.0039 [-0.0093, +0.0172], d_S -0.0057 [-0.0196, +0.0082], learned 8/10;
  sac d_F -0.0017 [-0.0076, +0.0041], d_S +0.0029 [-0.0018, +0.0076], learned 10/10 -> neutral and neutral for both ->
  **not kept** (tree-backup n = 3 does not strengthen either agent at 12k, noise 0).
- Against E1a (the open question): oc-sac -0.0593 [-0.0765, -0.0422], sac -0.0566 [-0.0646, -0.0486], runs learned 8 and
  10 of 10 -> **"the collapse was the missing correction"**: with the trace cut by the current policy, multi-step targets
  no longer collapse; E1a's drop was the uncorrected target's bias, not an implementation fault and not evidence against
  multi-step returns. OC-SAC minus SAC with tree-backup on: +0.0064 [-0.0107, +0.0235], unresolved.
- 12:59 E1d launched (hidden_dim 256; ledger 2026-12-07T12:59:18), 4 workers, under the rule fixed above.

## Design 2 check read (2026-12-07 13:4x) and its cells

Output runs/cost_budget_check/measured_instance_check_20261207_133438.txt (script SHA-256 5eb4fc8f...). Drug-space minus
mechanism-space failure at matched alpha on maltas-wood-2019 with the hard map: alpha 0.01 +0.00000, 0.03 -0.00024, 0.1
+0.00067, 0.3 +0.00037, 1 +0.00741. Under the rule fixed before computing: "the tilt has a price on the measured instance"
holds (alpha 1, +0.00741 >= 0.005; not at 0.3) and "tie predicted at the tuned optimum" holds (|difference| below m/4 at
0.01-0.1). The price appears only at alpha 1, where the regularised schedules fail 0.171-0.179 against about 0.099 near
the optimum (same file): an entropy-dominated regime, as B1's is. The alpha-0 schedule (0.10207) is worse than the
alpha 0.03-0.1 ones, an optimiser artefact (the unregularised descent stops in a worse deterministic schedule), noted.
Driver change for the cells: experiments/train_comparators.py takes --instance (the instance's class sizes and measured
C, as train_agent.py's) and a "sim-sac" comparator (OC-SAC's entropy in the similarity form over the rows of C); test
added in tests/test_comparator_agents.py.
Cells (cluster, hpc-a, patched clone; the session submits), fixed now:
  common: python experiments/train_comparators.py --tier dev --condition c-given --instance maltas-wood-2019-efaecalis-15drug
          --sigmas 0.0 0.2 --seeds 0 1 ... 19 --quarters 24000 --episodes 10 --workers 40 --reference oc-sac
          --comparator sac sim-sac --out runs/train
  D2-a  --set temperature=fixed alpha=1 class_map=1,3,1,3,1,1,1,2,1,1
  D2-b  --set temperature=fixed alpha=0.1 class_map=1,3,1,3,1,1,1,2,1,1
Reading (crossed moments intervals, d = OC-SAC minus SAC): D2-a "the class-size tilt shows on the measured instance" if
d's 95% interval lies below 0 at noise 0, with runs learned per agent beside it and "entropy-dominated" said if either
agent learned on fewer than half its runs; D2-b "tie as predicted" if d's 90% interval lies inside (-m, m) at noise 0;
noise 0.2 descriptive in both; sim-sac minus OC-SAC descriptive (does the soft similarity form agree with the hard map).
20 seeds (the noise-0 paired SDs at matched temperatures are below 0.003 in the sizing file). Cost: 2 x 20 seeds x 2
noise levels x 3 agents = 240 runs at 24k, about 240 core-hours. Neither cell is a test of OC-SAC's superiority; D2-a is
the identity's predicted consequence on a measured C, D2-b the predicted tie.
- 14:2x design-2 cells sent to the session: 82 tests passed (bit-identity included) on oc_sac.py SHA-256 5118a06bc3ae1239b0603dcc1db1fab03ee17d93c324a67c3d5f13123ae4bf9d and train_comparators.py 57fd7d2e88a08f1532c6e337bdbb708c9de0def8d7621feb7d775d30cf8197c7.

## 2026-12-07 evening: design 1 read, S3 read, E1d read (results that landed while this session was stopped)

- **Design 1 check** (runs/cost_budget_check/cost_budget_check_20261207_144926.txt, script SHA-256 f06cba54..., worktree
  8d78c08 plus the v3 diff 54a1c013...), read under the rule fixed before computing. The session's reading is confirmed:
  (i) the constrained optimum randomises in L (alpha-0 mechanism entropy 1.342 nats, no excess) and S (1.217), and not in
  the control E (0.003), as required; (ii) the tilt's price is at least m/2 in L only (drug minus mechanism +0.00610 at
  alpha 0.3, no excess; +0.00006 at 0.1); in S it is -0.00429 at alpha 0.1 (the opposite sign, below m/2) and +0.00461 at
  0.3; (iii) fails: in the control E the difference is +0.00610 at alpha 1 (above m/4), although it is -0.00016 and
  +0.00014 at 0.1 and 0.3. Under the rule the check is in doubt and **design 1 does not go forward**. Stated for the owner,
  not acted on: rule (iii) was written over every alpha, while the price that fails it at alpha 1 is the class-size
  identity's large-temperature price, which exists without any budget (the same effect as the toy's matched curve);
  restricted to the alphas (ii) reads, the control would have tied. That is an observation after the outcome, so it
  licenses no re-reading; a corrected design would need a new dated rule, fresh cost arms and a fresh check, and would
  still carry the knowledge of this one.
- **S3** (explore_epsilon 0.1; runs/oc_sac_improvement/stage2_explore_epsilon-0.1_20261207_145744.txt, read by the session
  with this file's stage2 reader under C-13): not adopted. At noise 0.2, h is +0.00813 [+0.0044, +0.0119] (oc-sac) and
  +0.00888 [+0.0035, +0.0143] (sac), "no evidence" for d; at noise 0 both non-inferior (oc-sac d -0.00094 [-0.0017,
  -0.0002]). The stopping rule of 10:00 applies: the SAC family's noise deficit is reported as a limitation of the SAC
  family on this task, no further switch is screened on dev seeds 0-39, and design 3 (the noise arm) is not started.
- **E1d** (hidden_dim 256; runs/oc_sac_improvement/comparators_20261207_130246_53084.json, launched 12:59, ledger
  2026-12-07T12:59:18; reading runs/oc_sac_improvement/bakeoff_hidden_dim-256_20261207_172357.txt, written by the session
  with this file's bakeoff reader): fingerprints equal to L1's. oc-sac d_F -0.0081 [-0.0149, -0.0013] better, d_S -0.0165
  [-0.0328, -0.0002] faster; sac d_F -0.0054 [-0.0129, +0.0020] neutral, d_S -0.0113 [-0.0181, -0.0046] faster; no
  divergence -> **kept** under the rule (each agent better or faster, neither worse nor slower). OC-SAC minus SAC with it
  -0.0019 [-0.0052, +0.0013], unresolved. What keeping it implies: it is a dev finding at 12k and noise 0 only, like
  LayerNorm (E1b); the two were not tested together; any tuned comparison run with either changes both agents and needs
  its temperatures selected again on val at the new width (a val-tier decision for the owner, as the session says). The
  cells already specified (D2-a, D2-b) stay at the default width, as submitted.
- ZK1 and ZK3 were read by the analyst under C-27 (runs/results_critique/critic_split_train_20261207_123958_3882700_20261207_145722.txt
  and ..._124003_789114_20261207_145731.txt): the actor-space effect (OC-SAC lower) shows at alpha 0.3 at both noises and
  at alpha 1 under noise 0.2, partly offset by the critic term at noise 0. Not this session's reading; recorded by reference.
- Nothing runs locally (the 17:20 restart killed no job of this session's; E1d had finished at 16:19).
