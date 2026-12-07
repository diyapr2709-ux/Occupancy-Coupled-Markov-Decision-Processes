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
