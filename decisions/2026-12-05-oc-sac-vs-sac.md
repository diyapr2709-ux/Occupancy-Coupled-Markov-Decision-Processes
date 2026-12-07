# Decisions, 2026-12-05: OC-SAC against SAC, dev diagnostics and method strengthening

Scope: dev seeds 0-99 only; every outcome here is a diagnostic, never a result or a claim. Paths edited: ocmdp/agents,
ocmdp/objectives, ocmdp/components, experiments, tests, tools. Nothing under runs/, preregistrations/, ocmdp/envs,
ocmdp/eval, ocmdp/core, ocmdp/baselines, ocmdp/theory, seeds.yaml, budget.yaml or .claude is touched.

## Reading of the state of play

- Line B (runs/line_b/score_line_b_20261130_142814.txt): tuned OC-SAC (fixed 0.03) and SAC (fixed 0.1) on (8,5,4,2,1)
  at L* = 48000 are equivalent within m = 0.01; the bias bound for OC-SAC is below m, so the tuned comparison is
  "entropy against effectively none".
- Val matched-temperature curve (runs/val_selection/selection_48000.txt): OC-SAC fails less only from fixed alpha 1
  at noise 0 and from 0.3 at noise 0.2 (coupled critic); at and below 0.1 the intervals contain zero. The learned
  c=0.77 target goes the other way (+0.0081 [+0.0062, +0.0101]) and c=0.89 favours OC-SAC (-0.0051 [-0.0063, -0.0038]).
- Structural reading: with the full Markov observation a deterministic optimal policy exists, so the tuned
  temperature is driven to the floor and both agents converge to the same near-deterministic policy. Mechanism-level
  entropy can only pay through (i) exploration and sample efficiency, (ii) robustness to a perturbed kernel,
  (iii) partial observability of resistance, (iv) an adversarial or uncertain kernel, (v) a temperature that is not
  tuned to zero because a stewardship cost of concentrated pressure is modelled.

## Plan and pre-fixed checks (written before any run)

Output folder for every launch of this session: runs/oc_sac_vs_sac/ (train_agent.py --out), so the diagnostics
stay apart from runs/train. Each launch is one ledger line; seeds are batched inside one command.

Lever (i), sample efficiency. Check fixed before the run: on (8,5,4,2,1), noise 0, dev seeds, both agents at the
val-selected temperatures (oc-sac fixed 0.03, sac fixed 0.1) and at matched temperatures (both 0.03, both 0.1,
both 0.3), the paired difference OC-SAC minus SAC in expected failure rate at 6k, 12k and 24k decisions. OC-SAC
is "predicted to help" at a length only if the 95% t-interval of the paired mean lies below zero at that length;
"no evidence" otherwise. Learning curves (the report's learning_curve field, 25-episode windows) are reported as
descriptives. A 48k point is not run locally (cost); 48k is line B's L*.

Lever (ii), robustness to kernel misspecification. Checkpoints of the (i) runs at 12k and 24k are evaluated, by a
script written under experiments/ (evaluate_checkpoints.py), on perturbed instances: within-class cross-resistance
rows perturbed (each drug's row gets off-mechanism entries drawn uniformly in [0, rho] for rho in {0.1, 0.3}, and
within-class on-mechanism entries scaled by 1 - u, u uniform in [0, spread]), kappa and delta scaled by 1.5 and by
1/1.5, and higher resistance noise (0.2, 0.4). The agents are not retrained. The check: the paired difference
OC-SAC minus SAC on each perturbed instance, 95% t-interval over seeds, same evaluation episodes. "Robustness
regime" is read only where the interval excludes zero on the perturbed instance and contains zero on the training
instance. The observation under a perturbed C stays mapped through the training C (the agent's belief), since the
agent cannot know the perturbation.

Lever (iii), partial observability. The same checkpoints evaluated with an observation wrapper written under
experiments/ (diagnostics only) that (a) adds Gaussian noise of sd s in {0.05, 0.1} to the resistance block of the
observation, (b) delays the resistance block by one quarter. Check as in (ii). A separate training run under the
wrapper is also made at 12k (training on noisy observations is the honest version of (iii)); check as in (i).

Lever (iv), adversarial or uncertain kernel: covered by (ii)'s evaluation on a kernel drawn from a set, since the
agents are trained on one kernel and evaluated on a family. No separate run.

Lever (v), a stewardship cost: a design question. A written proposal, no environment change.

Step 2 (strengthening) bake-offs on dev seeds, pre-fixed check: the paired difference of each candidate OC-SAC
against the identical-code-path SAC at the same temperature, and against the current OC-SAC, 12k decisions, same
seeds; a candidate "helps" only when its 95% interval against the current OC-SAC lies below zero. Candidates:
similarity-form pushforward entropy with the real C rows as embeddings; entropy of the predicted selection
pressure (occupancy pushforward through C); critic_entropy 0 vs 1 (already on the val curve: decoupled critic does
not change the picture, so not rerun here); learned temperature targets in the agent's own space (already on the
val curve: c=0.77 is worse for OC-SAC, c=0.89 better; the target rule itself is examined below).

## Log

- Written before any run finished: experiments/observation_wrappers.py (NoisyResistance, DelayedResistance; evaluation-time
  wrappers over MechanismObservation, diagnostics only, ocmdp/envs untouched), experiments/evaluate_checkpoints.py (final
  checkpoints of dev reports rolled out on a fixed instance family FAMILIES["robustness"], with a self-check that the
  training-instance recomputation equals the report's per-episode numbers to 1e-9 before any perturbed number is read),
  tests/test_evaluate_checkpoints.py (18 tests, pass), tools/launch_dev_diagnostics_slurm.sh (40-seed cells for the owner).
- Code-rule note for the owner: ocmdp/ and experiments/train_agent.py are VAL_CODE_PATHS. Any edit under ocmdp/agents or
  ocmdp/objectives made in this session changes the code state behind pending/2026-11-30-b1-matched-temperature-draft.yaml's
  val_commit; a B1 test launch from the edited code needs its val selection re-established on the new commit (or the
  draft launched from the old commit). Not my decision; flagged here.

## Lever (v): a stewardship cost of concentrated pressure (design proposal, not implemented)

The toy's reward is the mean failure probability of the drugs given; the entropy term is the only thing that ever
asks for spread, and with a deterministic optimum the tuned temperature removes it. Stewardship practice prices
concentration itself: guidelines cap the share of a class (restriction and pre-authorisation), and diversity of
prescribing is tracked as a quality indicator, independent of outcomes. Modelling that gives the entropy space a
task-level reason to exist, and makes the comparison a question about which space the cost is paid in.

Proposal (environment change, owner-applied under ocmdp/envs): a per-quarter cost
    c_t = beta * D(Phi(mu_t)),   D = log M - H(Phi(mu_t) / sum Phi(mu_t))
the pressure's divergence from uniform over mechanisms (zero when selection pressure is spread evenly over the M
mechanisms, log M when it all falls on one), added to the reward as -c_t, beta in scaled-reward units and part of
the instance, not of either agent. A second variant prices concentration over drugs, D_A = log A - H(mu_t); the two
variants are the two "spaces" of the claim, lifted into the task. Predictions fixed before any run: under the
mechanism-space cost, OC-SAC's bonus is aligned with the task and SAC's drug-space bonus is partly wasted on
within-class spread, so at matched temperature OC-SAC should reach a lower failure-plus-cost return; under the
drug-space cost the order reverses; under no cost (the current toy) both tie at the tuned temperature (line B).
Primary metric for a preregistration: the task return including c_t (not the failure rate alone), with the failure
rate and the realised D reported beside it. This would belong in the v3 environment arena, since it is a change to
ocmdp/envs; nothing of it is implemented here.

## Step 2: strengthening candidates implemented (ocmdp/agents/oc_sac.py, tests/test_entropy_forms.py)

- Baseline test suite before the change: 501 passed, 1 failed (tests/test_system.py::test_no_file_carries_a_home_directory_path
  _beyond_the_known_reports, caused by the pre-existing untracked pending/2026-11-30-claim-s-proof-note.md, not a file of
  this session; left for the owner).
- Added to SACConfig, defaults reproducing the old behaviour exactly: `entropy="similarity"` (Leinster-Cobbold H_Z with
  Z = exp(-|psi_a - psi_b|^2 / similarity_bandwidth) over the drug embeddings, i.e. the real rows of C under c-given; equals
  the pushforward form to 1e-6 on exact classes, tested, and lies between the merged and the Shannon entropy when classes
  are only approximate, tested) and `entropy_of="occupancy"` (the bonus is the entropy, in the agent's space, of the
  occupancy the kernel will see once this quarter's prescribing has entered it: projected_occupancy_base(mu, pending,
  lam) + (1 - lam) pi; exactness against OccupancyMeasure tested for delays 0, 1, 2 and every pending count). Both agents
  of a pair share the form; SAC (entropy="action") stays the identical code path with only the assignment differing
  (tested). The similarity kernel is a plain attribute, not a buffer, so state dicts, weight hashes and old checkpoints
  are unchanged (tested: a checkpoint without the new fields loads).
- Why the occupancy form is the candidate worth a bake-off: under the policy form a deterministic optimal policy has zero
  entropy, so any alpha > 0 trades failure for randomisation within a quarter and the tuned alpha sits at the floor
  (line B). Under the occupancy form a deterministic rotation over mechanisms earns the mechanism-space bonus at no cost
  in failure, so the bonus is aligned with the task and a larger alpha need not hurt; SAC's drug-space occupancy bonus
  keeps its alpha * sum_j q_j log n_j pull toward the 8-drug class. Pre-fixed check for the bake-off (dev, 12k,
  (8,5,4,2,1), noise 0, seeds 0-9, both agents at one matched alpha): (a) OC-SAC occupancy form against OC-SAC policy form
  at the same alpha, paired by seed; "helps" only if the 95% t-interval lies below zero; (b) OC-SAC minus SAC under the
  occupancy form, same alphas. Alphas 0.1 and 0.3 (the smallest at which the val curve's policy form shows a cost).
- Bit-identity of the policy form: the launch record of the timing run (runs/oc_sac_vs_sac/launches/
  train_20261205_152444_27843.json, old code) and platform_fields() on the patched code give the same platform fingerprint,
  arithmetic canary included (four short trainings' final weights), so the default path is unchanged bit for bit.
- Not rerun here, already on the val curve (runs/val_selection/selection_48000.txt): critic_entropy 0 against 1 (no row
  changes the picture at or below alpha 0.1) and the learned targets c in {0.77, 0.89} (c=0.77 favours SAC, c=0.89
  OC-SAC, both far from the tuned rows). n-step and twin-critic details: not touched; no mechanism by which they would
  separate the two entropy spaces, since both agents share them.

## Runs

- Timing (runs/oc_sac_vs_sac/train_20261205_152444_27843.json, seed 0, 12k, both at fixed 0.03, --workers 1): oc-sac 496 s,
  sac 366 s of training and evaluation; the launch took about 50 min wall because the platform canary and the baselines
  (the every-quarter replanner's planning) ran serially in the one worker. Plan: 10 seeds per launch with 10 workers,
  about 40 min wall each; 24k is affordable, 48k is not and goes to the Slurm script. Seed 0 at 12k is a descriptive
  single run (both agents at 70-79% of the replanner's gain: at 12k neither has converged, which is the regime lever (i)
  asks about).
- L1 launched: 12k, (8,5,4,2,1), noise 0, seeds 0-9, oc-sac fixed 0.03, sac fixed 0.1 (the val selections).
- Ledger today: the 15:23:31 and 15:23:40 lines are the two timing-run attempts the permission system denied after the
  hook had logged them (no report exists for them); 15:30:15 is the timing run; 15:47:03 is L1 (launch id 155023); the
  15:47:15 and 15:48:55 lines belong to commands that produced no report of mine. 6 of 100 used before the launches below.
- L1 read (runs/oc_sac_vs_sac/train_20261205_155023_44580.json; 12k; oc-sac fixed 0.03, sac fixed 0.1; seeds 0-9; noise 0;
  no pairing defects). Expected failure rate: oc-sac mean 0.1428, 95% half-width 0.0077, IQM 0.1405, learned 10/10;
  sac mean 0.1420, half-width 0.0070, IQM 0.1406, learned 10/10; replanner 0.1263, uniform 0.2508. Paired OC-SAC minus
  SAC: mean +0.0007, 95% t-interval [-0.0060, +0.0074], IQM -0.0004, P(OC-SAC fails less) 0.51, lower on 6 of 10.
  Pre-fixed rule: the interval contains zero -> "no evidence" that mechanism entropy helps sample efficiency at 12k at
  the val-selected temperatures. Descriptive learning curves (mean over seeds, 25-episode windows): sac leads in the
  early windows (window 2: sac 0.2746, oc-sac 0.3333; window 6: 0.1817 against 0.2074) and the two meet by window 12
  (0.1435 against 0.1433); the agent with the larger alpha (sac, 0.1) explores faster, which is a temperature effect,
  not an entropy-space one, and is why L2 holds alpha matched.
- Another session edited experiments/train_agent.py (--instance for measured C matrices) and .gitignore while L1 ran;
  not mine. experiments/evaluate_checkpoints.py reads the report's instance and is unaffected.
- Launched together: the robustness evaluation of L1's final checkpoints (FAMILIES["robustness"], 11 instances, --workers 4)
  and L2 (12k, both agents fixed alpha 0.1, seeds 0-9, --workers 6).

## Comparators adopted by the programme arena (arena/2026-12-05-results-programme-outcome.md, decision section)

- 18:30 implemented in ocmdp/agents/oc_sac.py, defaults unchanged: `actor="class"` (the actor scores one embedding per
  class of tied drugs and is uniform inside the chosen class; with `entropy="pushforward"` this is SAC over a
  mechanism-level action space, the construction of inbox/2026-12-05-comparator-registry-draft.md section 4) and
  `entropy="hybrid"` with `hybrid_within_ratio` r = alpha_within / alpha_class (H(psi#pi) + r (H(pi) - H(psi#pi)); r = 0
  is OC-SAC, r = 1 is SAC, tested to equality at both ends). experiments/reference_policies.py: uniform_over_mechanisms
  (p(a) = 1 / (K n_class(a))). experiments/train_comparators.py: a dev-only driver training a reference and a comparator
  on paired seeds in one process per seed (same initial weights, resets, replay order, evaluation episodes; the
  initial weight hashes are asserted equal in tests/test_train_comparators.py), reporting both agents, the paired
  difference with its 95% t-interval, IQM, P(comparator fails less), runs learned, and the uniform-over-mechanisms null
  beside uniform and the replanner. Tests: tests/test_entropy_forms.py (16 pass), tests/test_train_comparators.py.
- Under c-given with exact classes the drug-level actor already ties the logits of tied drugs, so OC-SAC and
  mechanism-level SAC have the same policy class and the same objective and differ only by a log n_class reparametrisation
  of the class logits. Pre-fixed tie check, written before the run: (8,5,4,2,1), noise 0, dev seeds 0-4, 12k decisions,
  both at fixed alpha 0.1; d = mech-sac minus oc-sac in expected failure rate, paired by seed. Predicted: the 95%
  t-interval contains 0 (a tie). An interval excluding 0 points to a bug in the class actor or in the pairing, not to a
  result; either way the within-class policy entropy of both agents should sit near its maximum sum_c q_c log n_c.
- Repeated for the record: every edit under ocmdp/agents in this session changes the code behind
  pending/2026-11-30-b1-matched-temperature-draft.yaml's val_commit, so B1 as drafted cannot be frozen on the current tree.
- 18:34 experiments/evaluate_checkpoints.py gained the family "mechanism_shock" (five members for (8,5,4,2,1), one per
  mechanism class, that class's kappa doubled as a per-mechanism tuple, everything else at the training instance;
  observation mapped through the training C as the robustness family does); the "robustness" family is unchanged. Test
  added (the member configs differ from the training config in the one kappa entry only). SHA-256 of the file:
  5be45717d287f4861966626074d8bd4a9a655649560021213921152d16ebeb03. The Zaratan 24k checkpoints (jobs 24427505-24427509)
  are evaluated by the session, not here. Robustness framing in this log is empirical only: Theorem 4.1 of
  arXiv 2506.07085 (verified by the reviewer) rules out entropy regularisation as a solution to kernel-robust RL.

# 2026-12-06

- Overnight the two 2026-12-05 18:2x launches finished: L2 (runs/oc_sac_vs_sac/train_20261205_182921_90387.json) and the
  robustness evaluation of L1 (runs/oc_sac_vs_sac/eval/eval_20261205_185159_90342.json). Ledger: 8 dev lines on 12-05;
  the 18:23:19 line is L2 (launch id 182921, written after the platform canary), the 18:29:59 line corresponds to no
  report of mine (the evaluation script is not a launch under the hook's pattern); none yet today before the two below.
- L2 read (12k, both at fixed 0.1, seeds 0-9, noise 0, no pairing defects): oc-sac mean 0.1408, half-width 0.0041,
  IQM 0.1398, learned 10/10; sac mean 0.1420, half-width 0.0070, IQM 0.1406, learned 10/10. Paired OC-SAC minus SAC:
  mean -0.0013, 95% t-interval [-0.0058, +0.0033], IQM -0.0000, P(OC-SAC fails less) 0.51, lower on 4 of 10. Pre-fixed
  rule: interval contains zero -> "no evidence" at matched alpha 0.1 at 12k. Learning curves (mean, 25-episode windows):
  sac still leads early (window 2: 0.2746 against 0.2914), the curves meet by window 7 (0.1734 against 0.1738) and end
  at 0.1435 against 0.1418; the early lead at the same alpha is therefore not a temperature effect alone. Both agents'
  mean evaluation policy entropy inside classes is near its maximum (oc-sac 1.102, sac 1.136 nats), i.e. both are
  uniform within class as the tied embeddings force.
- Robustness evaluation read (L1's final 12k checkpoints, 11 instances, same 10 dev episodes; the training-instance
  recomputation matched the report to 1e-9, no recomputation problems). Paired OC-SAC minus SAC, 95% t-interval over
  10 seeds, learned (share of the perturbed replanner's gain > 0.5) oc-sac/sac:
    training                      +0.0007 [-0.0060, +0.0074]  IQM -0.0004  10/10, 10/10
    cross rho 0.1 spread 0.1 s0   -0.0004 [-0.0054, +0.0046]  IQM -0.0008  10/10, 10/10
    cross rho 0.3 spread 0.3 s0   -0.0040 [-0.0088, +0.0008]  IQM -0.0033   2/10,  0/10
    cross rho 0.3 spread 0.3 s1   -0.0002 [-0.0032, +0.0029]  IQM -0.0012   0/10,  0/10
    rates x1.5                    +0.0003 [-0.0061, +0.0066]  IQM -0.0014  10/10, 10/10
    rates x0.6667                 +0.0007 [-0.0042, +0.0056]  IQM -0.0006  10/10, 10/10
    noise sigma 0.2               +0.0022 [-0.0012, +0.0056]  IQM +0.0034  10/10, 10/10
    noise sigma 0.4               +0.0036 [-0.0045, +0.0118]  IQM +0.0036  10/10, 10/10
    observe noise 0.05            -0.0012 [-0.0091, +0.0066]  IQM -0.0037  10/10, 10/10
    observe noise 0.1             -0.0016 [-0.0065, +0.0034]  IQM -0.0023  10/10, 10/10
    observe delay 1               -0.0001 [-0.0038, +0.0036]  IQM -0.0020  10/10, 10/10
  Pre-fixed rule for (ii) and (iii): a "robustness regime" is read only where the interval excludes zero on the perturbed
  instance. No instance does -> no evidence that mechanism entropy buys robustness to the kernel (ii) or to partial
  observation (iii) for agents trained at the tuned temperatures. Descriptively: under a strongly perturbed C (rho 0.3)
  neither agent learned by the perturbed replanner's standard; under dynamics noise the sign is against OC-SAC; under
  observation noise and delay it is for OC-SAC; all within noise. Empirical only (arXiv 2506.07085, Theorem 4.1).
- Launched together, 15:2x: L3 (12k, both agents at fixed 0.1 with entropy_of=occupancy, seeds 0-9, --workers 6; the
  bake-off's (a) and (b) are read against L2 at the same seeds) and the tie check (experiments/train_comparators.py,
  mech-sac against oc-sac, 12k, fixed 0.1, seeds 0-4, --workers 4), under the rules fixed above.
- 18:35 the two 15:18 launches left no report: L3 (occupancy form) crashed in the evaluation's critic check
  (experiments/train_agent.py _continuation_return called the agent's entropy without the projected occupancy base;
  training itself had run) and the tie check was cut off with the session. Both ledger lines of 15:18:19 stand for
  these failed launches. Fixed: _continuation_return now computes projected_occupancy_base from the counterfactual
  environment's occupancy and passes it (the policy form ignores it, so its numbers are unchanged).
- Full suite after yesterday's edits (run 15:2x-16:4x): 816 passed, 23 skipped, 2 failed. (1) tests/test_claim_a_acc.py
  is another session's new test, not mine. (2) tests/test_per_agent_overrides.py bit-identity against commit c6cd08c
  failed on checkpoint bytes only (weight hashes equal): train() hands every agent the environment's lam, and the
  checkpoint stored it. Fixed: a checkpoint carries occupancy_memory only for entropy_of="occupancy" and the later
  config fields only when they differ from their defaults, so a default-path checkpoint is byte-identical to the
  reference commit's (checked directly: SHA-256 850837cd... from both trees on a tiny training). The bit-identity and
  train-CLI tests are rerunning.
- Relaunched 18:4x: the tie check (mech-sac against oc-sac, 12k, fixed 0.1, seeds 0-4, --workers 4) and L3 (12k, both
  agents fixed 0.1 with entropy_of=occupancy, seeds 0-9, --workers 6). Rules as fixed above; 4 dev ledger lines today.

## Proposed next Zaratan batch (for the session to submit; committed code at HEAD 8d78c08 only, so no entropy_of or comparator cells)

Read first: runs/dev_protocol/matched_dev_20261206_152801.txt (24k, 40 seeds): matched 0.1 no evidence at either noise;
matched 0.3 lower for OC-SAC at noise 0.2 only (-0.0033 +/- 0.0022); matched 1 lower at both (SAC learned 0/40 at
noise 0); val selections higher for OC-SAC at noise 0 (+0.0010 +/- 0.0008), a temperature effect at a length where
neither agent has converged (0.03 against 0.1). Everything seen so far fits one explanation: with exactly
interchangeable drugs and tied networks the two objectives differ by alpha sum_c q_c log n_c, a pull toward the 8-drug
class that costs SAC only when alpha is large (decisions/2026-11-23.md). The batch below is built to refute that
explanation where it makes a sharp prediction, not to find a cell where OC-SAC wins: every cell's prediction is a tie or a
replication of a logged row, written here before any of it runs. Common arguments: --tier dev --condition c-given
--sigmas 0.0 0.2 --quarters 24000 --episodes 10 --seeds 0 ... 39 --workers 82 --platform hpc-a --backend local --out runs/train.

- ZA  --class-sizes 4 4 4 4 4 --set temperature=fixed alpha=1
  Prediction: no difference at either noise (sum_c q_c log n_c = log 4 is constant, so the two objectives differ by a
  constant and the pull vanishes). Reading: the 95% t-interval of d over 40 seeds. If it excludes zero at alpha 1,
  where (8,5,4,2,1) gave -0.0046 +/- 0.0004, the class-size explanation is refuted and the entropy space matters on
  its own; if it contains zero, the explanation stands and OC-SAC's large-alpha advantage is a class-size artefact.
- ZB  --class-sizes 4 4 4 4 4 --set temperature=fixed alpha=0.3
  Same prediction and reading at the alpha where (8,5,4,2,1) was lower under noise 0.2 only.
- ZC  --class-sizes 8 5 4 2 1 --lam 0.9 --set temperature=fixed alpha=0.1
  Longer occupancy memory, the coupling the method is named after. Prediction: no evidence at matched 0.1 (the
  deterministic-optimum argument does not depend on lam). Reading: the interval; an interval excluding zero at 0.1 is
  the first regime where the entropy space would matter at a near-tuned temperature.
- ZD  --class-sizes 8 5 4 2 1 --delay 3 --set temperature=fixed alpha=0.1
  Longer pending-occupancy lag with the Markov observation still carrying it (assert_pending_occupancy). Prediction: no
  evidence. Reading as ZC.
- ZE  --class-sizes 8 5 4 2 1 --set temperature=auto target_fraction=0.89
  Replication at 24k and 40 dev seeds of the val curve's learned c=0.89 row (48k, 10 val seeds: -0.0051 [-0.0063, -0.0038]
  at noise 0). Prediction: lower for OC-SAC at noise 0. Reading: the interval; "replicates" or "does not replicate",
  and both agents' realised temperatures and entropies against their targets (a target outside (H_floor, H_max) or a
  clamp hit is a bug, CLAUDE.md).
Floor and ceiling: as the Z1-Z5 reading used. Nothing in this batch is chosen after an outcome, and no cell is added
or dropped once the readings exist. Cost: five jobs of 82 workers at 24k, the same as Z1-Z5.
- 19:02 after the checkpoint fix, tests/test_per_agent_overrides.py (bit-identity against commit c6cd08c, weights and
  checkpoint bytes) and the train-CLI tests of tests/test_system.py pass (18 passed). The only failures left in the full
  suite are not this session's: tests/test_claim_a_acc.py (another session's new test) and the pre-existing home-path
  test caused by pending/2026-11-30-claim-s-proof-note.md.
- Scope change received 18:4x: a dedicated agent now owns ocmdp/agents/oc_sac.py, ocmdp/objectives/, ocmdp/components/
  and experiments/train_comparators.py. No further edits to those files from this session after the fix above; the
  running L3 and tie check are read and logged, then this session reports.
- 19:10 tie check read. Correction to the 18:35 entry: the 15:18 tie check had not died; it was still running at 18:34 and
  wrote runs/oc_sac_vs_sac/comparators_20261206_151900_43034.json, so the 18:36 relaunch
  (runs/oc_sac_vs_sac/comparators_20261206_183615_63822.json) is a repeat of the same cell. The two reports are identical
  seed by seed, final weight hashes included, which is the pairing the driver promises. Both stand in runs/; the reading
  is one reading. (8,5,4,2,1), noise 0, 12k, both at fixed 0.1, dev seeds 0-4, no diverged runs: oc-sac mean 0.1445
  [0.1377, 0.1513], IQM 0.1441, learned 5/5; mech-sac mean 0.1486 [0.1284, 0.1687], IQM 0.1421, learned 5/5;
  uniform-over-mechanisms 0.2051 [0.2027, 0.2076] against uniform-over-drugs 0.2508 and the replanner 0.1263.
  d = mech-sac minus oc-sac: mean +0.0041, 95% t-interval [-0.0145, +0.0226], IQM +0.0011, P(mech-sac fails less) 0.52,
  lower on 2 of 5. Pre-fixed reading: the interval contains zero -> the predicted tie; no sign of a bug in the class actor
  or the pairing. Both agents sit near the maximum within-class policy entropy (oc-sac 1.129, mech-sac 1.094 nats).
  The spread comes from one seed (seed 4: mech-sac 0.1773 against oc-sac 0.1491) at a length where neither has converged.
  Five seeds is the pre-fixed count; this is a tie check, not a result.
- 20:55 STOP on the occupancy-form line (coordinator): an unruled PRE-EMPTS hit filed 2026-11-29 (DAC, ICML 2021, against
  an occupancy-mixture entropy; pending/2026-12-06-remediation-tracker.md item 3, R-37) bears on entropy_of="occupancy",
  which is that construction. Nothing further is launched with it. L3 (launch id train_20261206_184318_64890, 12k, both
  agents fixed 0.1 with entropy_of=occupancy, seeds 0-9) is still running at 20:55 on a machine shared with other
  sessions' jobs (4 workers at about 45% CPU each, 2 h 10 elapsed); it is left to finish and will write
  runs/oc_sac_vs_sac/train_20261206_184318_64890.json. That file is to be read only as a logged descriptive with the DAC
  hit named beside it, never as a bake-off outcome: (a) its oc-sac row against L2's oc-sac row
  (train_20261205_182921_90387.json, same seeds, same alpha) and (b) its own paired OC-SAC minus SAC row, both
  descriptive. The pre-fixed bake-off rule of 2026-12-05 is withdrawn for this form until the owner rules on the hit.
- Hand-over: a dedicated agent owns ocmdp/agents/oc_sac.py, ocmdp/objectives/, ocmdp/components/ and
  experiments/train_comparators.py from here. State of this session's code at hand-over:
  ocmdp/agents/oc_sac.py: SACConfig gained entropy="similarity" (+ similarity_bandwidth), entropy="hybrid"
  (+ hybrid_within_ratio), entropy_of in {"policy", "occupancy"}, actor in {"drug", "class"}; Agent gained
  occupancy_memory, space_entropy(), entropy(probs, base), class_to_drug and class_embeddings (plain attributes), the
  class-level policy(); projected_occupancy_base(); _Replay stores base and next_base; train() passes the environment's
  lam and the bases; checkpoints store the later fields only when non-default (LATER_FIELDS) and occupancy_memory only
  for the occupancy form, so default-path checkpoints are byte-identical to commit c6cd08c (test passes). Defaults
  reproduce the old behaviour bit for bit (arithmetic canary unchanged; bit-identity test passes).
  experiments/train_agent.py: _continuation_return passes the projected occupancy base to the agent's entropy (one
  edit; another session's --instance edits are theirs). experiments/train_comparators.py: dev-only paired driver with
  COMPARATORS oc-sac, sac, mech-sac, hybrid-sac and the uniform-over-mechanisms null. Tests: tests/test_entropy_forms.py
  (17), tests/test_train_comparators.py (2), tests/test_evaluate_checkpoints.py (19). Failing in the full suite and not
  this session's: tests/test_claim_a_acc.py (another session) and the home-path test (pending/2026-11-30-claim-s-proof-note.md).
- Recommended next preregistration, as a draft only: pending/2026-12-06-equal-classes-null-draft.md (the class-size
  explanation of the large-alpha gap tested where it predicts a tie; contingent on the ZA/ZB dev cells).

# 2026-12-07

- L3 read as a logged descriptive only, with the unruled DAC PRE-EMPTS hit (ICML 2021, occupancy-mixture entropy;
  pending/2026-12-06-remediation-tracker.md R-37) named beside it; the 2026-12-05 bake-off rule stays withdrawn and no
  conclusion is drawn. runs/oc_sac_vs_sac/train_20261206_184318_64890.json: 12k, (8,5,4,2,1), noise 0, seeds 0-9, both
  agents fixed 0.1 with entropy_of=occupancy, no pairing defects, no diverged runs. oc-sac 0.1438 (half-width 0.0057,
  IQM 0.1418, learned 10/10); sac 0.1392 (0.0050, IQM 0.1383, 10/10); replanner 0.1263, uniform 0.2508.
  (a) occupancy-form oc-sac minus policy-form oc-sac (L2, train_20261205_182921_90387.json, same seeds and alpha):
  +0.0030 [+0.0000, +0.0060], IQM +0.0030, lower on 2 of 10; the same contrast for sac: -0.0028 [-0.0073, +0.0017],
  lower on 5 of 10. (b) within L3, OC-SAC minus SAC: +0.0045 [+0.0017, +0.0074], IQM +0.0046, P(OC-SAC fails less) 0.33,
  lower on 2 of 10. Descriptively the occupancy form did not help OC-SAC at 12k and alpha 0.1 and left SAC where it was;
  with two forms and two agents at one length and one alpha this is the kind of comparison that a rule would have had
  to fix beforehand, and the rule is withdrawn, so nothing follows from it. Realised occupancy entropies in mechanism
  space are 1.168 (oc-sac) and 1.130 (sac) nats; both policies stay uniform within class (1.100, 1.102).
- No code edits and no launches today. The ZA-ZE batch is the session's to submit.
