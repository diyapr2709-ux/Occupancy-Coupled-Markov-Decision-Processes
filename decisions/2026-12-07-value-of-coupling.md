# Value of coupling, 2026-12-07

Question: what does modelling the occupancy coupling buy, compared with treating stewardship as an ordinary memoryless
MDP over resistance? Two arms, each with a control cell where the coupling carries no information and a tie is
predicted. Dev tier only; every outcome below is a dev diagnostic, never a result or a claim. Written before any cell
of either arm has run. Nothing below is changed after an outcome; a changed rule means a new dated entry beside it.

Closest existing work (inbox, not promoted, so named here and cited nowhere): the history-dependent DCMDP formulation
(inbox/2026-11-16-prior-art-occupancy-coupled-kernel.md, PRE-EMPTS on the formulation, already logged) and the
memoryless-kernel drug-cycling RL of the rung-1 paper (inbox/2026-11-26-existing-work-comparison.md, row 6). In this
repository the nearest measurement is ocmdp/eval/vv.py's planner under a misspecified lam (effective horizon scaled by
a factor); the memoryless planner below is the extreme case lam_hat = 0 with the delay also dropped, which vv does not
cover. No logged runs/ file answers this question.

## Arm 1: planners (no training)

- Script: experiments/sweep_value_of_coupling.py (named sweep_* so the tier guard sees it and the ledger counts it).
  ocmdp/theory and ocmdp/baselines through imports only.
- Instances: class sizes (2, 2) and (8, 5, 4, 2, 1), condition irrelevant (planners read the simulator, not the
  observation). Every other parameter at line B's values: ToyConfig defaults with train_agent.ENV_KWARGS (expected
  reward, Markov observation, r0_spread 0.04, mu0_spread 0.5); kappa 0.10, delta 0.05, r0 0.05, 40 quarters of 25
  decisions.
- Grid, fixed now, the same for both instances: lam in {0.0, 0.5, 0.8, 0.9} by delay in {0, 1, 3}, noise in {0.0, 0.2}.
  48 cells. Line B's defaults are the (0.8, 1) cell; the control is the (0.0, 0) cell.
- Episodes: 20 dev evaluation episodes, eval_seed(0..19) = 10000..10019, the same in every cell and for every policy
  (the first ten are the episodes every dev training report evaluates on). Start jitter and noise draws do not depend
  on lam or delay, so episodes are common random numbers across cells as well as across policies.
- Policies, all executed and evaluated on the true kernel of the cell:
  - aware replanner: ocmdp.baselines.oracle.FullInformationOracle(env, replan_every=1), the repository's planner on
    the true mean-field model (train_agent.REPLANNER);
  - memoryless replanner: the same class with every setting equal (200 initial and 50 refinement Adam steps, 4 random
    starts, planner seed 0, rotation warm start, class averaging, replanning every quarter), whose model is the
    cell's ToyConfig with lam = 0 and delay = 0 (selection pressure = this quarter's share) and whose planning state is
    the true resistance with nothing pending;
  - references, not comparators: one-step myopic greedy (MyopicGreedy), the tuned rotation (tuned_cycling, true model,
    open loop from the nominal start), and uniform mixing (the normaliser only).
- Metric: expected failure rate per decision over the episode (ocmdp.eval.metrics.expected_failure_rate), line B's.
- Per cell: d_e = memoryless minus aware, paired by episode. Reported: mean, 95% t-interval (n = 20), IQM of d,
  P(aware fails less) over all pairs with ties one half (train_agent.probability_of_improvement), the number of
  episodes where the aware replanner fails less, and the memoryless replanner's share of the aware replanner's gain
  over uniform. Runs learned: not applicable (nothing is trained). Reading: "larger" if the interval lies above 0
  (the memoryless model fails more), "smaller" if it lies below, "no evidence" otherwise. With noise neither planner
  is a bound; the aware replanner is the reference, not an upper bound.
- Control check: at (lam 0, delay 0) the two planners run the same computation (same model, same state, same starts),
  so d_e must be exactly 0 on every episode, for both instances and both noise levels. Any nonzero d there is a bug:
  stop, and read no other cell.
- Growth, per instance and noise level, contrasts paired by episode with 95% t-intervals:
  - along lam, for each delay: adjacent d(0.5) - d(0), d(0.8) - d(0.5), d(0.9) - d(0.8), and end to end d(0.9) - d(0);
  - along delay, for each lam: adjacent d(1) - d(0), d(3) - d(1), and end to end d(3) - d(0).
  A row or column reads "grows" if its end-to-end contrast reads larger and no adjacent contrast reads smaller;
  "shrinks" if end to end reads smaller and no adjacent contrast reads larger; "non-monotone" if at least one adjacent
  contrast reads larger and at least one reads smaller; "no evidence" otherwise. "Grows with lam" holds for an
  instance and noise level only if all three delay rows read grows; "grows with delay" only if all four lam columns do.
- Multiplicity: 48 cell intervals and 96 growth contrasts, each at 95%, unadjusted. A few readings away from "no
  evidence" are expected by chance; this is a diagnostic, and the count of each verdict is reported beside every one.
- Prediction (the hypothesis under test, written before any cell ran): d is exactly 0 at the control; d reads larger
  at every other cell; the gap grows with lam and with delay (every row and column reads grows), for both instances
  and both noise levels.

## Arm 2: learned agents, full OC-MDP observation against the plain-MDP view

- Ablation: experiments/plain_mdp.py, PlainMDPView (beside arm 1's MemorylessReplanner), a labelled comparator and
  not the method. It wraps the method's environment (train_agent.make_env, which asserts the pending occupancy) and
  zeroes the visible occupancy,
  this quarter's counts and the pending occupancy, keeping resistance and the elapsed fraction of the horizon: the
  agent sees a memoryless MDP over resistance and time. Zeroing rather than removing keeps the observation's width,
  so for a seed both views start from the same initial weights; a zero input gets no gradient, so the weights it meets
  never move and the networks compute a function of resistance and time only (checked by a test). The counts block is
  zero at every state the agent acts on in either view (it chooses at the first decision of each quarter), so the
  information removed is the visible and the pending occupancy.
- Driver: experiments/train_mdp_ablation.py, importing train_agent's make_env, variant settings, evaluation and
  statistics and ocmdp.agents.oc_sac.train unchanged. ocmdp/agents/oc_sac.py, ocmdp/objectives/,
  ocmdp/components/ and experiments/train_comparators.py are not edited.
- Instance (8, 5, 4, 2, 1), condition c-given. Cells: (lam 0.8, delay 1) line B's defaults; (lam 0.9, delay 3); the
  control (lam 0, delay 0). At the control the next transition depends on resistance and the current drug only (the
  occupancy block holds last quarter's drug, which the kernel never reads again; nothing is pending), so the plain
  view loses no Markov information.
- Agents: OC-SAC at fixed alpha 0.03 and SAC at fixed alpha 0.1, the val selections on (8, 5, 4, 2, 1) at line B's
  defaults, carried unchanged to the other two cells and to both views. Not re-tuned per cell or per view: the view
  contrast is at each agent's own fixed temperature, a stated limitation.
- 12 000 decisions, dev seeds 0-9, 10 evaluation episodes (10000..10009), at most 4 local workers. Both views of an
  agent and seed train in one process, one after the other: same initial weights (initial parameter hash checked),
  same training reset sequence, same replay sampling stream, same evaluation episodes. A pair that breaks any of
  these is listed as a pairing defect and the launch exits 1.
- References on the same episodes per cell and noise level: uniform, the aware replanner, the memoryless replanner,
  myopic greedy. Runs learned = runs whose failure rate captures more than half the aware replanner's gain over
  uniform, a diverged run counted as not learned (train_agent's rule).
- Launch order, fixed now: V1 = all three cells at noise 0.0; then V2 = all three cells at noise 0.2, locally once V1
  has finished, unless the session moves V2 to the cluster. Neither is dropped or changed after any outcome.
- Per cell, noise level and agent: d_s = plain minus full, per seed (mean over the 10 episodes). Reported: mean, 95%
  t-interval over the seeds both views finished, IQM, P(full fails less) over all pairs, seeds where full fails less,
  each view's runs learned and diverged, and the same d under argmax evaluation as a secondary. Reading "larger",
  "smaller" or "no evidence" as in arm 1. Where one view learned in fewer runs than the other, the reading says so.
- Growth, per agent and noise level: Welch 95% intervals of d(0.9, 3) - d(0.8, 1) and d(0.8, 1) - d(0, 0). Seeds are
  not paired across cells (the observation's width changes with the delay, so do the initial weights).
- Control rule: if the control's interval excludes 0, the ablation changes training in a way that is not the
  coupling's information, and the gaps at the other two cells are not attributed to the coupling.
- Reproduction check, descriptive: the full-view runs at (0.8, 1), noise 0, use the code path, seeds, configuration and
  evaluation episodes of runs/oc_sac_vs_sac/train_20261205_155023_44580.json (val selections, 12k, seeds 0-9, platform
  fingerprint 32b5e578...). If this launch's fingerprint equals it, their final parameter hashes and failure rates
  should match bit for bit; a mismatch at an equal fingerprint is reported to the session, a different fingerprint makes
  the check inapplicable.
- Prediction (the hypothesis under test, written before any cell ran), for each agent and noise level: control "no
  evidence"; line B's defaults "larger"; (0.9, 3) "larger"; both growth contrasts "larger". The prediction holds for an
  agent and noise level only if all five do.

## Launch log

- 01:17 code and tests before any cell ran: experiments/plain_mdp.py (MemorylessMeanField, MemorylessReplanner,
  PlainMDPView), experiments/sweep_value_of_coupling.py, experiments/train_mdp_ablation.py,
  tests/test_value_of_coupling.py (14 passed: the memoryless model's pressure is this quarter's share; its state drops
  the pending quarters; the two planners take identical actions at lam 0, delay 0 with and without noise; every planner
  setting but the model is equal; the view keeps resistance and time and zeroes the rest at delays 0, 1, 3; both views
  start from the same weights and the first-layer columns that read a zeroed input are bit-identical to their initial
  values after training; reading and growth verdicts; Welch formula; both drivers end to end on tiny settings). The
  only outcomes seen are the test fixtures' (class sizes (2, 1), 2 episodes, 240 decisions), none on a cell of either
  arm. Time per replanner episode on this machine under the current load: about 13-16 s.
- 01:18 launch P1 (arm 1, all 48 cells, 20 episodes, 4 workers; about 8 CPU-hours, so 2-3 h):
  .venv/bin/python experiments/sweep_value_of_coupling.py --tier dev --episodes 20 --workers 4
  Arm 2's V1 starts when P1 finishes, keeping this session at 4 workers on the shared machine.
- Ledger: two dev lines at 2026-12-07T01:17:38 and 01:17:44. The first was written by the tier guard for the shell
  command that appended the entry above, because the entry quotes the launch command; it launched nothing. The second
  is P1. The ledger is not edited (runs/); from here launch commands go into this file through the editor only.

## Cluster cells proposed (sent to the session; not launched by this agent)

Arm 2 at the length and seed count of Z6-Z10: the same three cells, both noise levels, 40 dev seeds, 48 000 decisions,
the val selections, rules exactly as written above for the local launch (the interval is over 40 seeds). One job per
noise level with all three cells, so each report carries the between-cell Welch contrasts: 240 view-pair jobs and 3
reference jobs on one node's 122 workers, two rounds. From the logged 48k runs on hpc-a
(runs/train/train_20261206_152843_3251627.json, median 7544 s per run with the critic check, which this driver skips)
a view pair takes about 4 h, so about 8.5-9 h per job: a 10 h limit, about 2 x 122 x 9 = 2.2 kSU in all.

  python experiments/train_mdp_ablation.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 \
      --cells 0.8:1 0.9:3 0:0 --sigmas SIGMA --seeds 0 1 ... 39 --quarters 48000 --episodes 10 --workers 122 \
      --set temperature=fixed --set-oc-sac alpha=0.03 --set-sac alpha=0.1 --out runs/value_of_coupling

with SIGMA 0.0 in one job and 0.2 in the other. Predictions and reading as for V1 and V2. What
the owner must commit first: experiments/plain_mdp.py, experiments/train_mdp_ablation.py,
experiments/sweep_value_of_coupling.py, tests/test_value_of_coupling.py and this file. The existing cluster launcher
(tools/launch_line_b_test.sh) runs train_agent.py only, so the job script calls the driver directly; the report records
git commit, dirty flag and code_diff_sha256 as train_agent.py's do. Arm 1 needs no cluster time.

## Addendum, 01:30, after a design review and before any outcome (runs/value_of_coupling/ empty)

An adversarial-reviewer read the design and code before any output existed. P1 was running and had written nothing.
The rules below add to the readings above and govern the wording where the two differ. They apply to P1, V1, V2 and the
cluster cells. The original readings are still computed and reported. The additions are implemented in
experiments/read_value_of_coupling.py, written and tested before P1 finishes. It reads a finished report and writes an
addendum reading beside it as new files. The four files the session froze for the cluster are not edited.

Arm 1:
- A1. Label. Arm 1 measures the cost of planning on the uncalibrated memoryless model (lam 0, delay 0, the instance's
  own kappa and delta) instead of the aware model, both replanning every quarter. It is not the value of the coupling
  outright. A memoryless model fitted to data would have other rates (owner item (a) below). Part of its growth with
  lam is built in, because the model's timescale error grows as 1/(1 - lam).
- A2. Material size. m = 0.05 times the cell's mean over episodes of (uniform minus aware). A cell is "material" only if
  its 95% interval lies beyond m on one side; otherwise it reads "larger, below material size" (or "smaller, below material size").
  The logged planner restart spreads are at most 3.8% of the gain over uniform (runs/planner/: 5 classes of 4 at the
  default cell; 0 at (8, 5, 4, 2, 1) and (2, 2)). They are not checked at other lam and delay.
- A3. Floor. A cell whose mean (uniform minus aware) is below 0.01 is excluded from every reading, and any row or column
  containing it reads "incomplete". No ceiling applies.
- A4. Share. The memoryless replanner's share of the aware gain is the ratio of means, mean(uniform - memoryless) /
  mean(uniform - aware), with a percentile 95% interval from 10 000 bootstrap resamples of episodes (seed 0).
- A5. Growth. A row or column also reads "non-monotone" when an adjacent contrast reads the opposite of a non-null
  end-to-end contrast. Growth is read on raw d; each cell's aware gain over uniform is printed beside it.
- A6. The primary paired statistic beside the t-interval is the sign count: episodes where the aware replanner fails
  less, and ties. P over all pairs is secondary.
- A7. Noise 0.2. Both planners plan on the noise-free model, so the aware replanner is a reference, not a bound. If a
  cell's greedy-minus-aware interval lies below 0, the cell is flagged "greedy beats aware" and its d is not read as a
  value of the coupling. A "smaller" d anywhere reads as "the memoryless model's plans fail less on the true kernel
  here", never as a cost of modelling the coupling.
- A8. The (0, 0) control is a code check by construction, not a scientific control. It says nothing about A1.

Arm 2:
- B1. Label. Arm 2 measures what observing the visible and pending occupancy is worth to a model-free agent at the full
  view's val-selected temperature. It is never pooled with arm 1 into one sentence.
- B2. Control as equivalence. The margin is m_ctrl = 0.05 times the mean (uniform minus aware replanner) at the control
  cell and noise level, on the same episodes. The control "holds" only if the 90% t-interval of its d lies inside
  (-m_ctrl, m_ctrl) (two one-sided tests at 5%). It "fails" if its 95% interval excludes 0. Otherwise it is
  "inconclusive", and nothing is attributed to the coupling. Power at 10 seeds is not computed; the 40-seed cluster
  cells are the ones that can resolve it.
- B3. The attributable quantity is d(cell) - d(control), with a Welch 95% interval. The cells share reset seeds, replay
  draws and evaluation episodes, so they are not independent, and the direction of that error is unknown. It reads
  "larger", "smaller" or "no evidence", and "material" against that cell's m (5% of its aware gain over uniform).
  The raw d(cell) reading stays beside it.
- B4. Temperature. The plain view is tuned nowhere, and neither view is tuned at the two cells other than (0.8, 1).
  This bias pushes d toward "larger". A "larger" reading is therefore at matched temperature, not at parity.
  "No evidence" and "smaller" readings are not weakened by it.
- B5. Divergence. d is recomputed with every diverged run scored at uniform's mean rate on its cell (intention to
  treat) and reported beside the main d. Where the two readings differ, both are given.
- B6. Learning. Where the two views' runs-learned counts differ, the reading names both counts.
- B7. Noise 0.2 (V2). Under noise the SAC family trails greedy and the untuned value-based agents (decisions/2026-12-07.md,
  ZC1c). V2's readings are reported, but they are not read as a value of the occupancy observation on any cell where
  both views fail more than greedy.
- B8. Two confounds are stated, not removed:
  - Zeroing keeps the first layer's fan-in at full width (16, 21 and 31 inputs at delay 0, 1 and 3 on (8, 5, 4, 2, 1)),
    so the six kept inputs start at a smaller initial scale than in a network built for six, and that scale shrinks
    with delay (owner item (c)).
  - The plain view keeps elapsed time, so time-indexed rotations stay in its policy class.
- B9. pairing_defects checks process, job order, host and initial weights. The reset sequence, replay stream and
  evaluation episodes are equal by construction (same seed and code path) and are not checked per run.
- B10. The arm-2 prediction is reread. For each agent and noise level it holds only if the control holds (B2) and both
  d(0.8, 1) - d(control) and d(0.9, 3) - d(control) read larger. The (0.9, 3) - (0.8, 1) change moves lam and delay
  together and is descriptive.

Owner items (CLAUDE.md: comparators and scope are the owner's; sent to the session, not done):
- (a) A calibrated memoryless replanner. kappa_hat and delta_hat would be fitted per cell by least squares on one-step
  quarterly transitions of true-kernel trajectories, under a fixed exploration policy, on dev episodes disjoint from
  10000-10019.
- (b) A matched-temperature curve for both views.
- (c) A native-width plain agent, with the inputs removed rather than zeroed.
- (d) Sign-off that the plain view is a labelled exception to "assert the pending occupancy".

Code defects found by the review and reported to the session before the cluster ship:
- Both drivers write their JSON only after summarising.
- train_mdp_ablation.py does not refuse entropy_of=occupancy or state_entropy > 0.
- The "fewer runs learned" flag is missing from the text reading; B6 supplies it.

Coordinator's decisions on these items, about 01:40 (decisions/2026-12-07.md):
- (a) Yes: build the calibrated memoryless replanner and make it arm 1's primary memoryless comparator, with the
  uncalibrated replanner reported beside it. Its rule is fixed below, before any of it runs.
- (b) Yes in principle: a matched-temperature curve for both views at alpha {0.03, 0.1, 0.3}, proposed as cluster
  cells after V1 lands, with an estimated cost. Not launched by this agent.
- (c) Yes, as a sensitivity: a native-width plain agent at one cell at the main setting, proposed the same way.
- (d) The plain view is a labelled comparator and an explicit exception to the pending-occupancy assertion. The
  assertion still holds for the method's own observation. This is stated in experiments/plain_mdp.py's docstring.
- The driver defects are patched before anything ships. train_mdp_ablation.py writes <launch>.raw.json (runs and
  references) before summarising, records "not_summarised" with the error for a noise level whose summary fails, and
  refuses --set entropy_of=occupancy and state_entropy > 0. The operator holds the cluster cells until told.

## Addendum 2, about 01:40: the calibrated memoryless replanner, fixed before it exists or runs

- C1. Model. The calibrated memoryless replanner is the memoryless replanner with one change. Its model has lam 0 and
  delay 0, as before, but its per-mechanism rates are kappa_hat and delta_hat, fitted to the cell's true kernel.
  Everything else is the memoryless replanner's: the planner settings, replanning every quarter, and planning from
  the true resistance with nothing pending.
- C2. Fit data. The fit uses 20 dev episodes, eval_seed(50..69) = 10050..10069, which are disjoint from the 20
  evaluation episodes. They run on the cell's true kernel, with its lam, delay and noise. The fixed exploration policy
  draws one mechanism class uniformly at random at each quarter boundary, from the episode's policy stream, and gives
  that class's drugs in equal shares for the whole quarter. That makes 800 quarterly transitions per mechanism.
- C3. Fit. For each mechanism j, ordinary least squares without an intercept regresses r_{q+1,j} - r_{q,j} on two
  regressors: x1 = (d_q C)_j (1 - r_{q,j}) and x2 = -r_{q,j}, where d_q is quarter q's realised share. This is the
  memoryless model's own one-step law.
  - A negative kappa_hat_j is set to 0, and delta_hat_j is refitted alone.
  - The cell's calibration fails if delta_hat_j <= 0 or kappa_hat_j + delta_hat_j > 1. Its calibrated replanner is
    then not run, and the cell is reported without a reading.
  - The fitted rates, R^2 and transition count per mechanism are recorded.
- C4. Check. At (lam 0, delay 0, noise 0) the memoryless law is exact. The fit must therefore recover kappa 0.10 and
  delta 0.05 to within 1e-9 on every mechanism, or the agent stops with a bug. The calibrated replanner's d there
  is predicted to lie within +/- m (A2). At noise 0.2 the control's fit uses noisy data, so its d is reported but is
  not a check.
- C5. Arm 1's primary gap becomes d_cal = calibrated minus aware, paired by episode. It is read under every arm-1 rule
  and addendum A2-A7. The uncalibrated d is reported beside it. The prediction keeps its form: d_cal reads larger
  (and material) at every cell but the control, and it grows with lam and with delay. The honest expectation is
  smaller gaps than the uncalibrated model's. Nothing about that is a criterion.
- C6. Launches.
  - P2 runs the calibrated group only, on P1's 48 cells and P1's 20 evaluation episodes. It is paired with P1's aware
    replanner and references by cell and episode seed.
  - P2b re-evaluates the aware replanner on one cell, (8, 5, 4, 2, 1) at line B's (0.8, 1), noise 0 and 0.2, from
    the code as it stands at P2. Its per-episode values must equal P1's bit for bit. Otherwise P1's aware values are
    not paired with P2, and arm 1's calibrated reading waits for a launch that runs both.
  - Order: P2 and P2b when P1 ends, then V1. This keeps the session at 4 workers.

## Addendum 3, about 01:48: C1, C3 and C4 amended before P2 exists or runs

A unit-test fixture showed that the two-rate law of C3 cannot fit a cell with memory. The fixture was (2, 2), lam 0.9,
delay 3, noise 0, three calibration episodes 10050-10052; it touched no evaluation episode and no gap. There the fit
returns delta_hat < 0 on both mechanisms, so the C3 rule would refuse the calibration exactly where the coupling
matters. The cause is structural. Past prescribing keeps exerting pressure, which the memoryless law has no term for,
and the fit compensates with a negative reversion. A three-term fit on the same fixture returns a background of about
0.05, a response of about 0 and a reversion of about 0.045-0.048. That three-term law is the honest best memoryless
model. So, replacing C1, C3 and C4:

- C1'. Model. The calibrated memoryless replanner plans on AffineMemorylessMeanField (experiments/plain_mdp.py). Per
  mechanism j its law is r_j' = r_j + (background_j + response_j (d C)_j)(1 - r_j) - reversion_j r_j, where d is this
  quarter's share. Everything else is the memoryless replanner's. With background 0, response kappa and reversion
  delta it is the uncalibrated memoryless model; a test checks this to 1e-15.
- C3'. Fit. For each mechanism, least squares on the same 800 transitions as C2.
  - Background and response are held non-negative, as selection pressure is. The fit is the smallest-residual
    least-squares solution among the four ways of leaving those two free or fixing them at zero, keeping only
    solutions whose free coefficients are non-negative.
  - The cell's calibration fails if a reversion is not positive or if background + response + reversion exceeds one.
    Its calibrated replanner is then not run, and the cell is reported without a reading.
  - Background, response, reversion, R^2 and the transition count are recorded per mechanism.
- C4'. Check. At (lam 0, delay 0, noise 0) the fit must recover background 0, response 0.10 and reversion 0.05 to
  within 1e-9, or the agent stops with a bug. A test checks this on three calibration episodes.
- C2, C5 and C6 stand. Under the random-class exploration a delayed system's current share carries little of its
  pressure. A calibrated model's response can therefore come out near 0, and its planner then reduces to choosing on
  current failure probabilities. That is what a memoryless model fitted to this system implies, and the reading says
  so where it happens (fitted response printed per cell).
- B2, made explicit while writing the reading script's tests, before any arm-2 outcome: when the control's 90%
  interval lies inside +/- m_ctrl but its 95% interval excludes 0, the control holds. Its effect is detectable but
  immaterial; it is subtracted by B3 and named in the reading ("nonzero but within the margin").
- experiments/read_value_of_coupling.py implements addenda 1-3 (tests/test_read_value_of_coupling.py, 10 passed, on
  synthetic reports only).
- 01:53 sweep_value_of_coupling.py gains the calibrated group and --groups (P1 runs from the version it started with;
  its git_at_finish records the change). The driver patch for the cluster is done and reported to the session
  (train_mdp_ablation.py: raw report first, not_summarised, refusals; 22 tests passed).
- Launches fixed now, to follow P1 in this order, 4 workers at most:
  - P2: --tier dev --episodes 20 --workers 4 --groups "calibrated memoryless replanner" (all 48 cells, defaults).
  - P2b: --tier dev --episodes 20 --workers 2 --groups "aware replanner" --instances 8,5,4,2,1 --lams 0.8 --delays 1
    --sigmas 0.0 0.2.
  - Both run experiments/sweep_value_of_coupling.py. Then read_value_of_coupling.py --planner P1 P2 P2b, then V1.
- 01:58. At load about 34 on 10 cores, each P1 worker gets about 36% of a core. Projected ends: P1 about 07:00, P2 about
  10:00, a local V1 about 18:00 or later.
- Coordinator's decision: V1 (and V2) go to the cluster in the operator's value-of-coupling batch. They run after the
  smoke passes, from the same patched clone, on 62 CPUs with a 3 h limit: one launch with --sigmas 0.0 0.2, seeds
  0-9, 12k, the val selections.
- V1 is not launched locally; P1 and P2 stay local. Cells, predictions and reading are unchanged (addenda 1-3).
- The driver ships as is. Its unused MEMORYLESS_REPLANNER import is removed only after the operator confirms
  submission, and the test file is rerun then.
- About 05:00 this agent was stopped by the account's spend limit, and resumed at 09:35.
  - Cluster submissions, relayed by the session: VC-s0.0 job 24446393 and VC-s0.2 job 24446394 (48k, 122 CPUs, 10 h),
    and V1 job 24446395 (12k, 62 CPUs, 3 h), all from clone wt-f3e508c9 (patch f3e508c9).
  - The unused import is removed now that the shipped code is fixed. Both test files are being rerun.
  - P1 finished at 03:54 with exit 0, writing runs/value_of_coupling/planner_20261207_011747_38658.json and .txt.
  - P2 and P2b had not been launched: they were to follow P1, and the agent was stopped before P1 ended. They launch
    now with exactly the arguments fixed at 01:53.

## P1 read, 09:40. Arm 1, uncalibrated memoryless replanner only. Dev diagnostic.

The calibrated comparator, which is now primary (C5), waits for P2. This is the beside-it comparison.

Files:
- runs/value_of_coupling/planner_20261207_011747_38658.json (SHA-256 6b29b966...) and .txt: P1's own reading.
- runs/value_of_coupling/addendum_20261207_093609.txt (SHA-256 06908d5c...) and .json: the addendum-rule reading.
- P1 ran 01:17-03:54 from 788de3f with the working tree dirty. git_at_finish records the sweep script's later edit,
  which P1's workers had not loaded.

Checks:
- Control check passed. d is exactly 0 on all 20 episodes at (lam 0, delay 0) for both instances and both noise levels.
- Harness check. At (8, 5, 4, 2, 1), (0.8, 1), noise 0, the aware replanner, greedy and uniform on episodes
  10000-10009 equal runs/oc_sac_vs_sac/train_20261205_155023_44580.json's baselines bit for bit.

Floor and flags:
- A3 floor: the (2, 2) noise-0 control is excluded, because the aware replanner's gain over uniform there (0.0096) is
  below 0.01. The (2, 2) noise-0 delay-0 row and lam-0 column therefore read "incomplete".
- A7 flag at (8, 5, 4, 2, 1), noise 0.2: greedy beats the aware replanner in all 12 cells (greedy minus aware
  -0.0095 to -0.0295). No noise-0.2 cell of that instance is read as a value of the coupling.
- A7 flag at (8, 5, 4, 2, 1), noise 0 [corrected 11:24]: greedy fails less than the aware replanner at the control by
  0.00014 [0.00010, 0.00017]. So at noise 0 the aware replanner is not an exact bound. The margin is about 5% of the
  smallest uncalibrated gap (0.0026). The control's d of 0 still enters the delay-0 row and the lam-0 column growth
  verdicts. A7's text sits under "noise 0.2", but the code applies it at every noise level. At noise 0 it fires only
  here.
- A2 caveat: the logged planner restart spreads (up to 3.8% of the gain) are close to m (5%), and they were not
  checked at lam and delay values other than line B's.

Cells. The uncalibrated memoryless replanner minus the aware replanner, paired by episode, 20 episodes. The control is
shown beside every block. Numbers are from the two files above.

- (2, 2), noise 0 (control d 0, excluded by the floor). All 11 other cells read "larger, material", aware lower on
  20/20 episodes each. d ranges from +0.0068 [+0.0057, +0.0079] at (0, 1) to +0.0310 [+0.0297, +0.0323] at (0.9, 0).
  The memoryless replanner keeps 0.108 [0.0930, 0.1235] to 0.747 [0.7064, 0.7700] of the aware gain over uniform.
- (2, 2), noise 0.2 (control d 0). All 11 cells read "no evidence": every interval contains 0. The intervals also
  contain material gaps in both directions, reaching +0.0208 at (0, 3) against m = 0.0045. No equivalence was tested,
  and none is read.
- (8, 5, 4, 2, 1), noise 0 (control d 0). All 11 other cells read "larger", aware lower on 20/20 episodes each.
  - 7 are material: (0.5, 0), (0.8, 0), (0.8, 1), (0.8, 3), (0.9, 0), (0.9, 1) and (0.9, 3).
  - 4 are below material size: (0, 1), (0, 3), (0.5, 1) and (0.5, 3).
  - d ranges from +0.0026 [+0.0017, +0.0034] at (0, 1) to +0.0305 [+0.0269, +0.0341] at (0.9, 0).
  - The share of the aware gain kept ranges from 0.728 [0.6987, 0.7577] to 0.975 [0.9665, 0.9813].
- (8, 5, 4, 2, 1), noise 0.2 (control d 0). Every cell is flagged "greedy beats aware" and not read. Greedy minus aware
  runs from -0.0295 [-0.0394, -0.0196] at the control to -0.0095 at its largest. Descriptively, 6 cells read larger,
  for example (0.9, 3) at +0.0289 [+0.0153, +0.0425]. No material label is given, because material size is relative
  to the yardstick A7 rejects here.

Growth (A5 verdicts, paired by episode):
- (2, 2), noise 0.
  - Along lam: delay 1 grows, delay 3 grows, delay 0 incomplete.
  - Along delay: lam 0.5 grows; lam 0 incomplete.
  - lam 0.8 shrinks: end to end -0.0013 [-0.0023, -0.0003], smaller than the material size of every cell in the column
    (m 0.0016-0.0032). The aware gain over uniform rises across the column, 0.0322, 0.0443, 0.0646.
  - lam 0.9 shrinks: -0.0053 [-0.0064, -0.0043].
  - On (2, 2) at noise 0 the lam clause fails only because the floor made the delay-0 row incomplete; both computable
    rows grow. A5 asks for each cell's aware gain beside the verdicts; the gains are in the addendum files.
- (2, 2), noise 0.2: every row and column reads no evidence.
- (8, 5, 4, 2, 1), noise 0.
  - Along lam: all three delay rows grow.
  - Along delay: lam 0 grows; lam 0.5 and lam 0.8 non-monotone (delay 0 to 1 smaller, delay 1 to 3 larger); lam 0.9
    no evidence.
- (8, 5, 4, 2, 1), noise 0.2: not read (A7). No growth verdict is given for unread cells.

Descriptive, not a rule outcome: on (2, 2) the uncalibrated memoryless replanner's per-episode failure equals myopic
greedy's bit for bit in 23 of 24 cells. The remaining cell differs by at most 0.000122. On (8, 5, 4, 2, 1) it equals
greedy in none.

Reading against the prediction:
- The arm-1 prediction (larger everywhere but the control, growing with lam and with delay, on both instances and
  both noise levels) does not hold for the uncalibrated comparator.
- What holds: every non-control noise-0 cell reads larger on both instances, and the gap grows with lam at noise 0 on
  (8, 5, 4, 2, 1) in every delay row.
- What fails: it does not grow with delay on either instance at noise 0. On (2, 2) it shrinks with delay at lam 0.8
  and 0.9.
- At noise 0.2 there is no evidence on (2, 2). On (8, 5, 4, 2, 1) the aware replanner is not a valid yardstick (A7).
- Under A1 this is the cost of planning on the uncalibrated memoryless model, not the value of the coupling. The
  calibrated comparison (P2) is the primary reading and is pending.

- 09:47 P2b finished: runs/value_of_coupling/planner_20261207_093558_75492.json (SHA-256 ecb587bc...; 788de3f, dirty,
  code_diff_sha256 07f229c1...). The aware replanner's per-episode values at (8, 5, 4, 2, 1), (0.8, 1), noise 0 and 0.2
  equal P1's bit for bit on all 20 episodes. Under C6 this licenses pairing P2's calibrated replanner with P1's aware
  replanner and references.
- 09:47 P2 launched: the calibrated group, all 48 cells, 20 episodes, 4 workers, the arguments fixed at 01:53.
  - Both test files were rerun after the import removal: 32 passed.
  - Machine load before this agent's launches was about 3.

## P2 read, 11:14: arm 1 with the calibrated memoryless replanner (primary, C5). Dev diagnostic.

Files:
- runs/value_of_coupling/planner_20261207_094716_82578.json (P2: SHA-256 7f4372f7...; 788de3f, dirty, code_diff_sha256
  21b7b05e...; ran 09:47-11:13; no job errors).
- runs/value_of_coupling/addendum_20261207_111341.txt and .json (SHA-256 50f53c18...): read with
  experiments/read_value_of_coupling.py from P1, P2b and P2, earliest first.

Checks:
- [corrected 11:24] P2b (code_diff 07f229c1) reproduced P1's aware values bit for bit.
  - P2 ran from code_diff 21b7b05e, and the tree changed again during P2 (a15fd88c at finish).
  - Identified by file times, every change between P2b's start (09:35:58) and P2's end is off P2's computation path:
    experiments/summarise_oc_sac_improvement.py (09:36), claim_s_certify.py (09:41), per_seed_tails.py (09:42),
    read_equal_class_control.py (10:06), track_oc_sac.py (10:25) and audit_comparator_report.py (11:20), plus
    ocmdp/agents/oc_sac.py at 09:52.
  - oc_sac.py changed after P2's workers had imported it at 09:47. It supplies only gamma for the discounted metric.
  - Every file P2 computes with was last modified before P2b started: plain_mdp.py, sweep_value_of_coupling.py,
    train_agent.py, stats.py, and ocmdp/envs, core, theory, baselines and eval.
  - P2 holds only the calibrated group, so the merge cross-checked nothing from P2 itself. Its "no merge problems"
    could not have failed.
- C4' check passed: the fitted law at both noise-free controls is within 8.3e-17 of background 0, response 0.10 and
  reversion 0.05.
- [corrected 11:24] The calibrated replanner's d at those controls is exactly 0, as an identical computation requires
  given an exact fit. This is a code check (as A8), not a prediction.
- Calibration failed under C3' in two cells, both (8, 5, 4, 2, 1) at noise 0 (mechanism indices 0-based):
  - (0.9, 1): reversion -0.000127 on mechanism 3;
  - (0.9, 3): reversion -0.0015 on mechanism 4.
  Both cells are reported without a reading, and their rows and columns read "incomplete". The three-term fit still
  fails in the two strongest-coupling delayed cells. Both values are knife-edge, and the fit records no standard
  errors.

Cells. Calibrated memoryless minus aware, paired by episode, 20 episodes. The control is shown beside every block:
- (2, 2), noise 0 (control d 0, excluded by the floor). All 11 other cells read "larger, material", aware lower on
  20/20 each. The calibrated d is within 0.0009 of the uncalibrated d in every cell.
- (2, 2), noise 0.2 (control d +0.0014 [-0.0026, +0.0054]; not a check at noise). All 11 other cells read
  "no evidence".
- (8, 5, 4, 2, 1), noise 0 (control d 0). All 9 cells with a calibration read "larger, material", aware lower on 20/20
  each.
  - d ranges from +0.0072 [+0.0066, +0.0078] at (0, 1) to +0.0380 [+0.0367, +0.0394] at (0.8, 1).
  - The share of the aware gain kept ranges from 0.698 [0.6868, 0.7086] at (0.8, 1) to 0.930 [0.9243, 0.9354] at
    (0, 1).
  - [corrected 11:24] By point estimates, the calibrated d is higher than the uncalibrated d in 7 of 9 cells. It is
    lower at (0.5, 0) and (0.9, 0): at (0.9, 0), 0.0211 [0.0189, 0.0232] against 0.0305 [0.0269, 0.0341].
  - Paired calibrated-minus-uncalibrated intervals: not measured.
  - At (0, 1) the calibrated replanner fails more than greedy: d 0.0072 [0.0066, 0.0078] against greedy minus aware
    0.0058 [0.0056, 0.0060].
  - IQM at the extremes: (0, 1) 0.0071 calibrated, 0.0021 uncalibrated; (0.8, 1) 0.0381 calibrated, 0.0160
    uncalibrated.
- (8, 5, 4, 2, 1), noise 0.2 (control d -0.0038 [-0.0101, +0.0025]). Greedy beats aware in every cell, so none is
  read (A7). Descriptively, 10 of the 11 other cells read "smaller": the calibrated memoryless replanner's plans fail
  less than the aware replanner's on the true noisy kernel. No material label is given, because material size is
  relative to the yardstick A7 rejects here.

The fitted laws are descriptive, from the addendum JSON [corrected 11:24].
- In all 32 fitted cells with delay 1 or 3 (both instances, both noise levels), the fitted response to the current
  share is at most 0.0103 on every mechanism, against a true kappa of 0.10.
- This follows from C2's exploration: it draws a class independently each quarter, so the current share is
  uncorrelated with the pending share. A fit under an autocorrelated policy was not run.
- With any delay, then, the calibrated planner plans with almost no action effect on resistance; addendum 3 named this
  case in advance.
- At delay 0 the fit returns responses near (1 - lam) kappa: 0.0486-0.0505 at lam 0.5, 0.0186-0.0209 at lam 0.8 and
  0.0087-0.0107 at lam 0.9, on both noise-0 instances.

Growth (A5), calibrated:
- (2, 2), noise 0.
  - Along lam: delay 1 grows, delay 3 grows, delay 0 incomplete.
  - Along delay: lam 0.5 grows, lam 0.8 no evidence, lam 0.9 shrinks, lam 0 incomplete.
- (2, 2), noise 0.2: every row and column reads no evidence.
- (8, 5, 4, 2, 1), noise 0.
  - Along lam: delay 0 non-monotone; delays 1 and 3 incomplete (failed calibrations).
  - Along delay: lam 0 grows; lam 0.5 and 0.8 non-monotone; lam 0.9 incomplete.
- (8, 5, 4, 2, 1), noise 0.2: not read (A7).

Arm-1 reading against the prediction (C5), rewritten 11:24 after the adversarial review and the coordinator's
decision on critique C-23:
- The prediction does not hold.
- Larger: the calibrated comparator fails more than the aware replanner in all 20 noise-0 coupled cells where
  calibration succeeded. All 20 are material, with the aware replanner lower on 20/20 episodes. There is no reading at
  (0.9, 1) or (0.9, 3) on (8, 5, 4, 2, 1).
- Growth: the growth clause fails for the calibrated comparator. No instance and noise level has every row and column
  reading "grows".
  - (2, 2) at noise 0: along lam, delays 1 and 3 grow and delay 0 is incomplete. Along delay, lam 0.5 grows, lam 0.8
    no evidence, lam 0.9 shrinks, lam 0 incomplete.
  - (8, 5, 4, 2, 1) at noise 0: along lam, delay 0 non-monotone, delays 1 and 3 incomplete. Along delay, lam 0 grows,
    lam 0.5 and 0.8 non-monotone, lam 0.9 incomplete.
  - Neither result shows that the gap does not grow.
  - For the uncalibrated comparator on (8, 5, 4, 2, 1) at noise 0, every delay row grows with lam.
- Uncalibrated comparator at noise 0: it fails more than the aware replanner in all 22 coupled cells, aware lower on
  20/20 episodes each. 18 are material; 4 are below material size, all on (8, 5, 4, 2, 1): (0, 1), (0, 3), (0.5, 1)
  and (0.5, 3).
  - On (2, 2) its failures equal myopic greedy's bit for bit in every coupled noise-0 cell but one, so there the gap
    is the aware replanner's gain over greedy.
- The calibrated comparator is not the strongest memoryless baseline. It plans worse than the uncalibrated one in 7
  of 9 cells (point estimates) and worse than greedy at (0, 1). The "material at every cell" result belongs to it.
- Noise 0.2:
  - On (2, 2) there is no evidence in any cell. The intervals contain material gaps in both directions, and no
    equivalence was tested.
  - On (8, 5, 4, 2, 1), one-step greedy fails less than the aware replanner in all 12 cells. The calibrated memoryless
    replanner's plans fail less than the aware replanner's in 10 of 11 coupled cells.
  - The replanner on the noise-free model is beaten by greedy there, so this arm says nothing at noise 0.2 about the
    value of modelling the coupling.
- Scope, by the coordinator's decision on C-23 (decisions/2026-12-07-results-critique.md):
  - Arm 1's value-of-coupling reading is confined to delay 0. At delay 1 and 3 both memoryless comparators are close
    to one-step greedy (the fitted response is near 0), so no value-of-coupling sentence comes from arm 1's delayed
    cells.
  - Arm 2 (learned agents, plain view) is the only test at delay >= 1, together with the delay-aware planner of
    addendum 4 below.
- At delay 0 and noise 0 (dev only), the labels are:
  - uncalibrated gap: "the cost of planning on the uncalibrated memoryless model" (A1);
  - calibrated gap: "the cost of planning on a memoryless model fitted by one-step least squares under C2's
    exploration".
  - Both read larger at lam 0.5, 0.8 and 0.9 on both instances (the delay-0 row; the lam-0 cell is the control).

Adversarial review of these two readings ran at 11:2x (adversarial-reviewer). Its corrections are applied in place
above, each marked [corrected 11:24]. Its findings that no rule could fail are recorded here: "no merge problems" for
P2, the C4' d check, and the (2, 2) noise-0 growth clause once the floor fired.

## Addendum 4, 11:25: a delay-aware, occupancy-unaware planner, fixed before its code exists or runs

The coordinator approved this comparator after critique C-23. It separates the value of knowing the delay from the
value of knowing lam.

- D1. Models. Each plans with lam = 0 and the cell's true delay, from the true resistance and the true pending
  quarters (it knows what has been prescribed but not yet felt). Both replan every quarter with every other planner
  setting equal, and both are executed on the true kernel.
  - Delay-aware replanner, uncalibrated: ocmdp.baselines.oracle.FullInformationOracle(env, lam=0.0, replan_every=1).
    This is the repository's own misspecified-lam planner, with the instance's kappa and delta.
  - Calibrated delay-aware replanner (primary, as C5): plain_mdp.AffineDelayedMeanField at a least-squares fit.
    - Law: r' - r = (background + response (s_q C))(1 - r) - reversion r, where s_q is the share driving quarter q's
      close under lam 0 and delay D: d_{q-D} for q >= D, and the episode's initial occupancy for q < D.
    - It uses C2's data (episodes 10050-10069, a random class per quarter) and C3''s constraints and failure rule.
    - With background 0, response kappa and reversion delta it equals the uncalibrated model (test, 1e-15).
    - At delay 0 its fit is C3''s fit (test, bit for bit).
- D2. Cells. The 32 cells with delay 1 or 3: both instances, every lam, both noise levels, P1's 20 evaluation
  episodes. At delay 0 the delay-aware planners are the memoryless ones by construction, so those cells are not rerun.
- D3. Gaps, paired by episode, each read under A2-A7 (material size and floor from the cell's aware gain over uniform):
  - d_lam = delay-aware minus aware: the cost of planning without lam when the delay is known.
  - d_delay = memoryless minus delay-aware, within one calibration status: the cost of also dropping the delay.
  - For the uncalibrated pair, d_delay + d_lam = d_unc on every episode by construction.
  - Growth of d_lam is read along lam in each delay row (A5).
- D4. Checks (code checks, as A8; any failure stops the reading):
  - At lam 0 the uncalibrated delay-aware model is the true model, so its d_lam must be exactly 0 on every episode, at
    delays 1 and 3, on both instances and at both noise levels.
  - At lam 0 and noise 0 the calibrated fit must recover background 0, response 0.10 and reversion 0.05 within 1e-9.
- D5. Prediction (the hypothesis under test, written before any of it runs). At noise 0:
  - d_lam (calibrated, primary; uncalibrated beside) reads larger and material at every lam >= 0.5 cell;
  - d_lam grows with lam in both delay rows on both instances;
  - d_delay reads larger at every noise-0 cell.
  At noise 0.2 the A7 rule applies unchanged. This comparator's readings are the only arm-1 readings at delay >= 1
  that may speak to the value of modelling the coupling. Under the labels above they say "knowing lam" and "knowing
  the delay", nothing more.
- D6. Launch P3: experiments/sweep_value_of_coupling.py --tier dev --episodes 20 --workers 4 --delays 1 3 --groups
  "delay-aware replanner" "calibrated delay-aware replanner". It is read with P1, P2b and P2 by
  experiments/read_value_of_coupling.py. P1's aware and reference values reproduce bit for bit (P2b), and the
  computation path is unchanged unless this addendum's code touches it. P2's reading is not rerun.

- 11:30 addendum 4's code, written after the addendum.
  - experiments/plain_mdp.py: AffineDelayedMeanField, DelayAwareReplanner, driving_shares, and fit_law, which
    replaces fit_memoryless_law (its lag-0 case is the old function).
  - The sweep gains the "delay-aware replanner" and "calibrated delay-aware replanner" groups. The reading script
    gains d_lam, d_delay and the D4 checks, and keys calibrations by (cell, group).
  - One-off check: the refactored lag-0 fit reproduces P2's logged fits exactly (every field, three cells).
  - Tests: the delayed affine law at the instance's rates equals MeanFieldModel at lam 0 (1e-15). The lagged fit is
    exact at lam 0, delay 3, noise 0. driving_shares is lagged correctly. The delay-aware replanner keeps the delay
    and the true state. The reading's d_lam, d_delay and D4 checks work on synthetic rates. A CLI run at lam 0,
    delay 1 gives d_lam tied on every episode, and both checks pass.
  - All 36 tests pass across the two files. The full-file run of the CLI tests is repeated below.
- 12:35 resumed after the spend limit (stopped about 11:30). The aware replanner's path is unchanged, but
  plain_mdp.py and the sweep changed after P2b. Mirroring C6, P3b first re-evaluates the aware replanner at
  (8, 5, 4, 2, 1), (0.8, 1), noise 0 and 0.2, 20 episodes. Then P3 runs as fixed in D6. Both run
  experiments/sweep_value_of_coupling.py:
  - P3b: --tier dev --episodes 20 --workers 2 --groups "aware replanner" --instances 8,5,4,2,1 --lams 0.8 --delays 1
    --sigmas 0.0 0.2
  - P3: --tier dev --episodes 20 --workers 4 --delays 1 3 --groups "delay-aware replanner" "calibrated delay-aware
    replanner"

## V1 read, 12:40. Arm 2, 12k decisions, seeds 0-9, 10 episodes. Dev diagnostic.

Read under addendum 1's B rules with experiments/read_value_of_coupling.py.

Files:
- runs/value_of_coupling/ablation_20261207_093554_2835319.json (SHA-256 b7931392...), with .raw.json and .txt. This is
  cluster job 24446395 from ee8dae0 with the working-tree patch (dirty, code_diff fc716341), platform fingerprint
  1ccf4349.
- runs/value_of_coupling/addendum_20261207_123401.txt (SHA-256 c4bcab32...) and .json.

Checks:
- No pairing defects and no job errors. No run diverged, so every diverged-as-uniform reading equals its main reading.
- Reproduction check (pre-stated): inapplicable. The fingerprint is 1ccf4349, not 32b5e578.
- V1's aware replanner equals P1's within 2.1e-17 per episode across platforms; it is bit-identical at both controls.

Margins: m_ctrl = 0.0036 at noise 0 and 0.0062 at noise 0.2 (5% of the aware gain over uniform at the control).

Noise 0.

OC-SAC (fixed alpha 0.03):
- Control holds: d +0.0009 [-0.0002, +0.0020]; 90% interval [+0.0000, +0.0018], inside +/-0.0036. Both views learned
  10 of 10.
- (0.8, 1): full 0.1427, plain 0.1799. d +0.0372 [+0.0157, +0.0588], larger and material, IQM +0.0351. Full lower
  on 9 of 10 seeds; P(full fails less) 0.94. d minus control +0.0363 [+0.0148, +0.0579], larger and material.
  Runs learned differ: full 10 of 10, plain 6 of 10.
- (0.9, 3): full 0.1486, plain 0.1763. d +0.0277 [+0.0142, +0.0412], larger and material, IQM +0.0295. Full lower on
  9 of 10; P 0.92. d minus control +0.0268 [+0.0133, +0.0403], larger and material. Runs learned differ: full 9 of
  10, plain 5 of 10.

SAC (fixed alpha 0.1):
- Control holds: d +0.0002 [-0.0002, +0.0005]; 90% interval [-0.0001, +0.0005].
- (0.8, 1): full 0.1404, plain 0.1709. d +0.0306 [+0.0264, +0.0348], larger and material, IQM +0.0309. Full lower on
  10 of 10; P 1.00. d minus control +0.0304 [+0.0262, +0.0346], larger and material.
- (0.9, 3): full 0.1355, plain 0.1570. d +0.0215 [+0.0148, +0.0282], larger and material, IQM +0.0211. Full lower on
  10 of 10; P 0.94. d minus control +0.0213 [+0.0146, +0.0281], larger and material.
- Both views learned 10 of 10 in every cell.

Prediction B10 holds for both agents at noise 0: the control holds, and both attributable contrasts read larger. Its
scope is limited by four things:
- B4: matched temperature, not parity. The plain view was never tuned, and that bias pushes toward "larger".
- B8 confounds: the first-layer fan-in, and elapsed time kept in the plain view.
- At 12k neither view has converged (line B's L* is 48k). The 48k, 40-seed cluster cells VC-s0.0 and VC-s0.2 are
  pending.
- Part of OC-SAC's gap is runs that did not learn in the plain view: 6 and 5 of 10 learned there, against 10 and 9 in
  the full view.

Noise 0.2.

B7 flag: in every cell and for both agents, both views fail more than greedy. No noise-0.2 cell is read as a value of
the occupancy observation, and B10 does not hold there. Descriptively, with both views trailing greedy:

OC-SAC:
- Control inconclusive: d +0.0001 [-0.0101, +0.0103]; 90% interval [-0.0082, +0.0083], against +/-0.0062.
- (0.8, 1): d +0.0054 [-0.0081, +0.0188], no evidence.
- (0.9, 3): d -0.0238 [-0.0475, -0.0002], smaller and below material size. Full lower on 1 of 10. Runs learned:
  full 9 of 10, plain 10 of 10.
- Both d minus control contrasts read no evidence.

SAC:
- Control holds: d -0.0021 [-0.0059, +0.0018]; 90% interval [-0.0052, +0.0010].
- (0.8, 1): d -0.0124 [-0.0153, -0.0094], smaller and material. Full lower on 0 of 10.
- (0.9, 3): d -0.0234 [-0.0317, -0.0150], smaller and material. Full lower on 0 of 10.
- d minus control: (0.8, 1) -0.0103 [-0.0148, -0.0058], smaller, below material size; (0.9, 3) -0.0213
  [-0.0301, -0.0125], smaller and material.

So under noise, at 12k, the agent without the occupancy blocks fails less in both SAC cells (and in both SAC d minus
control contrasts) and in OC-SAC's (0.9, 3) cell. Both views still trail greedy (greedy 0.0716 at (0.8, 1), 0.0556 at (0.9, 3)).

This matches the session's first reading in direction. Under the fixed rules the noise-0.2 half is not read as a
value of the observation. The adversarial review of the V1 reading has not been run.

- 12:37 P3b finished: runs/value_of_coupling/planner_20261207_123357_39571.json (SHA-256 84d7881f...; code_diff baf4cf9a).
  Its aware replanner equals P1's bit for bit at (8, 5, 4, 2, 1), (0.8, 1), noise 0 and 0.2, so P3 pairs with P1.
- 12:37 P3 launched as fixed in D6 (4 workers, 32 cells, 2 groups).

## Proposed cluster cells (b) and (c), about 12:39. Rules fixed now; launched by the session, not by this agent.

Costs come from V1. Its 240 runs at 12k on hpc-a had a median of 1350 s each and took 1 h 43 min on 62 CPUs.

(b) Matched-temperature curve for both views, beside V1.
- Setup: both agents at the same fixed alpha, A in {0.03, 0.1, 0.3}; three cells; noise 0 and 0.2; 12k; seeds 0-9;
  10 episodes. The same driver is used, once per A:
    python experiments/train_mdp_ablation.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 \
        --cells 0.8:1 0.9:3 0:0 --sigmas 0.0 0.2 --seeds 0 1 2 3 4 5 6 7 8 9 --quarters 12000 --episodes 10 \
        --workers 62 --set temperature=fixed alpha=A --out runs/value_of_coupling
- Cost: three jobs of 62 CPUs at about 1.75 h, roughly 0.33 kSU. The 48k, 40-seed version would be about 4.4 kSU, to be
  proposed only after VC-s0.0 and VC-s0.2 are read.
- Reading: the B rules per A, reported as the matched-temperature curve beside V1. No temperature is chosen from it,
  since choosing one at parity needs val seeds.
- Free check: the rows at OC-SAC alpha 0.03 and SAC alpha 0.1 repeat V1's configuration on the same platform. Their
  final parameter hashes must equal V1's. A mismatch is reported.

(c) Native-width plain agent, a sensitivity check for confound B8.
- Code still to be written and shipped (none exists yet): PlainMDPView(env, native=True), which returns only the six
  kept entries, and a --views option in the driver adding "plain-mdp-native". The initial-weights pairing check would
  be exempted for the native view, whose first layer has a different width.
- Run: one launch at the main setting, cell 0.8:1, noise 0, the val selections, views full, plain-mdp and
  plain-mdp-native, 12k, seeds 0-9, 10 episodes. That is 20 three-view jobs on 22 CPUs, about 1.2 h, under 0.05 kSU.
- Reading: d_native = native minus full and d_zeroed = plain-mdp minus full, paired by seed, under the B rules.
  native minus plain-mdp is read with a 95% t-interval. "No evidence" there means zeroing and removing are not told
  apart at this n; it is not equivalence.
- Prediction: native minus plain-mdp reads "no evidence". If it reads larger or smaller, the zeroed view's gaps carry
  the fan-in confound and are reread with that named.

- 12:45 the session submitted (b) from wt-f3e508c9 (three jobs, alpha 0.03, 0.1 and 0.3, 62 CPUs, 3 h) and approved
  (c). Code for (c), written and tested:
  - PlainMDPView(env, native=True) keeps only the M + 1 kept entries.
  - train_mdp_ablation.py --views takes "full" first plus one or more plain views, the default being full and
    plain-mdp, unchanged.
  - pairing_defects checks consecutive job order across all the views and equal initial weights for full against
    plain-mdp only. The native view's first layer is narrower, so it is exempt.
  - summarise reports every contrast whose two views ran: plain minus full, as before; plain-mdp-native minus full,
    with its own Welch block; and plain-mdp-native minus plain-mdp.
  - read_value_of_coupling.py reads every such contrast under the B rules.
  - Tests: both files pass, 40 tests. One 2-minute driver test ran beside P3, briefly using 6 processes on a machine
    otherwise at load 2.5.
- SHA-256 of the files for the session's patched clone:
  - experiments/plain_mdp.py 9c2906ca...
  - experiments/train_mdp_ablation.py 1a11c888...
  - tests/test_value_of_coupling.py d593f2ca...
  - not needed on the cluster: experiments/read_value_of_coupling.py b6cbb7ef..., tests/test_read_value_of_coupling.py
    41ae3a37..., experiments/sweep_value_of_coupling.py 69a3178a...
- Cell (c) command, as fixed at 12:39:
    python experiments/train_mdp_ablation.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 --cells 0.8:1 \
        --sigmas 0.0 --seeds 0 1 2 3 4 5 6 7 8 9 --quarters 12000 --episodes 10 --workers 22 \
        --views full plain-mdp plain-mdp-native --set temperature=fixed --set-oc-sac alpha=0.03 --set-sac alpha=0.1 \
        --out runs/value_of_coupling

## Addendum 5, 12:45: a model-learning OC-MDP planner, fixed before its code exists or runs

The owner, through the session, asked for a planner that learns the resistance model rather than being given it, as an
arm-1 comparator.

- E1. Model class: the toy kernel's own, with every parameter learned.
  - Per-mechanism kappa and delta.
  - One occupancy memory lam.
  - A discrete delay D in {0, 1, 2, 3, 4}, which includes delays the grid never uses.
  - The cross-resistance matrix C and the failure law are given, as they are to every planner here. Only the
    resistance dynamics are learned.
- E2. Data: the same 20 exploration episodes as C2 (eval_seed(50..69), one class drawn at random per quarter, on the
  cell's true kernel), disjoint from the 20 evaluation episodes.
  - The fit reads the prescribing record (each quarter's realised shares), resistance at each quarter start, and the
    episode's starting occupancy mu0.
  - mu0 is set at reset and does not depend on lam. The fit never reads the environment's running occupancy, which is
    computed with the true lam and would reveal it.
- E3. Fit, a profile least-squares search.
  - For every D in {0..4} and every lam in {0.00, 0.01, ..., 0.99}: rebuild each episode's occupancy path from mu0 and
    the shares with the environment's own recursion (append the quarter's share; once more than D are pending,
    mu <- lam mu + (1 - lam) oldest).
  - Then fit kappa_j and delta_j per mechanism by least squares without intercept, regressing r_{q+1,j} - r_{q,j} on
    (mu C)_j (1 - r_{q,j}) and -r_{q,j}.
  - Keep the (D, lam) with the smallest residual sum of squares over all mechanisms and transitions. A negative
    kappa_j is set to 0 and delta_j refitted. Ties go to the smaller D, then the smaller lam.
  - The fit fails if some delta <= 0 or kappa + delta > 1. That cell's learner is then not run and the cell is
    reported without a reading.
- E4. Planner: FullInformationOracle machinery, replanning every quarter with every planner setting equal.
  - It plans on MeanFieldModel at the fitted kappa, delta, lam and D, executed on the true kernel.
  - Its state is the true resistance plus its own occupancy and pending quarters. It rebuilds those from the episode's
    prescribing record, its own sampled actions and mu0, using the fitted lam and D. It never reads the environment's
    occupancy.
- E5. Identifiability check, in every cell. The fit is repeated on the first n of the 20 exploration episodes, for n in
  {1, 2, 5, 10, 20}, with every estimate recorded.
  - "Recovered" means D_hat = D, |lam_hat - lam| <= 0.02, every |kappa_hat - 0.10| <= 0.01 and every
    |delta_hat - 0.05| <= 0.005.
  - Bug check, which stops the reading: at noise 0 and n = 20 the fit must be exact in every cell, with D and lam
    exactly the true ones and kappa and delta within 1e-9. The data are noise-free and the true (D, lam) is on the grid.
  - Reported per cell: the smallest n from which recovery holds at every larger n tried. At noise 0.2 that n is
    descriptive: it says how many episodes the learner needs.
- E6. Reading: d_learn = learner minus aware replanner, paired by episode, in all 48 cells, read under A2-A7 (material
  size, floor, sign counts, IQM, greedy flag). Its share of the aware gain over uniform is reported beside it.
- E7. Prediction, written before it runs:
  - At noise 0, d_learn lies within +/- m in every cell, since an exact fit gives the aware model.
  - At noise 0.2 on (2, 2), d_learn reads no evidence in every cell.
  - On (8, 5, 4, 2, 1) at noise 0.2, A7 leaves the cells unread.
  - Identifiability: recovery at noise 0.2 with n = 20 in every cell on both instances.
  These are hypotheses. The noise-0.2 ones in particular could fail, which would say the learner needs more data.
- E8. Launch P4: experiments/sweep_value_of_coupling.py --tier dev --episodes 20 --workers 4 --groups
  "model-learning replanner". All 48 cells, after P3 finishes. Read with P1, P2b and P3b by read_value_of_coupling.py.

- 12:55 addendum 5's code, written after the addendum. experiments/learned_model.py, a new module, contains
  occupancy_paths, fit_ocmdp, recovered, learn and LearnedModelReplanner. The sweep gains the "model-learning
  replanner" group. The reading script gains d_learn, learner_check (E5) and learning_summary.
  - tests/test_learned_model.py, 7 passed:
    - the rebuilt occupancy matches OccupancyMeasure to 1e-15 at delays 0, 1 and 3;
    - the fit recovers D, lam, kappa and delta exactly from two noise-free exploration episodes at (0, 0), (0.8, 1)
      and (0.9, 3);
    - the learner, given the true model, takes the aware replanner's actions bit for bit at (0.8, 1) noise 0 and
      (0.9, 3) noise 0.2;
    - the learner's planning state uses its own lam and delay, never the environment's occupancy;
    - the summary and exactness-check rules hold.
  - The fit itself saw only these fixtures and no evaluation episode of any cell.
- Session, 12:50-12:55:
  - Cell (c) was submitted as job 24452428 from clone wt-aff8acf8 (patch aff8acf8; the three file hashes matched).
  - Cell (b) was submitted as jobs 24452264-24452266.
  - The freeze on plain_mdp.py, train_mdp_ablation.py and their test is lifted. The planner CLI test's expected policy
    set gains the learner.

## Addendum 6 (session, 2026-12-07 18:3x): a plain-view-expressible memoryless planner, fixed before its code exists or runs

Why: the adversarial review of report/2026-12-07-results-update-draft.md showed that the memoryless replanner is not a
policy the plain-view agents can express (it mixes drugs within a quarter and warm-starts each replan from its previous
plan), so it cannot separate information value from learning shortfall in arm 2. This addendum adds a reference that
the plain view can express.
- F1. Policy P* = one drug per quarter (train_agent.committed_per_quarter, the argmax of the plan's first quarter) of
  FreshMemorylessReplanner. FreshMemorylessReplanner is MemorylessReplanner with every replan started from scratch: the
  previous plan is discarded and the random-start generator is reseeded to the planner's seed. Its action at a quarter
  is therefore a function of the true resistance and the quarter index only. The memoryless model replaces the
  occupancy by the current share (lam 0, delay 0) and has no pending quarters. Resistance and elapsed time are both in
  the plain view, so P* is expressible by a plain-view agent. It is a reference for that class, not its optimum.
  Descriptive beside it: FreshMemorylessReplanner without the one-drug wrapper.
- F2. Cells and episodes: (8, 5, 4, 2, 1) at (0.8, 1), (0.9, 3) and the control (0, 0); noise 0; the cell (b) reports'
  10 evaluation episodes, built exactly as train_mdp_ablation.evaluate_references builds them (make_env, _rollouts at
  the dev tier's start, _episode_stats). Planner settings at their defaults.
- F3. Quantities, per cell and per learned configuration, paired by evaluation episode, 95% t-interval over the 10
  episodes:
  - g_plain = (the plain-view learner's mean over its 10 seeds on episode e) - P*(e);
  - g_full = (the full-view learner's mean over its seeds on episode e) - P*(e).
  Read for the val-selection configurations (OC-SAC at alpha 0.03, report ablation_20261207_123930_615161; SAC at alpha
  0.1, report ablation_20261207_123958_307517). The other alpha rows are descriptive.
- F4. Reading, fixed now:
  - g_plain's interval above 0: "the plain view admits a policy that fails less than the plain learners". At least
    that much of the plain-minus-full gap is learning shortfall.
  - g_full's interval above 0: "a plain-expressible policy fails less than the full-view learners". The 12k
    learned-agent gap at that cell is not evidence of information value.
  - g_full's interval below 0: "the full-view learners beat this plain-expressible reference". Consistent with
    information value, not proof, since P* is not the plain class's optimum.
  - Otherwise: "not separated at n = 10".
  - The control cell is a check: P*'s mean there is printed beside the aware replanner's.
- F5. No prediction is recorded; this is a check of an interpretation, and its outcome is reported whichever way it
  falls. Output: a new file under runs/value_of_coupling/. Script: experiments/check_plain_expressible_planner.py, with
  a test that a used and a fresh instance give identical probabilities at the same environment state.
