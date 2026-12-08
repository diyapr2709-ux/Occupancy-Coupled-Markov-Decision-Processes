# Occupancy-coupled MDPs: what changed on 6-7 December, claim by claim (draft)

Draft for the owner. It adds to report/2026-12-06-results-report-draft.md, which stays as written. That draft's
preregistered results (its sections 1-4) are unchanged: no test-tier run has happened since 30 November.

Status of what follows:
- Everything is a dev-tier diagnostic or a seedless computation, read under a rule written before the run, unless
  marked post hoc.
- Every number is read from the file under `runs/` cited beside it.
- Every paragraph is [not approved].

This version applies two run-auditor passes (no mismatched value among about 38 and 29 checked; labels and sources
fixed) and two adversarial-reviewer passes (13 and 10 findings, all applied). All are logged in decisions/2026-12-07.md.
A third adversarial pass on the addendum 6 material had it withheld after a gate failure. The cluster rerun under the
unchanged gate passed, and the addendum 6 paragraph now reads that rerun; it has had no adversarial pass since.

Conventions:
- "crossed 95%" is the method-of-moments seeds-and-episodes interval (experiments/crossed_design.py).
- "t95" is the 95% t-interval over seeds.
- The every-quarter or aware replanner is the files' oracle[replans every quarter].

## 1. Summary: is there a solid improvement over the earlier results?

| Line | Earlier standing (6 December draft) | Now | Solid improvement? |
|---|---|---|---|
| Line B: OC-SAC against SAC, tuned at parity | Test tier: "equivalent" within m = 0.01; tuned entropy near zero | Unchanged. On dev at the val selections, SAC is slightly lower at noise 0 (2.1) | No |
| What drives OC-SAC minus SAC at untuned temperatures | Not separated | On (8, 5, 4, 2, 1), OC-SAC ties or fails less in every attributed cell, with the critic's entropy term on or off. On equal classes, where the entropy spaces coincide, SAC fails less with the term on, a gap the pre-fixed rule assigns to the critic term (2.1) | Not an advantage at any temperature either agent's tuning selects |
| Comparator breadth | Drug-entropy SAC only | Double-DQN, Munchausen-DQN, PPO and heuristics, all untuned (2.2) | Breadth, yes. Under noise, greedy, both DQN variants and PPO (argmax) each fail less than OC-SAC |
| Noise regime | No verdict | Not diagnosed. No switch screened closes the gap; the pre-fixed stopping rule makes it a limitation (2.3) | No |
| Network width | - | Kept: OC-SAC better at the end, SAC only faster early (2.4) | For OC-SAC alone; no evidence about the gap |
| Value of the occupancy coupling | Not measured for learners | Learners: the plain view fails more at noise 0, also at 48k and 40 seeds. Noise 0.2 is not read (B7). At 12k, a policy the plain view can express beats the plain learners in 4 of 4 read rows, and the full-view learners beat it in 3 of 4 (cluster rerun, gate passed) (2.5) | Not established: part of the 12k gap is learning shortfall; the remainder is consistent with information value, not proof |
| Claim S | Frozen test passed on accuracy only; it did not test sign or zero | Sign change certified exactly on six designed instances. Adaptive extension narrowed by its reviewer (2.6) | Yes for the certificate on six designed instances. Not a population claim |
| Claim A | Test 1 inconclusive; test 2 passed, but every crude variant of the theory passes it too | Dev cells landed and the reproduction gate passed. The next test is not freezable (2.7) | Not yet |
| Regimes where entropy must act | Proposed | Design 1 failed its own control. Design 2 (measured instance) is running (2.8) | Not yet |

## 2. Per line

### 2.1 Line B, OC-SAC against SAC

- **Test tier, unchanged.** Mean d -0.0001, 90% interval [-0.0006, +0.0005], "equivalent" within m = 0.01
  (runs/line_b/score_line_b_20261130_142814.txt).
  - It carries the flags "both near the reference" and "entropy against effectively none".
  - The tie follows from near-zero tuned entropy in both agents. This is the 6 December draft's reading, and nothing
    since changes it.
- **Dev, val selections, 48k decisions, 40 seeds, sampled policy**
  (runs/results_critique/audit_comparators_20261206_205900_94911_20261207_010826.txt):
  - Noise 0: SAC minus OC-SAC -0.00051, crossed 95% [-0.00102, -0.00001]. SAC is lower, by far less than m.
  - Noise 0.2: +0.00220 [-0.00022, +0.00461].
  - No crossed interval shows OC-SAC lower than SAC at the tuned temperatures. At noise 0.2 the t95 interval does: +0.00220,
    t95 [+0.00051, +0.00388], crossed [-0.00022, +0.00461] (episode-conditional).
- **Critic-split cells ZK, read under rule C-27** (runs/results_critique/critic_split_train_20261207_123958_3882700_20261207_145722.txt
  and ..._124003_789114_20261207_145731.txt; OC-SAC minus SAC, crossed 95%, 40 seeds).
  - Both ZK runs set the critic's entropy term to 0 in both agents, at temperatures neither agent's tuning selects.
  - With the term off:
    - alpha 0.3, noise 0: -0.00315 [-0.00564, -0.00066]
    - alpha 0.3, noise 0.2: -0.00574 [-0.00766, -0.00382]
    - alpha 1, noise 0.2: -0.01513 [-0.02132, -0.00894]
    - Every run learned at alpha 0.3. At noise 0.2, "learned" is measured against the replanner, which greedy beats, so
      it does not imply beating greedy. At alpha 1, noise 0, SAC learned on 0 of 40, so nothing is attributed there.
  - With the term on, in the same cells:
    - alpha 0.3, noise 0 is a tie: -0.00020 [-0.00155, +0.00114].
    - alpha 0.3, noise 0.2: -0.00332 [-0.00560, -0.00103].
    - alpha 1, noise 0.2: -0.01241 [-0.01925, -0.00557].
  - C-27's verdicts, fixed before the runs: "actor-space" at alpha 0.3, noise 0.2 and at alpha 1, noise 0.2; "both
    contribute" at alpha 0.3, noise 0 (C +0.00294 [+0.00033, +0.00556]).
  - These are eight unadjusted dev quantities at untuned temperatures. C-27 recorded no prediction of the sign, so
    reading them as the class-size identity's consequence is post hoc.
- **On equal classes (4, 4, 4, 4, 4), alpha 0.3, noise 0, critic term on (ZB), SAC fails less**
  (runs/results_critique/audit_train_20261207_094218_3524172_base-reference-oc-sac_20261207_123356.txt):
  - SAC minus OC-SAC -0.00973, crossed 95% [-0.01359, -0.00588].
  - OC-SAC learned on 20 of 40 runs, SAC on 40 of 40 (runs/dev_protocol/matched_dev_20261207_093426.txt).
  - With the critic term off (ZB0) the pre-fixed rule reads "identity holds": -0.00240 +/- 0.00342 (t95), with 26 and 25
    of 40 runs learned (runs/dev_protocol/matched_dev_20261207_123253.txt). That gap therefore belongs to the critic term.
- **Independent check.** The ZK and Z means and t95 intervals were recomputed from the raw run records and match the
  reader's. The crossed intervals were not recomputed.

### 2.2 Comparators (untuned)

Comparator minus OC-SAC, val selections, 48k decisions, 40 seeds, crossed 95% (same file as 2.1).

- **Noise 0:**

  | Comparator | Comparator minus OC-SAC |
  |---|---|
  | Munchausen-DQN | -0.00088 [-0.00140, -0.00035] |
  | Double-DQN | +0.00013 [-0.00061, +0.00088] |
  | PPO | +0.02255 [+0.02043, +0.02468] |
  | Greedy | +0.03570 [+0.03417, +0.03723] |
  | Every-quarter replanner | -0.00447 [-0.00508, -0.00386] |

- **Noise 0.2:**

  | Comparator | Comparator minus OC-SAC |
  |---|---|
  | Double-DQN | -0.01380 [-0.01852, -0.00909] |
  | Munchausen-DQN | -0.01482 [-0.01886, -0.01077] |
  | PPO, argmax policy | -0.01050 [-0.01574, -0.00525] |
  | PPO, sampled policy | -0.00258 [-0.01069, +0.00553] |
  | Greedy | -0.01942 [-0.02555, -0.01330] |
  | Every-quarter replanner | -0.00218 [-0.01119, +0.00683] |

- Under noise, greedy, Double-DQN, Munchausen-DQN and PPO (argmax) each fail less than OC-SAC. Greedy was not contrasted
  with any of them, and its interval overlaps both DQN variants'.
- Every comparator is untuned, so this is not yet a comparison at parity.
- IQM, probability of improvement and runs learned for these rows are printed in the same file and not repeated here.

### 2.3 Noise regime (stages 0-3)

- **Not diagnosed.** Stage 1 (runs/results_critique/stage1_crossed_20261207_013625.txt), OC-SAC in Z10
  (train_20261206_152843_3251627, the val selections per decisions/2026-12-06-oc-sac-improvement.md),
  noise 0.2, crossed 95%:
  - gap to Double-DQN +0.01380 [+0.00909, +0.01852];
  - acting greedily on the agent's own critic changes failure by -0.00645 [-0.00900, -0.00391];
  - that critic-greedy policy is still behind Double-DQN by +0.00735 [+0.00411, +0.01059].
  Neither the seven stage-2 switches nor S3 closes the gap.
- **S3** (exploration floor 0.1; runs/oc_sac_improvement/stage2_explore_epsilon-0.1_20261207_145744.txt; dev seeds 0-19):
  - h lies above 0 for both agents (OC-SAC +0.00813 [+0.0044, +0.0119], SAC +0.00888 [+0.0035, +0.0143]).
  - So the switch does not close half the gap to Double-DQN, and it is not adopted.
- **The stopping rule fixed before S3 applies.**
  - The SAC family's deficit under noise 0.2 is reported as a limitation of the SAC family on this task.
  - No further switch is screened on dev seeds 0-39.

### 2.4 Network width (E1d)

Source: runs/oc_sac_improvement/bakeoff_hidden_dim-256_20261207_172357.txt. Noise 0, 10 seeds, against L1, 12 000
decisions per runs/oc_sac_improvement/comparators_20261207_130246_53084.json. d is width 256 minus the default width,
per agent.

- **Kept under its rule.**
  - OC-SAC: d_final -0.0081 [-0.0149, -0.0013], better at the end.
  - SAC: d_final -0.0054 [-0.0129, +0.0020], no evidence either way. It was kept on early speed alone: d_early -0.0113
    [-0.0181, -0.0046].
  - Both learned on 10 of 10 runs. The initial weights differ from L1's by construction, so the initialisation is not
    paired.
- **OC-SAC minus SAC:** +0.0007 [-0.0060, +0.0075] at the default width and -0.0019 [-0.0052, +0.0013] at width 256.
  There is no evidence that the gap changes. No margin was set, so this is not equivalence.
- A tuned comparison at the new width needs val re-selection. That is the owner's call.

### 2.5 Value of the occupancy coupling (OC-MDP against a plain MDP)

**Learned agents, read under the B rules.**

- Files: runs/value_of_coupling/addendum_20261207_145815.txt for alpha 0.03, _145825 for alpha 0.3, _145835 for alpha
  0.1, and _145844 for the native-width view. They read ablation_20261207_123930_615161, _123957_3020363,
  _123958_307517 and _125421_2695834.
- Setup: 12k decisions, dev seeds 0-9. Per-cell intervals are t95 over seeds.
- **Noise 0:**
  - B10 holds in all 5 agent-temperature pairs with a valid control. In three of them a plain view learned on only 5 or
    6 of 10 runs in a coupled cell.
  - SAC at alpha 0.03 has an inconclusive control (90% [+0.0002, +0.0054] against ±0.0036), so its rows are not
    attributed.
  - Example, SAC at alpha 0.1, cell (0.8, 1), plain minus full: +0.0306 [+0.0264, +0.0348].
  - OC-SAC's plain view learned on 6 and 5 of 10 runs at alpha 0.03.
- **Noise 0.2** is not read under B7: both views trail greedy in every cell.
- **48k, 40 seeds, noise 0 (VC-s0.0; OC-SAC at alpha 0.03, SAC at alpha 0.1, the val selections, per the report's args;
  runs/value_of_coupling/addendum_20261207_181929.txt, reading
  runs/value_of_coupling/ablation_20261207_093523_1963659.json):** control holds and B10 holds for both agents.
  - d(cell) - d(control), Welch 95% (rule B3 in decisions/2026-12-07-value-of-coupling.md): OC-SAC +0.0349 [+0.0325, +0.0373] at (0.8, 1) and +0.0352 [+0.0304, +0.0399] at
    (0.9, 3); SAC +0.0415 [+0.0407, +0.0423] and +0.0337 [+0.0327, +0.0348]. All read "larger, material".
  - The plain view learned on 39 and 38 of 40 runs for OC-SAC and 40 of 40 for SAC, so non-learning does not drive these.
  - The same qualifier applies: information value against learning shortfall is not separated by this arm.
- **Native-width plain view,** at (0.8, 1), noise 0:
  - With the inputs removed rather than zeroed, SAC's gap is +0.0301 [+0.0260, +0.0342] and OC-SAC's +0.0201 [+0.0100,
    +0.0302].
  - At n = 10, zeroing and removing cannot be told apart (OC-SAC native minus zeroed -0.0171 [-0.0346, +0.0003]). That
    is not equivalence.
- **Information value against learning shortfall: unresolved.**
  - The planner that never reads the occupancy (the memoryless replanner) cannot be used to settle it. It mixes drugs
    within a quarter, and it carries its plan across quarters. Neither is open to the agents.
  - A one-drug-per-quarter memoryless replanner that replans from scratch each quarter, P*, was run under addendum 6,
    which was fixed before the code existed (decisions/2026-12-07-value-of-coupling.md). By code inspection P* is a
    function of resistance and the quarter index, both in the plain view; no test changes the occupancy or the pending
    quarters while holding resistance fixed.
  - **Read from the cluster rerun under the unchanged exact gate.** The first local run failed its episode gate and is
    not read. The rerun passed: "episodes reproduced (greedy, every cell): True"
    (runs/value_of_coupling/plain_expressible_20261207_190022.txt; 12k learners, val selections OC-SAC at alpha 0.03
    and SAC at alpha 0.1, paired by evaluation episode).
  - The intervals are t95 over the 10 evaluation episodes, with each learner first averaged over its 10 seeds. They
    leave out seed-to-seed variance, and OC-SAC's plain view learned on only 5 or 6 of 10 runs.
  - g_plain = plain learner minus P*. In all four read rows the plain view admits a policy that fails less than the
    plain learners:
    - (0.8, 1) OC-SAC: +0.0285 [+0.0233, +0.0338]
    - (0.8, 1) SAC: +0.0196 [+0.0144, +0.0247]
    - (0.9, 3) OC-SAC: +0.0307 [+0.0210, +0.0403]
    - (0.9, 3) SAC: +0.0114 [+0.0008, +0.0219]
    So at least half of each plain-minus-full gap at 12k is plain-learner shortfall.
  - g_full = full-view learner minus P*:
    - (0.8, 1) OC-SAC: -0.0087 [-0.0135, -0.0039]
    - (0.8, 1) SAC: -0.0110 [-0.0157, -0.0063]
    - (0.9, 3) SAC: -0.0101 [-0.0191, -0.0012]
    - (0.9, 3) OC-SAC: +0.0029 [-0.0048, +0.0107], not separated
  - In the three separated rows, under F4, the full-view learners beat this plain-expressible reference: consistent
    with information value, not proof. P* is not the plain class's best policy, so g_full sets no lower bound on
    information value.
  - The control cell is a check: P* 0.1797, equal to the aware replanner's 0.1797.
  - Even when read, this arm cannot separate the value of observing the occupancy from the value of memory: the
    occupancy is a summary of past prescribing.
- **Independent check.** The 18 noise-0 plain-minus-full means and t95 intervals were recomputed from the raw run
  records and match.
- The 48k, 40-seed cells (VC-s0.0, VC-s0.2) are still running.

**Planners, under addenda A1 and C-23.**

- Arm 1 is labelled the cost of planning on a memoryless model.
- The delay-0 readings are in the value-of-coupling log (P2) and are not read here.
- Delay >= 1 has no reading until P3, the delay-aware occupancy-unaware planner, which is running.

### 2.6 Claim S

- **Exact certification** (runs/sampling/score_claim_s_certify_20261207_124312_44529.txt):
  - consistency pass;
  - H1 6 of 6;
  - H2 6 of 6, the gap certified below 0 at the predicted root;
  - H3 pass, with an exact rational gap at lam 0;
  - zeros certified at lam / lam_root between 0.965 and 1.000.
  This covers what the 29 November test did not: sign and zero, on six designed instances.
- **Limits of the certificate:**
  - The uniqueness of each zero is not shown.
  - The one three-drug point behaves opposite to the two-drug points.
  - It is not a population claim.
- **Adaptive extension** (runs/sampling/score_claim_s_adaptive_20261207_125413_50170.txt): sign-powered cells 23, agreeing
  23. Its reviewer narrowed it:
  - A closed-loop gap for this policy family was already computed on 29 November.
  - S was mostly foregone.
  - The size check fails at beta -3.
  - Under use-when-high feedback one cell shows harm, so the open-loop no-harm results do not carry over to feedback.
  - Novelty sources are still owed.

### 2.7 Claim A

- **All six A-acc dev cells landed.** That is 19 reports under runs/phase/, mapped to jobs in decisions/2026-12-07.md.
- **The reproduction gate passed:** "PASS: 1680 results, 840000 values compared, 0 mismatched".
  - This is the printed output of the check tool tools/compare_phase_reports.py, recorded in decisions/2026-12-07.md.
  - No runs/ file holds it. It is a check, not a result.
- **No values have been read.** The revised draft is not freezable: the test-preparation reviewer and the agent's own
  review both say "do not freeze".

### 2.8 Regimes where entropy must act

- **Design 1** (per-quarter cost budget; runs/cost_budget_check/cost_budget_check_20261207_144926.txt) does not go
  forward. Its equal-cost control gave +0.00610 at alpha 1, above the rule's bound m/4 = 0.0025 (rule:
  decisions/2026-12-06-oc-sac-improvement.md, "Design 1"). This is a deterministic mean-field computation, so the rule
  reads the value itself and no interval applies.
- **Design 2** (the measured Maltas-Wood instance with a hard class map) is running, in two cells:
  - D2-b at alpha 0.1 predicts a tie.
  - D2-a at alpha 1 tests the class-size tilt where both agents are entropy-dominated.

## 3. What would make a NeurIPS submission defensible

- **What holds now:**
  - a preregistered test-tier equivalence at tuned temperatures (line B), whose tuned entropy was near zero;
  - Claim S's certified sign change on six designed instances.
- **What a hostile reviewer will raise:**
  - a self-built benchmark;
  - comparators untuned;
  - under noise, a myopic heuristic and untuned DQN variants each failing less than OC-SAC;
  - Claim A's second-family test does not separate the theory from its crude variants, and the family was chosen after
    test 1;
  - rung 1 not reproduced;
  - the value of coupling for learners not separated from learning shortfall.
- **The cheapest steps that would change that:**
  - parity tuning of the DQN family on val;
  - a history-aware learner in the value-of-coupling arm, and the addendum 6 check rerun on the cluster against the 48k
    learners;
  - a population Claim S design under a frozen sampler;
  - reading D2 on the measured instance.
- **The headline is not supported.** "Entropy over mechanisms preserves efficacy better than entropy over drugs" is not
  supported at tuned temperatures. On (8, 5, 4, 2, 1) at untuned temperatures OC-SAC ties or fails less in every
  attributed dev cell, but no agent is tuned there.
