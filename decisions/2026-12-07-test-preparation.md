# Decisions, 2026-12-07: test-launch preparation

Scope: for every claim with a candidate confirmatory test, decide with an adversarial reviewer whether it is worth
running at NeurIPS main-track standard, and for each that is, prepare the owner's package: a dated draft
preregistration under pending/, the power calculation printed by a script under runs/, the scorer written and tested
before freeze, the launch command and the cost. The owner freezes, commits, creates approvals/*.ok and edits
seeds.yaml; nothing here does any of those. Nothing is launched on val or test seeds. Times are local (EST).

Candidates named in the brief: (1) value of the occupancy coupling; (2) Claim B noise regime, only as a null with the
value-based agents and greedy; (3) B1, only as a test of the predictor (H2); (4) Claim A-acc (owned by the Claim A
agent, coordinated through its files); (5) Claim S at test tier after certify; (6) an OC-SAC regime test, only once its
pre-training check has passed.

## Round 1, about 13:00: worth reviews (adversarial-reviewer, hostile NeurIPS main-track brief, read-only)

Each reviewer was given the files, not this session's view, and asked for PREPARE or DROP with file evidence.

- (2) Claim B noise regime as a null: DROP. Fatal findings, each checked against the file it cites:
  - the null cannot fail and adds almost nothing to line B: line B's test-tier noise-0.2 secondary already has its 90%
    interval inside +/- m (runs/line_b/score_line_b_20261130_142814.txt), and every near-tuned noise-0.2 contrast on file
    is far inside m;
  - the regime makes the contrast meaningless: the greedy heuristic and untuned Double-DQN beat both SAC agents by more
    than half of m (runs/oc_sac_improvement/noise_gap_stage0_20261207_010633.txt, table_20261207_093752.txt), so
    "equivalent within m" measures the shared deficit, not the entropy space;
  - the comparators cannot run at val or test (experiments/train_comparators.py takes --tier dev only), Double-DQN has
    no temperature to put on a "nine-value grid", and Munchausen-DQN would need CLAUDE.md's full candidate set.
  Major: L* not qualified at noise 0.2 (stage 0 shows degradation with length); no "not tested" gate (fixed 0, where
  d = 0 by construction, is within noise of the predicted selection on val); the predicted configuration's test data
  (line B's both-at-0.1 arm at noise 0.2) is already seen; coupled critic only (C-25 puts the critic term at order m);
  sizing on truncated negative components. Conditions for a new dated draft: the noise deficit closed and confirmed
  (stage 3 or later), L* qualified at noise 0.2, a regime whose tuned temperatures keep entropy above the bias bound,
  the DQN family through the test-tier guards on a CLAUDE.md grid, TOST hypothesis, both critic constructions, upper-bound
  sizing, fresh episodes. Decision: DROPPED. Not prepared. The existing draft stays untouched.
- (3) B1 as a predictor test (H2 only): DROP. Fatal findings, checked:
  - by the predictor's own files, OC-SAC's predicted policy at alpha 3 is uniform over mechanisms on all three held-out
    structures (class entropy 2.1970 against log 9; 2.3021 and 2.3023 against log 10;
    runs/predict/predict_20261130_2026{15,47}_*.json, _202718_76154.json), so H2 measures the gap between two
    near-uniform policies, close to the published one-shot tilt (eq. 28 of the source gathered in
    inbox/2026-11-30-b1-preempts-recheck.md, unpromoted);
  - the factor-of-2 band does not discriminate: a no-training rival (uniform over mechanisms minus uniform over drugs,
    -0.0457 on (8,5,4,2,1), derived here as 0.2051 minus 0.2508 from the summary of
    runs/oc_sac_improvement/comparators_20261207_004258_18713.json, dev episodes, 12 000 decisions), set against the val
    matched-temperature gap at fixed alpha 3, noise 0, coupled critic, -0.0279 (runs/val_selection/selection_48000.txt
    line 61), also lands in the band; two point estimates on different episode sets and tiers, no intervals.
  Major: H1 cannot fail; per-agent prediction misses at alpha 3 are as large as the predicted gaps; the critic term is
  not in the predictor; under H2's own rule the predictor failed all three line B arms, where the agents learn; the
  alpha rule was written after the val curve was seen. No grid alpha rescues it (alpha 1 and 0.3 predict gaps below m
  or below the critic-side effect; decoupled critic changes the estimand; noise 0.2 is outside the predictor). Worth it
  only in a regime where randomising is optimal at the tuned temperature, with a no-training rival predictor fixed
  beforehand and a band only one of them can pass. Decision: DROPPED. Not prepared. Draft-2 stays untouched.
- (5) Claim S at test tier: reviewer stopped at its turn limit; asked to deliver.
- (5) Claim S at test tier: DROP. Findings:
  - fatal: no test-tier design has dev evidence, a hashed prediction, a declared population and a rule that can fail at
    once. On the certified instances a Monte Carlo adds nothing to an enclosure; elsewhere every cell is designed, none
    drawn from a declared distribution (pending/2026-12-07-claim-s-future-work.md says so); the adaptive extension has
    no simulate report; the lam -> 1 census rule cannot fail (the judge's Q <= 0); the measured matrices are block
    diagonal or need the owner's scope call; experiments/claim_s_fresh.py refuses any tier but dev;
  - major: most certify verdicts were near-foregone (reviewer's arithmetic on the predictions file); dev support for harm
    away from lam = 0 is effectively D03 and D06; Lemma E rests on proof-note lemmas not yet theory-checked (check 3
    skipped).
  - Reviewer error corrected here: it says the certification report exists only in a scratch worktree. The Claim S log,
    step 5, records it copied into runs/sampling/ (claim_s_certify_20261207_124312_44529.json and its score files,
    SHA-256 equal in both trees). The run was dirty (ee8dae0 plus a recorded four-file patch, --allow-dirty) on the
    owner's run-before-commit instruction; for its output to carry confirmatory weight the reviewer's list stands: the
    owner commits byte-identical script, cells and predictions, a clean-worktree rerun reproduces every enclosure, the
    proof-note lemmas pass the theory-checker, then the run-auditor and adversarial reviewer on the score.
  Decision: DROPPED as a test-tier step. Certification is the confirmatory act in kind; its re-run at a clean commit is
  listed in the owner package as a non-test item, not a launch.

## Round 2, about 12:55-13:30: the value-of-coupling test (candidate 1)

- Written before review, all uncommitted:
  - experiments/check_test_range_fresh.py (freshness of a candidate test range against every JSON under runs/, the
    seeds.yaml history, preregistrations/ and pending/ declarations and the ledger's test slugs; Claim A's blinded paths
    not opened). Two defects found on its own dry runs and fixed before its printouts were used: count fields named
    seeds_at_* read as seeds (key rule narrowed to names ending in seed or seeds), and its own earlier printouts read
    as runs (skipped). Positive control: the spent range [1000, 1299] reads not fresh, through line B's three test
    reports, their launch records and the ledger's line B slugs (dry run in the scratchpad, not kept).
  - Printouts under runs/test_prep/: fresh_range_1300_2299_20261207_131526 (fresh), fresh_range_1300_3299_20261207_132626
    (not fresh, its only hits being the 131526 printout itself: the self-reference defect above),
    then the rerun after the fix (fresh; newest fresh_range_1300_3299_* file).
  - experiments/size_value_of_coupling.py and runs/test_prep/vc_sizing_20261207_131403.txt (sized from V1).
  - pending/2026-12-07-value-of-coupling-test-draft.yaml.
- Adversarial review (hostile NeurIPS brief, read-only): REVISE, and DROP unless a history-aware arm is added. Findings
  checked against the files:
  - F1 (fatal), confirmed in runs/value_of_coupling/ablation_20261207_093554_2835319.txt at noise 0: at (0.9, 3) the
    one-step greedy heuristic, which reads only current failure probabilities and so is a policy the plain view can
    represent, fails 0.1358 against full-view SAC 0.1355 and plain-view SAC 0.1570 (OC-SAC full 0.1486, plain 0.1763).
    At that cell the measured gap is the plain learner's failure to reach an in-class policy, not information the plain
    view lacks. At (0.8, 1) greedy (0.1665) does not match the full view (0.1404, 0.1427); the memoryless replanner
    (0.1410) does, but it mixes drugs within a quarter, which the agents cannot. No rule in the draft separated the two
    readings. Required: an in-class-reference rule at every noise level (greedy and the tuned rotation as references).
  - F2 (fatal to worth): the premise holds by construction in the simulator, and "material" is the expected direction
    for any agent denied the Markov state; the informative question is explicit occupancy against a learned memory, and
    the project's own triage marks the recurrent comparator (PAE-POMDP) and delay-aware RL as must-run
    (inbox/2026-11-26-existing-work-comparison.md rows 9 and 11). Adding a comparator is the owner's decision.
  - Major: B7 applied at noise 0.2 but not at noise 0 where the same condition holds (OC-SAC at (0.9, 3)); noise 0 made
    the only confirmatory regime after V1 showed the reversal; no "shown immaterial" verdict, so a null was worded as
    equivalence; the control gate is narrower in width than the coupled cells and nearly cannot fail; the pairing hash
    covers log_alpha, so a fixed-against-learned temperature pair would void the test after the seeds are spent
    (ocmdp/agents/oc_sac.py lines 265-266 and 363-368, train_mdp_ablation.py pairing_defects); parity below line B's
    17-candidate standard (no critic_entropy 0 candidates, though C-25 puts the critic term at order m); the N rule's
    text and code disagreed (code dropped over-cap needs: 40 printed, the text reads 60) - code fixed to set N to the
    cap, the printed 40 in vc_sizing_20261207_131403.txt is under the defective rule and is not used; 3 m_c and the N
    rule were written after V1 was read (the draft said only "before either 48k cell").
  - Minor: the "not tested" floor cannot fire at noise 0; one variance bound misquoted (1.47e-05 at OC-SAC 0.9:3, not
    "7.6e-06 and below"); val_commit invariance omits the driver and the scorer; a number cited from decisions/ rather
    than runs/.
- Decision: WITHDRAWN from this package; not freezable this week. The draft is kept in pending/ with a status header
  and its body unchanged, as the version the review read. What would make a successor worth preparing, in order:
  (1) the owner's scope decision on a history-aware comparator (the plain view plus the agent's own last H quarters of
  prescribing, or a recurrent agent), and on Double-DQN on both views as a second agent family; (2) dev cells at 48k
  with the in-class-reference rule fixed before they run, a width-matched control (for example kappa 0 at (0.9, 3)) and
  per-network-weight pairing hashes; (3) a new dated draft with both critic constructions in the candidate set, a
  "shown immaterial" verdict, noise 0.2 kept in the confirmatory family cell by cell under B7, and the val_commit
  invariance extended to the driver and the scorer.
- For the value-of-coupling line (coordinated through its log, not edited here): F1's comparison of each view with the
  in-class references applies to VC-s0.0 and VC-s0.2 when they land.

## Claim S, about 13:35: the population design (coordinator's input after the Claim S agent finished)

The Claim S agent's final recommendation (decisions/2026-12-07-claim-s.md, "Results and next-step recommendation")
names one meaningful test-tier design: a population claim over instances drawn by a frozen sampler from a declared
distribution with fresh test-tier seeds (its item (c)). Recorded here as NOT READY, DEV WORK FIRST. Reasons, each
checkable:
- Nothing of it exists: no sampler or declared distribution in code (experiments/ holds claim_s_fresh.py,
  claim_s_certify.py and claim_s_adaptive.py, all on designed cell files), no drawn population, no dev pilot. The
  agent's own design lessons require power from a pilot, so a test draft cannot be sized today.
- Severity has to be designed in, not assumed: for M = 2 with Sigma_12 < 0 the proof note's Corollary 8.3 already gives
  positivity on some [0, lam_0) (decisions/2026-12-07-claim-s.md, review item W7), so "the exact gap at a small lam is
  above 0" over such a population is close to proved. A population rule that can fail needs M >= 3 instances with a
  three-mechanism drug at lam away from 0, or the sign-agreement rate with G2 at a lam where the certified zeros say
  G2's root misplaces the exact zero (0.965 to 1.0 times the root on six instances,
  runs/sampling/score_claim_s_certify_20261207_124312_44529.txt).
- No script can run at test tier (experiments/claim_s_fresh.py accepts the dev tier only, as the round-1 reviewer
  checked), and the instances' freshness rule must work by distance from every seen cell, which the drawn sampler must
  enforce.
- Provenance comes first by the agent's item (a): the owner's commit and the clean-worktree reruns of the certification
  and the adaptive run.
Dev path before any draft (the agent's items (a) and (d), plus what a population test needs): commit and rerun; a
frozen sampler with its distribution and a distance-based freshness filter, tested; a dev pilot on a dev-seeded draw
with hashed predictions; then a dated draft sized from the pilot, through the adversarial reviewer. Test seeds and
episodes would come from the seeds patch in the owner package (a separate seed block reserved there).

## Candidates 4 and 6, about 13:30 (candidate 6 corrected at 14:20)

- (4) Claim A-acc: not prepared here, by the brief (another agent owns the design). Read from its files only: its own
  adversarial review says do not freeze as written (decisions/2026-12-07-claim-a.md, step 3); its dev cells A-D were
  submitted to the cluster at the owner's word (same file, "Dev cells for A-acc"), and its second pass plans the design
  n over {400, 600, 800, 1 000} test episodes per cell, fixed by a rule after the dev maps measure rho_x. So A-acc is not
  freezable today, and the seeds patch must leave it room for up to 1 000 fresh evaluation episodes (it does: package,
  section 3). Nothing of A-acc was opened beyond those two files and its 2026-12-07 draft; nothing under runs/claim_a/.
- (6) OC-SAC regime tests. Correction at 14:20: this entry first said no check output existed. That was true at this
  session's two looks, both before 13:34. Design 2's check was written at 13:34:38
  (runs/cost_budget_check/measured_instance_check_20261207_133438.txt) and read by the OC-SAC agent under its pre-fixed
  rule (decisions/2026-12-06-oc-sac-improvement.md, "Design 2 check read"). Both readings hold:
  - "The tilt has a price on the measured instance", but only at alpha 1: drug minus mechanism +0.00741, where both
    schedules fail 0.171-0.179 against about 0.099 near the optimum.
  - "Tie predicted at the tuned optimum": |difference| below m/4 at alpha 0.01-0.1.
  So design 2 meets the brief's condition (its pre-training check has passed). It is still not prepared as a test:
  - No dev agent cell has run. D2-a (alpha 1) and D2-b (alpha 0.1) are fixed in that file and not submitted.
  - The check's own reading places the only price in an entropy-dominated regime and predicts a tie at the tuned
    optimum. These are the two forms the round-1 reviewers found uninformative for B1 (a gap between near-uniform
    policies) and for the Claim B noise null (a near-certain tie).
  - A test draft waits for D2-a and D2-b, and would have to show a reason to expect anything beyond those two forms.
  Design 1 (the constrained treatment-cost budget) has no check output at 14:20.

## Round 3, about 13:38-13:50: run-auditor on every number, adversarial review of the package

- Run-auditor (pending/2026-12-07-test-launch-package.md first version, this file, the withdrawn draft): no numeric
  mismatch in the package or this file. Every V1 figure, the line B noise-0.2 interval, the predictor entropies, the
  freshness counts and the 17-candidate count were verified against runs/. Flags acted on:
  - the -0.0457 rival figure is derived, not stored in a file: now labelled as derived, with its inputs;
  - the -0.0279 val gap now carries "matched fixed alpha 3, noise 0, coupled critic";
  - the positive control was cited from a scratch dry run: rerun into runs/test_prep/fresh_range_1000_1299_20261207_134816
    (140 hits, not fresh);
  - the Claim S bracket range 0.965 to 1.0 was only partly checked by the auditor: checked here against
    runs/sampling/score_claim_s_certify_20261207_124312_44529.txt lines 16-21 (0.96484 to 1.0 over T1-T6);
  - "13 passed" is a pytest process fact, not a result, and is stated as such.
  Flags left as they are: the withdrawn draft repeats the review-found 7.6e-06 slip (kept as read) and cites a planner
  figure from decisions/ (kept as read). The cost bases (1 350 s per 12k run, 2.1 core-hours per 48k run) are from
  decision files and are labelled estimates. The auditor's early broad grep printed lines from runs/claim_a/ and
  runs/phase/phase_20261126_*; it used none of them, and no value from those paths enters any file here.
- Adversarial review of the package: REVISE, nothing fatal; "nothing can be frozen today" holds. No drop costs a test
  freezable this week. Findings and responses:
  - Weakest claim: row 1(b) "the premise holds by construction" is contradicted by V1's noise-0.2 reversal for learned
    agents. Accepted: reworded. The withdrawal rests on the in-class-reference finding, the seven majors and the owner's
    scope call on a history-aware arm.
  - M1: experiments/val_selection.py builds test seed blocks from test.start (lines 757-761). Accepted: stated. The
    file is pinned by line B and is not edited, so a new line takes its block from the allocation.
  - M2: tools/val_code_rule.py lists seeds.yaml in the training library, so "apply at the first freeze" could break a
    learned-agent line between step 1 and val. The claim that applying early "only moves first episodes" was false.
    Accepted: the timing is now "before the next learned-agent step 1, never between a step 1 and its val launch".
  - M3: the freshness rerun at a freeze would flag every old test report once the working copy holds start 1300, and
    the frozen file's own seeds line trips the declaration rule. Accepted and fixed in experiments/check_test_range_fresh.py:
    a start inside the candidate range is ignored by the implied-index rule, and the package's command carries
    --exclude for the frozen files. Test added. Also from the minor findings: two-integer seed lists are read as ranges
    too, and keys ending in seed_range, _block, _first or _last are seed keys (test added). Governing printout rerun:
    fresh_range_1300_3299_20261207_134653 (fresh). The 132819 printout is superseded.
  - M4: moving the start works for one batch of learned-agent tests only. M5: the moved-out range 1000-1299 loses
    validate.py's and check_seed_file's guard. Accepted: the package now recommends option B (widen to [1000, 3299],
    with a declared first_episode for test launches in train_agent.py, which this session specifies but does not
    write, because it changes the launcher's test guards). Option A (move the start) stays as the no-code
    alternative, with its limits stated.
  - Minor, accepted:
    - "not missing information" became "consistent with a learning shortfall", with no margin test run;
    - "the null cannot fail" became "already seen; low information";
    - the B1 rival is labelled as two point estimates;
    - the blinded-path coverage is called a structural argument;
    - the ledger rule's planner gap is stated;
    - seed blocks are bookkeeping (training resets use 1 000 000 + seed x 100 000 + episode, oc_sac.py TRAIN_SEED_BASE);
    - every frozen preregistration is launched or superseded by a launched later version (checked against the ledger
      here).

## Round 4, about 13:50-14:01: second-pass review of the package

Verdict: REVISE, nothing fatal. Responses to the second-pass findings:
- Weakest claim ("every test, not only the first batch, gets unseen episodes" under B): true only once the declared-
  window rule and the reuse refusal are in every test-tier launcher. Accepted: the package says so.
- Major 1: B's specification left out the planner drivers. sweep_phase_diagram.py evaluates test launches from
  tier.start; sweep_phase_offset.py checks only that a window lies inside the tier. sampling_vs_mixing.py also accepts
  --tier test. Accepted: the specification now covers every launcher that accepts --tier test, plus any later taken to
  it. sweep_phase_diagram.py refuses --tier test without a declared window.
- Major 2: the reuse clause read a field launch records do not have (record_launch writes args only, train_agent.py
  651-663; checked). Accepted: the specification records the window in the launch record before any job starts, and
  derives older windows from args (first_episode and episodes, else the tier's start, 1000, and episodes). Reading
  Claim A's launch records is left to its owner under its blindness rule, with a hand-entered fallback.
- Major 3: under B the freshness command could not clear a test's window once earlier new tests exist. Accepted and
  fixed in experiments/check_test_range_fresh.py: --eval-first and --eval-last check a test's evaluation window apart
  from its training-seed block, with seeds-line declarations against the block and episode declarations against the
  window. A test was added. The allocation now keeps windows (1300-1699) and blocks (1700-1999) apart.
- Major 4: M1 is not resolved under B either (val_selection.py prints from 1000). Accepted: the package states it for
  both options and names the mechanism, each line's own dated selection script with an explicit block.
- Major 5: the M3 unit test passed without the fix, because it put tier outside args. Accepted and fixed. It now uses
  the reports' layout and a second case with a start outside the candidate. A mutation check on a scratch copy (the
  exemption removed) makes it fail, as it should.
- Minor:
  - Cost gate corrected: VAL_CODE_PATHS binds val_commit to a test launch, and tools/val_code_rule.py exempts
    train_agent.py; the only draft naming a val_commit, B1 draft-2, is dropped.
  - The positive control cannot exercise the implied-index rule (stated; unit tests cover it).
  - The allocation is unenforced under A (stated).
  - SHA-256 of the final script recorded.
- Printouts rerun with the final script (2a7479aa76ce32c5891327259dccb781feb1bbc3cb9113d94151b2c33d54dd1a):
  runs/test_prep/fresh_range_1300_3299_20261207_135925 (fresh) and the control fresh_range_1000_1299_20261207_140057
  (140 hits). _134653 and _134816 are superseded.
- File hashes at this point:
  - experiments/check_test_range_fresh.py 2a7479aa76ce32c5891327259dccb781feb1bbc3cb9113d94151b2c33d54dd1a
  - tests/test_check_test_range_fresh.py ec877ede2ee620de1392ffd9357845b06fdfe8983ecda91c7c42e881caa03121
  - experiments/size_value_of_coupling.py 9421a65db1a43fad1257ab56ef589a3744f21b7b55e766f05f7dc9bce751ede4
  - tests/test_size_value_of_coupling.py cb760e3485b9b86fdf41bed096e251679bef1cf49a7630bec4230832753fe9bb
  - Both test files: 16 passed.

## Round 5, about 14:02-14:10: third-pass review of the package

Verdict: REVISE, nothing fatal. The five second-pass points were confirmed addressed; the reviewer traced the window
test and the M3 test. Responses:
- M1: experiments/sampling_vs_mixing.py draws seeds as tier[:replicates] (line 236; checked), so under B it would draw
  the Claim S test's spent seeds from 1000, and it has no evaluation window for the spec to catch. Accepted: B's
  specification now requires a declared seed block for seed-drawing drivers, and the reuse refusal covers seed blocks as
  well as windows, across drivers.
- M2: experiments/sweep_phase_offset.py passes the sweep its arguments without --first-episode (_split, lines 21-26;
  checked), so launch records would place Claim A's second-family windows (declared 1100-1299) at 1000-1199 if derived
  from args. Accepted: the specification now has a hard floor, under which every index and seed below 1300 is spent and
  every new window and block starts at 1300 or later, so no old window has to be derived.
- M3: row 1(b) cited the sizing printout that section 2 called "not used". Accepted: only its N line is under the
  defective rule; its per-cell d, intervals and components are unaffected, and both places say so.
- M4: point estimates without intervals:
  - Row 1(a) now gives the full- and plain-view t-intervals from the V1 text file, says greedy has no interval printed,
    and says the full-view-versus-greedy difference is not measured.
  - Row 2(b) now gives the stage-0 t-intervals against greedy and the crossed Double-DQN interval.
  - Row 3(b) is reworded as a design weakness ("no evidence that the band separates the predictor from a rival"), not
    a measured failure.
- Minor:
  - A declared first_episode line is now read with the file's episodes line as a span. Fixed in
    experiments/check_test_range_fresh.py, with a test.
  - The window rule finds no (first_episode, episodes) pair in any readable file, because sweep_phase_offset.py does
    not record it: the package states that this printout line is vacuous on today's files, as is the implied-index rule
    in the control.
- Scratch test runs of the seeds change (copy of the working tree, targeted tier tests; the whole-file run had stalled
  under a load average near 190 and was stopped by PID):
  - baseline: 76 + 17 passed;
  - option A: 4 failures in the first set, all guards that A removes: validate.py refusing seed 1000 and noise seed
    1001, a train_agent launch-order test on seed 1000, and val_selection's blocks from test.start. The test_system
    subset and option B were still running at the time of writing; results are in the package, section 3a.

## Round 6, about 14:10-14:20: fourth-pass review of the package; the scratch tests

Verdict: PASS (nothing fatal or major left), with minor fixes required before the package goes to the owner. Each was
done:
- Weakest claim (row 1(a), "its learner did not reach the best policy its own view allows"): reworded to the sampled
  policy at the untuned fixed alpha 0.1. The argmax gap (+0.0124 [+0.0037, +0.0212] against +0.0215 sampled, V1 text
  file) is given beside it, and whether a tuned plain view would reach greedy is stated as not measured.
- m1: row 3(b) now prints the val gap with its interval and noise level (-0.0279 [-0.0282, -0.0275], noise 0).
- m2: the script hash was recomputed. It equalled the 140813/140951 printouts' (09dce029...) until the m4 fix below
  changed it, so both ranges are rerun and the package cites the new printouts.
- m3: the sizing printout's provenance is the pre-fix script (SHA-256 6a6cec13..., recorded in the printout), stated
  in the package.
- m4: a declared first_episode with no readable episodes line now fails closed (its span is taken to the end of the
  window checked), and the episodes line may be indented or carry a comment. A test was added, and the window test's
  fixture now declares its span.
- m5: the ledger caveat now names the Claim S test, whose policy seeds the control flags through its report.
- m6: option A's limits now include sampling_vs_mixing.py drawing from 1300 upward.

Scratch tests of the seeds change. These are process facts from a copy of the working tree, not results. Targeted
tier tests, run unchanged, with option A and with option B:
- unchanged: 76 + 17 passed;
- option B ([1000, 3299]): 76 + 17 passed;
- option A ([1300, 3299]): 6 failures, each a guard A removes: validate.py's two refusals, a launch-order test on
  seed 1000, val_selection's blocks, the seed-file relabelling refusal, and one refusal test using seed 1000.
The scratch copy's seeds.yaml was restored after each run. The main tree's seeds.yaml was never touched: one command
whose relative path the permission rule resolved against the main checkout was blocked, and it was redone with
absolute scratch paths.

Note on times: the round headings of this file were first written with estimated times, some ahead of the clock. At
14:19 they were corrected to bounds taken from the modification times of the runs/test_prep/ printouts and the pending
files each round wrote.

Final state at 14:20:
- Printouts: governing runs/test_prep/fresh_range_1300_3299_20261207_141713 (fresh); control
  fresh_range_1000_1299_20261207_141843 (140 hits). Both are from script 5234bd1d77c6016bfd9ff7e0f6be3d6d23627fae6653bac5e9f1b8f85057b2b8.
- File hashes:
  - tests/test_check_test_range_fresh.py d96045df7f053a6e1a829bf85a162a99b2d8dd60c28e0bd51b65f77d9d5e9d54 (13 tests);
  - experiments/size_value_of_coupling.py 9421a65db1a43fad1257ab56ef589a3744f21b7b55e766f05f7dc9bce751ede4;
  - tests/test_size_value_of_coupling.py cb760e3485b9b86fdf41bed096e251679bef1cf49a7630bec4230832753fe9bb (5 tests);
  - 18 passed together.
- Outcome of the preparation: no test is ready to freeze. Package: pending/2026-12-07-test-launch-package.md.
