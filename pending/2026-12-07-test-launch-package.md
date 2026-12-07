# Test-launch package, 2026-12-07

For the owner. Prepared by the test-launch preparation session; the round-by-round record is
decisions/2026-12-07-test-preparation.md. Nothing here is frozen, committed, approved or launched. Every number is read
from the runs/ file named beside it; figures derived by arithmetic and cost estimates are labelled as such.

## Bottom line

No candidate confirmatory test is ready to freeze today. Each was put to an adversarial reviewer briefed as a hostile
NeurIPS main-track reviewer. Each failed on worth or severity, or is not yet in a state to review. So this package has
no preregistration to freeze, no approvals file to create and no launch to order. What it does carry:

- the verdict and reasons for each candidate;
- a seeds.yaml change with two options, checked fresh, to be applied before the next learned-agent line's step 1;
  the recommended option needs a launcher change, specified here and not written;
- the conditions under which each line becomes worth a test.

## 1. Verdicts

| # | Candidate | Verdict | Deciding reasons (detail and file evidence in the decisions file) |
|---|---|---|---|
| 1 | Value of the occupancy coupling (learned agents, full view against the plain memoryless view) | Withdrawn after review (REVISE, or DROP without a history-aware arm). Not freezable this week. | (a) In-class reference. At (lam 0.9, delay 3), noise 0, 12 000 decisions, 10 dev seeds: full-view SAC 0.1355 [0.1282, 0.1428], plain-view SAC 0.1570 [0.1512, 0.1628] (95% t-intervals over seeds), and the memoryless greedy heuristic, a policy the plain view can represent, 0.1358 (a mean over the same 10 episodes; no interval printed) (runs/value_of_coupling/ablation_20261207_093554_2835319.txt). So the plain view's sampled policy at the untuned fixed alpha 0.1 trails a reference it can represent. Under argmax evaluation the gap is smaller, +0.0124 [+0.0037, +0.0212] against +0.0215 sampled (same file), and whether a tuned plain view would reach greedy is not measured. Whether full-view SAC and greedy differ is not measured. The draft had no rule to separate missing information from a learning shortfall, so the gap at that cell cannot be attributed to either. At (0.8, 1) greedy (0.1665) is above the full view's interval. (b) Missing comparator. Whether the learned agents' gap appears is an empirical question: at noise 0.2 the plain view fails less for SAC, -0.01235 [-0.01935, -0.00536] and -0.02336 [-0.03214, -0.01457], crossed intervals (runs/test_prep/vc_sizing_20261207_131403.txt; its per-cell d and intervals are unaffected by the count-rule defect, which concerns only its N line). The comparator that would make the answer informative, a history-aware or recurrent agent, is missing; the project's triage marks it as must-run, and adding it is the owner's call. (c) Seven major defects; these are in the decisions file. |
| 2 | Claim B noise regime, as a null with Double-DQN, Munchausen-DQN and greedy | DROP | (a) Low information. Line B's test-tier noise-0.2 secondary already has its 90% interval inside +/- m (runs/line_b/score_line_b_20261130_142814.txt); it has been seen, and it carries no verdict word because L* was qualified at noise 0 only. (b) Shared deficit. On 40 dev seeds at 48 000 decisions, OC-SAC minus greedy is +0.01942 [+0.01778, +0.02107] and SAC minus greedy +0.02162 [+0.02043, +0.02282] (t over seeds, runs/oc_sac_improvement/noise_gap_stage0_20261207_010633.txt); Double-DQN minus OC-SAC is -0.0138 [-0.0185, -0.0091] (crossed, runs/oc_sac_improvement/table_20261207_093752.txt). So "equivalent within m" would mostly measure the deficit both SAC agents share. (c) No test-tier path. The comparators cannot run at val or test: experiments/train_comparators.py accepts dev only. |
| 3 | B1 as a test of the predictor (H2) | DROP | (a) Uniform prediction. At alpha 3 the predictor's own OC-SAC policy is uniform over mechanisms on all three held-out structures: class entropy 2.1970, 2.3021 and 2.3023 against log 9, log 10 and log 10 (runs/predict/predict_20261130_202615_76012.json, _202647_76085.json, _202718_76154.json). (b) No evidence that the band separates the predictor from a rival that trains nothing. On (8, 5, 4, 2, 1) the point estimate of uniform over mechanisms minus uniform over drugs (dev episodes, runs/oc_sac_improvement/comparators_20261207_004258_18713.json) and the val gap at matched alpha 3, noise 0, -0.0279 [-0.0282, -0.0275] over 10 val seeds (runs/val_selection/selection_48000.txt line 61), are within a factor of 2 of each other. These are two point estimates on different episode sets and tiers, the rival without an interval, so this is a design weakness, not a measured failure. (c) No usable alpha. No grid alpha gives a predicted gap above m where both agents learn. |
| 4 | Claim A-acc | Not prepared here; owned by the Claim A agent; not freezable today | Its own review says do not freeze as written. Its dev cells are running. Its design n, from 400 to 1 000 test episodes per cell, is fixed by a rule after those cells land (decisions/2026-12-07-claim-a.md). |
| 5 | Claim S at test tier | Not ready, dev work first | (a) The certification is seedless and deterministic, so held-out seeds protect nothing. (b) The adaptive regime is not established on dev. (c) The one meaningful design, a population drawn by a frozen sampler, has no sampler, no declared distribution in code and no dev pilot. (d) No Claim S script runs at test tier. |
| 6 | OC-SAC regime tests (constrained budget; measured instance) | Not prepared | Design 2's pre-training check passed under its pre-fixed rule (runs/cost_budget_check/measured_instance_check_20261207_133438.txt). The price appears only at alpha 1, drug minus mechanism +0.00741, where both schedules fail 0.171-0.179 against about 0.099 near the optimum, and a tie is predicted at the tuned optimum. Those are the forms dropped for B1 and Claim B, and no dev agent cell (D2-a, D2-b) has run. Design 1 has no check output at 14:20. |

## 2. Files to commit (this session's; none is a preregistration, so committing them freezes nothing)

- experiments/check_test_range_fresh.py and tests/test_check_test_range_fresh.py: the freshness check for a candidate
  test range, whole or as a training block and an evaluation window apart (13 tests).
- experiments/size_value_of_coupling.py and tests/test_size_value_of_coupling.py: the value-of-coupling sizing, kept
  as the provenance of its printout, with the count-rule defect the review found now fixed (5 tests).
- runs/test_prep/ (added by the scripts; new files only):
  - fresh_range_1300_3299_20261207_141713.txt and .json: the governing freshness printout. Its script SHA-256 is
    5234bd1d77c6016bfd9ff7e0f6be3d6d23627fae6653bac5e9f1b8f85057b2b8, the file's at 14:20; recompute before
    committing.
  - fresh_range_1000_1299_20261207_141843.txt and .json: the positive control.
  - Earlier printouts of the same check, each superseded by a later fix and kept:
    - _131526 (range 1300-2299);
    - _132626 (read its own earlier printout);
    - _132819 (before the M3 fix);
    - _134653, _135925 and _140813 (before separate windows and declared spans);
    - the controls _134816, _140057 and _140951.
  - vc_sizing_20261207_131403.txt and .json: written by the pre-fix script (SHA-256 6a6cec13..., recorded in the
    printout), not by the file being committed. Its N line is under the pre-fix count rule and is not used; its
    per-cell d, intervals and variance components do not depend on the count rule and are cited in section 1.
- pending/2026-12-07-value-of-coupling-test-draft.yaml: withdrawn, kept with a status header as the version the review
  read.
- decisions/2026-12-07-test-preparation.md and this file.

## 3. seeds.yaml change (owner path; not applied). Two options; B is recommended

Both options give new tests training seeds and evaluation episodes in [1300, 3299], the range checked fresh below.

### Option B, recommended: widen the tier, and every test-tier launch declares its own evaluation window

```diff
--- a/seeds.yaml
+++ b/seeds.yaml
@@
 dev:  [0, 99]
 val:  [100, 199]
-test: [1000, 1299]
+test: [1000, 3299]
```

B needs a code change in the same commit. This session has specified it but not written it: it changes the test
guards of every launcher, so it is the owner's to approve, and then it needs its own tests and review.

The specification:
1. Scope. Every launcher that accepts --tier test today: experiments/train_agent.py, experiments/sweep_phase_diagram.py,
   experiments/sweep_phase_offset.py and experiments/sampling_vs_mixing.py. Also any launcher later taken to the test
   tier: train_mdp_ablation.py, train_comparators.py, sweep_value_of_coupling.py and claim_s_fresh.py accept dev only
   today. The shared rule belongs beside check_test_launch.
2. Declared window and seed block. At --tier test, a launcher that evaluates episodes requires `first_episode:` and
   `episodes:` lines in the preregistration and evaluates on eval_seed(first_episode + e), e < episodes;
   sweep_phase_diagram.py refuses --tier test without them, and sweep_phase_offset.py's --first-episode must equal
   first_episode. A launcher that draws seeds from the tier requires a declared seed block. sampling_vs_mixing.py takes
   tier[:replicates] today (line 236), which under B is 1000 upward, the Claim S test's spent seeds.
3. A hard floor. Indices and seeds below 1300 are spent in every case: every test window and seed block starts at 1300
   or later. Deriving old windows from launch records is not enough on its own: sweep_phase_offset.py removes
   --first-episode before the sweep's parser, so its records would place Claim A's second-family windows (declared
   1100-1299) at 1000-1199.
4. Recorded window and block. The window (first_episode, episodes, evaluation_episode_seeds) and the seed block are
   written into the launch record before any job starts. Today's launch records carry only args (train_agent.py
   record_launch, lines 651-663).
5. Reuse refusal. The launcher refuses a window or a seed block that leaves the tier, falls below the floor, or meets
   any earlier test launch's recorded window or block, of any driver. Above the floor no older record exists, so
   nothing has to be derived from old args. The refusal reads launch records only, which carry no outcomes.
6. Selection printouts. experiments/val_selection.py builds test seed blocks from test.start (lines 757-761); under B
   that prints 1000 upward, spent. It is pinned by line B's frozen file and is not edited. Every new learned-agent line
   takes its seed block and window from the allocation below, written by its own dated selection script. That script is
   a code item of the line, not of this change.

Why B:
- The spent range 1000-1299 stays inside the test tier, so experiments/validate.py and check_seed_file keep refusing it
  as non-test seeds.
- Once items 1-5 are in every test-tier launcher, every test gets an evaluation window and seed block no earlier test
  launch has used, not only the first batch. Until then B gives no such guarantee.

When B can be applied. VAL_CODE_PATHS binds a preregistration's val_commit to its test launch
(train_agent.py check_test_fingerprint), so changing train_agent.py breaks any draft holding a val_commit that waits
for its test launch. Today the only draft naming one is B1 draft-2 (line B's 2b431fbe, as an option), which is dropped.
tools/val_code_rule.py exempts train_agent.py between step 1 and val, but it lists seeds.yaml in the training library
(see "When to apply").

### Option A: move the tier's start, no code change

```diff
--- a/seeds.yaml
+++ b/seeds.yaml
@@
 dev:  [0, 99]
 val:  [100, 199]
-test: [1000, 1299]
+test: [1300, 3299]
```

This works because train_agent.py and sweep_phase_diagram.py evaluate test launches on eval_seed(tier.start + e). Its
limits:
- Only one batch of tests gets fresh episodes. Every later one evaluates on 1300 upward again, after an earlier test's
  outcomes there are seen.
- Seeds 1000-1299 leave every tier, so validate.py and check_seed_file would accept them. The tier hook blocks
  --seeds-file on agent-run launches, but a direct run is not hooked.
- Nothing enforces the allocation: train_agent.py allows up to len(tier) = 2 000 episodes, and sampling_vs_mixing.py
  would draw its seeds from 1300 upward (tier[:replicates]), not from the 3000-3299 block.
Under either option, val_selection.py's printed blocks are unusable for new drafts (item 6 above).

### Freshness

For a whole new tier, one range as both training seeds and evaluation indices:

    .venv/bin/python experiments/check_test_range_fresh.py --first 1300 --last 3299

For one test inside a tier that earlier new tests have used (option B), its own training-seed block and evaluation
window are checked apart, with the files being frozen excluded:

    .venv/bin/python experiments/check_test_range_fresh.py --first <block first> --last <block last> \
        --eval-first <window first> --eval-last <window last> --exclude <files being frozen>

Result in runs/test_prep/fresh_range_1300_3299_20261207_141713.txt (script SHA-256 5234bd1d...):
FRESH yes. The check found:
- no overlap with dev or val;
- 0 hits in 416 JSON files under runs/: no training seed in [1300, 3299]; no evaluation episode seed in [11300, 13299];
  no two-integer seed range reaching either; no (first_episode, episodes) window and no (tier, episodes) pair reaching
  an index in the range;
- the tier's start was 1000 in both committed versions of seeds.yaml;
- no seeds or episode declaration in preregistrations/ or pending/;
- every ledger test slug's seeds line outside the range;
- the two unparseable files (both known owner items) carry no number of the range outside strings.

Positive control, runs/test_prep/fresh_range_1000_1299_20261207_141843.txt: the spent range reads not fresh, with 140
hits from explicit seeds, and line B's three slugs. The implied-index rule cannot fire in that control (start 1000 lies
inside the range checked); it is exercised by the unit tests only, one of which fails when the M3 fix is removed
(checked on a scratch copy).

What the check does not cover:
- The 47 files under runs/claim_a/ and runs/phase/phase_20261126_* were not opened (Claim A's blindness rule). They are
  covered by a structural argument, not a scan: every launcher refuses more episodes than its tier holds, and the old
  test tier ended at 1299. The Claim A agent can run the command over its own paths.
- A declared `first_episode:` line is read with the file's `episodes:` line as a span; without a readable one the check
  fails closed, taking the span to the end of the window checked.
- No JSON file outside the blinded paths carries a (first_episode, episodes) pair, because sweep_phase_offset.py does not
  record --first-episode. The printout's "no window" line is therefore vacuous on today's files, like the implied-index
  rule in the control; both rules are exercised by the unit tests.
- The ledger rule reads `seeds:` lines only. Tests whose seeds are declared otherwise (the planner tests; the Claim S
  test, whose policy seeds the control flags through its report, not its ledger line) are covered by the scan alone.
- Training resets draw env seeds 1 000 000 + seed x 100 000 + episode (ocmdp/agents/oc_sac.py TRAIN_SEED_BASE). Seed
  blocks never meet evaluation episodes, so keeping blocks apart is bookkeeping, needed because check_test_seeds
  refuses reuse.

### When to apply

Before the next learned-agent line's step 1. tools/val_code_rule.py lists seeds.yaml in the training library, so a
change between a step 1 and its val launch makes the val launch refuse. Never between those two. A planner-only line
(Claim A-acc) can take it at any time before its freeze. Every frozen preregistration is either launched, per the ledger,
or superseded by a later dated version that launched, so no frozen launch waits on today's seeds.yaml.

### Allocation inside [1300, 3299]

Non-overlapping, so the per-test check above can clear each test. A proposal: each preregistration names its own, and
nothing here reserves anything by itself.
- Evaluation windows of learned-agent tests: 1300-1699, a window per test. Under option A every test's window is
  1300 + e.
- Training-seed blocks: 1700-1999, a block per test.
- Claim A-acc evaluation episodes: 2000-2999, via experiments/sweep_phase_offset.py --first-episode 2000. That is room
  for its planned n up to 1 000, and the script accepts a window inside the tier.
- A future Claim S population draw: 3000-3299.

Gap to know about: experiments/train_agent.py check_test_seeds checks reuse only against earlier launch records whose
id starts with train_ (line 563). Option B's item 4 is the window analogue; seed reuse across drivers needs the same
widening.

### 3a. Test suite with the change applied (scratch copy of the working tree, not this tree)

The repository's tests that name the test tier's numbers were run three times in a scratch copy of the working tree:
unchanged, with option A's line, and with option B's line. These are tests/test_launch_fixes.py, test_score_line_b.py,
test_line_b_secondaries.py, test_line_b_class_entropy.py, test_claim_a_second_test.py, the validate.py tier test of
test_checker_fixes.py, val_selection's seed-block test, and the five tier and seed-file tests of test_system.py. The
whole files were not run: under a load average near 190 from other sessions the whole-file run stalled and was stopped.
These are process facts from that copy, not results.

- Unchanged: 76 and 17 passed.
- Option B (test: [1000, 3299]): 76 and 17 passed. B's code change is not written, so its own tests do not exist yet.
- Option A (test: [1300, 3299]): 6 failures, each a guard that A removes:
  - validate.py's refusal of seed 1000 and of noise seed 1001 (two cases);
  - train_agent's launch-order test on seed 1000;
  - val_selection's blocks from test.start;
  - test_system's refusal of a seed file relabelling 1000-1099 as dev;
  - a test_system refusal test run with seed 1000.
  Option A would need those tests rewritten. The validate.py and seed-file refusals among them are exactly the
  protection A gives up.

## 4. Approvals files the owner must create

None today. When a test is frozen, it needs approvals/<slug>.ok with the frozen file's own stem; only the owner
creates it.

## 5. Order of launches

None today. Under option B, once its launcher change is in, tests freeze and launch in any order, each on its own
declared window. Under option A,
freeze every learned-agent test that will share tier.start's episodes in one commit, before any of them launches. Only
that batch gets fresh episodes.

## 6. Costs

- This session: local scripts and the scratch test runs only, a few CPU-hours on this machine at most. No cluster time
  and no ledger line; the scripts are not launchers.
- Spend avoided by the drops. These are estimates, not measured; the bases are each draft's own compute field.
  - The value-of-coupling test: about 3-4.5 kSU of hpc-a (1 080 val runs and 960 test runs at 48 000 decisions).
  - B1: 60 runs at 48 000 decisions.
  - The Claim B noise null: 180 val runs, at least 160 test runs, and DQN grids it never specified.

## 7. What would make each line worth a test (owner decisions first)

1. Value of coupling:
   - The owner decides on a history-aware comparator (the plain view plus the agent's own last H quarters of
     prescribing, or a recurrent agent) and on Double-DQN on both views. Both are adding comparators.
   - Then dev cells at 48 000 decisions, with an in-class-reference rule fixed before they run (greedy and the tuned
     rotation, at every noise level), a width-matched control (for example kappa 0 at (0.9, 3)), and pairing hashes
     over network weights only.
   - Then a new dated draft: both critic constructions in the candidate set; a "shown immaterial" verdict; noise 0.2
     kept cell by cell under rule B7; the driver and scorer under the val_commit invariance.
   - VC-s0.0 and VC-s0.2 (running at the time of writing) should be read against the in-class references.
2. Claim B noise, only if all of these hold:
   - the SAC family's noise deficit is closed and confirmed on dev seeds 20-39;
   - L* is qualified at noise 0.2;
   - the regime keeps the tuned entropy above the bias bound;
   - the DQN family runs at val and test through the test-tier guards, on a CLAUDE.md grid;
   - the draft uses a TOST hypothesis, both critic constructions, upper-bound sizing and fresh episodes.
3. B1: only in a regime where randomising is optimal at the tuned temperature (OC-SAC design 1 is the candidate). It
   needs a no-training rival predictor fixed beforehand and a band only one of the two can pass.
4. Claim A-acc: the Claim A agent's freeze / revise / retire recommendation, after its dev cells and deciding gate. If
   it freezes, its first episode comes from the allocation above.
5. Claim S, in order:
   - commit and clean reruns of the certification and the adaptive run;
   - a frozen sampler over a declared distribution, with distance-based freshness;
   - a dev pilot with hashed predictions;
   - a population rule that can fail: M >= 3 with a three-mechanism drug at lam away from 0, or sign agreement with
     G2 where the certified zeros say G2's root misplaces the zero (0.965 to 1.0 times the root on six instances,
     runs/sampling/score_claim_s_certify_20261207_124312_44529.txt). For M = 2 at small lam, Corollary 8.3 already
     gives the sign.
6. OC-SAC designs:
   - Design 1 (budget): its pre-training check runs and passes.
   - Design 2 (measured instance): its dev cells D2-a and D2-b run.
   - Either: a draft only if the dev evidence shows a reason to expect an informative outcome at the tuned temperature,
     beyond an entropy-dominated gap or a predicted tie, with every comparator able to run at val and test.
