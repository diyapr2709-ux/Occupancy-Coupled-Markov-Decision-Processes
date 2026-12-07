# Occupancy-coupled MDPs: what was tested and what came out, 6 December 2026 (draft)

Draft for the owner. It refreshes report/2026-11-29-results-report.md, which stays as written, and adds the three
preregistered results that landed after it: Claim A's second family (2026-11-29), Claim S's frozen test (2026-11-29) and
line B's scored test (2026-11-30). Every number is read from a file under `runs/` cited beside it; the traceability
check run on this draft is in pending/2026-12-06-remediation-tracker.md (item R-03).

**Approval marks.** A quotation marked [approved] was approved by the owner at the source named. A quotation marked
[preregistered] is a frozen preregistration's or scorer's fixed sentence whose use the owner has not yet approved.
Every paragraph or bullet marked [not approved] was drafted for this report and is not owner-approved; the mark covers
every sentence in it. Nothing here is a claim worded by the owner. A run-auditor and an adversarial reviewer read the
first version of this draft on 2026-12-06; their findings are applied here (tracker R-03), and a second pass on this
version is owed before any of it leaves the machine.

## 1. What stands on 6 December

- **Claim A, first held-out test: inconclusive.** [not approved] Unchanged since 29 November (section 3.1).
- **Claim A, second held-out family: the preregistered test passed.** On 40 held-out lines at two settings chosen from
  18 for theory-null disagreement, the blind theory placed the noise crossings closer than a kappa-blind carry-over null
  (D's [1.25, 98.75] interval [-1.4805, -0.8902], runs/claim_a/2026-11-29-claim-a-second-family/primary.json). Every crude variant of the theory also passes this rule, so the
  result does not show that the closure is accurate (section 3.2). [not approved]
- **Claim S, accuracy of the second-order closed form (open loop, one-hot C, long run): the preregistered test passed
  under the owner's reading of FREEZE, accepted after the verdict was read**; under the literal run_order the run is
  "not completed". It checks the approximation's accuracy only, in a regime where a development diagnostic from
  uncommitted code had already found it accurate (preregistrations/2026-11-29-sampling-closed-form.yaml, severity), and
  does not test the proposition's identity, sign or zero (section 3.3). [not approved]
- **Line B, OC-SAC against drug-entropy SAC tuned at parity on (8, 5, 4, 2, 1): "equivalent" within m = 0.01** (mean d
  -0.0001, 90% interval [-0.0006, +0.0005], runs/line_b/score_line_b_20261130_142814.txt), with both preregistered flags, "both near the reference" and "entropy
  against effectively none". Val selected near-floor temperatures for both agents, and this outcome was foreseeable from
  the val printout read at freeze. OC-SAC did not fail less than SAC on this instance. Under the preregistration this
  licenses no sentence about entropy over mechanisms against entropy over drugs (section 3.4). [not approved]
- **The claims ladder**: rung 1's verdict is "not reproduced" and no later rung was stood on; line B's test-tier run
  departed from the ladder's order (section 4). [not approved]

## 2. The setting, in brief

As in report/2026-11-29-results-report.md section 2. Seeds come in three tiers (seeds.yaml): dev 0-99, val 100-199,
test 1000-1299. Line B's three test arms trained on test seeds 1000-1009, 1010-1019 and 1020-1029 and were evaluated on
the test tier's first ten episodes (field evaluation_episode_seeds of runs/train/train_20261130_102133_2588700.json,
_102152_1697314 and _102232_4114525; seeds in their launch records under runs/train/launches/); Claim S drew its
sequences with policy seeds 1000-1039 (runs/sampling/sampling_20261129_204935_1498815.json); Claim A's two tests used
every test-tier evaluation episode (decisions/2026-11-30.md line 40; pending/2026-11-30-claim-a-next-test-design.md line
14). [not approved]

## 3. Results

### 3.1 Claim A, first held-out test (preregistered; unchanged)

The approved sentence, with disclosures D1-D5 of report/2026-11-29-results-report.md section 3.1, three of which await
re-approval there:

> On these 40 held-out lines the test was inconclusive at n = 100 episodes per cell: E − E_null 95% interval [−0.0410, 0.0237] contains 0; the resolution on D was 0.707 SD* / Delta_min = 4.12.

[approved, decisions/2026-11-28.md lines 683-698, flagged by the owner for a follow-up review with a collaborator that
has not happened; disclosures D1, D4 and the verdict wording await re-approval; "the resolution on D" is the template's
word for r, a first-order upper bound (resolution.json, field kind), not a measured precision] Source:
runs/claim_a/2026-11-27-claim-a-boundary-kappa-3/primary.json (E_minus_E_null_ci95) and resolution.json (r).

### 3.2 Claim A, second held-out family (preregistered; scored 2026-11-29)

**Design.** Two settings at kappa 0.8 with delta 0.05 and 0.1, 40 held-out lines, chosen from 18 candidate settings by
a gate on theory-null disagreement written after the first test's outcome; primary D = E - E_null with its [1.25, 98.75]
percentile interval, one-sided level 0.0125 (preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml and
-k08-d01-2.yaml). [not approved]

**The preregistered sentence_pass**, with the scorer's interval (runs/claim_a/2026-11-29-claim-a-second-family/primary.json,
field D_interval; the review licensed this sentence, decisions/2026-11-29.md line 298):

> On the 40 held-out lines at (kappa, delta) = (0.8, 0.05) and (0.8, 0.1), horizon 40, the blind theory placed the noise crossing of planned_once_minus_greedy closer to the measured crossing than the carry-over null did: D = E - E_null, 97.5% percentile interval [-1.4805, -0.8902], lies below 0. The second of two preregistered held-out tests passed; the first was inconclusive. The second family was chosen from 18 candidate settings for theory-null disagreement.

[preregistered]

**Numbers** (runs/claim_a/2026-11-29-claim-a-second-family/primary.json and
runs/claim_a/2026-11-29-claim-a-second-family/null_as_theory.json): D = -1.1652,
[1.25, 98.75] interval [-1.4805, -0.8902], verdict_d5 "pass", 10000 resamples at seed 0. Secondary, against the margin
log sqrt 2 = 0.3466: the theory's median error E = 0.0226, 95% interval [0.0079, 0.0658], "pass"; the null scored as if
it were the theory, E_null = 1.1878, 95% interval [0.9552, 1.4530], "fail". [not approved]

**Censoring** (runs/claim_a/2026-11-29-claim-a-second-family/descriptives.json, field censoring): measured crossings lie
above the grid on 18 of 40 lines, below it on 1 and inside on 21; the theory's are above on 15 and inside on 25; the
null's are below on 2 and inside on 38. 15 of the theory's errors are 0 only because theory and measurement are both
censored at the 0.8 cap (the null's: 1). D's sign is the result; the review finds its size is set by the cap, so the
size is not interpreted. The replication unit is 200 episodes, not 40 independent lines. [not approved]

**What the pass does not show.** [not approved]
- Every crude variant of the theory scored on the same reports also passes D5 (exploratory, post hoc on test data,
  approved by the owner before it ran, decisions/2026-11-29.md line 311;
  runs/claim_a/2026-11-29-claim-a-second-family-exploratory/): D intervals gain x0.6 [-1.1851, -0.5657], x0.75
  [-1.3613, -0.7539], x1.25 [-1.3147, -0.7563], x1.5 [-1.1648, -0.6090], no-fold [-1.2739, -0.7613]. Against the margin,
  the secondary E clause passes for the theory and for x0.75, x1.25 and no-fold, is inconclusive for x0.6 and x1.5, and
  fails none. Variant E values with marginal 95% intervals: x0.6 0.3246 [0.2572, 0.4200], x0.75 0.1497 [0.0719, 0.2244],
  x1.25 0.1980 [0.1302, 0.2417], x1.5 0.3429 [0.2769, 0.3938], no-fold 0.2224 [0.1220, 0.2753]; all lie above the
  theory's 0.0226 [0.0079, 0.0658]. No paired theory-minus-variant comparison was preregistered or computed. The test
  therefore separates a kappa-aware theory from a theory-free null, not an accurate closure from a crude one.
- Multiplicity: the second test exists because the first did not pass, so the procedure as run bounds the familywise
  error at 0.0375 (0.025 for the first test plus 0.0125 for the second; decisions/2026-11-29.md, adversarial review),
  not 0.025; "familywise 0.025" is not said. The frozen file's own text says 0.025.
- The 40 lines share one kappa and one null across settings; the severity clause cannot fail by construction;
  shared-side censoring counts as a hit here and was called an artefact in the first test (decisions/2026-11-29.md,
  same review).
- Not licensed: generalisation beyond these settings, "the theory is accurate" as a confirmed result, placement on lines
  without an interior measured crossing, a familywise 0.025, anything about Claim B.

### 3.3 Claim S, accuracy of the second-order closed form (preregistered; scored 2026-11-29)

**Design.** Open loop, one-hot C, one drug drawn per quarter from a stationary mix: the second-order closed form's
prediction of the long-run sampled-minus-mixed failure gap is compared with simulation on 24 mean-field cells held out
from development, 40 fresh replicate sequences; pass if the 95% interval of the pooled measured-to-predicted ratio rho
lies inside [0.95, 1.05] and no cell's Bonferroni ratio interval lies entirely outside [0.85, 1.15]
(preregistrations/2026-11-29-sampling-closed-form.yaml). No learned agent takes part. The preregistration says of the
proposition's identity, sign and zero: "This test does not establish them". [not approved]

**The preregistered sentence**, with the scorer's interval (runs/sampling/score_sampling_20261129_204935_1498815.txt):

> On 24 held-out mean-field cells and 40 fresh random sequences, the second-order closed form predicted the pooled long-run effect of drawing one drug per quarter within 5% (95% interval of the measured-to-predicted ratio [0.9857, 1.0064]), and no cell departed from it by more than 15%.

[preregistered; the run-auditor's wording note applies: the last clause is an interval rule, so where the sentence is
used it should read "every cell's Bonferroni interval of its ratio lay inside [0.85, 1.15]", which
runs/sampling/score_sampling_20261129_204935_1498815_cells.json supports: the 24 per-cell intervals span 0.9266 to 1.0566]

**Numbers.** rho = 0.9961, 95% interval [0.9857, 1.0064], margin 0.05; 0 cells off the [0.85, 1.15] band
(runs/sampling/score_sampling_20261129_204935_1498815.txt). Descriptive, and not a test of the sign, which the design
does not test: 24 of 24 cells have a Bonferroni upper bound on the gap below 0 (same file). [not approved]

**Disclosures.** [not approved]
- FREEZE: the report ran at 3467854, the commit that adds only the approval file to 461a508. Under the literal
  run_order (step 3, "its git commit is FREEZE") the run is "not completed"; the pass is conditional on the owner's
  reading that 3467854 is FREEZE, accepted by committing pending/2026-11-29-claim-s-freeze-reading.md in d825d60
  (decisions/2026-11-30.md). That note was written after the verdict was read, and the session applied the reading
  before asking.
- Outcome-informed design: the margin 0.05, the cell band 0.15 and the 40 replicates were set after the development
  reports were read; the held-out kappa cap of 0.2 sits below kappa 0.3, where a scratch check had found truncation
  error, and the frozen severity text dropped the sentence that said so (decisions/2026-11-29.md, adversarial review).
- The scorer's optional --json mode crashed on a numpy integer and left an empty file,
  runs/sampling/score_sampling_20261129_204935_1498815.json (0 bytes), which the runs/ rule keeps; the per-cell values
  are in the _cells.json beside it, written by the pinned score() function.
- The corner kappa 0.2, delta 0.07, lam 0.9 has relative errors +0.0100 and +0.0125 on the two structures, the largest
  of the 24 (_cells.json). At the Bonferroni level 0.05/24 its two ratio intervals, [0.9703, 1.0096] and
  [0.9691, 1.0060], contain 1; whether a bias of about 1% exists there was not tested against any margin.
- Not licensed: the exact identity, the sign by the Harris inequality, the zero at lam = 0, delay or class-mass
  independence, other regimes, the 40-quarter episode, closed loop, agents, Claim B; and the words "confirmation",
  "held-out validation" or "verified proposition".

### 3.4 Line B: OC-SAC against drug-entropy SAC tuned at parity (preregistered; scored 2026-11-30)

**Design.** Class sizes (8, 5, 4, 2, 1), training length L* = 48 000 decisions, each agent at its own val selection
(OC-SAC fixed temperature 0.03, SAC fixed 0.1, both with the coupled critic), test seeds 1000-1009, 10 evaluation
episodes; primary d = OC-SAC minus SAC in the stochastic policy's expected failure rate at noise 0; "equivalent" if the
95% interval contains 0 and the 90% interval lies inside (-0.01, 0.01); two companion arms train both agents at one
agent's selection, descriptive unless the tuned verdict is "lower" or "higher"
(preregistrations/2026-11-29-line-b-primary.yaml, -matched-oc-sac.yaml, -matched-sac.yaml). Claimed as nothing new; run
on a self-built toy with one comparator, drug-entropy SAC. [not approved]

**The scorer's verdict sentence** (runs/line_b/score_line_b_20261130_142814.txt), never quoted without both flags:

> OC-SAC and drug-entropy SAC tuned at parity, on (8, 5, 4, 2, 1), at L*, are equivalent within m = 0.01 in the stochastic policy's expected failure rate: the 90% interval of the mean paired difference lies inside (-0.01, 0.01) and its 95% interval contains 0.

Flags: "both near the reference"; "entropy against effectively none (B_i below m for oc-sac)". [preregistered]
Under the preregistration's outcome_licensing, "equivalent" licenses no sentence about entropy over mechanisms against
entropy over drugs, and the matched arms are descriptive output, never inference. "At equal treatment cost" was not
tested: every policy gives one drug per quarter and no drug cost is modelled. [not approved]

**Primary numbers** (runs/line_b/score_line_b_20261130_142814.txt): floor U - R = 0.1262 at noise 0, PASS; mean d
-0.0001, 95% interval [-0.0007, +0.0006], 90% interval [-0.0006, +0.0005] over 10 seeds, IQM -0.0002, probability that
an OC-SAC run fails less than a SAC run 0.570, OC-SAC lower on 7 of 10 seeds, exact sign-flip p = 0.8418; each agent
learned on 10 of 10 seeds (Clopper-Pearson 95% interval [0.692, 1.000]), none diverged; each agent's share of the
replanner's gain 0.970 (OC-SAC [0.965, 0.976], SAC [0.966, 0.974]). Noise 0.2, secondary without a verdict word: mean d
-0.0002, 95% interval [-0.0060, +0.0056], IQM -0.0003, probability 0.540, OC-SAC lower on 5 of 10 seeds. Matched arms,
descriptive: both at 0.03, mean d +0.0004, 95% interval [-0.0017, +0.0026], IQM -0.0003, probability 0.520, lower on 5
of 10; both at 0.1, mean d -0.0001, 95% interval [-0.0013, +0.0011], IQM +0.0004, probability 0.400, lower on 3 of 10.
[not approved]

**Each agent's mean and the preregistered reference rows on the same episodes** (same file; the agents' intervals are
over 10 seeds, the references' over 10 episodes of one deterministic policy). [not approved]
- Noise 0: OC-SAC 0.1308 [0.1301, 0.1315], SAC 0.1308 [0.1303, 0.1313], tuned cycling 0.1331 [0.1304, 0.1359], myopic
  greedy 0.1672 [0.1647, 0.1697].
- Noise 0.2: OC-SAC 0.0758 [0.0716, 0.0801], SAC 0.0760 [0.0720, 0.0801], tuned cycling 0.1215 [0.0905, 0.1525], myopic
  greedy 0.0557 [0.0408, 0.0705]. Myopic greedy's share of the replanner's gain there is 1.137 [1.050, 1.225], so
  "learned" at noise 0.2 is a bar a myopic policy clears.

**Why the verdict carries little information about either entropy space** (adversarial reviews of 2026-11-30,
decisions/2026-11-30.md line 146, and of this draft; numbers from runs/line_b/secondaries_20261206_191455.txt and
runs/line_b/class_entropy_20261130_142814.txt). [not approved]
- The equivalence clause could practically not fail. m = 0.01, 0.079 of U - R (score file), exceeds both agents'
  headroom above the planner references in the primary arm (+0.0036 to +0.0038); the val printout read at freeze already
  placed the two selections 0.0003 apart (runs/val_selection/selection_48000.txt, means 0.1281 and 0.1284 at noise 0);
  no proposal tied the margin to clinical relevance (the preregistration's equivalence_margin note).
- Ceiling: for d to reach -m, OC-SAC's mean would have had to sit 0.0062 below the every-quarter replanner, a
  multi-start planner whose optimality is not certified. In discounted failure both agents sit at the replanner (shares
  1.003 [0.994, 1.011] and 0.997 [0.990, 1.004]). The ceiling exclusion was "None".
- Entropy: the realised shares alpha (mean evaluation entropy - H_floor) / reward_scale at test are 0.0001 for OC-SAC and
  0.0124 for SAC, the latter above m; SAC's counts within-class nats, which cannot move failure on one-hot C
  (disclosures_at_freeze, T5), and its class-only share is not measured.
- Class entropy at evaluation, noise 0, descriptive: primary arm OC-SAC 0.0340 [0.0276, 0.0404], SAC 0.1150
  [0.1088, 0.1212] nats; both at 0.03, 0.0370 [0.0269, 0.0472] and 0.0329 [0.0282, 0.0376]; both at 0.1, 0.1188
  [0.1086, 0.1291] and 0.1180 [0.1146, 0.1215]. Under "equivalent" no attribution is drawn from the matched arms.

**Preregistered secondaries the frozen scorer did not print**, now printed in runs/line_b/secondaries_20261206_191455.txt
(descriptive, unadjusted for multiplicity, none changes the verdict). [not approved]
- Argmax policy, primary arm, noise 0: OC-SAC minus SAC mean +0.0004, 95% interval [-0.0004, +0.0013], IQM +0.0001,
  probability 0.410, OC-SAC lower on 4 of 10 seeds.
- Runs learned: 10 of 10 for both agents in every arm at both noise levels, so the exact McNemar test has no discordant
  seed (p = 1.0000 everywhere) and the contrast among seeds where both learned equals the primary contrast.
- The difference as a share of U - R, primary arm, noise 0: mean -0.0005, 95% interval [-0.0056, +0.0046].
- Mean-field prediction at the agents' evaluation temperatures (experiments/predict_entropy_gap.py, pinned, run on
  2026-12-06 from a clean worktree at 8a9849d on (8, 5, 4, 2, 1) read from each arm's report, the files' field
  args.class_sizes being the unused command-line default; runs/predict/predict_20261206_190552_77203.json, _190632_77377,
  _190708_77518), computed after the verdict: primary arm predicted +0.0011, outside the measured 95% interval
  [-0.0007, +0.0006]; both-at-0.03 arm predicted -0.0009, inside [-0.0017, +0.0026]; both-at-0.1 arm predicted
  +0.0004, inside [-0.0013, +0.0011].
- Of the twelve OC-SAC-minus-SAC intervals in that file (three arms, two noise levels, two policies), two exclude 0,
  one in each direction, both at noise 0.2 in companion arms. They are unadjusted for multiplicity, carry no inference
  and are not quoted by value.
- The detectable-difference line in that file is post hoc and describes the spread of d only; it says nothing about the
  equivalence test or the margin.

**Disclosures.** [not approved]
- The freeze decision was taken with the val outcomes known (decisions/2026-11-30.md, adversarial review item 5), and
  "equivalent" was foreseeable from them.
- The gate that let line B be tested at all passed on a val difference far inside its own interval; the frozen
  preregistration's disclosures_at_freeze states it.
- Not compared (comparators.not_compared): MinRed with a learned inverse model, MNSE, mechanism-level and two-level SAC,
  the class-size-corrected variant, PPO, DQN and others. At known classes MinRed's known-class form coincides with
  OC-SAC's class entropy. Two unpromoted filings tagged PRE-EMPTS bear on the method; they are named, not cited
  (prior_art_disclosure).
- The prior-art section does not name the two-temperature formulation of which OC-SAC is a special case (arXiv
  1912.11077) or that the decoupled-SAC source is a workshop paper, both promised for it on 2026-11-29
  (decisions/2026-11-29.md); a write-up names them.
- After the verdict, dev work explores regimes chosen after the val matched-temperature curve was read, including a B1
  draft at alpha 3 (decisions/2026-11-30.md, 20:20 entry; decisions/2026-12-05-oc-sac-vs-sac.md;
  decisions/2026-12-06-oc-sac-improvement.md). Any result from it is selected after an outcome and needs a fresh
  preregistration on untouched seeds. The mean-field predictor's value for line B's primary arm lies outside the
  measured interval.

## 4. What the claims ladder licenses

1. Reproduce: "Rung 1 not reproduced: the published result is not specified precisely enough to fix a reproduction
   target." (experiments/repro/weaver2024/VERDICT.md). [approved, as quoted in report/2026-11-29-results-report.md]
2. Control, 3. Bridge, 4. Parity: not stood on. [not approved]
5. Confirm: not stood on. Line B's test-tier run took place before rungs 2-4, out of the ladder's order, on the owner's
   approval (8a9849d). It is a preregistered comparison on a self-built instance with one comparator, claimed as nothing
   new (the preregistration's wording: "rungs 1-3 not stood on"). Claim A and Claim S are planner-only and mean-field
   results beside the ladder. [not approved]
6. Release: not stood on. [not approved]

## 5. Diagnostics since 30 November (dev tier; never results)

Listed so that no one reads them as results: the 40-seed matched-temperature diagnostics named Z1-Z5 in
decisions/2026-12-06.md (runs/dev_protocol/matched_dev_20261206_152801.txt, rows by temperature), the B2 pre-training
gate (runs/predict/robust_v2_*.json; every family "no headroom", so B2 is not trained on this kernel and family), and the
v3 headroom check (runs/v3_check/v3_check_20261206_184911.json; its reading is uninterpretable because of a reference
defect, fixed in pending/2026-12-06-v3-check-reference-fix.patch). They explore regimes chosen after outcomes were seen
(section 3.4, disclosures), and none enters a claim. [not approved]

Correction to report/2026-11-29-results-report.md section 3.5: the horizon ablations do have an analysis output,
runs/ablation/2026-11-28-horizon-shift.json (committed in 217d659, before that report), and their values were read by an
assessment agent before any analysis rule passed review (decisions/2026-11-28.md, line 950), so any table from them is
post hoc; none is reported. The same report's "paused under a prior-art hit" for line B was lifted by the owner on
2026-11-28 (decisions/2026-11-28.md). [not approved]

## 6. Open before any of this is used

[not approved]
- A second run-auditor and adversarial-reviewer pass on this version.
- Owner approval of every [preregistered] sentence's use and the re-approval of Claim A test 1's D1, D4 and verdict
  wording.
- The owner's commit of this version (the first version and the line B secondaries are in ee8dae0).
