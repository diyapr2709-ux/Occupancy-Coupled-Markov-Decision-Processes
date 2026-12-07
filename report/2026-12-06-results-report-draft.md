# Occupancy-coupled MDPs: what was tested and what came out, 6 December 2026 (draft)

Draft for the owner. It refreshes report/2026-11-29-results-report.md, which stays as written, and adds the three
preregistered results that landed after it: Claim A's second family (2026-11-29), Claim S's frozen test (2026-11-29) and
line B's scored test (2026-11-30). Every number is read from a file under `runs/` cited beside it; the traceability
check run on this draft is in pending/2026-12-06-remediation-tracker.md (item R-03).

**Approval marks.** A quotation marked [approved] was approved by the owner at the source named. A quotation marked
[preregistered] is a frozen preregistration's or scorer's fixed sentence whose use the owner has not yet approved.
Every paragraph or bullet marked [not approved] was drafted for this report and is not owner-approved; the mark covers
every sentence in it. Nothing here is a claim worded by the owner. The run-auditor and the adversarial-reviewer pass on
this draft as a whole is still owed before any of it leaves the machine.

## 1. What stands on 6 December

- **Claim A, first held-out test: inconclusive.** [not approved] Unchanged since 29 November (section 3.1).
- **Claim A, second held-out family: the preregistered test passed**, with a caveat that limits what it shows: every
  crude variant of the theory also passes the same rule (section 3.2). [not approved]
- **Claim S, numerical verification of the sampling proposition: the preregistered test passed**, as a check of a
  second-order approximation in a regime where it was already known to be accurate on development cells (section 3.3).
  [not approved]
- **Line B, OC-SAC against drug-entropy SAC tuned at parity on the toy structure (8, 5, 4, 2, 1): "equivalent" within
  m = 0.01**, with both preregistered flags, "both near the reference" and "entropy against effectively none"; at the
  tuned temperatures neither agent kept an entropy bonus that moves failure by m, so the test does not bear on which
  entropy space is better where entropy is needed (section 3.4). [not approved]
- **The claims ladder is unchanged**: rung 1 was not reproduced and rungs 2-4 were not stood on, so line B's test-tier
  comparison is a preregistered test on a self-built toy, not rung 5 ("Confirm") of the ladder (section 4). [not approved]

## 2. The setting, in brief

As in report/2026-11-29-results-report.md section 2. Seeds come in three tiers (seeds.yaml): dev 0-99, val 100-199,
test 1000-1299. Line B's three test arms trained on test seeds 1000-1009, 1010-1019 and 1020-1029 and were evaluated on
the test tier's first ten episodes (runs/train/launches/train_20261130_102133_2588700.json, _102152_1697314,
_102232_4114525); Claim S drew its sequences with policy seeds 1000-1039 (runs/sampling/sampling_20261129_204935_1498815.json);
Claim A's two tests used every test-tier evaluation episode (decisions/2026-11-30.md, Claim A improvement entry).
[not approved]

## 3. Results

### 3.1 Claim A, first held-out test (preregistered; unchanged)

The approved sentence, with disclosures D1-D5 of report/2026-11-29-results-report.md section 3.1, three of which await
re-approval there:

> On these 40 held-out lines the test was inconclusive at n = 100 episodes per cell: E − E_null 95% interval [−0.0410, 0.0237] contains 0; the resolution on D was 0.707 SD* / Delta_min = 4.12.

[approved, decisions/2026-11-28.md; disclosures D1, D4 and the verdict wording re-approval pending] Source:
runs/claim_a/2026-11-27-claim-a-boundary-kappa-3/primary.json (E_minus_E_null_ci95) and resolution.json (r).

### 3.2 Claim A, second held-out family (preregistered; scored 2026-11-29)

**Design.** Two settings at kappa 0.8 with delta 0.05 and 0.1, 40 held-out lines, chosen from 18 candidate settings by
a gate on theory-null disagreement written after the first test's outcome; primary D = E - E_null with its [1.25, 98.75]
percentile interval, one-sided level 0.0125 (preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml and
-k08-d01-2.yaml). [not approved]

**The preregistered sentence**, printed by the scorer in runs/claim_a/2026-11-29-claim-a-second-family/primary.json
(field sentence):

> The second of two preregistered held-out tests passed; the first was inconclusive. The second family was chosen from 18 candidate settings for theory-null disagreement.

[preregistered]

**Numbers** (runs/claim_a/2026-11-29-claim-a-second-family/primary.json): D = -1.1652, [1.25, 98.75] interval
[-1.4805, -0.8902], verdict_d5 "pass", 10000 resamples at seed 0. The theory's median error E = 0.0226, 95% interval
[0.0079, 0.0658], against the margin log sqrt 2 = 0.3466 (secondary). The null's E_null = 1.1878. [not approved]

**What the pass does not show.** [not approved]
- Every crude variant of the theory scored on the same reports also passes D5 (exploratory, post hoc on test data,
  approved by the owner before it ran; runs/claim_a/2026-11-29-claim-a-second-family-exploratory/): D intervals gain x0.6
  [-1.1851, -0.5657], x0.75 [-1.3613, -0.7539], x1.25 [-1.3147, -0.7563], x1.5 [-1.1648, -0.6090], no-fold
  [-1.2739, -0.7613]; only the secondary E separates them (x0.6 0.3246, x1.5 0.3429, both "inconclusive" against the
  margin; the unscaled control reproduces primary.json). The test therefore separates a kappa-aware theory from a
  theory-free null, not an accurate closure from a crude one.
- Multiplicity: the second test exists because the first did not pass, so the procedure as run bounds the familywise
  error at 0.0375 (0.025 for the first test plus 0.0125 for the second; decisions/2026-11-29.md, adversarial review),
  not 0.025; "familywise 0.025" is not said. The frozen file's own text says 0.025.
- The 40 lines share one kappa, one null across settings and the same 200 episodes, so they are not independent; the
  severity clause cannot fail by construction; shared-side censoring counts as a hit here and was called an artefact in
  the first test (decisions/2026-11-29.md, same review).
- Not licensed: generalisation beyond these settings, "the theory is accurate" as a confirmed result, placement on lines
  without an interior measured crossing, a familywise 0.025, anything about Claim B.

### 3.3 Claim S, the sampling proposition (preregistered; scored 2026-11-29)

**Design.** Open loop, one-hot C, one drug drawn per quarter from a stationary mix: the second-order closed form's
prediction of the long-run sampled-minus-mixed failure gap is compared with simulation on 24 mean-field cells held out
from development, 40 fresh replicate sequences; pass if the 95% interval of the pooled measured-to-predicted ratio rho
lies inside [0.95, 1.05] and no cell's Bonferroni ratio interval lies entirely outside [0.85, 1.15]
(preregistrations/2026-11-29-sampling-closed-form.yaml). No learned agent takes part. [not approved]

**The preregistered sentence**, with the scorer's interval (runs/sampling/score_sampling_20261129_204935_1498815.txt):

> On 24 held-out mean-field cells and 40 fresh random sequences, the second-order closed form predicted the pooled long-run effect of drawing one drug per quarter within 5% (95% interval of the measured-to-predicted ratio [0.9857, 1.0064]), and no cell departed from it by more than 15%.

[preregistered; the run-auditor's wording note applies: the last clause is an interval rule, so where the sentence is
used it should read "every cell's Bonferroni interval of its ratio lay inside [0.85, 1.15]", which
runs/sampling/score_sampling_20261129_204935_1498815_cells.json supports: the 24 per-cell intervals span 0.9266 to 1.0566]

**Numbers.** rho = 0.9961, 95% interval [0.9857, 1.0064], margin 0.05; 0 cells off the [0.85, 1.15] band; 24 of 24
cells have a Bonferroni upper bound on the gap below 0 (runs/sampling/score_sampling_20261129_204935_1498815.txt).
[not approved]

**Disclosures.** [not approved]
- FREEZE: the report ran at 3467854, the commit that adds only the approval file to 461a508; the owner accepted that
  reading by committing pending/2026-11-29-claim-s-freeze-reading.md in d825d60 (decisions/2026-11-30.md). That note was
  written after the verdict was read.
- Outcome-informed design: the margin 0.05, the cell band 0.15 and the 40 replicates were set after the development
  reports were read; the held-out kappa cap of 0.2 sits below kappa 0.3, where a scratch check had found truncation
  error, and the frozen severity text dropped the sentence that said so (decisions/2026-11-29.md, adversarial review).
- The scorer's optional --json mode crashed on a numpy integer and left an empty file,
  runs/sampling/score_sampling_20261129_204935_1498815.json (0 bytes), which the runs/ rule keeps; the per-cell values
  are in the _cells.json beside it, written by the pinned score() function.
- The corner kappa 0.2, delta 0.07, lam 0.9 has relative errors +0.0100 and +0.0125 on the two structures, the largest
  of the 24, with per-cell Bonferroni ratio intervals [0.9703, 1.0096] and [0.9691, 1.0060], which contain 1
  (_cells.json); the review's description of it as a detectable bias is not supported by those intervals.
- Not licensed: the exact identity, the sign by the Harris inequality, the zero at lam = 0, delay or class-mass
  independence, other regimes, the 40-quarter episode, closed loop, agents, Claim B; and the words "confirmation",
  "held-out validation" or "verified proposition".

### 3.4 Line B: OC-SAC against drug-entropy SAC tuned at parity (preregistered; scored 2026-11-30)

**Design.** Class sizes (8, 5, 4, 2, 1), training length L* = 48 000 decisions, each agent at its own val selection
(OC-SAC fixed temperature 0.03, SAC fixed 0.1, both with the coupled critic), test seeds 1000-1009, 10 evaluation
episodes; primary d = OC-SAC minus SAC in the stochastic policy's expected failure rate at noise 0; "equivalent" if the
95% interval contains 0 and the 90% interval lies inside (-0.01, 0.01); two companion arms train both agents at one
agent's selection, descriptive unless the tuned verdict is "lower" or "higher"
(preregistrations/2026-11-29-line-b-primary.yaml, -matched-oc-sac.yaml, -matched-sac.yaml). [not approved]

**The scorer's verdict sentence** (runs/line_b/score_line_b_20261130_142814.txt), never quoted without both flags:

> OC-SAC and drug-entropy SAC tuned at parity, on (8, 5, 4, 2, 1), at L*, are equivalent within m = 0.01 in the stochastic policy's expected failure rate: the 90% interval of the mean paired difference lies inside (-0.01, 0.01) and its 95% interval contains 0.

Flags: "both near the reference"; "entropy against effectively none (B_i below m for oc-sac)". [preregistered]
Under the preregistration's outcome_licensing, "equivalent" licenses no sentence about entropy over mechanisms against
entropy over drugs, and no matched arm is read. "At equal treatment cost" was not tested: every policy gives one drug
per quarter and no drug cost is modelled. [not approved]

**Primary numbers** (runs/line_b/score_line_b_20261130_142814.txt): floor U - R = 0.1262 at noise 0, PASS; mean d
-0.0001, 95% interval [-0.0007, +0.0006], 90% interval [-0.0006, +0.0005] over 10 seeds, IQM -0.0002, probability that
an OC-SAC run fails less than a SAC run 0.570, OC-SAC lower on 7 of 10 seeds, exact sign-flip p = 0.8418; each agent
learned on 10 of 10 seeds (Clopper-Pearson 95% interval [0.692, 1.000]), none diverged; each agent's share of the
replanner's gain 0.970 (OC-SAC [0.965, 0.976], SAC [0.966, 0.974]). Noise 0.2, secondary without a verdict word: mean d
-0.0002, 95% interval [-0.0060, +0.0056], IQM -0.0003. Matched arms, descriptive: both at 0.03, mean d +0.0004, 95%
interval [-0.0017, +0.0026]; both at 0.1, mean d -0.0001, 95% interval [-0.0013, +0.0011]. [not approved]

**Why the verdict says little about entropy spaces** (adversarial review, decisions/2026-11-30.md; every number below
is printed by experiments/line_b_secondaries.py in runs/line_b/secondaries_20261206_191455.txt or by
experiments/line_b_class_entropy.py in runs/line_b/class_entropy_20261130_142814.txt). [not approved]
- Ceiling: at noise 0 each agent's mean sits +0.0036 to +0.0038 above the planner references in the primary arm, so for
  d to reach -m OC-SAC's mean would have had to sit 0.0062 below the every-quarter replanner. "Lower by more than m" was
  structurally unreachable, and the preregistration's ceiling exclusion was "None".
- Manipulation check: the realised entropy shares alpha (mean evaluation entropy - H_floor) / reward_scale at test are
  0.0001 for OC-SAC and 0.0124 for SAC in the primary arm; at matched temperature the two agents' class entropies are
  close (0.0370 against 0.0329 nats at 0.03; 0.1188 against 0.1180 at 0.1, noise 0), so the primary arm's entropy gap
  follows the temperature level, not the entropy space.
- Resolution: the smallest true difference the primary paired t-test detects with 80% power at the test's own spread is
  0.0009 (post hoc, descriptive), so the equivalence verdict is not a power artefact; it is the ceiling and the near-zero
  entropy that limit it.

**Preregistered secondaries the frozen scorer did not print**, now printed in runs/line_b/secondaries_20261206_191455.txt
(descriptive, uncorrected, none changes the verdict). [not approved]
- Argmax policy, primary arm, noise 0: OC-SAC minus SAC mean +0.0004, 95% interval [-0.0004, +0.0013], IQM +0.0001.
- Runs learned: 10 of 10 for both agents in every arm at both noise levels, so the exact McNemar test has no discordant
  seed (p = 1.0000 everywhere) and the contrast among seeds where both learned equals the primary contrast.
- The difference as a share of U - R, primary arm, noise 0: mean -0.0005, 95% interval [-0.0056, +0.0046].
- Mean-field prediction at the agents' evaluation temperatures (experiments/predict_entropy_gap.py, pinned, run on
  2026-12-06 from a clean worktree at 8a9849d; runs/predict/predict_20261206_190552_77203.json, _190632_77377,
  _190708_77518): primary arm predicted +0.0011, outside the measured 95% interval [-0.0007, +0.0006]; both-at-0.03 arm
  predicted -0.0009, inside [-0.0017, +0.0026]; both-at-0.1 arm predicted +0.0004, inside [-0.0013, +0.0011]. The
  prediction was computed after the verdict.
- Of the twelve OC-SAC-minus-SAC intervals printed across arms, noise levels and the two policies, two exclude 0, both
  at noise 0.2 in a companion arm: the argmax policy at both-0.03, +0.0045, 95% interval [+0.0021, +0.0069] (against
  OC-SAC), and the stochastic policy at both-0.1, -0.0040, 95% interval [-0.0079, -0.0001]. Under the outcome licensing
  these are descriptive output, unadjusted for multiplicity, and support no inference.

**Disclosures.** [not approved]
- The freeze decision was taken with the val outcomes known (decisions/2026-11-30.md, adversarial review item 5).
- The gate that let line B be tested at all passed on a val difference far inside its own interval; the frozen
  preregistration's disclosures_at_freeze states it.
- Line B's prior-art section does not name the two-temperature formulation of which OC-SAC is a special case (arXiv
  1912.11077) or that the decoupled-SAC source is a workshop paper, both promised for it on 2026-11-29
  (decisions/2026-11-29.md); a write-up names them.

## 4. What the claims ladder licenses

1. Reproduce: "Rung 1 not reproduced: the published result is not specified precisely enough to fix a reproduction
   target." (experiments/repro/weaver2024/VERDICT.md). [approved, as quoted in report/2026-11-29-results-report.md]
2. Control, 3. Bridge, 4. Parity: not stood on. [not approved]
5. Confirm: not stood on. Line B ran on test seeds on the project's own toy before rungs 1-4, so its result is a
   preregistered comparison on a self-built instance and does not stand on rung 5; with only a self-built benchmark the
   strongest wording any later result could earn is "outperforms the strongest baselines that could be constructed,
   tuned at parity", and line B does not earn it. Claim A and Claim S are planner-only and mean-field results beside
   the ladder. [not approved]
6. Release: not stood on. [not approved]

## 5. Diagnostics since 30 November (dev tier; never results)

Listed so that no one reads them as results: the 40-seed matched-temperature diagnostics Z1-Z5
(runs/dev_protocol/matched_dev_20261206_152801.txt), the B2 pre-training gate (runs/predict/robust_v2_*.json; every
family "no headroom", so B2 is not trained on this kernel and family), and the v3 headroom check
(runs/v3_check/v3_check_20261206_184911.json; its reading is uninterpretable because of a reference defect, fixed in
pending/2026-12-06-v3-check-reference-fix.patch). None enters a claim. [not approved]

Correction to report/2026-11-29-results-report.md section 3.5: the horizon ablations do have an analysis output,
runs/ablation/2026-11-28-horizon-shift.json (committed in 217d659, before that report), and their values were read by an
assessment agent before any analysis rule passed review (decisions/2026-11-28.md, line 950), so any table from them is
post hoc; none is reported. The same report's "paused under a prior-art hit" for line B was lifted by the owner on
2026-11-28 (decisions/2026-11-28.md). [not approved]

## 6. Open before any of this is used

[not approved]
- Run-auditor and adversarial-reviewer on this draft as a whole.
- Owner approval of every [preregistered] sentence's use and the re-approval of Claim A test 1's D1, D4 and verdict
  wording.
- The owner's commit of runs/line_b/secondaries_20261206_191455.txt, the three runs/predict/predict_20261206_* files,
  experiments/line_b_secondaries.py and its test, so the secondaries cited here are reproducible from a commit.
