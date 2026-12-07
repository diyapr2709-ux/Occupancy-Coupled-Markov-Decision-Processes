# Remediation tracker, 2026-12-06

Every defect, reviewer finding and unfinished consequence found in decisions/2026-11-28.md through decisions/2026-12-06.md
(with the 2026-12-05 sub-logs), the arena outcomes from 2026-11-27 on, report/2026-11-29-results-report.md, pending/,
inbox/2026-11-30-* and inbox/2026-12-0*, runs/line_b/score_line_b_20261130_142814.txt and test runs made in this pass.
Each item was checked against the files named in it; nothing is carried from a summary.

Status words: **FIXED** (done in this pass or earlier, with the evidence), **OWNER** (the owner's act or decision; the
exact text or patch is in pending/2026-12-06-owner-items.md under the O-number given), **OPEN** (not fixable now, with the
reason), **OTHER AGENT** (owned by the session or the OC-SAC agent; flagged to them). No number below is a result unless a
runs/ file is named beside it.

The owner's commit ee8dae0 (19:49, also at origin/main) took in this pass's files as they stood then, so every "owner
commits" step below is done except for the edits made after it (O-5).

## The five items whose neglect would most damage the work's credibility

1. **Line B's "equivalent" read as more than it is (R-02, R-36).** Both agents sit at 0.970 of the replanner's gain with
   +0.0036 to +0.0038 of headroom above the planner references in the primary arm, so "lower by more than m" was
   unreachable; OC-SAC's realised entropy share is 0.0001; the freeze came after val outcomes were known; the test ran
   before rungs 1-4 (runs/line_b/score_line_b_20261130_142814.txt, runs/line_b/secondaries_20261206_191455.txt).
   Action: use only the scorer's sentence with both flags and the disclosures in report/2026-12-06-results-report-draft.md
   section 3.4; never call it rung 5; commit the secondaries (O-5).
2. **Claim A's second-family pass read as accuracy (R-13).** Every crude variant also passes D5, the familywise error as
   run is 0.0375 while the frozen file says 0.025, and the family was chosen after the first test failed. Action: every
   use of the pass carries these three statements (report draft section 3.2); the owner approves the wording (O-7).
3. **An unruled PRE-EMPTS hit under active OC-SAC work (R-37).** The DAC hit filed 2026-11-29 against an
   occupancy-mixture entropy was routed to the owner and never ruled on, and the OC-SAC agent's entropy_of="occupancy"
   is that construction; one more possible threat (OpenReview WZ88blgtwX) is unread. CLAUDE.md: a PRE-EMPTS hit stops
   the work. Action: the owner rules on both before any OC-SAC result or novelty sentence (O-8.1, O-8.2).
4. **B1 frozen as first drafted would collide with spent test seeds and test agents that did not learn (R-01).** Action:
   use pending/2026-12-06-b1-matched-temperature-draft-2.yaml; the owner fixes the seed block, the code identity and the
   60-run budget (O-2, O-3); a scorer is written and pinned before any freeze.
5. **Restricted-licence data committed and pushed (R-09).** The EARS-Net Atlas export was struck at the 2026-11-29
   promotion because its disclaimer forbids redistribution without ECDC's written consent, yet its adapted panel
   data/calibration/ears-net/ears_net_resistance.csv was committed in ee8dae0 (19:49 today) and origin/main points at
   ee8dae0; the WHO GLASS panel (CC BY-NC-SA 3.0 IGO) and the Massachusetts antibiogram CSV (no licence statement) went
   with it. Action: the owner decides now whether to seek ECDC's consent or take the panel off the branch (git rm
   --cached plus the .gitignore line in O-4); removing it from history is a history rewrite, which only the owner may do;
   no draft cites runs/calibration/ until this is settled.

## Items named in the brief

**R-01. B1 draft: seeds, alpha 3, val_commit.**
- Source: pending/2026-11-30-b1-matched-temperature-draft.yaml line 8 ("no other run has used these");
  runs/val_selection/selection_48000.txt lines 85-88; lines 15 and 38; arena/2026-12-05-results-programme-outcome.md
  line 74-75.
- Wrong: test seeds 1010-1019 trained line B's matched-oc-sac arm (runs/train/train_20261130_102152_1697314.json) and
  1020-1029 its matched-sac arm; at fixed alpha 3 on (8,5,4,2,1), noise 0, OC-SAC and SAC each learned 0 of 10 on val;
  no val_commit or platform_fingerprint line; imputation misdescribed (own worst, not the pooled worst); --platform
  missing; no scorer for its Holm and H2 rules; unpromoted sources cited by author name.
- Consequence: train_agent.py check_test_seeds would refuse the launch; a B1 sentence at alpha 3 describes agents that
  did not learn; check_test_fingerprint refuses without val_commit.
- Status: FIXED in scope: pending/2026-12-06-b1-matched-temperature-draft-2.yaml (old draft untouched) with the
  collision stated, the alpha-3 numbers read from the val file (lines 15, 38, 61) and carried into the licensing, the
  imputation and arguments corrected, sources named by title and inbox file. OWNER: seed block (O-2), code identity
  (O-3), budget. OPEN: the scorer, which blocks freezing.
- Verification: every launch record under runs/*/launches/ read on 2026-12-06: test training seeds used are exactly
  1000-1029; the three frozen prediction files hash to their pins (shasum); experiments/predict_entropy_gap.py hashes to
  26f6d9a1... at HEAD; `git diff --quiet 2b431fbe HEAD -- ocmdp experiments/train_agent.py experiments/stats.py` is clean
  while the working tree differs in four training-code files.

**R-02. Line B: preregistered secondaries not printed; ceiling; freeze with val known.**
- Source: decisions/2026-11-30.md line 146 (adversarial review); preregistrations/2026-11-29-line-b-primary.yaml
  secondary_metrics, mean_field_prediction (implementation_gap), ceiling_exclusion "None"; decisions/2026-11-29.md line 24.
- Wrong: the frozen scorer prints no argmax failure, McNemar test, learned-only contrast, realised entropy share at test,
  d as a share of U - R or mean-field prediction; the review's headroom, detectable-difference and discounted-share
  figures existed only as hand arithmetic.
- Consequence: a preregistered secondary unreported is a selective report; derived numbers could not enter any draft.
- Status: FIXED. New experiments/line_b_secondaries.py (runs the scorer's own report checks first, reuses its pairing and
  imputation) printed runs/line_b/secondaries_20261206_191455.txt (SHA-256 cf835994...); the mean-field predictions were
  made by the pinned predictor from a clean worktree at 8a9849d (runs/predict/predict_20261206_190552_77203.json,
  _190632_77377, _190708_77518). Freeze-with-val-known and the ceiling are disclosed in the report draft section 3.4; the
  frozen ceiling exclusion cannot change. Findings now on file: the primary arm's prediction +0.0011 lies outside the
  measured 95% interval [-0.0007, +0.0006]; two of twelve descriptive OC-SAC-minus-SAC intervals exclude 0, both at noise
  0.2 in companion arms, one in each direction (report draft section 3.4).
- Verification: tests/test_line_b_secondaries.py, 8 passed (exact McNemar values, pooled-worst argmax imputation,
  learned-only contrast, U - R share, headroom, detectable difference against t-table quantiles, prediction matching and
  pin refusal, the scorer's checks running first, the CLI writing a new file); on the real reports the script reproduces
  the scorer's matched-arm d (+0.0004 [-0.0017, +0.0026]; -0.0001 [-0.0013, +0.0011]) and the class-entropy printout
  (0.0340 [0.0276, 0.0404]).

**R-03. The results report was stale.**
- Source: report/2026-11-29-results-report.md lines 12, 57, 69.
- Wrong: "Line B produced no comparison" and "paused under a prior-art hit" (lifted 2026-11-28, decisions/2026-11-28.md
  line 969); "no runs/ file analyses them" while runs/ablation/2026-11-28-horizon-shift.json was committed in 217d659;
  Claim A's second family and Claim S absent.
- Status: FIXED as a new file, report/2026-12-06-results-report-draft.md (the old report untouched), with every sentence
  marked approved, preregistered or not approved. OWNER: approvals (O-7). OPEN: the run-auditor and adversarial-reviewer
  pass on the draft as a whole.
- Verification. (1) The run-auditor's check, run here by script: every number in the draft is matched against the runs/
  files cited in its section (as text or as a JSON value at the stated rounding). On the final version: 361 numbers, 14
  not traced, none of them a result: section labels, the title's date, the tracker label "R-03", the arXiv identifier
  1912.11077 and "97.5", the preregistered sentence's own name for the [1.25, 98.75] interval. The familywise levels
  0.0375 and 0.025 in section 3.2 trace to decisions/2026-11-29.md and the preregistration, not to a run, and are labelled
  so. (2) A run-auditor agent on the first version: about 100 numbers matched; its citation findings (the Claim A test-1
  approval lines, the test-episode source, the owner's approval of the exploratory check, the Z1-Z5 labels, the
  prediction files' unused args.class_sizes, an unsourced "already known to be accurate") are applied; its doubt about
  the Claim A test-1 approval does not hold (the approved block at decisions/2026-11-28.md lines 683-698 contains the
  sentence with "= 4.12"). (3) An adversarial reviewer on the first version: "reject as written", fifteen items, all
  applied after checking each against the files: the equivalence clause could practically not fail (replacing a
  "not a power artefact" sentence), SAC's realised share 0.0124 is above m (the "neither agent kept an entropy bonus"
  sentence and "where entropy is needed" removed), the matched arms are no longer read for attribution, the
  preregistered reference rows and each agent's mean added, the required "claimed as nothing new", not-compared and
  PRE-EMPTS disclosures added, Claim A's sentence_pass quoted in place of the joint reading, the censoring counts and
  "200 episodes, not 40 independent lines" added, the variant E values given with intervals, the struck "outperforms"
  phrase removed, the ladder departure stated, the post-verdict regime search disclosed, the replanner described as
  uncertified, Claim S's pass stated as conditional on the FREEZE reading, the seeds-lower counts given for every
  contrast, E_null's interval and verdict added, and the 1% corner stated as untested. A second pass on the final version
  is owed.

**R-04. The B2 predictor record.**
- Source: decisions/2026-12-06.md lines 18-37; experiments/cells/2026-12-05-robust-scenarios.json gates.P1;
  decisions/2026-12-05-predictor.md lines 116-128.
- Wrong: the 2026-12-05 cell file says P1 reads "the robust mixed optimum"; the script reads whichever robust schedule is
  better; the superseded script (SHA-256 e4a665ba...) is not on disk; the gate reading was stated more strongly than the
  kernel allows.
- Status: P1 wording FIXED in experiments/cells/2026-12-06-robust-scenarios-v2.json (gates.P1 states the script's
  reading); the narrowed reading is recorded in an addendum to arena/2026-12-05-results-programme-outcome.md. OPEN: the
  superseded script cannot be recovered (no file in experiments/ hashes to e4a665ba and it was never committed), so its
  four outputs stay uncitable. OWNER: commit the predictor, v2 and both cell files with runs/predict/robust_* (O-5).
- Verification: the four runs/predict/robust_v2_* files classify every family "no headroom"; the largest gates.headroom
  is 0.00758, below the 0.02 threshold.

**R-05. Simulator proposal 1's robustness premise withdrawn without an addendum.**
- Source: arena/2026-12-05-realistic-simulator-v3-proposal-1.md line 91; decisions/2026-12-05.md lines 160-165, 204-214.
- Status: FIXED. Dated addenda appended to arena/2026-12-05-realistic-simulator-v3-outcome.md (withdrawn premise, M1
  inert under one drug per quarter, the G-check defect, logged deviations) and
  arena/2026-12-05-results-programme-outcome.md (robustness rationale, narrowed gate, P1 wording, line B's ceiling, B1).
  No proposal file edited.
- Verification: `git diff` shows only appended lines in the two outcome files (both untracked; the appended block starts
  at "## Addendum, 2026-12-06").

**R-06. Ten Zaratan launches missing from runs/ledger.txt.**
- Source: decisions/2026-12-05.md lines 148-153; decisions/2026-12-06.md lines 50-53.
- Status: OWNER (O-1): the five Z1-Z5 lines at their launch records' times and a command that prints the Z6-Z10 lines
  once their records are copied back. Caveat found here: the ledger carries one dev line at 2026-12-05T18:23:19 that no
  launch record on this machine accounts for one-to-one; if the hook wrote it for the ssh command that submitted Z1-Z5,
  four lines are missing for that batch, not five. The submitting session can say which.
- Verification: `grep -c "^2026-12-05T18:2[3-6]\|^2026-12-06T15:2[6-9]" runs/ledger.txt` finds only that 18:23:19 line.

**R-07. Tests.**
- (a) Home-path test. Source: decisions/2026-12-05.md lines 70-73, 90-92. Status: FIXED in the working tree; the pending
  proof note's path was stripped by the session, and this pass pinned by hash four runs/ files that recorded an absolute
  path: the three mean-field prediction files this pass wrote (its own defect: the predictor records the --from-report
  path as given, and an absolute path was passed) and the v3 check's report (absolute --out). OWNER: commit (O-5).
  Verification: tests/test_system.py::test_no_file_carries_a_home_directory_path_beyond_the_known_reports passes.
  Prevention: pass repo-relative paths to every script that records its arguments; the v3 fix patch makes that script
  record paths relative to the repository (R-11).
- (b) tests/test_per_agent_overrides.py bit-identity. OTHER AGENT (the OC-SAC agent owns ocmdp/agents/oc_sac.py). It
  failed in the first full run of this pass on a replay-stub signature, and passes in the second (R-48); it guards line
  B's val-to-test code identity, so it is rerun before any test launch from new agent code.
- (c) tests/test_app.py flake. Root cause found: the Lab server releases its one-simulation lock only after the previous
  response is written, so under load the next request can arrive inside that window and get 429 "already running"; the
  error seen here was "HTTP Error 429: Too Many Requests" in test_paired_seeds_are_identical_across_policies, the same
  path the stream test takes. FIXED in the test: post() retries a 429 for up to 60 s, which is what the server's message
  asks of a client. Verification: before, 2 of 6 runs of the whole of tests/test_app.py failed, both on a 429, at load averages
  35-55 on 10 cores (6 of 6 runs of the stream test alone passed); after, 4 of 4 whole-file runs passed (17 passed each). The server-side window (app/server.py do_POST) is left as is.

**R-08. Two spreadsheet readers in experiments/data/.**
- Source: decisions/2026-12-06.md line 89; decisions/2026-12-05-oc-mdp.md line 159.
- Wrong as found: spreadsheet.read_xlsx crashed on Excel error cells ("could not convert string to float: '#NUM!'" on
  the ESAC-Net workbook) and resolved an absolute relationship target "/xl/..." to "xl/xl/...", which is why a second
  reader was written.
- Status: FIXED. One module, experiments/data/spreadsheet.py: both .xlsx views (typed cell map; stored-text rows with
  cell_float) come from one parse; error and date cells keep their text; absolute targets resolve. The three pull_*
  scripts import from it; experiments/data/xlsx_reader.py removed.
- Verification: on the three raw workbooks present (ESAC-Net 2022, ESPAUR chapters 2 and 3) the new read_workbook equals
  the old reader's output exactly, and the ESAC-Net and ESPAUR parse outputs are identical before and after (4156, 372 and
  168 rows); the typed view equals the old one on both ESPAUR workbooks; tests/test_spreadsheet_views.py (4 passed) covers
  relative and absolute targets, error and boolean cells and agreement of the views; tests/test_data_instances.py,
  test_data_pulls.py, test_stewardship_data.py and test_calibrate_occupancy.py: 92 passed, 23 skipped (raw files absent).

**R-09. Licence and promotion decisions.**
- Source: data/calibration/ears-net/README.md lines 16-32; references/2026-11-29-ocmdp-v2-data.md "Not promoted";
  data/calibration/who-glass-gho/README.md line 13; inbox/2026-12-05-additional-cross-resistance-data.md (two CC BY-NC
  4.0 entries); decisions/2026-12-05-oc-mdp.md lines 20-22; inbox/2026-12-05-nichol-2015-reproduction-targets.md lines
  139-162; decisions/2026-12-05.md line 170.
- Status: OWNER (O-4), with the exact .gitignore line for the keep-out option. Escalated at 19:49: commit ee8dae0, now
  at origin/main, tracks data/calibration/ears-net/ears_net_resistance.csv, data/calibration/who-glass-gho/
  who_glass_indicators.csv and data/stewardship/massachusetts-antibiogram/percent_susceptible.csv (git ls-files). New here: the EARS-Net Atlas source was
  struck at the 2026-11-29 promotion, so its use since 2026-12-05 contradicts that decision; the WHO panel's NC-SA terms
  were never raised; the promotion rule for unlicensed supplementary files is applied one way to the 24-drug panel and the
  other way to the 2024 chemical-genetics map. The calibration wording rule holds today (grep finds no "calibrated to").

**R-10. Memory note on Claim A's state (dated 2026-11-27) is stale.** OTHER AGENT (the session's): it predates Claim A's
second test, line B's score and Claim S. Flagged, not edited.

**R-11. v3 headroom check's one-hot reference (coordinator item).**
- Source: decisions/2026-12-06.md, v3 headroom entry; runs/v3_check/v3_check_20261206_184911.json (epsilon-0 control
  G = +0.04766 on (8,5,4,2,1)).
- Status: OWNER (O-6): pending/2026-12-06-v3-check-reference-fix.patch, applied after the v3 patch. It computes G against
  the best one-hot-per-quarter schedule from coordinate descent over quarters (started from both rotations, seeded random
  one-hot schedules and the rounded plans; the planner also starts from it), keeps the old gap as
  drug_rotation_minus_best_plan, records paths relative to the repository, and makes the script importable alone (the v3
  patch's own test_the_check_script_writes_a_report failed when run alone, an order dependence found here).
- Verification (scratch worktree at 8d78c08 with both patches applied): the epsilon-0 control gives G = -2.5e-09 on
  (8,5,4,2,1) at 40 quarters, 300 steps, 4 random starts, dev seeds 0-2 and dev seed 0; coordinate descent equals brute
  force on three tiny instances; tests/test_check_v3_share_entropy.py 5 passed and tests/test_stewardship_env.py 41
  passed, including the report test alone. The corrected check was not run for a reading; that is the session's, under
  its rule fixed before the first run.

## Items found in the sources

**R-12. Line B's mean-field prediction.** preregistrations/2026-11-29-line-b-primary.yaml mean_field_prediction. FIXED
by R-02; the prediction was computed after the verdict and is labelled so in the report draft.

**R-13. Claim A second family: what the pass shows.** decisions/2026-11-29.md lines 291-297 and 331 (adversarial review,
exploratory check); preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml line 221 ("familywise one-sided
alpha 0.025"). The crude variants' D intervals all pass (runs/claim_a/2026-11-29-claim-a-second-family-exploratory/
score_*.json); the familywise error as run is 0.0375; the 40 lines are not independent; the severity clause cannot fail.
Status: FIXED in the report draft section 3.2 (stated beside the sentence); OWNER: wording approval (O-7.2); the frozen
file's 0.025 cannot be edited, so every use must say 0.0375. Verification: the exploratory score files read here.

**R-14. Claim S: outcome-informed design and a dropped sentence.** decisions/2026-11-29.md lines 371-372. FIXED in the
report draft section 3.3 disclosures. Also found here: the review's "detectable bias of about 1%" at kappa 0.2, delta 0.07,
lam 0.9 is not supported by the logged per-cell Bonferroni intervals, which contain 1
(runs/sampling/score_sampling_20261129_204935_1498815_cells.json, relative errors +0.0100 and +0.0125); stated in the
draft.

**R-15. Claim S scorer's 0-byte JSON.** decisions/2026-11-29.md lines 338-340; the file is 0 bytes. OWNER may remove it
(O-8.3). Its content exists in the _cells.json. OPEN: experiments/score_sampling.py's --json bug stays (the file is
pinned by a frozen preregistration).

**R-16. Line B prior-art disclosures promised but absent.** decisions/2026-11-29.md lines 151, 154; the frozen
preregistration has no 1912.11077 (grep). FIXED as a disclosure in the report draft section 3.4; the frozen file cannot
change.

**R-17. Horizon ablation: values read before the rule.** decisions/2026-11-28.md line 950 against lines 1379, 1595, 1693;
decisions/2026-11-28-ablation-horizon-draft.md line 3. OWNER: the dated note text in O-7.3; the report draft states it
(section 5).

**R-18. Claim A test 1 disclosures re-approval.** report/2026-11-29-results-report.md line 3; decisions/2026-11-28.md line
957. OWNER (O-7.1).

**R-19. Claim A test 1 open points** (inconclusive possibly built into the design; E_null bootstrap coverage; assumption
A2 unchecked). decisions/2026-11-28.md lines 692-696, 714. OPEN: disclosed as limitations (report/2026-11-29 lines 89-91);
the A-acc design's bootstrap calibration (runs/claim_a_acc_design/calibration_20261206T233521Z.json) addresses coverage
for the next test, not this one.

**R-20. Ledger over-counts and a hook false positive.** decisions/2026-11-28.md line 1797; decisions/2026-11-29.md lines
146, 155. OWNER (O-8.5): .claude/hooks/launch.sh matches a launch pattern anywhere in a command; narrowing it trades
false counts against missed wrapped launches.

**R-21. Claim A test 1 outputs lack provenance fields** (resamples, seed, report hashes, commit). decisions/2026-11-28.md
lines 604, 638. OPEN: those outputs are under runs/ and cannot change; the second test's scorer records resamples and seed
(experiments/claim_a2_score.py).

**R-22. experiments/claim_a_resolution.py review notes** (main() untested, exists-then-write, descriptives without its dev
map). decisions/2026-11-28.md lines 705-707. OPEN: the script's outputs for the scored test exist and are pinned; a
change would only matter for a new test, which would use a new dated script.

**R-23. Ablation Clopper-Pearson bounds never checked independently.** decisions/2026-11-28.md line 1712. FIXED:
tests/test_ablation_clopper_pearson.py (3 passed): the bisection on binomial tails agrees with the incomplete-beta
implementation to 1e-9 over n up to 2000, matches published values, and reproduces all 56 bounds stored in
runs/ablation/2026-11-28-horizon-shift-calibration.json from their counts (largest difference below 1e-13).

**R-24. The ablation draft's open wording items.** decisions/2026-11-28.md lines 1730-1739 (a self-contradiction at draft
line 9, interval directions matching the calibration bias, an inverted caveat, stale phrases, the banned-word list, no
nominal rates). OPEN: the draft is not reported anywhere (report draft section 5); it is fixed only if the owner wants
the ablation reported, after O-7.3.

**R-25. experiments/step1_designs.json says "dropped" where the code flags.** decisions/2026-11-28.md lines 1774, 1780,
1809. OPEN: the design file is pinned by the step-1 records; the conflict is disclosed in the line-B preregistration.

**R-26. occ-sac normalisation bug for non-one-hot C.** decisions/2026-11-29.md line 163. Not in the main tree (no
ocmdp/objectives/occupancy_entropy.py); the abandoned worktree .claude/worktrees/agent-a7e034825484a53de keeps it. OTHER
AGENT: the OC-SAC agent's entropy_of="occupancy" should be checked for the same defect class on non-one-hot C before
v3's measured C is used.

**R-27. Planner and the charge-before-update convention.** decisions/2026-11-29.md line 176. OPEN: a write-up robustness
question no run has answered.

**R-28. Claim S novelty sources unread** (a 2008 drug-cycling paper, Markov-jump first-moment theory, population-genetics
Jensen results, the 2021 collateral-sensitivity review flagged in decisions/2026-12-05.md line 28). OPEN: a lit-scout pass
before any Claim S novelty wording.

**R-29. The exploratory Claim A folder under runs/.** decisions/2026-11-29.md line 332. OWNER (O-8.4).

**R-30. experiments/predict_entropy_gap.py's stale third approximation in its docstring.** decisions/2026-11-29.md line
177. OPEN: the file is pinned by line B's frozen preregistration and by the B1 drafts; any write-up states the
approximation correctly.

**R-31. Stale statements in pending/.** pending/2026-11-29-line-b-stopped-at-step1.md lines 42-47, pending/2026-11-29-
line-b-prereg-draft.yaml lines 33-40, pending/2026-11-29-sampling-closed-form-prereg-draft.yaml lines 80-84 and 100,
pending/2026-11-29-claim-a-second-family-README.md lines 3-8, pending/2026-11-30-claim-a-next-test-design.md line 226,
pending/2026-11-29-v2-exploratory-maps.md lines 9-10, pending/2026-11-30-claim-s-proof-note.md lines 6-7,
pending/2026-11-30-claim-s-extension-design.md (the 52-cell design). Each is superseded by a frozen file, a run or a later
design (named in the decisions logs). OPEN: drafts are history; none is edited here. A reader takes the frozen file or the
later design, never these.

**R-32. pending/code-standards-worktree-2026-11-26.patch no longer applies** (`git apply --check` fails on five files).
OWNER: discard or regenerate.

**R-33. The mechanism-level SAC tie check has no logged reading.** decisions/2026-12-05-oc-sac-vs-sac.md lines 160-166,
226; its report runs/oc_sac_vs_sac/comparators_20261206_151900_43034.json landed at 18:55. OTHER AGENT: read under the
rule fixed before the launch.

**R-34. A state-entropy comparator now exists in code** (ocmdp/objectives/state_entropy.py, uncommitted) while
decisions/2026-12-05.md lines 164-165 and 211-214 route adding it to the owner. OWNER: confirm that the 2026-12-06
instruction ("stronger baselines, all relevant 2026-2027 strategies") covers adding comparators (CLAUDE.md stops for
adding a comparator).

**R-35. The Lab app offers line B's OC-SAC test agent alone.** decisions/2026-11-30.md line 154 (SAC test agents
withheld at the owner's request; a value computed by the app on dev seeds is quoted in the log, not from runs/). A
one-sided display of a test-tier agent invites the comparison line B did not license. OWNER: show both agents or neither;
never quote an app-computed value as a result.

**R-36. Claims-ladder order.** CLAUDE.md, claims ladder; report/2026-11-29-results-report.md section 4. Line B ran on test
seeds while rungs 1-4 were not stood on. FIXED in wording: the report draft section 4 says line B does not stand on rung
5. OWNER: approve.

**R-37. PRE-EMPTS questions unruled.** decisions/2026-11-29.md lines 162-167 (DAC, ICML 2021, against an occupancy-mixture
entropy); decisions/2026-12-06.md, OpenReview WZ88blgtwX. OWNER (O-8.1, O-8.2). The OC-SAC agent is told through the
session.

**R-38. Gathered material cited before promotion.** experiments/train_comparators.py line 15 cites the unpromoted
comparator registry (OTHER AGENT: the OC-SAC agent's file); pending/2026-12-05-v3-environment.patch would put an inbox
citation into ocmdp/envs/stewardship.py's docstring (OWNER, patch review); the first B1 draft (fixed in draft-2).

**R-39. baselines/registry.md does not exist** although CLAUDE.md stores "reported by" numbers there. OPEN: its content
would come from inbox/2026-12-05-comparator-registry-draft.md, which is unpromoted; OWNER: promote, then the registry is
written with every number labelled "reported by".

**R-40. The v3 patch states abx_amr_simulator's dynamics as fact** (patch lines 417-418) from a pass in which every fetch
went through a summarising model and the doc and code disagree (inbox/2026-12-05-abx-amr-simulator-recheck.md lines 29,
46-49). OWNER, patch review: a human read of the source files, or wording that says "as read from its code".

**R-41. Unverified gathered content.** The comparator registry's configuration conflicts (a gin file against its table,
two alpha values for one method, an update interval against its comment), unread licences of several repositories and
datasets, the replicate-count doubt in the 2015 growth-rate data, and the uncorrected values in its correction notice
(inbox/2026-12-05-comparator-registry-draft.md, inbox/2026-12-05-nichol-2015-reproduction-targets.md). OPEN: each is
resolved at promotion, from the pinned files; none is used today.

**R-42. Mechanism-shock evaluation of the Z checkpoints is blocked.** decisions/2026-12-06.md lines 54-57. OWNER: commit
experiments/evaluate_checkpoints.py (SHA-256 5be45717...) so it runs on the cluster, or copy the checkpoints by hand.

**R-43. Claim A-acc's open items.** pending/2026-12-05-claim-a-acc-prereg-draft.yaml lines 312-322 (third-attempt bar,
episode range, platform, no-fold out of the rule, permutation seed, sigma above 0.8, alpha family, population refix). Two
inconsistencies found by this pass's mining: arena/2026-11-29-claim-a-second-test-outcome.md D5 ("Bonferroni 0.0125 +
0.0125") against the draft's "0.0375 as run"; and the draft's power simulation uses the 2026-11-26 dev map (4-sigma grid)
where the second test pinned the 2026-11-28 map. OWNER (with O-2 for the episode range).

**R-44. The third-attempt bar.** arena/2026-11-29-claim-a-second-test-outcome.md lines 24-25 and 62 ("there is never a
third candidate round"); A-acc draws from the same lattice's unspent settings. OWNER: whether the bar covers A-acc
(A-acc open item 1).

**R-45. v3 deviations from the arena decision** (import composition and prices as required arguments; within-class rows
from a different promoted panel). Logged in decisions/2026-12-06.md; FIXED as a record in the simulator outcome addendum.

**R-46. Stale pins in an old draft.** pending/2026-11-29-sampling-closed-form-prereg-draft.yaml line 100 pins
score_sampling.py at a hash the frozen file superseded. OPEN: draft history (R-31); the frozen preregistration's pins
hold.

**R-47. Line B's val gate fragility.** preregistrations/2026-11-29-line-b-primary.yaml disclosures_at_freeze. Disclosed
at freeze; carried into the report draft section 3.4.

**R-48. Full test suite after this pass.** First full run (started before this pass's edits, 46 min): 824 passed, 23
skipped, 3 failed: tests/test_oc_sac.py::test_entropy_modes_share_initial_weights_reset_seeds_and_replay_order and
tests/test_per_agent_overrides.py::test_agents_at_different_temperatures_share_seed_initial_weights_resets_replay_order_and_evaluation
(both a TypeError: the tests' replay stub takes three arguments and ocmdp/agents/oc_sac.py line 470, mid-edit by the
OC-SAC agent, passed four), and the home-path test (collected before the four runs/ pins were added). Second full run
after every edit of this pass and the owner's commit ee8dae0 (`.venv/bin/python -m pytest -q`, 47 min, load average
about 40-55 on 10 cores): 897 passed, 23 skipped, 0 failed.
