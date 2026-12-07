# Owner items prepared by the remediation pass, 2026-12-06

Each item is the owner's to apply, decide or commit. Nothing here has been applied. The tracker
(pending/2026-12-06-remediation-tracker.md) gives each item's source and why it matters; the numbering here (O-1 ...) is
the tracker's "owner" column.

## O-1. Ten Zaratan launches missing from runs/ledger.txt

The session's hand append was refused (decisions/2026-12-05.md, Z1-Z5 entry; decisions/2026-12-06.md, Z6-Z10 entry).
The tier guard counts a day's launches with `grep -c "^<date>"`, so line order does not affect the count.

Z1-Z5 (2026-12-05, jobs 24427505-24427509). The times below are the launch records' own times
(runs/train/launches/train_20261205_182558_113003.json, _182559_3805112, _182559_425888, _182600_2309375,
_182600_3364529); the sbatch submissions were at 18:23:47 to 18:23:57 by the cluster's launcher records, whose three
middle names are not on this machine. Append:

    2026-12-05T18:25:58|dev|
    2026-12-05T18:25:59|dev|
    2026-12-05T18:25:59|dev|
    2026-12-05T18:26:00|dev|
    2026-12-05T18:26:00|dev|

Z6-Z10 (2026-12-06, jobs 24432076-24432080, submitted 15:26). Their launch records come back with their reports; once
they are in runs/train/launches/, this prints the five lines in the same convention:

    for f in runs/train/launches/train_20261206_15*.json; do b=$(basename "$f" .json); d=${b:6:8}; t=${b:15:6}; \
      echo "${d:0:4}-${d:4:2}-${d:6:2}T${t:0:2}:${t:2:2}:${t:4:2}|dev|"; done

If the records cannot be copied, the launcher records in the cluster clone
(slurm-logs/launcher-check-dev-20261206152627 to ...152649) give the submission times instead.

## O-2. Test seeds for B1 and Claim A-acc (seeds.yaml is an owner path)

Facts (verified 2026-12-06 from every test launch record under runs/):
- test tier [1000, 1299]; training seeds used by test launches: 1000-1029 (line B's three arms); Claim S drew with
  1000-1039; Claim A used every test-tier evaluation episode;
- experiments/train_agent.py evaluates every test run on eval_seed(1000 + e), so all learned-agent tests share the
  tier's first evaluation episodes; check_test_seeds refuses only training seeds an earlier train_ launch record names.

Decision needed, one for both drafts:
- B1 (pending/2026-12-06-b1-matched-temperature-draft-2.yaml): (a) training seeds 1040-1049 inside the current tier,
  evaluation episodes shared with line B and disclosed; or (b) a seed block from a widened tier.
- Claim A-acc (pending/2026-12-05-claim-a-acc-prereg-draft.yaml): 200 evaluation episodes no earlier test used, which the
  current tier cannot give, so (b) is needed for it. A candidate seeds.yaml line, if the owner widens the tier:

      test: [1000, 1599]

  with B1 training seeds 1300-1309 and A-acc episodes 1400-1599 named in their own preregistrations. Widening changes no
  earlier result; the guard and the seed tests read the tier from this file.

## O-3. B1's code identity (val_commit)

B1 needs a `val_commit:` whose training code equals the launching commit's. Today 8d78c08 equals line B's val commit
2b431fbe in ocmdp/, experiments/train_agent.py and experiments/stats.py; the OC-SAC work's uncommitted edits to
ocmdp/agents, ocmdp/components and train_agent.py would end that once committed. Choose: launch B1 from a clean clone at
a commit equal to 2b431fbe in those paths, or re-establish a val reference on the new code (draft-2, val_commit_question).

## O-4. Licence decisions

1. EARS-Net Surveillance Atlas. The Atlas disclaimer asks recipients to "refrain from distributing ... without the
   written consent of ECDC" (data/calibration/ears-net/README.md); the 2026-11-29 promotion struck this source for that
   reason (references/2026-11-29-ocmdp-v2-data.md, "Not promoted"). The 2026-12-05 pull nevertheless produced the adapted
   panel data/calibration/ears-net/ears_net_resistance.csv, which experiments/data/calibrate_occupancy.py reads, and
   commit ee8dae0, now at origin/main, tracks it. Options: seek ECDC's written consent, or take the panel off the branch
   and keep it out of later commits:

       git rm --cached data/calibration/ears-net/ears_net_resistance.csv
       # and in .gitignore:
       data/calibration/ears-net/ears_net_resistance.csv

   The pull script re-fetches the panel for anyone who runs it. The copy in ee8dae0 stays in history unless the owner
   rewrites it. Until decided, nothing that cites runs/calibration/ is drafted.

       data/calibration/ears-net/ears_net_resistance.csv

2. WHO GLASS GHO (data/calibration/who-glass-gho/who_glass_indicators.csv): CC BY-NC-SA 3.0 IGO, non-commercial and
   share-alike, so a committed copy binds any release that contains it. Not raised before. Options: keep out of commits
   (same .gitignore route) or accept NC-SA for that file and keep it out of the rung-6 package.
3. Two CC BY-NC 4.0 sources in inbox/2026-12-05-additional-cross-resistance-data.md (the 2017 and 2019 entries the file
   marks non-commercial): promote for internal analysis only and keep out of anything released, or decline.
4. The 2024 chemical-genetics cross-resistance map promoted on 2026-11-29 (references/2026-11-29-ocmdp-v2-data.md): its
   data, app and Zenodo record state no licence; the promotion rule there uses unlicensed supplementary files under the
   article's licence (and the 24-drug panel in data/instances/ is used that way), while the OC-MDP agent excluded this
   map for the same condition (decisions/2026-12-05-oc-mdp.md). Fix one rule for both.
5. The 2015 drug-ordering targets (inbox/2026-12-05-nichol-2015-reproduction-targets.md, CC0): Table 3 has three internal
   inconsistencies as the inbox file reports them (a percentage cell in each of two drug rows, and per-drug cells
   summing to 33191 against 33200 printed), and the paper gives no tie tolerance. Before any rung-1 reproduction code reads it: promote or decline, and
   fix in the reproduction's preregistration that the three cells are flagged and not matched, the tie tolerance, and
   the per-cell tolerance (Table 1 is printed to two decimals).
6. Massachusetts antibiograms (data/stewardship/massachusetts-antibiogram/): state-agency reports with no licence
   statement. Decide whether the derived CSV may be committed.
7. Calibration wording: every file checked on 2026-12-06 uses "bounded by" or "calibration" as the name of the
   procedure; none says "calibrated to" (grep over data/, experiments/, pending/, report/, arena/2026-12-05-*,
   decisions/2026-12-0*). Keep that rule in any draft that cites runs/calibration/.

## O-5. Commits that close remediation items

Commit ee8dae0 (19:49) took in everything listed below as it stood then, so the remaining owner commits are the later
edits: report/2026-12-06-results-report-draft.md (the run-auditor's and adversarial reviewer's fixes),
decisions/2026-12-06-remediation.md, and this file and the tracker as they now stand. The list is kept as the record of
what closes which item:
- experiments/line_b_secondaries.py, tests/test_line_b_secondaries.py, runs/line_b/secondaries_20261206_191455.txt and
  runs/predict/predict_20261206_190552_77203.json, _190632_77377.json, _190708_77518.json (line B's secondaries);
- runs/predict/ as a whole (the B1 frozen predictions of 2026-11-30 rest on file times until committed);
- experiments/predict_robust_gap.py, experiments/predict_robust_gap_v2.py, experiments/cells/2026-12-05-robust-scenarios.json
  and -2026-12-06-robust-scenarios-v2.json with runs/predict/robust_* (the B2 gate reading);
- pending/2026-11-30-claim-s-proof-note.md (home path removed) and tests/test_system.py (four runs/ files with a recorded
  absolute path pinned by hash: three created by this pass, one by the v3 check);
- experiments/data/spreadsheet.py with the three pull_* scripts, tests/test_spreadsheet_views.py, and the removal of
  experiments/data/xlsx_reader.py (one spreadsheet module);
- tests/test_app.py (the 429 retry);
- arena/2026-12-05-*-outcome.md (addenda), report/2026-12-06-results-report-draft.md,
  pending/2026-12-06-b1-matched-temperature-draft-2.yaml, this file and the tracker.

## O-6. The v3 patch and its check fix

Apply pending/2026-12-05-v3-environment.patch, then pending/2026-12-06-v3-check-reference-fix.patch (both verified to
apply in that order on a scratch worktree at 8d78c08, tests passing); then the session reruns the v3 headroom check under
the rule fixed before its first run.

## O-7. Re-approvals and wording the owner owns

1. Claim A test 1: disclosures D1, D4 and the verdict wording were revised after the 05:40 approval and await
   re-approval (report/2026-11-29-results-report.md, header).
2. Every [preregistered] quotation in report/2026-12-06-results-report-draft.md: approve its use, with Claim S's
   cell-guard wording corrected as the run-auditor asked.
3. The horizon-ablation draft (decisions/2026-11-28-ablation-horizon-draft.md) says it is "under the analysis rule
   (revision 4)", whose entries say no h20 or h80 value had been read, but decisions/2026-11-28.md line 950 records that
   an assessment agent read them before any rule passed review. Text for a dated note appended to the draft if it is ever
   used: "Post hoc: the h20 and h80 values were read by an assessment agent before any analysis rule passed review
   (decisions/2026-11-28.md, line 950); the 'before any value is read' statements of revision 4 refer to the session that
   wrote it, not to the project."

## O-8. Open questions only the owner can settle

1. The DAC PRE-EMPTS hit (ICML 2021, filed 2026-11-29 against occ-sac's occupancy-mixture entropy, decisions/2026-11-29.md)
   was routed to the owner and never ruled on. The OC-SAC agent's entropy_of="occupancy" option is an entropy of a
   mixture of past prescribing and the current policy, the construction that hit concerned. Rule on it before any
   result of that option is worded.
2. OpenReview WZ88blgtwX: open it in a browser and record title, abstract and decision (decisions/2026-12-06.md).
3. The 0-byte runs/sampling/score_sampling_20261129_204935_1498815.json from the crashed --json run may be removed by the
   owner (the runs/ rule bars agents); its content is in the _cells.json beside it.
4. The exploratory Claim A folder under runs/ (runs/claim_a/2026-11-29-claim-a-second-family-exploratory/): keep or move
   (decisions/2026-11-29.md left it to the owner).
5. The launch hook counts any command whose text contains a python call of experiments/train*, compare* or sweep*,
   including a read-only grep (decisions/2026-11-29.md), so the ledger over-counts by such commands. A narrower pattern
   risks missing wrapped launches (nohup, sh -c), so this is a trade-off for the owner, not a fix this pass applies.
