# Decisions, 2026-12-07: Zaratan operator (dev-tier cluster runs, submit and retrieve only)

Scope: submit and retrieve dev-tier cluster runs on Zaratan for cells already written in decisions/ with their arguments
and reading rules; no experiment design, no val or test tier, no preregistration, no approvals file, nothing under runs/
except copied-back reports, no commit or push. Times are this machine's local time (EST). Ledger lines are the owner's to
add; each launch's timestamp is listed here for that.

- 01:01 ssh control connection to Zaratan checked: "Master running".
- 01:01 sacct for ZC1a-c: 24435384 (zc1a-20261206) RUNNING 4 h 07 of its 10 h limit; 24435385 (zc1b-20261206) RUNNING
  4 h 06; 24435386 (zc1c-20261206) COMPLETED, exit 0:0, 2 h 40 53 (20:57:00 to 23:37:53, 82 CPUs). ZC1c's sbatch log ends
  "copied back and verified" after writing its report; no traceback in summarise.
- 01:01 ZC1c report copied back with rsync --ignore-existing (it did not exist here):
  runs/train/comparators_20261206_205900_94911.json, SHA-256
  0333da0064ed4b4a399defca37d1b42095a8af19f32cdb9add5e9447a5888f76 on the cluster (sha256sum) and on this machine
  (shasum -a 256), equal. Its git state: commit ee8dae0a10fa, dirty false. Checkpoints stay on the cluster (copying them
  was declined by the permission settings on 2026-12-06). Its sbatch record and log stay in the clone's
  slurm-logs/zc1c-20261206.job and .out.
- 01:02 sbalance before ZA-ZE: msai635-class limit 49.75 kSU, used 32.98 kSU, unused 16.77 kSU. Queue: only ZC1a and ZC1b
  (RUNNING, 4 h 07 of 10 h). Upper estimate for ZA-ZE: 5 jobs x 82 CPUs x 5 h = 2.05 kSU, inside this round's 8 kSU.
- ZA-ZE arguments, taken verbatim from decisions/2026-12-05-oc-sac-vs-sac.md "Proposed next Zaratan batch" and
  decisions/2026-12-07.md (flags checked against ee8dae0's experiments/train_agent.py and SACConfig.target_fraction).
  Common: --tier dev --condition c-given --sigmas 0.0 0.2 --quarters 24000 --episodes 10 --seeds 0 1 ... 39; the
  launcher adds --platform hpc-a --workers 82 --backend local --out runs/train. Launcher: the clone's
  tools/launch_line_b_test.sh submit none 5 -- <args>, from repo-dev-20261206-ee8dae0 (HEAD ee8dae0, code clean), with
  OCMDP_ENV_ARCHIVE=<project>/env-snapshot-val.tar, OCMDP_ENV_BASE=<project>, account msai635-class, constraint
  epyc_7763, partition standard. Per cell: ZA --class-sizes 4 4 4 4 4 --set temperature=fixed alpha=1; ZB --class-sizes
  4 4 4 4 4 --set temperature=fixed alpha=0.3; ZC --class-sizes 8 5 4 2 1 --lam 0.9 --set temperature=fixed alpha=0.1;
  ZD --class-sizes 8 5 4 2 1 --delay 3 --set temperature=fixed alpha=0.1; ZE --class-sizes 8 5 4 2 1 --set
  temperature=auto target_fraction=0.89.
- 01:02:48-01:02:52 ZA-ZE submitted (script /private/tmp/claude-501/s/233276478630/scratchpad/submit_za_ze.sh, run on
  the login node through the owner's control connection), each "82 workers, from HEAD ee8dae0a10fa", 5 h limit:
  ZA job 24437671 (record slurm-logs/launcher-check-dev-20261207010248.job, submitted 2026-12-07T01:02:48);
  ZB job 24437672 (launcher-check-dev-20261207010249, 01:02:49); ZC job 24437673 (launcher-check-dev-20261207010250,
  01:02:50); ZD job 24437674 (launcher-check-dev-20261207010251, 01:02:51); ZE job 24437675
  (launcher-check-dev-20261207010252, 01:02:52). Ledger lines for the owner: five dev launches at 2026-12-07T01:02.
- 01:03 tracker refreshed after ZC1c landed: .venv/bin/python experiments/track_oc_sac.py wrote
  runs/oc_sac_tracker/tracker_20261207_010317.md and .json (184 rows from 144 reports; the ZC1c report is among them).
- 01:03 queue after submission: ZA-ZE PENDING (Resources/Priority), ZC1a and ZC1b RUNNING. No further cell is eligible
  now: ZC2 waits on E1b's reading (E1a dropped n_step=3; E1b, launched locally 00:42, has no report yet), and
  decisions/2026-12-07-value-of-coupling.md does not exist yet.
- 01:08 all of ZA-ZE RUNNING (started 01:03-01:05); ZC1a and ZC1b RUNNING 4 h 13.
- 01:1x session message: submit stage 1 of the noise-gap diagnosis (decisions/2026-12-06-oc-sac-improvement.md, "Diagnosis
  plan" and "Stage 0 read": evaluation only, rule fixed there) under task 3, from a patched clone. Command, as given:
  python experiments/evaluate_critic_greedy.py runs/train/train_20261206_152840_161085.json
  runs/train/train_20261206_152835_235341.json runs/train/train_20261206_152843_3251627.json --dqn-report
  runs/train/comparators_20261206_205900_94911.json --sigmas 0.0 0.2 --workers 82 --out runs/oc_sac_improvement
  (one node, 82 CPUs, 1 h limit; upper estimate 82 CPU-hours = 0.08 kSU).
- 01:13:14 patch made from this checkout (HEAD 788de3f, working tree as of 01:13): a temporary index (GIT_INDEX_FILE in
  the scratchpad; the repository's own index untouched) read from ee8dae0, `git add -A -- ocmdp experiments tests`
  (tracked changes plus untracked, non-ignored files), then `git diff --cached --binary --full-index --no-renames
  --no-color --no-ext-diff --no-textconv --diff-algorithm=myers --indent-heuristic ee8dae0 -- ocmdp experiments tests`.
  Patch /private/tmp/claude-501/s/233276478630/scratchpad/stage1/wt.patch, 2821 lines, SHA-256
  ee92025e80a6f0a18a41e97fea8720f968d1138516d28abd17313457ee5346ab. Files (status against ee8dae0):
    A	experiments/audit_comparator_report.py
    A	experiments/crossed_design.py
    A	experiments/diagnose_noise_gap.py
    A	experiments/evaluate_critic_greedy.py
    A	experiments/plain_mdp.py
    A	experiments/power_claim_b_noise.py
    A	experiments/size_from_dev.py
    M	experiments/summarise_matched_dev.py
    M	experiments/summarise_oc_sac_improvement.py
    A	experiments/sweep_value_of_coupling.py
    A	experiments/track_oc_sac.py
    M	experiments/train_comparators.py
    A	experiments/train_mdp_ablation.py
    M	ocmdp/agents/dqn.py
    M	ocmdp/agents/oc_sac.py
    M	ocmdp/agents/ppo.py
    M	ocmdp/objectives/state_entropy.py
    M	tests/test_comparator_agents.py
    A	tests/test_crossed_design_and_sizing.py
    A	tests/test_evaluate_critic_greedy.py
    M	tests/test_summarise_oc_sac_improvement.py
    A	tests/test_track_oc_sac.py
- 01:15 check on this machine: a fresh shared clone checked out at ee8dae0 with the patch applied (git apply --binary)
  regenerates a diff with the same SHA-256 ee92025e...; tests/test_evaluate_critic_greedy.py on that clone (PYTHONPATH
  the clone): 2 passed.
- 01:15 notice sent to the session for stage 1 (name, command, 0.08 kSU, patch SHA-256), submission after 01:31 unless
  stopped.
- 01:17 patch copied to the cluster as <project>/patches/wt-ee92025e.patch (SHA-256 ee92025e..., equal; made read-only).
  New sbatch generator <project>/launch_patched_sbatch.sh (copy /private/tmp/claude-501/s/233276478630/scratchpad/
  launch_patched_sbatch.sh, SHA-256 21a3738653dd3304b790a8b0c78cd132e84149ae878951e4f9f5dc6471a3cd21 on both sides):
  launch_comparators_sbatch.sh's archive check, node-local environment and verified copy-back, with the clean-code
  refusal replaced by a refusal unless the clone's diff against ee8dae0 (temporary index; tracked and untracked files
  under ocmdp, experiments, tests; the same git diff flags as above) has exactly the given SHA-256, checked on the login
  node and again on the compute node after the node-local clone is patched; also refuses --tier val/test and --prereg,
  copies listed input files (reports, checkpoints) into the node-local clone and checks them by one SHA-256 over the
  sorted per-file hashes, runs the given experiments/ script, and copies back new files under OUTDIR only.
- 01:19 cluster clone repo-dev-20261207-ee8dae0-wt-ee92025e made (git clone of repo-dev-20261206-ee8dae0, detached at
  ee8dae0, patch applied with git apply --binary). Its diff against ee8dae0, regenerated on the cluster (git 2.43.7; this
  machine has 2.53.0), has SHA-256 ee92025e..., equal to the patch; patched tree id cbc246f9e2a3c3ad39ef7beadf0dc5061a1fdd4c
  on both sides. Inputs copied in (cp -an, inputs only): the Z6, Z7 and Z10 reports and their checkpoint folders (160
  checkpoints each) from repo-dev-20261205-21a9b4c/runs/train/, and ZC1c's report from repo-dev-20261206-ee8dae0; report
  SHA-256 equal to this machine's copies (75d5bf74..., 008d936b..., a0063472..., 0333da00...). Reports run from this
  clone carry git state dirty=true.
- 01:20 login-node dry check of the job's node-local steps (clone of the patched clone, checkout, apply, diff SHA-256
  ee92025e..., inputs hash 2492aed18873bd4fce2bb10007f6adfb683321283e17db9a8db00affc95af63c equal before and after the
  copy); the check folder was removed.
- 01:20 session message: two value-of-coupling cells plus a smoke (decisions/2026-12-07-value-of-coupling.md), from a
  fresh patch; handled after stage 1's submission.
- 01:20:49 second patch, for the value-of-coupling cells (decisions/2026-12-07-value-of-coupling.md, "Cluster cells
  proposed"), made from this checkout's working tree as of 01:20 by the same method: /private/tmp/claude-501/s/
  233276478630/scratchpad/voc/wt.patch, 3140 lines, SHA-256
  3f818c346b638f68e053eb4ca5d4cf7a4bf2cfb80ed834f19361ebcbe6837731, patched tree id
  2b833fe0daa060b003fbb6cfa26c44a2559fa23d (reproduced from a fresh shared clone here). Files (status against ee8dae0):
    A	experiments/audit_comparator_report.py
    A	experiments/crossed_design.py
    A	experiments/diagnose_noise_gap.py
    A	experiments/evaluate_critic_greedy.py
    A	experiments/plain_mdp.py
    A	experiments/power_claim_b_noise.py
    A	experiments/size_from_dev.py
    M	experiments/summarise_matched_dev.py
    M	experiments/summarise_oc_sac_improvement.py
    A	experiments/sweep_value_of_coupling.py
    A	experiments/track_oc_sac.py
    M	experiments/train_comparators.py
    A	experiments/train_mdp_ablation.py
    M	ocmdp/agents/dqn.py
    M	ocmdp/agents/oc_sac.py
    M	ocmdp/agents/ppo.py
    M	ocmdp/objectives/state_entropy.py
    M	tests/test_comparator_agents.py
    A	tests/test_crossed_design_and_sizing.py
    A	tests/test_evaluate_critic_greedy.py
    A	tests/test_summarise_matched_dev.py
    M	tests/test_summarise_oc_sac_improvement.py
    A	tests/test_track_oc_sac.py
    A	tests/test_value_of_coupling.py
- 01:21 cluster: patch copied as <project>/patches/wt-3f818c34.patch (SHA-256 equal, read-only); clone
  repo-dev-20261207-ee8dae0-wt-3f818c34 made as the first (detached at ee8dae0, git apply --binary); regenerated diff
  SHA-256 3f818c34... and tree 2b833fe0... equal to this machine's. A truncated helper script left one empty directory
  (runs/train/checkpoints/dev) in this new clone; removed with rmdir. No inputs needed (training cells).
- 01:22 generator revised before any use (no job has been submitted with it): HOURS also accepts whole minutes with a
  trailing m (the smoke's 30 min limit), and an empty INPUTS list is recorded as "none" instead of hashing the clone.
  Final <project>/launch_patched_sbatch.sh SHA-256 0de4086cbd06c47afe497c7b2b54904efc92a44240dbb8961d5a8e9111be6484 on
  both sides (scratchpad copy /private/tmp/claude-501/s/233276478630/scratchpad/launch_patched_sbatch.sh). Dry run on the
  login node with a stand-in sbatch that submits nothing: its checks pass on wt-3f818c34 and the rendered job script
  parses (bash -n); the dry-run record and script were then deleted from that clone's slurm-logs. Each real job's
  rendered script is kept as slurm-logs/<name>.sbatch beside its .job record.
- 01:23 session message: ZA0 (ZA plus critic_entropy=0), rule fixed by the analyst in
  decisions/2026-12-07-results-critique.md C-08 before any ZA outcome. C-08's command equals the session's: --tier dev
  --condition c-given --class-sizes 4 4 4 4 4 --sigmas 0.0 0.2 --quarters 24000 --episodes 10 --seeds 0 ... 39 --set
  temperature=fixed alpha=1 critic_entropy=0 (launcher adds --workers 82 --platform hpc-a --backend local --out
  runs/train); critic_entropy is a SACConfig field in ee8dae0. Committed code, clean clone, launch_line_b_test.sh, 5 h,
  0.41 kSU upper. Notice sent; submission at about 01:39. (C-08 and C-09 are headed 01:45 and 01:50 but were in the file
  at 01:23 by this machine's clock; reported to the session.) sbalance 01:23: unused 16.57 kSU.
- 01:25 tests/test_value_of_coupling.py on a fresh shared clone at ee8dae0 with patch 3f818c34 applied (PYTHONPATH the
  clone): 14 passed in 4 min 20.
- 01:27 session STOP for VC-smoke, VC-s0.0 and VC-s0.2: the driver writes its report only after summarise() succeeds, so
  a long job could lose every per-episode value; the value-of-coupling agent is patching it. None was submitted (queue
  checked: no vc-* job). Clone repo-dev-20261207-ee8dae0-wt-3f818c34 and patch wt-3f818c34 stay on the cluster unused;
  after the session's go, a fresh patch and clone, a fresh smoke, then the two full jobs. Stage 1 and ZA0 proceed.
- 01:32 sbalance before stage 1: unused 16.53 kSU. 01:32:35 stage 1 submitted (no stop received since the 01:15 notice):
  job 24437811, name noise-gap-s1-20261207, from repo-dev-20261207-ee8dae0-wt-ee92025e via launch_patched_sbatch.sh
  (script /private/tmp/claude-501/s/233276478630/scratchpad/stage1/submit_stage1.sh), 82 CPUs, 1 h limit, OUTDIR
  runs/oc_sac_improvement; record slurm-logs/noise-gap-s1-20261207.job and rendered script .sbatch in that clone. Ledger
  line for the owner: one dev launch at 2026-12-07T01:32 (evaluation only, dirty code, patch ee92025e).
- 01:35 stage 1 (job 24437811) COMPLETED, exit 0:0, 1 min 26 (01:33:46 to 01:35:12, 82 CPUs). Its log shows the
  node-local code check (ee8dae0 with patch SHA-256 ee92025e...) and inputs check (2492aed1...) passed, and "copied back
  and verified". Copied back here with rsync --ignore-existing (neither existed):
  runs/oc_sac_improvement/noise_gap_stage1_20261207_013510.json SHA-256
  5bc30771202b5f78834667d452aea8ac8b96deea8251c7761ed828fb1179fa2c and .txt SHA-256
  4455a3effa4d43522d328bb9a466a32419ca0447667886e8114600a08c782614, equal on both sides. 480 checkpoint rollouts, every
  sampled-actor recomputation within tolerance (no "recomputation FAILED" line). This output records its sources' SHA-256
  but no git state of its own; the code behind it is ee8dae0 plus patch ee92025e (uncommitted code, i.e. dirty), traced
  by the job record slurm-logs/noise-gap-s1-20261207.job in that clone. The tracker is not rerun for it (it reads training
  and comparator reports only; no new one landed).
- 01:39 sbalance before ZA0: unused 16.43 kSU. 01:39:07 ZA0 submitted (no stop received since the 01:23 notice; the
  session confirmed "ZA0 as noticed"): job 24437841, record slurm-logs/launcher-check-dev-20261207013907.job in
  repo-dev-20261206-ee8dae0, 82 workers, from HEAD ee8dae0, 5 h limit (script
  /private/tmp/claude-501/s/233276478630/scratchpad/submit_za0.sh). Ledger line for the owner: one dev launch at
  2026-12-07T01:39.
- 01:4x session message: stage-2 cells S2-i to S2-vii (decisions/2026-12-06-oc-sac-improvement.md "Stage-2 cells", fixed
  before any stage-2 run): train_agent.py, val selections, (8,5,4,2,1), noise 0 and 0.2, 48k, dev seeds 0-19, 10
  episodes, --workers 40 --platform hpc-a --backend local --out runs/train, one switch each (actor_lr=0.001,
  actor_updates=2, critic_loss=huber, target_copy_every=250, critic_target=double_q, critics=single, critic_norm=layer).
  Uncommitted code, so a fresh patch and clone, taken only after the session's "stage 2 go" (the OC-SAC agent is running
  the bit-identity test). Submission script prepared, nothing taken or submitted:
  /private/tmp/claude-501/s/233276478630/scratchpad/stage2/submit_stage2.sh (launch_patched_sbatch.sh, 40 CPUs, 10 h
  limit, OUTDIR runs/train, so the report, its launch record and checkpoints come back to the clone). Upper estimate
  7 x 40 x 10 = 2.8 kSU; round upper total with the held VC cells about 7.8 kSU.
- 01:4x session GO for the value-of-coupling cells (driver patched: writes <launch>.raw.json before summarising, records
  not_summarised on failure; the old wt-3f818c34 patch is not used).
- 01:48:02 third patch, from this checkout's working tree as of 01:48 by the same method:
  /private/tmp/claude-501/s/233276478630/scratchpad/voc2/wt.patch, 6505 lines, SHA-256
  f3e508c9d964cef44d700ec4cc6c98f1970b73d753c48f46b23a4f27b3817425, patched tree id
  d51a55b4c7466a3d95d37777dc0657cf493f8915 (reproduced from a fresh shared clone here). It includes the OC-SAC agent's
  in-progress stage-2 edit of ocmdp/agents/oc_sac.py (switches off by default), so the default-path bit-identity test
  (tests/test_per_agent_overrides.py) is run on it beside tests/test_value_of_coupling.py and tests/test_critic_switches.py
  before the smoke. Files (status against ee8dae0):
    A	experiments/audit_comparator_report.py
    A	experiments/cells/2026-12-07-claim-s-certify-cells.json
    A	experiments/check_crossed_coverage.py
    A	experiments/claim_a_acc_draw.py
    A	experiments/claim_a_acc_prefix_gate.py
    A	experiments/claim_s_certify.py
    A	experiments/crossed_design.py
    A	experiments/diagnose_noise_gap.py
    A	experiments/evaluate_critic_greedy.py
    A	experiments/plain_mdp.py
    A	experiments/power_claim_b_noise.py
    A	experiments/read_value_of_coupling.py
    A	experiments/reanalyse_noise_gap_stage1.py
    A	experiments/size_from_dev.py
    M	experiments/summarise_matched_dev.py
    M	experiments/summarise_oc_sac_improvement.py
    A	experiments/sweep_value_of_coupling.py
    A	experiments/track_oc_sac.py
    M	experiments/train_comparators.py
    A	experiments/train_mdp_ablation.py
    M	ocmdp/agents/dqn.py
    M	ocmdp/agents/oc_sac.py
    M	ocmdp/agents/ppo.py
    M	ocmdp/objectives/state_entropy.py
    A	tests/test_claim_a_acc_prefix_gate.py
    A	tests/test_claim_s_certify.py
    M	tests/test_comparator_agents.py
    A	tests/test_critic_switches.py
    A	tests/test_crossed_design_and_sizing.py
    A	tests/test_evaluate_critic_greedy.py
    A	tests/test_read_value_of_coupling.py
    A	tests/test_summarise_matched_dev.py
    M	tests/test_summarise_oc_sac_improvement.py
    A	tests/test_track_oc_sac.py
    A	tests/test_value_of_coupling.py
- 01:48 cluster: patch copied as <project>/patches/wt-f3e508c9.patch (SHA-256 equal, read-only); clone
  repo-dev-20261207-ee8dae0-wt-f3e508c9 (detached at ee8dae0, patch applied); regenerated diff SHA-256 f3e508c9... and tree
  d51a55b4... equal to this machine's. Submission scripts: /private/tmp/claude-501/s/233276478630/scratchpad/voc2/
  submit_smoke.sh (8 CPUs, 30 min, output smoke-value-of-coupling/ inside the clone, outside runs/) and submit_full.sh
  (vc-s0.0 and vc-s0.2, 122 CPUs, 10 h, OUTDIR runs/value_of_coupling). The tests run on this machine rather than on the
  login node, on the same patched tree (tree id equal on both sides).
- 01:5x session message: add V1 to the value-of-coupling batch, same clone wt-f3e508c9, after the smoke passes:
  train_mdp_ablation.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 --cells 0.8:1 0.9:3 0:0 --sigmas 0.0 0.2
  --seeds 0-9 --quarters 12000 --episodes 10 --workers 62 --set temperature=fixed --set-oc-sac alpha=0.03 --set-sac
  alpha=0.1 --out runs/value_of_coupling; 62 CPUs, 3 h, 0.19 kSU upper; reading in decisions/2026-12-07-value-of-coupling.md
  addenda 1-3 (V1 moved to the cluster there, "Coordinator's decision"). The working tree's train_mdp_ablation.py,
  plain_mdp.py, tests/test_value_of_coupling.py and ocmdp/agents/oc_sac.py are byte-identical to the 01:48 patch's, so
  "the driver as it stands" is the one in wt-f3e508c9. Script /private/tmp/claude-501/s/233276478630/scratchpad/voc2/
  submit_v1.sh. Round upper total if stage 2 also goes: 2.54 + 0.004 + 2.44 + 0.19 + 2.8 = about 7.97 kSU, at the cap.
- 01:5x session "stage 2 go": the OC-SAC agent's final code has ocmdp/agents/oc_sac.py SHA-256
  daf07fb310529a81f014fd4757a17b1931980d4307f2791b524d1265b36ea6d2 (its bit-identity test against c6cd08c and switch
  tests passed, by its report), experiments/summarise_oc_sac_improvement.py 2454da5b..., tests/test_critic_switches.py
  68db770c...; all three equal in this working tree.
- 01:58:27 fourth patch, from the working tree as of 01:58 by the same method:
  /private/tmp/claude-501/s/233276478630/scratchpad/stage2/wt.patch, 6520 lines, SHA-256
  d9ef325f9a409d851aa8974a80ffd2cca708283b35982d44efcb10358c589cf3, tree 0edb888de5651faca949e37d4cff47f8bf65a43a; the
  same 35 files as the third patch (list above), with changed contents in some. (The third patch's oc_sac.py is also
  daf07fb3....) Reproduced from a fresh shared clone here.
- 01:59 cluster: <project>/patches/wt-d9ef325f.patch (read-only, SHA-256 equal); clone repo-dev-20261207-ee8dae0-wt-d9ef325f
  (detached at ee8dae0, patch applied), regenerated diff SHA-256 d9ef325f... and tree 0edb888d... equal; in the clone
  oc_sac.py daf07fb3..., summarise_oc_sac_improvement.py 2454da5b..., test_critic_switches.py 68db770c..., as confirmed by
  the OC-SAC agent. sbalance 01:59: unused 16.21 kSU.
- 01:59:12-01:59:15 stage 2 submitted (script stage2/submit_stage2.sh with the patch SHA-256 as argument), 40 CPUs and
  --workers 40 each, 10 h limit, OUTDIR runs/train, records slurm-logs/<name>.job and .sbatch in wt-d9ef325f:
  S2-i actor_lr=0.001 job 24437937 (s2-i-20261207); S2-ii actor_updates=2 job 24437938; S2-iii critic_loss=huber job
  24437939; S2-iv target_copy_every=250 job 24437940; S2-v critic_target=double_q job 24437941; S2-vi critics=single job
  24437942; S2-vii critic_norm=layer job 24437943. Reports carry dirty=true (commit ee8dae0 plus patch d9ef325f).
  Ledger lines for the owner: seven dev launches at 2026-12-07T01:59.
- 02:02 S2-iii (job 24437939, node compute-a8-15) FAILED, exit 128, after 8 s (02:00:08 to 02:00:16): the node-local
  `git clone` stopped with "fatal: failed to copy file to '/tmp/ocmdp-24437939/repo/.git/objects/...': No such file or
  directory", before the patch check and before any training; nothing was written. The other six stage-2 jobs passed the
  node-local code check (S2-vi on the same node, about 30 s later). Read as a transient node-local file-system fault, not
  an outcome. 02:02:56 the identical cell was resubmitted under a new name (records never overwritten): S2-iii job
  24437956 (s2-iii-r2-20261207), script stage2/resubmit_s2iii.sh. Ledger lines for the owner: the failed launch at
  2026-12-07T01:59 (counted among the seven above) and one more dev launch at 2026-12-07T02:02.
- 02:03 tests on the patched tree f3e508c9 (fresh shared clone here, PYTHONPATH the clone): tests/test_value_of_coupling.py,
  tests/test_per_agent_overrides.py and tests/test_critic_switches.py, 68 passed, 1 skipped in 14 min 41. The skipped
  test is the cross-commit bit-identity check against c6cd08c, which needs a worktree of that commit at a fixed path and
  so does not run in a scratch clone; that check rests on the OC-SAC agent's run on the same oc_sac.py (daf07fb3...).
- 02:03:36 sbalance: unused 16.15 kSU. VC smoke submitted: job 24437959 (vc-smoke-20261207), clone wt-f3e508c9, 8 CPUs,
  30 min, output smoke-value-of-coupling/ in the clone (outside runs/, not copied here). Ledger line for the owner: one dev
  launch at 2026-12-07T02:03 (smoke).
