# Line B, step 1 under design 2026-11-30: stopped at DEFECT

Write-up section for option (B) of decisions/2026-11-29.md:70: the owner keeps design 2026-11-30, its step-1 check stands at DEFECT, and line B stops at step 1. It applies only if the owner chooses (B). It states no performance number. Every count is cited either to decisions/2026-11-29.md, written `:N` for its line N, or to the check printout runs/dev_protocol/step1_2026_11_30_check.txt, written `p:N`. It has passed neither run-auditor nor adversarial-reviewer, and both are required before it is used.

## What ran

- **Design 2026-11-30** (experiments/step1_designs.json, fixed before any run of the design) trains every val candidate configuration for both agents, OC-SAC (entropy over resistance classes) and SAC (entropy over drugs). The runs are on dev seeds on class sizes (8, 5, 4, 2, 1) at noise 0, at 12 000, 24 000, 48 000 and 96 000 decisions (:6, :8, :65): 19 configurations (:44), one report per configuration and length. The reports trained on one Slurm CPU cluster, platform label hpc-a, from commit c6cd08c (:13, :65).
- **All 76 step-1 reports landed by 08:18 on 29 November** (:64). Backup jobs were submitted for the configurations projected near the 12 h limit, under a rule fixed before any 96 000-decision outcome (:8). Every backup was cancelled unread when its original completed, and no original timed out (:63, :64).
- **The check.** experiments/check_dev_protocol.py step1, design 2026-11-30, checker at c6cd08c run from its worktree (:65). Its inputs were the 76 reports, the planner reference runs/planner/planner_20261128_202007_583.json, and as probe the f0 report at 24 000 decisions, whose jobs carry one fingerprint (p:68; :65). The platform rule of the design is that every job's fingerprint lies in the probe's set.

## The DEFECT

- The planner reference was established (p:1).
- The check returned DEFECT for design 2026-11-30, with no training length (p:102). The only defects printed are platform-rule breaches: ten DEFECT lines, each a report with job fingerprints outside the hpc-a probe set (p:2-11). The reports are nc0.89 at 12 000; f0.03d, f0.1d, f3 and f3d at 24 000; c0.77d, c0.77, f0.3d and f0 at 48 000; and f0.01 at 96 000 (:65). No other kind of defect is printed (p:2-11 are the only DEFECT lines): none for temperature-0 identity, cross-length weight hashes, pairing, baselines, evaluation episodes, seed sets or commits. An independent pass over the reports' host and provenance fields found every other step-1 defect check that reads no outcome passing (:67).
- 14 notes record runs whose lengths ran on two fingerprints, so their first-window hashes were not compared (p:12-25). All 14 such runs, at fixed temperatures, have first-window hashes equal to the same seed's runs at other lengths on the probe fingerprint (:67).
- Under the design a DEFECT is a stop (:65; experiments/check_dev_protocol.py, docstring item 2). The checker returns at the DEFECT before computing any convergence statistic (experiments/check_dev_protocol.py, `step1`), so the printout holds none (p:102).

## Diagnosis

- **From job host and provenance metadata only, with no outcome read** (:65, :67): 22 run records from 11 worker processes, all in the 10 named reports (c0.77 at 48 000 has two), lie outside the probe's single fingerprint (:67). In all 11 processes the only field that differs from the probe is `distributions_sha256`, the hash of the installed-package list the process read, with 5 distinct values (:67). The arithmetic canary, CPU, SIMD level, torch and numpy builds and configurations, threads and environment all equal the probe's (:65, :67).
- **Mechanism.** `importlib.metadata.distributions()` only lists dist-info directories and reads their METADATA: a failed read yields an empty or "None==None" entry, and it never touches imports. Workers fork from a driver that has already imported torch, numpy, gymnasium and the agent (:67). The most likely cause is the transient read failure of the shared parallel file system that had broken job start-ups earlier that night (:15), met here while the package metadata was listed (:65).
- **Disclosed beside it:** four 12 000-decision reports' launch-driver fingerprints also lie outside the probe set, and the probe-set rule does not compare driver fingerprints (:67).

## The reruns

- **Rule, fixed at 08:25 before any rerun landed and completed at 08:40** (:66, :67). A rerun replaces its original only if (i) every job fingerprint lies in the probe set, (ii) for every seed and agent its initial, first-window and final parameter hashes equal the original's, or both runs diverged at the same decision with the same message, and (iii) each run's record equals the original's. Otherwise the DEFECT stands. The comparison prints hashes and the names of differing keys only, never a value (:68). For (iii) the checkpoint file path is left out of the comparison and the checkpoint's SHA-256 and size are kept: the path embeds each report's own name, so it differs between any two reports (:68).
- **Ten reruns were submitted**, one per DEFECT report (:66).
- **Judged by 13:10** (:72):
  - Replaced their originals: nc0.89 at 12 000; f3, f3d and f0.1d at 24 000; c0.77, c0.77d and f0 at 48 000.
  - Failed condition (i) only, while bit-identical to their originals in every run's weight hashes and records: f0.03d at 24 000 and f0.3d at 48 000. In each, two runs again differ from the probe in `distributions_sha256` alone. For f0.03d the flipped runs belong to another seed than in the original (:69).
  - f0.01 at 96 000 was still running at the last line-B entry (:72) and is not judged in decisions/2026-11-29.md.
- **What the reruns show.** Every rerun judged so far computed bit-identically to its original (:68, :69, :72). Yet `distributions_sha256` flips with the file-system fault, independently of what a run computes, so reruns cannot reliably clear it (:69). Under the 08:25 rule, a rerun that fails (i) leaves the DEFECT standing, and it goes to the owner (:66, :69).

## The decision

Design 2026-11-30 is kept, and step 1 stays DEFECT. The amended design 2026-11-30b (platform rule probe-set-arithmetic) was prepared and left uncommitted. It was tested on synthetic reports only and run on no step-1 report (:70, :71), so that the choice could not be informed by any convergence outcome of step 1 (:70). With step 1 not CONVERGED, nothing downstream launches (:71).

## Not measured

- **L\*, the training length step 1 qualifies:** not measured. The check stopped at the DEFECT before computing any convergence step (p:102).
- **Whether either agent, in any configuration, converges by 96 000 decisions:** not measured. No agent's gain share, learned count or diverged count at any length was computed. The check stopped first (p:102), and the reports were read only for host, provenance and hash fields (:65, :67, :68). The reports hold these records; under design 2026-11-30 no rule reads them after a DEFECT.
- **Step 2:** not run. This covers whether fixed temperatures hold, whether learned temperatures stay off the clamps and reach their targets, and whether the fixed grid must widen in either direction.
- **The val selection:** not run. This covers each agent's tuned configuration among the candidates, the matched-temperature curve, the bias bound and the test sizing.
- **The test:** not run. Nothing downstream of step 1 launches (:71).
- **Claim B, OC-SAC against SAC tuned at parity on (8, 5, 4, 2, 1):** not measured, at noise 0 or at noise 0.2. "At equal treatment cost" is not tested by this design (arena/2026-11-28-line-b-prereg-open-fields-outcome.md, D6).

Line B stands on no rung of the claims ladder. This section licenses no sentence comparing OC-SAC with SAC.
