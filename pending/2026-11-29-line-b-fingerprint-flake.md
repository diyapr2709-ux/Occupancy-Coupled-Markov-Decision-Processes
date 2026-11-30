# Line B: the file-system flake against val's one-fingerprint rule (owner decision)

Written 2026-11-29 at about 20:05. Nothing in it reads a val outcome: only platform fields, canary flags and Error or
Traceback lines.

## Found

**18 of 19 val reports are in runs/train.**
- 17 of them, and every launch, carry one platform fingerprint: 1ccf434951e6de50...
- One process in `train_20261129_151231_2111318.json` (f0.03 at 48 000) is off it: seed 102's two runs at noise 0.2,
  fingerprint a18e7a916f823b23...
  - It differs from 1ccf... in `distributions_sha256` alone. The arithmetic canary is full and identical, and every
    other field is equal.
  - It is the BeeGFS metadata-read fault seen in step 1, which flipped the same field. The rescan of five
    (installed_distributions) did not absorb it.

**f0.1d at 48 000 failed after 3 h 58 min.**
- installed_distributions raised because the package list never read the same twice.
- It wrote no report and is rerunning as job 24326927, due about 23:15.

## Consequences as committed

**Val selection.** experiments/val_selection.py, check_reports (line 354), requires exactly one fingerprint over
every launch and job. On these reports it refuses the selection, so line B cannot reach a test.

**Test.** experiments/train_agent.py runs test jobs strictly (line 903): a job whose fingerprint differs from the
launch's raises. installed_distributions raises when scans never agree.
- Either failure spends the test slug with no report.
- In val the flake hit 2 of 19 jobs, so a test of a few jobs is exposed.
- train_agent.py is in VAL_CODE_PATHS (line 127), so it cannot change between val and test without the test launch
  refusing (check_test_fingerprint).

## Options

**A. Recommended.**
1. **Val selection: extend step 1's "probe-set-arithmetic" rule to val.**
   - This is the rule you accepted for step 1 in design 2026-11-30b. A job whose fingerprint matches val's in every
     field except `distributions_sha256`, with the full and identical canary, counts as on val's platform.
   - It is written as a new dated decision before any val outcome is read, and implemented in val_selection.py.
     val_selection.py is outside VAL_CODE_PATHS, so the val-to-test code identity holds.
   - The preregistration's `platform_fingerprint:` line stays 1ccf..., the fingerprint of every launch and of all
     jobs but that one process.
   - The selection then runs from the main checkout at your commit on the copied reports, not in the val clone,
     because the clone is locked at 2b431fb.
2. **Test: run each test job from a node-local copy** of the same virtual environment, interpreter and clone.
   - The copy is made on the compute node at job start, its package metadata checked file by file against the source,
     and the report copied back.
   - This changes only the job script, not the code.
   - It qualifies only if the copy's fingerprint equals 1ccf... exactly. Smoke job 24327041 checks that now: same
     node type, no training, no ledger line.

**B. Keep the strict rule.** The val selection is refused. Line B stops at val and is reported as a platform defect.

**C. Rerun f0.03.** The val launcher refuses to rerun a configuration that wrote a report, so this needs a rerun rule
like step 1's 08:25 rule. Step 1 showed that reruns do not reliably clear this field. The test exposure remains.
