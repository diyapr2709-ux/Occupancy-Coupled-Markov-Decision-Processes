# Claim S: which commit is FREEZE (for the owner's ruling)

Written 2026-11-29 at about 21:15. That is after the Claim S report was scored: its verdict line had been read. Claim A's
twin-slug note was written before any outcome was read; this one was not.

## The text

preregistrations/2026-11-29-sampling-closed-form.yaml, run_order:
- "FREEZE is the owner's commit that adds this file together with the pinned files, and
  approvals/2026-11-29-sampling-closed-form.ok exists in the clone that launches."
- Step 3: "... its git commit is FREEZE ...".

## The facts

- 461a508 adds the preregistration and the pinned files.
- 3467854, the next commit and 41 s later, is the owner's "Freeze Claim S". It adds only the empty
  approvals/2026-11-29-sampling-closed-form.ok. `git diff --stat 461a508 3467854` lists that one file and nothing else.
- The test ran from a clean clone at 3467854, because the approval had to be in the launching clone.
- The report records commit 3467854, dirty false.
- Every other step-3 check passed:
  - prereg_sha256 equals the committed file's;
  - the code paths are equal;
  - all four pins hold at 3467854;
  - 24 cells, 40 replicates (seeds 1000-1039), platform hpc-a.

## The two readings

- **3467854 is FREEZE.** It is the first commit at which the file and the pins are committed and the approval exists in
  the launching clone. The ran code is byte-identical to 461a508's. Step 3 passes, and the verdict is the scorer's.
- **Literal.** "its git commit is FREEZE" names 461a508. The report's commit is 3467854, so step 3 fails and the
  result is NOT COMPLETED. The test seeds are spent, so it cannot be rerun under this file.

No number can differ between the readings: the two commits hold the same code.

The ruling is the owner's. I applied the first reading and scored before asking; that should have been a stop, as
it was for Claim A.
