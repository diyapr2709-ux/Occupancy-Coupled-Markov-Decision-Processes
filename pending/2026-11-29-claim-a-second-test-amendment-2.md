# Claim A second test: the twin's slug in run_order steps 5 and 6 (amendment 2, draft)

Written 2026-11-29 at about 18:30. Both test reports exist, and nobody has read any outcome value in either. The only
printouts so far are step 5's metadata checks, listed below.

## The defect

Each superseding file names its own report by its own slug, but finds its twin by the twin's superseded slug.

- **preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml:**
  - lines 505 and 507 name the twin as `2026-11-29-claim-a-second-family-k08-d01`;
  - line 5's header comment names the twin's file as `...-k08-d01.yaml`.
- **preregistrations/2026-11-29-claim-a-second-family-k08-d01-2.yaml:**
  - lines 504 and 506 name the twin as `2026-11-29-claim-a-second-family-k08-d005`;
  - line 5's header comment names the twin's file as `...-k08-d005.yaml`.

The superseded files (committed in 0bc2c79) were never launched. Their approvals were retired in 39b1916; no launch
record and no ledger line carry their slugs. So the literal lookup finds no record for the twin, and step 5 then makes
the test NOT COMPLETED.

The supersession note in both files says each is "identical to it but for those fields, its slug and this note". The
twin references are the original files' text, carried over unchanged when only the file's own slug was updated.

## The correction

In steps 5 and 6 of both files, the twin's report is the one launched under the twin's superseding file:
`2026-11-29-claim-a-second-family-k08-d01-2` for the (0.8, 0.1) launch and `2026-11-29-claim-a-second-family-k08-d005-2`
for the (0.8, 0.05) launch.

Nothing else changes: the decision rule, D, its interval and alpha, the verdicts and sentences, the scorer, the pins,
the null, the episodes and the folder are all as committed. Neither preregistration file is edited.

## Step 5 under the correction, already run (metadata only, no outcome value)

FREEZE = b9c8f5d467b30e37f72ded2ef0a9c98950bb8251. One launch record matches each superseding slug. Zero records match
either superseded slug.

- **k08-d005-2:** runs/phase/phase_20261129_155927_104299.json
  - `test preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml a80e30d8... hpc-a 0.8 0.05 40 False 840 168000 True True`
  - `git show HEAD:` hash: a80e30d8... (equal)
  - code paths at the report's commit equal FREEZE's: PASS
- **k08-d01-2:** runs/phase/phase_20261129_155943_1100543.json
  - `test preregistrations/2026-11-29-claim-a-second-family-k08-d01-2.yaml ed0a439e... hpc-a 0.8 0.1 40 False 840 168000 True True`
  - `git show HEAD:` hash: ed0a439e... (equal)
  - code paths: PASS

Both reports and their launch records were copied unchanged from the cluster clone. SHA-256 is equal to the cluster's.

## The owner's choice

- **Accept this amendment:** commit this file before scoring. Steps 6 and 7 then run as written, with the corrected
  slugs.
- **Read the files literally:** the test is NOT COMPLETED, and its test episodes are spent.
