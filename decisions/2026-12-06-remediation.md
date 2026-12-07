# Decisions, 2026-12-06: remediation pass

Log of the remediation agent (brief in decisions/2026-12-06.md, last owner entry). Tracker:
pending/2026-12-06-remediation-tracker.md; owner texts: pending/2026-12-06-owner-items.md. Nothing committed, nothing
launched, nothing under runs/, preregistrations/, approvals/ or owner paths edited; no file of the OC-SAC agent touched.

- Line B secondaries as a new script, experiments/line_b_secondaries.py, never the frozen scorer. Chosen: import the
  scorer's own check_reports, pairing (paired_values) and per-agent cells (_cell), so every value uses the frozen
  imputation; the argmax contrast imputes a diverged run at the pooled worst of the argmax values, the scorer's rule
  carried to the secondary policy; McNemar is the exact two-sided binomial test on the discordant seeds (the design
  outcome names "exact McNemar"); the realised entropy share is printed at both noise levels, noise 0 being the
  preregistered one; the detectable difference is labelled post hoc and descriptive. Reason: no new rule, only the
  preregistration's definitions and the reviewer's derived quantities, printed under runs/ before any draft uses them.
- Mean-field predictions made by the pinned predictor from a clean worktree at 8a9849d (the arms' launch commit, the
  predictor's SHA-256 equal to the pin) with PYTHONPATH on that worktree, so no uncommitted ocmdp code entered them.
- Own defect: the predictor records --from-report as given, and an absolute path was passed, so the three
  runs/predict/predict_20261206_19* files carry a home path. runs/ is never edited, so they are pinned by hash in
  tests/test_system.py, the existing mechanism, beside the v3 check's report, which has the same defect. Every later
  command in this pass used repo-relative paths.
- Spreadsheet readers: spreadsheet.py kept as the one module because the extractors' typed view is the more general;
  the stored-text row view moved into it on the same parse, so the pull_* parsers see byte-identical rows. Decided on
  evidence: identical outputs on the three raw workbooks present, and two defects of the old typed reader (error cells,
  absolute targets) shown by tests before the merge.
- App flake: fixed in the test (retry on 429), not in app/server.py. Reason: the server's 429 is documented behaviour,
  the race is in the window between writing a response and releasing the lock, and app/ is outside this pass's brief;
  the server-side window is recorded in the tracker.
- B1 draft-2 keeps alpha 3: the rule fixed it from the frozen predictions alone; changing it after seeing the val
  non-learning rows would be a choice made after an outcome. The non-learning is disclosed with its numbers and carried
  into the licensing instead. Seeds, code identity and the scorer stay open.
- Ledger lines for Z1-Z5 use the launch records' times, the only per-launch times on this machine; the convention is
  stated beside them and the 18:23:19 ambiguity is reported, not resolved.
- Report draft: every sentence carries an approval mark; numbers traced by a script against the runs/ files cited in
  the same section; the run-auditor and adversarial-reviewer were run on it (their results in the tracker, R-03).
- v3 check fix built as a separate patch applied after the owner's v3 patch, verified on a scratch worktree with both
  applied; the corrected check is not run here (its reading belongs to the session under its pre-fixed rule).
