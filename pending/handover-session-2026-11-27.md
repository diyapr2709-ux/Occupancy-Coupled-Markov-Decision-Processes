# Session handover, 27 November 2026, 18:00 host time (rtx-1)

For the next Claude session on this host. Read first: `CLAUDE.md`, `HANDOVER.md`, `decisions/2026-11-27.md` (especially the run-1 records and "Rules for the two held-out launches"), and both `-2` preregistrations. Not committed: the collaborator decides.

## State at handover

- **Not yet pushed.**
  - Local `main` is at `b170fabd3805f21b46ff05e4d82a912f881dc570`, one commit behind `origin/main` at `1e18eed11cca226a9eb22676347a47011a469700`.
  - `1e18eed` is the owner's commit:
    - the two `-2` approval files, renamed from the superseded pair;
    - the hook patch in `.claude/hooks/guard-seeds.sh`;
    - two lines of `decisions/2026-11-27.md`.
    
    It changes no code path. That was checked by fetch, and must be re-checked after the pull.
  - Uncommitted: `decisions/2026-11-27.md`, `runs/ledger.txt`, and run 1's report and launch record (both untracked).
- **Run 1, done.**
  - `runs/phase/phase_20261127_152800_26800.json`, SHA-256 `0e0ef4d603d5d1bf9728b1a6701f9bff17be7fe461479a22f5161cb6a47a6e20`.
  - Dev tier, commit `b170fab`, clean, 17 workers.
  - Ran 15:28:00 to 17:15:38 (107.6 min, measured), exit code 0.
- **Gate `after-run1`:** GATE PASS under both `-2` files, with 8 of 8 PASS each. Run 1 reproduced the pinned map bitwise: 480 results, 96 000 values compared, 0 mismatched, with `workers` ignored.
  - Worker-count invariance is tested at 17 against 30.
- **Agents.** The validator (run-auditor plus stats-verifier) passed run 1. The reviewer passed the launch rules K1–K7 and N1–N4. Both agents are gone with this account. Start fresh instances under HANDOVER section 3's firewall, before anything else.
- **Memory.** About 30.0 GB of commit memory was available at 17:58; 20 workers need 30.3 GB.

## Next steps, in order

0. **The collaborator commits and pulls** (Git Bash, from the repository root):
   ```
   git stash push -- decisions/2026-11-27.md runs/ledger.txt
   git pull --ff-only origin main
   git stash pop
   git status --short
   git add runs/phase/phase_20261127_152800_26800.json runs/phase/launches/phase_20261127_152800_26800.json runs/ledger.txt decisions/2026-11-27.md
   git commit -m "Record run 1, the dev-map rerun at b170fab: bitwise match to the pinned map, gate PASS under both -2 preregistrations; rules for the two held-out launches"
   git push origin main
   ```
   If the pop conflicts in `decisions/2026-11-27.md`, keep both texts whole.
1. **Post-pull checks, each recorded in decisions:**
   - `git diff --quiet b170fab HEAD -- ocmdp experiments tools preregistrations pyproject.toml seeds.yaml` exits 0;
   - `claim_a_gate.py pins` gives 16 PASS under each `-2` file;
   - `grep -c sweep_phase_diagram .claude/hooks/guard-seeds.sh` prints 1;
   - `ls approvals/` shows only the two `-2` files;
   - the ledger has no `|test|` line for either superseded slug;
   - the validator reviews `git diff b170fab 1e18eed -- .claude/hooks/guard-seeds.sh`;
   - the OS build and the `pip freeze` hash are re-read against the values recorded in decisions (K5).
2. **Workers.** Run `bash tools/rtx_guard.sh check W` with no `-- CMD`. W = min(20, the count admitted). Below 17 is a stop for the owner. Record every attempt.
3. **Window-wrapper test (N3).** Run the identical `start` wrapper with `bash tools/rtx_guard.sh check W -- printf "%s\n"` and the launch's arguments, minus the interpreter and script path. Confirm `--workers W` arrives intact and the window stays open.
4. **Kappa launch.**
   - Use the command in HANDOVER.md section 5, with W substituted and the interpreter written `.venv/Scripts/python`.
   - Run it in its own Git Bash window, via `start`, from exactly one Claude Bash call.
   - Afterwards, confirm exactly one `|test|…-kappa-2` ledger line.
   - It takes about 229 min at W = 20 and about 269 min at W = 17 (derived from run 1's measured time).
5. **Delta launch,** after kappa's report exists. Use HANDOVER.md section 6, with the same procedure: re-read W, the code-equality check, and the pins.
6. **Scoring.** Run `claim_a_gate.py score` under both `-2` files, then `claim_a_descriptives.py` (HANDOVER section 7). The verdict maps to exactly one preregistered sentence.
7. **Review.** The validator and the reviewer check the scorer's output and the draft sentence before anything is written down (HANDOVER section 8). Record each agent run in decisions (HANDOVER section 13).

## Standing rules

- **One Claude session on this host at a time,** and one guarded launch at a time.
- **The test-command text appears only in the launch command itself.** Never in another Bash call: not in a record written through Bash, a commit message, `check -- CMD`, or a wrapper test. The hook spends the test slug on any matching command text. Write records with the Edit or Write tool.
- **No commit while a launch runs.**
- **Commits and pushes are made by the collaborator only, never by an agent, and carry no Co-Authored-By line.**
- **Any gate FAIL, scorer refusal, refused or LOST test launch, pin mismatch, or W below 17 is a stop.** Record it in decisions, tell the owner, and do nothing else on that line: no relaunch, no other W.
- **Firewall.** No value is read from the 26 November maps, run 1 or the test reports before the verdict. Never open a launch's `output.log`; on a non-zero exit, grep it for `Error|Traceback|error:` only.
- **Nothing under `runs/`, `preregistrations/`, `ocmdp/`, `experiments/`, `tools/`, `seeds.yaml`, `budget.yaml` or `.claude/` is edited.** No approval file is created, copied or renamed.
- **No training launch before the deadline.** B1 is paused.
- **Everything is pushed by the night of 28 November.**
