# Arena criteria: the open fields of the line-B (Claim B) preregistration

Written 2026-11-28, about 23:20, before any val run and with no line-B outcome read. Step 1 (design
"2026-11-30") is running on the cluster and fixes L* by about 05:00-06:00 on 29 November.

## The decision

pending/2026-11-29-line-b-prereg-draft.yaml collects every decided field of the line-B preregistration
with its source and marks the rest OPEN. Decide the OPEN fields below. Fields already decided there
(the tuned-at-parity B1, the primary metric, m = 0.01, the instance, the candidate set, val seeds 100-109,
the platform, the reporting rules, the PRE-EMPTS disclosures) are not reopened.

- **D1. The matched-temperature curve.** CLAUDE.md requires it beside the tuned comparison. The test path
  (experiments/train_agent.py) allows one test launch per preregistration and refuses reused test seeds.
  Alternatives: the val table itself (every val job trains both agents at the same candidate) is the
  matched curve; a second arm on a disjoint split of test seeds inside the one preregistration (needs code);
  or something else.
- **D2. The no-c cells.** In the val set as selectable configurations, reported but not selectable, or excluded.
- **D3. Critic construction in the tuned contrast.** Each agent selects its own (critic_entropy 1 or 0) by
  the selection rule, or the construction is matched across the two agents, or both are reported with one primary.
- **D4. Floor and ceiling exclusions,** fixed before any gap is inspected: what quantity (for example the
  instance's U - R gap, a run's learned status), at what threshold, applied at val, test or both.
- **D5. Step 2's scope:** which step-1 reports `check_dev_protocol.py step2` checks before val (all 76, or
  those at L*), and what happens if its widening rule fires.
- **D6. Hypothesis and primary decision rule of the test:** a single test on a single quantity (for example
  the paired difference in stochastic expected failure rate between the tuned agents), its direction, the
  margin's role (superiority, non-inferiority or equivalence at m), how the two noise levels (0 and 0.2) enter
  (one primary, pooled, or each with a multiplicity rule), and how "at equal treatment cost" (CLAUDE.md line 5;
  dropped by a later scope outcome) is treated.
- **D7. Test sizing:** the rule that fixes the number of test seeds from the val spreads (computed after val,
  rule fixed now), the rho it assumes, and the number of test episodes.

## What it affects downstream

D1-D5 shape the val launch and the selection script (tools/launch_val_selection.sh,
experiments/val_selection.py), which must be committed before val; D6-D7 define the one test run and its
scorer, which does not exist yet. Every later sentence about Claim B rests on these.

## Hard constraints

1. CLAUDE.md binds: parity in every shared setting, temperature tuned per agent over the identical candidate
   set; one test run per preregistration; no choice after any outcome; exclusions fixed before gaps;
   intervals always, with the interquartile mean or probability of improvement and the runs that learned
   beside any mean; a null is reported as a result, never converted; the planner normalisation rule under noise.
2. Feasible with the existing code or a change small enough to land, with tests and a bit-identity check,
   in the val commit tonight. A per-agent configuration override is being added to train_agent.py now.
3. One platform (the cluster, label hpc-a, one fingerprint) for val and test.
4. No new comparator can be implemented and tuned at parity before the deadline; behaviour cloning of the
   planner and CEE are listed as not run, not added weak.
5. Step 1 qualifies L* at noise 0 only.

## What makes one option clearly better

- One primary test on one quantity, with no free choice left after val or test outcomes.
- It survives a hostile reviewer: the strongest honest SAC, parity by construction, the matched curve shown,
  the PRE-EMPTS hits disclosed, and a null statable as equivalence.
- It needs the least new code before the val commit and none after it.
- It is consistent with decided material, in this order of authority: CLAUDE.md, then the latest decisions/
  entries, then earlier arena outcomes, then drafts.

## Evidence that would settle it empirically instead

None before val for D1-D6. D7's seed count needs the val spreads; only its rule is decided here.
