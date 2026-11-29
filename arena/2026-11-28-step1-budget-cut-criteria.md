# Arena criteria: cutting the 2026-11-30 step-1 design to a budget and an 11:00 deadline

Written 2026-11-28, about 21:55, before any outcome of the design has been read.

## The decision

The step-1 convergence design "2026-11-30" (experiments/step1_designs.json) is 19 configurations
(10 coupled, 9 decoupled with `critic_entropy` 0) x lengths {12 000, 24 000, 48 000, 96 000}
x dev seeds 0-39: 76 reports, each 40 Modal jobs (one job per seed trains both agents). The two
probe reports (fixed 0.3 at 12 000 on workspace a, fixed 1 at 12 000 on workspace b) and the
planner reference ran at commit c6cd08c; the probes finish about 22:50. No other report has
launched. The owner has rejected the full design's cost and wants every report in by 11:00 on
29 Nov. What reduced design runs instead?

## What it affects downstream

Step 1 fixes L*, the training length used by val tuning (step 2) and the one test run of line B.
Its joint verdict (CONVERGED, UNDECIDED, NOT CONVERGED or STOP) and per-configuration flags decide
whether line B can proceed, and which configurations are flagged in val. A cut that makes L*
unreachable, or that removes a configuration from the val candidate set, propagates to every
later result.

## Hard constraints

1. Spend: the owner said "avoid this high of a budget" to about 2 400 USD (non-preemptible) and
   did not choose about 870 USD (the full design, preemptible). budget.yaml sets
   `max_usd_headless: 400` per day. The design must stay near or under 400 USD in total.
   Estimates use about 0.055 USD per preemptible container-hour (1 core, 1 GiB, list price).
2. Every report finished by 11:00 on 29 Nov, launching about 22:50 on 28 Nov (about 12 h).
3. Observed on Modal, not from a file under runs/: a 12 000-decision seed pair took about 70-85
   minutes per job; a 96 000 pair is projected at up to 8 times that (9-11 h). Preemption
   restarts a job from scratch and was seen on at least two of 80 probe jobs. Preemptible only:
   non-preemptible needs a code change and costs 3x.
4. No code change: the reports run from a worktree at c6cd08c, so they share the commit of the
   probes and the planner. A new design entry for the checker can be added afterwards.
5. CLAUDE.md: the fixed-temperature set {0, 0.01, 0.03, 0.1, 0.3, 1, 3} and the learned targets
   c in {0.77, 0.89} are the tuning candidate set of every entropy-regularised agent, and the set
   may only be widened. The decoupled construction was added on the owner's decision. Agents are
   compared on paired seeds with identical protocol. A changed design is a new dated entry with
   disclosures, never an edit of the fixed one.
6. Two workspaces (Team plan, 1 000 containers each), split by whole configuration as now; at
   most about 38 local driver processes at once (one per report).

## What makes one option clearly better

- It meets constraints 1 and 2 with margin, counting one preemption restart of the longest job.
- It keeps step 1 able to qualify an L* for the line-B training length that val and test can use,
  at the precision the design's EQUIV band (+-0.05 on a 95% t-interval) needs. The power note:
  n = 40 sized from the largest logged late-step SD; one seed flipping forces UNDECIDED below
  about n = 54; the 24k->48k interval at n = 5 had an upper end of +0.0501.
- It keeps every configuration of the candidate set in step 1, or, if it cannot, says which
  configurations lose their convergence evidence and how they are flagged in val.
- It is fully disclosed, chosen before any outcome, and has no free choice left to make after
  outcomes arrive.

## Evidence that would settle it empirically instead

None available before the deadline: the only spread data are the first step 1 at n = 5
(runs/dev_protocol/step1_20261128_check.txt, already seen and used to size this design).
No cheap experiment answers which cut keeps L* reachable.
