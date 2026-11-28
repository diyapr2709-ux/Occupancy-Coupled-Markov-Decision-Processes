# Proposal 1

Recommendation in one line: one stage of 33 dev seeds; lengths {24k, 48k, 96k} with 12k dropped; four configurations run identically for both agents; c-given only; critic entropy kept; reports split across the two workspaces by configuration; 26 launches.

The checker could not be run because there is no shell in this session. I recomputed per-seed g by hand from each report's ten per-episode `expected_failure_rate` values, using U and R from the report summaries. As a check, the per-seed means reproduce the summary means of `train_20261126_021647_41464` (share 0.4854) and `train_20261126_052545_6788` (mean A 0.153157). Values are good to about ±0.0002.

## A. Seeds

Per-seed g for OC-SAC:

| Instance | Length | g, seeds 0–4 |
|---|---|---|
| (2,2) | 12k | .845 .685 .846 −.007 .058 |
| (2,2) | 24k | .940 .944 .862 .800 .085 |
| (2,2) | 48k | .957 .970 .870 .952 .138 |
| (8,5,4,2,1) | 12k | .649 .776 .952 .914 .631 |
| (8,5,4,2,1) | 24k | .940 .959 .960 .970 .882 |
| (8,5,4,2,1) | 48k | .963 .973 .964 .980 .943 |

Mean and SD of d per step:

| Instance | 12→24 | 24→48 | 12→48 |
|---|---|---|---|
| (2,2) | +.241, SD .331 | +.051, SD .059 | +.292, SD .386 |
| (8,5,4,2,1) | +.158, SD .122 | +.022, SD .0225 | +.180, SD .139 |

The (8,5,4,2,1) 24→48 interval is [−.006, +.050], INCONCLUSIVE by 0.0002.

n for a 95% half-width t(.975, n−1)·SD/√n below 0.05:
- (2,2): 12→24 needs n = 172; 12→48 needs n = 232; 24→48 needs n = 8.
- (8,5,4,2,1): 12→24 needs 26; 12→48 needs 33; 24→48 needs 4.

Each SD rests on 4 degrees of freedom. I plan on the one-sided 95% upper bound, SD·√(4/χ²₀.₀₅,₄) = SD × 2.372:
- (2,2) 24→48: 0.140, so n = 33 (33/t(32)² = 7.95 > (0.140/0.05)² = 7.84; n = 32 gives 7.69).
- (8,5,4,2,1) 24→48: 0.053, so n = 7.

**Adopt n = 33, dev seeds 0–32, fixed now.** There is one stage and no second look, so the full alpha of 0.025 per side applies. Caveats:
- A half-width below 0.05 is necessary but not sufficient. EQUIV needs |mean| + half < 0.05.
- The spreads come from α = 0. Spreads at α > 0 are not measured.
- 12k cannot be qualified at (2,2) at any affordable n, so it is dropped (B).

## B. Lengths and the convergence rule

- **Lengths {24k, 48k, 96k}.** 12k goes; 96k is added, because the (2,2) 24→48 mean of +0.051 sits at the margin.
- **Margin δ = 0.05, unchanged.**
- **Rule:**
  - L*_c = 24k iff 24→48, 48→96 and 24→96 all pass.
  - Otherwise 48k iff 48→96 passes.
  - Otherwise the configuration does not converge. It is classed by the 48→96 step as DIVERGING, DECLINING, FLAT_BELOW_MAJORITY, RISING or UNDECIDED, in that order.
- **Severity.** If any configuration or instance does not converge, the line stops for the owner. No L* is returned for any configuration, and no default length ever. L* is the maximum over configurations and instances.
- **The one checker change.** The length ladder becomes a versioned rule set:
  - v1 is (12k, 24k, 48k) with today's pins;
  - v2 is (24k, 48k, 96k), with seeds 0–32 and the four configurations below;
  - the version is selected by the report set and printed;
  - the step-1 pin to fixed temperature 0 becomes "one configuration per report set".
- **Tests:**
  - the six 26 November reports still give STOP and UNDECIDED under v1, with unchanged intervals;
  - synthetic v2 report sets give every class;
  - mixing v1 and v2 reports is refused.

## C. Which agents train

- **Configurations.** Fixed α ∈ {0.01, 0.3, 3} and learned c = 0.89, identical for both agents.
- **Argument.** The three fixed values span the grid's ends and middle, and the grid points they leave out sit between them. L* is the maximum over the four.
- **Not covered:** fixed 0.03, 0.1 and 1, which are interpolated, and learned c = 0.77. c = 0.77 matters because `alpha_lr` depends on `total_quarters`, so learned runs are not prefixes of longer ones. Fixed 0 is qualified by nothing, because v1 stopped.
- **What reports and the val preregistration must say:** L* was measured for these four configurations only.
- **Critic entropy: fixed now, not an axis.** Both agents keep the entropy term in the critic target. OC-SAC's claim concerns entropy in the return.
  - The decoupled discrete SAC (ζ = 0; arXiv 2509.09838, from `inbox/2026-11-28-next-round-baselines.md`) is a new comparator. Adding it is owner scope under CLAUDE.md.
  - If the owner adds it, it gets its own v2 step 1 before val.
  - This is fixed before data, so the variant cannot be picked after seeing which one learns. The cost is a reviewer's "SAC is not the strongest"; see F.

## D. Conditions

- **c-given only.**
- **The no-c confound, resolved now.** OC-SAC's entropy uses C's classes even in no-c, so a no-c result cannot read as "OC-SAC without C". No-c is not run this round, and L* stays unqualified for it. Any later no-c arm needs either a class map the agent is not given, or SAC given the same map. That is scope for the owner.

## E. Compute

Seconds per decision, from the logged `seconds` of the six reports:
- **Contended host:** total 372 271 s over 1 680 000 agent-decisions gives 0.222 s per decision.
- **Least contended:** the five (8,5,4,2,1) 48k SAC runs (`train_20261126_052545_12828`), 17 289.6 s over 240 000 decisions, give 0.072 s per decision.
- **Modal per-core speed: not measured.**

Container-hours and wall time:
- **Size.** 4 configurations × 2 instances × 33 seeds × 2 agents × (24k + 48k + 96k) decisions = 88.7 M decisions.
- **Container-hours:** 1 774 h at 0.072 s per decision; 5 470 h at 0.222 s (88.7 M × 0.222 / 3 600).
- **Longest job.** A 96k pair is 192k decisions: 3.84 h at 0.072 s, 11.8 h at 0.222 s.
- **Code change required.** `modal_backend.JOB_TIMEOUT` = 4 h (`experiments/modal_backend.py:26`) must rise to 24 h first. That file is in `experiments/`, not a protected directory.

Launches and workspaces:
- **Launch count:** 24, one per (configuration, instance, length), plus one probe per workspace, for 26 against the ledger's 40 per day.
- **Split by configuration, not by job.**
  - modal-a: fixed 0.01 and 0.3.
  - modal-b: fixed 3 and learned 0.89.
  - Each configuration's six reports are one checker call, so the one-fingerprint rule applies within a workspace.
- **Container concurrency limit per workspace: not derived.**

Calendar:
- Probes on the morning of 30 November; all launches the same day.
- Finished in about 4–12 h of wall time if concurrency allows 396 containers per workspace.
- Checker on the night of 30 November or on 1 December.
- Val could start on **2 December** at the earliest, after the owner's commits and the val preregistration, and only if everything converges with no DEFECT.

## F. Risks, reviewer, falsifiers

- **Fingerprints, the main risk.** `modal_backend.py:28-31` records that pinned containers land on different CPUs, and that identical launches matched on only 7 of 10 jobs. A 33-job report may carry more than one fingerprint, which is a DEFECT under (b) and the fingerprint rule.
  - The probes measure this first. If one probe of 33 jobs shows more than one fingerprint, stop for the owner. That is a second rule change, which this proposal does not spend.
- **Spreads at α > 0 may exceed the planned 0.140**, and then n = 33 ends UNDECIDED. That is a stop, not a reason to add seeds.
- **A hostile reviewer would say:**
  - "L* is untested at 0.03, 0.1, 1 and c = 0.77": granted and labelled.
  - "SAC is not the decoupled SAC": owner scope, decided before data.
  - "c-given only": the confound makes no-c uninterpretable.
  - "Timings come from a contended Windows host": they are, which is why a bracket is given.
- **What would show the design wrong:**
  - more than one fingerprint in a probe;
  - a logged SD(d) on 48→96 above 0.140;
  - any configuration ending INCONCLUSIVE at n = 33;
  - a fixed-α 96k run diverging where its 48k prefix did not.
- **Prior work:** Colas, Sigaud & Oudeyer 2018 ("How many random seeds?", a power analysis for RL seed counts); Henderson et al. 2018 (Deep RL that matters); Agarwal et al. 2021 (rliable, IQM). None of these was fetched this session.

## Files the numbers come from

- `runs/train/train_20261126_021647_41464.json`, `train_20261126_052546_10716.json`, `train_20261126_052540_28240.json`, `train_20261126_052545_6788.json`, `train_20261126_052547_23908.json`, `train_20261126_052545_12828.json`
- `experiments/check_dev_protocol.py`, `experiments/modal_backend.py`

Stored checker output is reported at `runs/dev_protocol/step1_20261128_check.txt`; I did not read it.
