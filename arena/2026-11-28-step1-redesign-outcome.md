# Outcome: the second step 1 for line B

## How it was decided

- **Criteria:** `2026-11-28-step1-redesign-criteria.md`, unchanged after the proposers were spawned.
- **Proposals:** three proposers, identical briefs, no access to each other, no phase or held-out data; `-proposal-1.md` to `-proposal-3.md`, verbatim, numbered in shuffled order. None could run the checker; all three recomputed the step-1 spreads by hand, and the judge verified them against the stored checker printout (`runs/dev_protocol/step1_20261128_check.txt`) to four digits. Proposal 2's seed table had two off-by-one errors.
- **The judge** ranked proposal 3 first, proposal 1 second, proposal 2 third; no hard constraint was broken. Proposal 3 was the only one to size seeds by power (TOST at 80% at a true change of 0, SD inflated to its 80% upper limit) and the only one whose checker change reduces exactly to today's rule.
- **Adopted: proposal 3, with amendments A1–A9.** Decided by the arena's scoring under the owner's instruction that the arena decides; the owner has separately authorised Modal spend across two workspaces and rule changes required by the platform (`decisions/2026-11-28.md`).

## Adopted design (step 1, version 2026-11-30)

- **Seeds:** 40 dev seeds, 0–39, one stage, no second look; a(40) = 4, majority 20 of 40.
- **Lengths:** {12 000, 24 000, 48 000, 96 000} decisions; margin δ = 0.05 on the change in g unchanged.
- **Rule:** for a cell, L* is the shortest length such that every step between lengths at or above it passes under the existing `_step`; for {12k, 24k, 48k} this is today's rule exactly, and the six 26 November reports score unchanged. A cell that does not converge stops the line, classed by its last step; no default length is ever returned. The overall L* is the maximum over cells.
- **Instance gated:** (8, 5, 4, 2, 1) only, the instance the val sweep and the test use (fixed on 26 November before any val data; (2, 2) is an A/A control by construction). n = 40 was still derived from (2, 2)'s spread, the worse one.
- **Configurations, identical for both agents (A1):** every val candidate, not a bracket: fixed temperatures {0, 0.01, 0.03, 0.1, 0.3, 1, 3} and learned targets at c ∈ {0.77, 0.89}. The judge found that fixed 0 is a val candidate no proposal qualified, and bracketing the other fixed values was an assumption; qualifying all nine removes the "interpolated" disclosure at 9/5 of proposal 3's compute. Learned targets must be trained at every length because `alpha_lr` depends on `total_quarters`.
- **Conditions:** c-given for all nine; no-c for the learned target at c = 0.89 only, its L* stated as qualified for that one configuration. The no-c confound is fixed in words: in no-c, OC-SAC still receives C through its regulariser, so a no-c contrast between agents is "C through the regulariser only, against no C" and licenses no sentence about entropy spaces; the clean no-c quantity is the within-agent contrast, condition against condition.
- **Critic entropy:** both agents keep the entropy term in the critic target, as the code is. The decoupled discrete SAC comparator is a scope addition the owner decides; if approved before launch it enters as further configurations on the same seeds and lengths, never after data.
- **Cells:** 10 (9 c-given + 1 no-c) × 4 lengths = 40 reports; 1 600 jobs, each one seed with both agents in one container.

## Amendments

- **A1.** All nine val candidates trained (above), so L* is qualified for every configuration val runs.
- **A2 (Modal fingerprint rule; owner-authorised rule change).** Modal places containers on different CPUs, so "one platform fingerprint per report set" cannot hold there. Replaced, for Modal designs only, by: each job records its fingerprint; a report set's set of fingerprints must be a subset of the set recorded by that workspace's probe launch; the two agents of a seed share one container and hence one fingerprint (pairing, unchanged); the set is reported with the verdict. Check (b) becomes: initial weight hashes must agree across lengths for a (variant, seed) (initialisation is seed-determined); first-window hashes must agree across lengths whenever the two jobs share a fingerprint, and are reported, not failed, otherwise; the (b) prefix rule for divergence applies to fixed-temperature cells only, since learned runs are not prefixes.
- **A3.** L* is combined across cells checked under different fingerprint sets by taking the maximum; this is stated as a rule.
- **A4 (probe).** Before the step launches, one probe report per workspace: the 12 000-decision length of the fixed-0.3 c-given cell on one workspace and of the fixed-1 c-given cell on the other, all 40 seeds. They are real cells of the design, so nothing is wasted; only their fingerprint sets and per-run `seconds` are read before the step; their outcomes are read by the checker with the rest. If a probe's fingerprints are not reproducible within the workspace on a re-launch of one job, the step stops for the owner.
- **A5 (timeout and concurrency).** `experiments/modal_backend.py`: `JOB_TIMEOUT` 24 h (a 96k pair takes up to about 14.8 h at the contended host rate); `max_containers` raised to the workspace's limit so the step's wall time approaches the longest job.
- **A6 (power caveats, disclosed in the design file and any later preregistration).** Per-step power 0.8 at a true change of 0 does not give the joint probability of qualifying any L* over cells; a real drift of +0.05 per doubling makes EQUIV unreachable at any n; one seed flipping between learning and not learning forces UNDECIDED below about n = 54; spreads at temperatures above 0 are unmeasured.
- **A7.** The planner reference (`experiments/planner_restarts.py --class-sizes 8 5 4 2 1`) is rerun at the design's commit; it is one launch.
- **A8.** Launch count: 40 reports + 2 probes (which are two of the 40) + 1 planner reference = 41 launch commands; the ledger's cap of 40 per day means two launch days or the owner raising `budget.yaml`.
- **A9.** Workspace split by whole cell (all four lengths of a cell on one workspace): five cells on `modal-a`, five on `modal-b`.

## Where the proposals disagreed

Seeds 33 / 30 / 40; lengths with or without 12k; both instances or one; four or five configurations; critic axis or not; c-given only, both conditions, or no-c at one candidate; split by configuration, condition or cell; 26 or 123 launches; probe of 33 jobs, about 10, or one job.

## Convergence

All three converged on one stage, δ = 0.05, adding 96k, the fixed bracket {0.01, 0.3, 3}, pairing within a job, splitting by report, probing first and stopping with no default length. Same brief, so weak evidence; the bracket in particular was not independently checked, and A1 replaces it.

## Owner acts

- Raise `budget.yaml` (headless USD and, if the step runs in one day, the launch cap).
- Decide the decoupled-SAC comparator before launch.
- Lift the B1 pause, with the prior-art question read.
- Run the probes and the launches, or authorise the agent's launch commands.
