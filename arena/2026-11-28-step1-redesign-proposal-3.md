# Proposal 3

I could not run `check_dev_protocol.py`: there is no shell here. Every spread below is my own arithmetic from the per-episode `expected_failure_rate` arrays of the six reports named in decisions/2026-11-26.md. For every report, my per-seed means average back to the report's own summary mean to within about 1e-7. Where my numbers and the checker's printout differ, the printout governs.

One limit up front: section E rests on Modal facts I did not measure. Per-core speed, the Modal concurrency limit and the CPU mix are all unknown. The recommendation is therefore conditional on two timing probes and on two decisions the owner has to take before any step-1 launch.

## A. Seeds

Per seed, g = (U − A)/(U − R). Then d = g(L′) − g(L) = (A(L) − A(L′))/(U − R).
- For (2, 2), U − R = 0.0438462 (from 0.38911679 and 0.34527059).
- For (8, 5, 4, 2, 1), U − R = 0.1245528 (from 0.25084398 and 0.12629117).

| Step | (2, 2) mean d, SD | (8, 5, 4, 2, 1) mean d, SD |
|---|---|---|
| 12k→24k | +0.2407, 0.3314 | +0.1579, 0.1224 |
| 24k→48k | +0.0514, 0.0590 | +0.0222, 0.0225 |
| 12k→48k | +0.2921, 0.3858 | +0.1801, 0.1387 |

For the (8, 5, 4, 2, 1) 24k→48k step I get the interval [−0.006, +0.0501]. That is INCONCLUSIVE by about 0.0001, and only the checker's own printout settles it.

**Seeds for a 95% t half-width below 0.05:** I solved n ≥ (t(0.975, n−1) · s / 0.05)² by iteration.
- 24k→48k: n = 8 for (2, 2) and n = 4 for (8, 5, 4, 2, 1).
- 12k→24k: n = 172 and n = 26.
- 12k→48k: n = 232 and n = 33.

A half-width of 0.05 is not enough to call EQUIV. It gives only about 50% power even when the true change is zero, because EQUIV needs the whole interval inside ±0.05.

**Seed count used for planning.** I used the TOST power formula: alpha 0.025 per side, power 0.8 at a true change of 0. I also inflated each SD to its 80% upper confidence limit from 4 degrees of freedom, a factor of √(4/1.649) = 1.557. This gives:
- (2, 2) 24k→48k: SD 0.0919, n = 38;
- (8, 5, 4, 2, 1) 24k→48k: SD 0.0350, n = 8.

**Recommendation: n = 40, dev seeds 0–39, in a single stage.**
- 40 is 38 rounded up, which makes a(40) = 4.
- It is taken from the worst logged SD of any late step. That SD stands in for the spread of the α > 0 configurations, which has never been measured. It was not chosen to favour either instance.
- 40 is above the 30-seed remedy of the 25 November arena, as P2-8 requires.
- There is no second stage, so there is no second look to pay for, and the derived two-look bound is not adopted.

The 12k-qualifying steps have mean changes of 0.16–0.29, far beyond δ, so no seed count makes them EQUIV. They are not powered.

## B. Lengths and the convergence rule

- **Lengths:** {12k, 24k, 48k, 96k}, with the margin δ = 0.05 kept.
- **The one checker change:** the lengths, seeds, instances and configurations are read from a design file. The file is committed and hashed before any launch.
- **The new rule:** L* for a cell is the shortest L such that every step between lengths ≥ L passes under the existing `_step`.
  - For {12k, 24k, 48k} this is exactly today's rule: 12k needs 12→24, 24→48 and 12→48; 24k needs 24→48. The old six reports therefore score unchanged.
  - With 96k added, 48k needs 48→96, and 24k needs 24→48, 24→96 and 48→96.
  - The overall L* is the maximum over the cells.
- **Tests:**
  - the six 26 November reports, checked against the 26 November design file, give the current output byte for byte;
  - synthetic fixtures check the 96k paths and the case where no length converges.
- **A cell that does not converge** stops line B, with the reason read from its last step: DIVERGING, DECLINING, FLAT_BELOW_MAJORITY, RISING or UNDECIDED. The checker never returns a default length.
- **Instance:** step 1 gates on (8, 5, 4, 2, 1) only, because val and test use only that instance. That was fixed on 26 November, before any val data (decisions/2026-11-26.md, "Toy claim design").

## C. Which agents train

- **Configurations, identical for both agents:**
  - fixed temperature 0.01 (the low end, closest to the α = 0 behaviour that failed to converge);
  - fixed 0.3 (the middle);
  - fixed 3 (the top);
  - learned targets at c = 0.77 and at c = 0.89.
- **Why both learned targets are trained:** `SACConfig.__post_init__` derives `alpha_lr` from `total_quarters`, so a learned configuration at L is a different configuration at each length. It has to be trained at every length.
- **What L* covers:** L* is the maximum over these five. Fixed 0, 0.03, 0.1 and 1 are covered only by bracketing, which is an assumption, not a test. The preregistration says so in those words.
- **Critic entropy, fixed now:** both agents keep the entropy term in the critic target (ζ = 1, the code as it is), in step 1 and in val.
  - Asad et al.'s decoupled SAC (ζ = 0; arXiv 2509.09838, BASELINE in inbox/2026-11-28-next-round-baselines.md) is a comparator addition, which CLAUDE.md reserves to the owner.
  - If approved before launch, it enters step 1 as a sixth configuration for SAC. If OC-SAC also drops its pushforward entropy from the critic, that is a seventh. Both would run on the same seeds and lengths.
  - It is never chosen after any step-1 data exist.
  - The code for it does not exist today: `oc_sac.py:343` hard-codes `alpha * agent.entropy(next_probs)` in the target.

## D. Conditions

- **c-given** is the primary condition and runs all five configurations.
- **no-c** runs only the learned target at c = 0.89. L* for no-c is stated as qualified for that one configuration only.
- **The confound's fixed resolution:** in no-c, OC-SAC still receives C through its regulariser, so the no-c contrast between agents is worded "C through the regulariser only, against no C". It licenses no sentence about entropy spaces. The clean no-c quantity is the within-agent contrast, condition against condition.

## E. Compute

- **Logged seconds.** The six reports sum to 372,271 s, or 103.4 h, over 60 runs and 1.68 M decisions. These are wall times under contention on rtx-1.
  - Mean rate on (8, 5, 4, 2, 1): 232,385 s / 840,000 = 0.2766 s per decision.
  - Fastest run, the 48k SAC run on seed 4: 0.0528 s per decision.
- **Size of the step.**
  - Each configuration and condition needs 40 seeds × 2 agents × 180k decisions = 14.4 M decisions.
  - Six configuration-condition cells × 4 lengths make 24 reports, or 960 jobs.
- **Container-hours:** 6,638 h at the mean rate, or 1,267 h at the fastest rate.
- **Longest job.** A 96k pair runs 53,107 s at the mean rate, or 10,138 s at the fastest rate.
  - `JOB_TIMEOUT` in experiments/modal_backend.py is 14,400 s.
  - Even a 48k pair at the mean rate (26,554 s) would be killed.
  - Raising the timeout is a code edit.
- **Launch count:**
  - 2 timing probes first, one per workspace: (8, 5, 4, 2, 1), 12k, dev seed 99, fixed 0.3. Only the seconds and fingerprints of the probes are read.
  - Then the 24 report launches.
  - That is 26 launches, under the ledger's 40 per day.
- **Split across workspaces:** by whole configuration-condition cell, so all four lengths of a cell share one workspace. Three cells go to `modal-a` and three to `modal-b`. Both agents of a seed share one container, so pairing holds.
- **Fingerprint rule (a likely fatal problem):** modal_backend.py itself records that containers land on different x86 CPUs, and that "two identical pinned launches trained identically on only 7 of 10 jobs".
  - The CPU string is part of the fingerprint, so the checker's "one fingerprint across all reports and jobs" will probably record a DEFECT on Modal.
  - If the probes show more than one fingerprint, Modal cannot satisfy step 1 without a second rule change. Criterion 5 forbids that. The choice then goes to the owner: change the rule, or run step 1 on rtx-1.
- **Wall time and val start date: not derived.** Modal's concurrency limit is in no file.
  - If all 960 jobs run at once, step 1 takes one longest job, about 2.8 h or 14.8 h.
  - Val could then start on 1 December at the earliest, after the probes on 30 November.

## F. Risks and what would show the design wrong

- **The strongest objection:** the α = 0 spreads may say little about α > 0. n = 40 rests on 5 seeds per step, inflated once.
  - It is not fatal: the check is still valid at any spread. A larger spread produces UNDECIDED, which is a stop, not a false pass.
- **Hostile reviewer, untrained candidates:** "L* is untested for fixed 0.03, 0.1 and 1." That is true; it is disclosed as bracketing.
- **Hostile reviewer, instance choice:** "Dropping (2, 2) dodged its 24k→48k mean of 0.051." The answer is that the instance was fixed on 26 November, and n was still derived from (2, 2)'s spread.
- **A known weakness carried over:** an instance can pass a step while 2 of 5 runs learned at the longer length. With a(40) = 4, the same weakness applies to counts out of 40.
- **What would show the design wrong:**
  - the observed SD of d at n = 40 being above 0.092 on any late step;
  - more than one fingerprint in the probes;
  - any 96k pair exceeding the timeout;
  - the no-c run at c = 0.89 not reaching ⌈n/2⌉ learned while c-given does (the flip stop of the 25 November outcome).

**Prior work:** Schuirmann (1987) for the TOST equivalence test; Browne (1995) for inflating a pilot SD to its upper confidence limit before computing n; Asad et al. (arXiv 2509.09838) for decoupling the critic's entropy term. The first two are cited from memory and were not fetched.

**Owner decisions before any step-1 launch:**
1. Adopt or reject the decoupled-SAC comparator.
2. Raise `JOB_TIMEOUT`.
3. Choose Modal or rtx-1 if the probes show more than one fingerprint.
4. Raise `budget.yaml`.

Files read: the six `runs/train/train_20261126_*.json` reports; `experiments/check_dev_protocol.py`; `experiments/modal_backend.py`; `ocmdp/agents/oc_sac.py`.
