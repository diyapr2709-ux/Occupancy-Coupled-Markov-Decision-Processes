# Proposal 2

I couldn't run the checker because I have no shell. I took the per-seed g values from the six reports' run-level `expected_failure_rate` arrays and worked them out by hand, using the checker's formula g = (U − A)/(U − R). The means reproduce each report's `summary` (for example (2,2) at 12k: 0.4855 against the logged 0.48544), and the intervals match the "±0.4" and "±0.15" in the criteria file. They are 4-digit hand arithmetic, so recompute them with the checker before anything is written down.

**Proposal: 30 dev seeds in a single stage, lengths {24k, 48k, 96k}, five configurations for both agents, two critic variants and two conditions. About 7 160 container-hours and 123 launches; val starts on 3 December at the earliest.**

## A. Seeds
Source reports: `runs/train/train_20261126_{021647_41464, 052546_10716, 052540_28240}` for (2,2) and `{052545_6788, 052547_23908, 052545_12828}` for (8,5,4,2,1). U − R is 0.043846 for (2,2) and 0.124553 for (8,5,4,2,1).

Per-seed g at 12k / 24k / 48k:
- (2,2): 0.845/0.940/0.957, 0.685/0.944/0.970, 0.846/0.862/0.870, −0.007/0.800/0.952, 0.059/0.085/0.138
- (8,5,4,2,1): 0.649/0.940/0.963, 0.776/0.959/0.973, 0.952/0.960/0.964, 0.914/0.970/0.980, 0.631/0.882/0.943

The required n is the smallest n with t(0.975, n−1)·SD/√n < 0.05:

| Step | SD(d), (2,2) | n | SD(d), (8,5,4,2,1) | n |
|---|---|---|---|---|
| 12→24 | 0.331 | 171 | 0.122 | 26 |
| 24→48 | 0.059 | 8 | 0.0225 | 5 (half-width 0.028 already at n = 5) |
| 12→48 | 0.386 | 232 | 0.139 | 33 |

The spread comes from g being bimodal: seeds either learn (g ≈ 0.8–0.97) or do not (g ≈ 0–0.14), and seeds that flip between the two dominate SD(d). If one seed flips by F ≈ 0.9, EQUIV needs n > F(1 + t)/0.05 ≈ 54.

**Adopt n = 30, dev seeds 0–29, one stage, no second look.**
- The single 95% t-interval keeps TOST at 0.025 per side, so there is no look to pay for.
- At n = 30, EQUIV at mean 0 needs SD(d) < 0.05·√30/2.045 = 0.134. That is 2.3 times the largest logged 24→48 SD.
- One seed flipping after 24k gives a mean of 0.03 and a half-width of 0.061, so the step is INCONCLUSIVE. This is intended: a flip means the cell has not converged.

## B. Lengths and the convergence rule
- **Lengths become {24k, 48k, 96k}.** 12→24 cannot be resolved at any affordable n (171 and 232 at (2,2)), and its logged means were +0.24 and +0.16.
  - This uses dev diagnostics at temperature 0, where the two agents are identical, so it cannot favour either one.
- **Rule:** L* is 24k iff 24→48, 48→96 and 24→96 all pass; otherwise 48k iff 48→96 passes; otherwise none.
- **Kept unchanged:** δ = 0.05, a(n) = 3, majority 15, the DIVERGING/DECLINING/FLAT_BELOW_MAJORITY/RISING/UNDECIDED stops, and "no default length".
- **A non-converging cell stops the line for the owner.** Cells are configuration × critic variant × condition × instance. L* is the maximum over all 40 of them.
- **The one checker change.** The design moves from module constants (`SEEDS`, `CONDITION`, `LENGTHS`, the fixed-0 check) into a named design table:
  - Entry `2026-11-26` reproduces today's constants.
  - Entry `2026-11-30` holds this design.
  - Within it, the (b) prefix and first-window-hash checks apply only to fixed-temperature cells. `alpha_lr` depends on `total_quarters` (`ocmdp/agents/oc_sac.py:90-92`), so learned runs are not prefixes of each other.
  - `_classify` and `_step` are not touched.
- **Tests for the change:**
  1. The six old reports under `2026-11-26` give output byte-identical to today's.
  2. A synthetic set with one 0.9 flip at n = 30 is INCONCLUSIVE.
  3. Learned cells at different lengths raise no (b) DEFECT.
  4. A wrong seed set is refused.

## C. Which agents train
- **Five configurations, the same for both agents:** fixed 0.01, 0.3 and 3, and learned at c = 0.77 and 0.89.
  - Both learned targets have to be in step 1. Their `alpha_lr` depends on the length, so only a run at L* qualifies what val will run.
  - The fixed temperatures cover both ends of the grid and its middle.
- **Not covered:** fixed 0.03, 0.1 and 1. L* is labelled "interpolated, not qualified" for them. The other route, all eight configurations, costs 8/5 of the compute.
- **The critic's entropy term is fixed now as a step-1 axis.** Both agents run with the term and with critic coefficient 0, in every cell. Val then treats the critic variant as part of each agent's candidate set, chosen identically by the val primary metric. It is never chosen from step-1 outcomes.
  - This needs a new `SACConfig` field and a test, which is code no one has written yet.
  - The 2025 preprint stays in `inbox/` and cannot be cited until the owner promotes it.

## D. Conditions
- **Both c-given and no-c run, at every configuration.**
- **The no-c confound has a fixed resolution:** no-c means "C is absent from the inputs but present in OC-SAC's regulariser".
  - Any no-c sentence states that OC-SAC receives C's classes through its entropy.
  - No class-free OC-SAC is built: that would be a new method and a scope change for the owner.

## E. Compute
- **Rates come from the host, not from Modal.** The least-contended logged runs are 2 534 s at 48k for (8,5,4,2,1), which is 0.0528 s per decision, and 3 607 s at 48k for (2,2), which is 0.0751 s per decision. The busiest is 18 704 s. Modal CPU speed is not measured.
- **Per seed and cell:** 168k decisions per agent, 336k per job set.
- **Container-hours:**
  - (8,5,4,2,1): 600 × 336 000 × 0.0528 s = 2 957 h.
  - (2,2): 600 × 336 000 × 0.0751 s = 4 206 h.
  - Total about 7 163 h, over 3 600 jobs. Without the critic axis it would be about 3 581 h.
- **Longest job:** 96k at (2,2) for both agents, 192 000 × 0.0751 s ≈ 4.0 h.
- **Split across workspaces by condition:** `modal-a` runs every c-given report and `modal-b` every no-c report. The checker is run once per condition, so its one-fingerprint rule holds within each workspace. Both agents of a seed stay in one job.
- **First, one probe launch per workspace** runs the full canary in about 10 containers. If their fingerprints differ inside a workspace, the design cannot meet the fingerprint rule on Modal, and it stops.
- **Launches:** 40 cells × 3 lengths = 120, plus 2 probes and 1 planner reference, for 123. At 40 per day that is three launch days: 30 Nov, 1 Dec and 2 Dec.
- **Wall time** is 7 163 / (2C) h for C concurrent containers per workspace. C is not measured; at C = 100 it would be about 36 h, and that figure is an assumption.
- **Earliest val start: 3 December.** That holds only if C ≥ 100 and Modal is no slower than the host; otherwise it moves later by the wall time above.

## F. Risks, the hostile reviewer, and what would show this design wrong
- **Modal CPU variety may break fingerprints** inside a workspace. The probe tests this before any spend.
- **96k is the first length where the replay buffer wraps** (`min(50 000, total_quarters)`, `oc_sac.py:287`). A drop at 96k could be that wrap, not instability.
- **`alpha_lr` at 96k is not derived**, because I did not read `alpha_lr_for` in full.
- **A reviewer would say:**
  - dropping 12k was chosen after seeing data;
  - three fixed temperatures are interpolated;
  - the critic axis doubles the tuning space;
  - n = 30 is fragile, since one flip gives UNDECIDED.

  My answers: the agents are identical at α = 0; the interpolated temperatures are labelled; the axis is applied identically to both agents; and the fragility is the severity the rule is meant to have.
- **The design is wrong if:**
  - SD(d) at 24→48 in any cell exceeds 0.134;
  - fingerprints differ inside a workspace;
  - fewer than 15 of 30 seeds learn at 24k in most cells;
  - the probe shows Modal more than about twice as slow as the host rates.
- **Prior work and owner acts:**
  - I did not check prior work on seed counts for discrete SAC in this session.
  - The two-look bound (`arena/2026-11-26-after-step1-stop-outcome.md`) is not used.
  - Promoting the preprint, adding the critic field, editing `budget.yaml` for the hours above, and lifting the B1 pause are all owner acts.
