# Arena outcome: the open fields of the line-B preregistration

2026-11-28, about 23:40. Criteria: arena/2026-11-28-line-b-prereg-open-fields-criteria.md. Three proposers
with identical briefs (arena/2026-11-28-line-b-prereg-proposal-1.md to -3.md, numbered blind), one blind
judge. No line-B outcome had been read. Ranking: proposal 2, then 3 (close), then 1; no proposal won every
field, so the adopted composite takes each field's winner, with the judge's consistency fixes.

## Adopted composite

- **D1, the matched curve (proposal 2, whole-configuration matching from 1 and 3).** The val table is the
  matched-temperature curve, one per critic construction: for each candidate, the paired OC-SAC minus SAC
  difference on val seeds 100-109 with a t-interval and the interquartile mean, labelled "selection seeds,
  descriptive". The matched arms on test seeds are two companion preregistrations, frozen with the primary
  in one commit, each run once on its own disjoint test-seed block: in each, both agents train at one agent's
  whole selected configuration (temperature and critic construction), a learned selection replaced by a fixed
  alpha equal to the median last-window alpha that the val selection prints. An arm whose matched alpha is 0
  is not launched (the agents are identical there, so its contrast is 0) and the attribution reads from the
  other arm alone; if both agents select the same configuration, no companion runs. Verdicts follow the
  design outcome's Holm rule.
- **D2, the no-c cells (proposal 3; 2 equivalent).** Trained in val, printed as descriptive within-agent rows,
  never selectable, never run at test.
- **D3, critic construction (proposal 3; 1 equivalent).** Each agent takes its lowest val mean over all 17
  c-given candidates, construction treated like temperature; the matched arms match construction too. If the
  two agents' constructions differ, the tuned verdict says so.
- **D4, exclusions (proposal 2).** No run is excluded; diverged runs are imputed as already decided. Floor: at
  noise 0, uniform minus the every-quarter replanner (U - R, from baselines only) must be at least 2m = 0.02,
  checked on the val baselines before any agent row is printed (below it, line B is "not tested" and no test
  seed is spent) and on the test baselines by the scorer before any difference. No ceiling; an equivalence
  verdict where both agents' lower 95% bounds on their share of the replanner's gain reach 0.9 must say "both
  near the reference".
- **D5, step 2 (proposal 3).** `check_dev_protocol.py step2` checks the 19 step-1 reports at L*, its rules
  unchanged while step 1 runs; the missing downward widening test is added (at fixed 0.01, either agent's mean
  class entropy above 0.1 log M); the val launcher refuses on either widening flag. If widening fires, there is
  no val under this file: new points need a new dated design, and Claim B is not measured by the deadline.
- **D6, hypothesis and primary rule (proposal 2, treatment-cost line from 3).** H-tuned: the per-seed paired
  difference d = OC-SAC minus SAC in stochastic expected failure rate at noise 0, each agent at its val
  selection, 10 episodes, a diverged run taking the pooled worst over both agents. On the 95% two-sided
  t-interval of mean d: "lower" if its upper end is below 0, "higher" if its lower end is above 0; otherwise
  "equivalent" if the 90% interval lies inside (-0.01, 0.01); otherwise "inconclusive"; "lower" or "higher"
  with the 90% interval inside the margin reads "by less than m". Noise 0.2: secondary, with intervals and no
  verdict word, L* being qualified at noise 0 only. The mean-field prediction: descriptive if the selection is
  coupled, pinned by SHA-256, "not computed" if decoupled. "At equal treatment cost": stated as not tested
  (every policy gives one drug per quarter by construction; no drug cost is modelled); the claim's wording is
  the owner's.
- **D7, sizing (proposal 2, imputation from 3).** From the noise-0 per-seed val values of the two selected
  rows (pooled-worst imputation): sigma_d is the larger of the paired SD and sqrt(s_OC^2 + s_SAC^2), each
  inflated to its 80% upper limit (factor sqrt(9 / chi2_0.20,9) = 1.293); n is the smallest n >= 10 with
  n >= ((t_0.95,n-1 + t_0.90,n-1) sigma_d / m)^2 (TOST, 80% power at a true difference of 0), capped so that
  2n + 2 fits one node's cores, with the achieved power stated when capped; 10 test episodes; seeds 1000 to
  1000 + n - 1 for the primary, the next two blocks for the companions.

## Items for the owner (not decided by the arena)

1. Three preregistrations (the primary and two companions) to keep "one test run per preregistration"
   literal; the fallback is a multi-arm single launch, a training-code change before the val commit.
2. decisions/2026-11-28.md:1769 ("the paired contrast is always made at matched construction") against :1771
   (free choice): the composite reads :1769 as governing the matched arms only; the owner confirms or reverses.
3. Whether the not-tested bias bound applies unchanged to a decoupled-critic selection; to be fixed before the
   val printout is read. Missed by all three proposals.
4. The claim's wording, including "at equal treatment cost".

## Missed by all three, resolved here

- A matched arm whose configuration step 1 flagged as not qualified carries the flag into its verdict line;
  nothing else changes.
- Deadline: val and three test arms fit before the morning only if L* is 12 000 or 24 000; otherwise Claim B
  is reported as not measured in the deadline write-up, as decisions/2026-11-28.md already expects.

## Convergence, treated as weak evidence

All three agreed on the val table as the curve, companion preregistrations on disjoint seeds, H-tuned as
primary with the same verdict wording, a 0.02 floor from baselines only with no ceiling, the downward widening
test, and TOST sizing from inflated val spreads. Identical briefs produce correlated answers.
