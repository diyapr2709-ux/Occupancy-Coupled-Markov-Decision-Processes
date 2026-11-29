# Arena criteria: the design of a second held-out test of Claim A

Written 2026-11-29, about 13:20, before any theory prediction or discrimination count exists for any setting the new
design will propose.

## The decision

Claim A's first held-out test (preregistrations/2026-11-27-claim-a-boundary-{delta,kappa}-3.yaml; result in
runs/claim_a/2026-11-27-claim-a-boundary-delta-3/primary.json) passed its error criterion and was inconclusive against
the theory-free null. The second family chosen by experiments/claim_a_family_gate.py from the six candidates of
experiments/claim_a_candidate_settings_2026-11-28.json failed its gate (decisions/2026-11-28.md, about 23:36): the best two
settings had 15 and 14 of 20 lines discriminating, and 15 each were needed. The owner asks for Claim A to be strengthened.
Decide the design of a new, separately preregistered held-out test:

- **D1. Candidate settings.** Which (kappa, delta, horizon) settings are candidates, and by what rule they are generated.
- **D2. The gate.** The statistic, the threshold, the family size and the tie-breaks that choose the family from the
  candidates; whether the gate's threshold stays at 15 of 20.
- **D3. Lines and base map.** Keep the 20 (delay, lam) lines of the base dev map runs/phase/phase_20261128_225704_2057779.json,
  or extend the delay and lam grid with a new base dev map (one cluster job, about an hour).
- **D4. The sigma grid.**
- **D5. The held-out test's decision rule**, including how it is read together with the first test (multiplicity), and
  which of E against the margin and E - E_null against 0 is primary.
- **D6. The held-out sweep's tier, seeds and episodes**, and its power.

## What it affects downstream

The new test either strengthens Claim A or reports a second honest null. The design determines whether a reviewer reads
it as a discriminating test or as a second bite after the first test failed.

## Hard constraints

1. The first test's verdicts and the failed gate stand as recorded and are reported beside any new result.
2. No setting may be a candidate whose dev map, test map, theory prediction or gate count has been seen: the six
   2026-11-28 candidates, the first family's held-out settings, the base setting, and the horizon-20 and horizon-80
   settings whose dev maps were read (experiments/claim_a_candidate_settings_2026-11-28.json, "fixed").
3. The candidate rule and the gate rule are fixed in a dated file before any prediction or count for a new candidate is
   computed. Predictions come from the existing stage-3 machinery (predictions/claim-a-2026-11-28/stage3/stage3_compute.py,
   numpy only, deterministic), run blind to every measured map.
4. CLAUDE.md: test seeds need a committed preregistration and the owner's approval file; one run per preregistration;
   intervals always; a null is a result; no search over instances, seeds, thresholds or metrics to convert a null.
5. The gate's inputs are the theory's predictions and a dev-tier map only; nothing at test tier is seen before the test.

## What makes one option clearly better

- The probability that the held-out test discriminates the theory from the null is high, by a rule that does not use any
  count already seen.
- It survives the reviewer's "second bite" objection: the multiplicity across the two Claim A tests is handled before
  the new test runs, and the reading of both together is fixed.
- It needs the least new compute and code, and fits on the cluster within a day.
- No free choice remains after any prediction, count or measurement.

## Evidence that would settle it empirically instead

None without computing predictions or counts for new settings, which constraint 3 forbids before the rule is fixed.
