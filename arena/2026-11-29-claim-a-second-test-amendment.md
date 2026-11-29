# Amendment to the second held-out test of Claim A

2026-11-29, about 15:15, before any theory prediction, gate count or power estimate exists for any of the 18 candidates.
It amends arena/2026-11-29-claim-a-second-test-outcome.md, which stays as committed in 1b80594.

**Struck:** in D2(c), the clause "E_null coverage at least 0.95 when the null is true".

**Why:** when the null is true, E_null's true value is 0, the lowest value E_null can take. A percentile interval of E_null
contains 0 only when more than half the lines are censored the same way as the null's, so the clause fails by construction
whenever most lines cross inside the grid, and D2(c) would then return "no test" whatever the design's power. The
implementer and an independent literature pass found this before any computation.

**What remains of D2(c):** the family launches only if its joint 40-line simulated power at n = 200 is at least 0.80, and the
false-pass share when the null is true is at most 0.0125 plus two Monte Carlo standard errors, the standard error being
that of a share of 0.0125 over the simulated data sets, sqrt(0.0125 x 0.9875 / N): with N = 400, a limit of about 0.0236,
so at most 9 false passes in 400 (the stricter of the two readings; the share's own estimated error would allow more).
Everything else in the outcome file is unchanged.

This file is committed by the owner before any prediction for a new candidate is computed.
