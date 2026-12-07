# Claim S: certified signs and a certified zero of the exact gap, an addendum to the proof note

Pending, 2026-12-07; not a preregistration and not a claim. It adds to pending/2026-11-30-claim-s-proof-note.md (cited
below as "the note") without editing it, and it is the drafting part of the step arena/2026-12-07-claim-s-next-outcome.md
adopted (proposal 2, with the judge's corrections), revised after a design review and a theory check
(decisions/2026-12-07-claim-s.md, step 4).
- Sections 1 to 8 were written before the certification ran and are left as written, apart from the two sentences on
  the ladder marked as post-run. The run, its score and both reviews are in decisions/2026-12-07-claim-s.md, step 5.
- Any sentence built on this addendum, including the candidate wording of section 6, is the owner's call. Before any:
  the owner's commit of the script, tests and cell file, the certification run from a clean worktree, its score, and the
  run-auditor and adversarial reviewer on that. Turning any candidate sentence into an exception to the note's 14.3 needs
  a further dated addendum after the outcome, not this one.

## 1. The object and the question

G is the note's long-run gap: the stationary expected conditional failure sum_a p_a F_a(r_0) when one drug is drawn per
quarter, iid from an interior mix p, minus sum_a p_a F_a(r*), the failure of p applied every quarter. The note proves
its sign at lam = 0 for M = 2 (Theorem 8.2), for per-drug comonotone C at every lam (Theorem 6.2), and positivity on some
[0, lam_0) for M = 2 with Sigma_12 < 0 (Corollary 8.3). It proves nothing about where the exact gap changes sign as lam
grows, and its 14.3 lists "memory sets the sign", any threshold in lam for the exact gap, and strict positivity for
M >= 3.

The 2026-12-07 dev diagnostic found, on its three M = 2 bracket instances, the exact gap above 0 at half G2's root and
below 0 at twice it (decisions/2026-12-07-claim-s.md, "Reading after review"; its three M >= 3 bracket instances rest on
low points next to lam = 0 that the review withdrew as M >= 3 evidence). That is Monte Carlo on designed instances, and
it locates nothing finer than a factor of 4.

Two facts make the bare existence of a sign change nearly free on any two-drug instance: G(0) > 0 is proved (Theorem 8.2
(iv)), and G is continuous in lam (Corollary 8.3), so one certified negative point at any lam > 0 proves a sign change
below it. The question this step can answer with certainty is therefore a finer one: where, relative to G2's root, does
the exact gap change sign, at the slowest relaxation the a priori width bound says the enumeration can resolve?

## 2. Lemma E (enclosure)

Setting: premises P1-P5 of the note, with kappa_j max_a C_aj + delta_j <= 1 for every j (P2). Write
Phi(r) = sum_a p_a F_a(r), lo_j = min_a C_aj and hi_j = max_a C_aj over the drawable drugs, r*_j(x) = kappa_j x /
(kappa_j x + delta_j), f_j(r, x) = r + kappa_j x (1 - r) - delta_j r. For a history h = (a_{-n}, ..., a_{-1}) of the n
most recent draws, w(h) = prod_k p_{a_k}, and r^lo(h), r^hi(h) are the results of the delay-0 recursion

    pi <- lam pi + (1 - lam) C[a],   r <- f(r, pi)   (componentwise)

applied to h, oldest draw first, from (pi, r) = (lo, r*(lo)) and (hi, r*(hi)). The corners need not be reachable
states (lo_j may come from different drugs for different j); the argument is per mechanism.

**Lemma E.** For every n >= 0 and lam in [0, 1),

    sum_h w(h) Phi(r^lo(h)) - Phi(r*)  <=  G  <=  sum_h w(h) Phi(r^hi(h)) - Phi(r*).

*Proof.*
1. The delay. By the note's Remark 2.3 the stationary law of (pi_t, r_t) does not depend on the delay, so G may be
   computed in the delay-0 indexing, where r_{t+1} = f(r_t, pi_t) and pi_t contains a_t.
2. Pressure range. In the infinite-past solution (Lemma 2.1), pi_{t,j} = (1 - lam) sum_k lam^k C_{a_{t-k}, j} is a convex
   combination of column j's entries, so it lies in [lo_j, hi_j].
3. Resistance range. Under P2, f_j(., x) has slope 1 - delta_j - kappa_j x >= 0 for x <= max_a C_aj, f_j is
   nondecreasing in x for r <= 1, and f_j(r*_j(x), x) = r*_j(x). So for x in [lo_j, hi_j], f_j(., x) maps
   I_j = [r*_j(lo_j), r*_j(hi_j)] into itself. Start a copy of the chain at time -N from a state whose resistance lies in
   I_j (its occupancy on the drawable drugs) and drive it with the infinite-past solution's draws; it stays in I_j. By
   Lemma 2.2 (i) its distance from the infinite-past solution at time 0 is at most K (1 + N) rho^N, with K independent of
   N, so it tends to 0; I_j is closed, so the stationary r_{0,j} lies in I_j. The same holds at every t.
4. Monotone sandwich. Condition on the draws before -n. Then (pi_{-n-1}, r_{-n}) is fixed, and h, which is independent of
   it, drives r_0. Mechanism j's coordinate uses only pi_j and r_j (selection.py acts componentwise). After k draws the
   pressure is lam^k times its start plus terms in h, so it is nondecreasing in the starting pressure; each step is
   nondecreasing in r (step 3's slope, with pi in [lo_j, hi_j]) and in pi (r in I_j, so 1 - r > 0). So r_{0,j} is
   nondecreasing in both starting values, and by steps 2 and 3, r^lo(h) <= r_0 <= r^hi(h) componentwise.
5. Readout. dF_a/dr_j = C_aj prod_{l != j} (1 - C_al r_l) >= 0 on [0, 1]^M, so Phi(r^lo(h)) <= Phi(r_0) <= Phi(r^hi(h)).
6. Average over h with weights w(h) (r^lo(h) and r^hi(h) do not depend on the earlier draws), then over the earlier
   draws, and subtract Phi(r*). QED.

**Width.** Let s_j = 1 - delta_j - kappa_j lo_j >= 0. With Delta r = r^hi - r^lo and Delta pi = pi^hi - pi^lo,

    Delta r_{t+1} = (1 - delta - kappa pi^hi) Delta r_t + kappa (1 - r^lo_t) Delta pi_t <= s Delta r_t + kappa Delta pi_t,
    Delta pi after m + 1 draws = lam^(m+1) (hi - lo),

both nonnegative by induction, so after n draws Delta r_j <= s_j^n (r*_j(hi_j) - r*_j(lo_j)) + kappa_j (hi_j - lo_j)
sum_{m<n} s_j^(n-1-m) lam^(m+1), and the enclosure's width is at most sum_j cbar_j Delta r_j (mean value theorem on F_a,
|dF_a/dr_j| <= C_aj). The width shrinks like max_j(s_j, lam)^n, times n when s_j = lam. This is apriori_width in
experiments/claim_s_certify.py; predict uses it, before any enclosure, to fix each point's resolution.

**Floating point.** float_error_bound is a standard-model bound (every operation correctly rounded, every quantity in
[0, 2]) that also charges one rounding for each use of a decimal parameter stored in binary, so the certified interval
[G_lo - e, G_hi + e] is for the instance as written in the cell file, whose mixes sum to exactly 1 in decimals. The sums
over histories use math.fsum, which is correctly rounded, so the summation order is not a source of error; the bound's
derivation is in its docstring and is doubled for second-order terms. The theory check (decisions/2026-12-07-claim-s.md, step 4)
measured float errors of a few unit roundoffs on instances not in the cell file, far inside the bound.

**lam = 0.** Proposition 8.4's closure is finite and exact; exact_gap_lam0_rational evaluates it in rational arithmetic
from the decimal inputs, refuses a mix that does not sum to exactly 1, and its sign is certain, with no truncation.

**What the lemma is not.** A certificate on named instances, not a theorem about a class. Its cost grows as A^n and its
width as max_j(s_j, lam)^n, so it resolves signs only where resistance relaxes fast or the gap is large; at the rates of
the frozen test (delta 0.03 to 0.07) it resolves nothing at feasible depth.

## 3. Instances, points and rules

Fixed in experiments/cells/2026-12-07-claim-s-certify-cells.json before any prediction was read or any enclosure or
exact value was computed on them; the rules are in experiments/claim_s_certify.py's docstring and score().
- Six two-drug instances TD(rho) = [[1, rho], [rho, 1]], rho in {0.15, 0.3, 0.75}, p in {(0.65, 0.35), (0.75, 0.25)}, and
  one broad-drug instance, three one-hot drugs plus (0.7, 0.7, 0.7), p (0.2, 0.2, 0.2, 0.4). The broad drug carries all
  three mechanisms and lies above every column's minimum, so the instance is outside Proposition 8.6's condition.
- kappa 0.45 throughout. delta by rule: each instance takes the slowest rung of the ladder {0.2, 0.3, 0.5} at which every
  signed point is powered, else the fastest. The design review showed that a fixed delta 0.5 with kappa 0.45 minimised
  the only proved measure of G2's error (Proposition 9.3 (iii) at lam = 0), so the fixed choice leaned towards passing;
  the ladder moves each instance towards slow relaxation as far as the a priori width bound allows, using predictions
  only. After the run, that bound proved 12 to 1000 times looser than the realised widths, so slower rungs might also
  have resolved (not measured); and resolvability and G2's accuracy both come from the same fast contraction.
- Freshness by distance: every rate (every ladder rung included), rho and broad entry at least 0.04 from every seen value
  of its coordinate; the cell file's test recomputes the seen sets from runs/sampling/ and the 2026-12-05 cell file. The
  arena outcome had said 0.05; 0.04 is used because a value exactly 0.05 from a seen one fails a floating-point
  ">= 0.05" test, and it is recorded here as the change. The mixes are not checked by the rule; both are 0.05 from a seen
  mix, and p = (1/2, 1/2) and rho 0.6 and 0.85 are not used. The rates are far from every seen rate (delta) or at the
  rule's edge (kappa 0.45 against 0.4), so each instance is jointly far from every seen cell. Freshness carries little
  severity for a deterministic certificate in any case.
- Depth: the largest n with A^n <= 2^24 (24 for two drugs, 12 for four).
- Points: two-drug, lam = 0 (consistency with the exact closure), 0.5 lam_root, lam_root and 2 lam_root, lam_root being
  G2's first root by bisection at the chosen delta, with 2 lam_root < 0.99 required; then certified bisection in lam
  (the script's docstring, "Certify"). Broad drug: the exact lam = 0 gap (H3) and 0.5 lam_root (H3b) if G2 has a root.
- Resolution: a signed point is powered when |G2| / (a priori width + 2 e) >= 20 at its depth; unpowered points are
  declared by predict and not scored. A powered point that comes back unresolved counts against the prediction.
- consistency: every two-drug lam = 0 interval contains the exact closure value; a miss stops all scoring. At lam = 0 the
  starting pressure is multiplied by 0, so this does not exercise the memory path; tests/test_claim_s_certify.py
  covers that path against MeanFieldModel.simulate, brute force and exact rationals.
- H1 (per instance, then family): certified G > 0 at 0.5 lam_root and < 0 at 2 lam_root. A low point certified < 0 or a
  high point certified > 0 or either powered point unresolved fails the instance. Family: fail if any instance fails;
  pass if none fails and at least 4 of 6 pass.
- H2 (per instance, then family): the sign of G at lam_root, predicted < 0 ("below": a zero of G lies below G2's root)
  from Proposition 9.3 (iii), which gives G - G2 <= 0 at lam = 0 for M = 2. Family: fail if any instance is "above"; pass
  if no instance is "above" and at least 4 resolve.
- Zero bracket (per instance passing H1, a measurement with no verdict): certified bisection from the lam_root point
  narrows a bracket whose ends carry certified opposite signs, so it contains at least one zero of G; reported with its
  ratio to lam_root. Nothing here shows that the zero is unique.
- H3: the broad-drug instance's exact lam = 0 gap > 0, in rational arithmetic at its chosen delta.
- H3b: the broad-drug instance at 0.5 lam_root, against sign(G2), if powered.

What is near-foregone, said before any outcome:
- the existence of a sign change on each two-drug instance (G(0) > 0 and one negative point suffice);
- H1's low point on small-root instances (G(0) > 0 and continuity), and its high point, which the proved direction of
  G - G2 at lam = 0 pushes further negative;
- H2 on small-root instances, by the same direction and continuity;
- H3, a closed-form rational evaluation; the closure at the seen neighbour BD3(0.45) was already found positive this
  session (decisions/2026-12-07-claim-s.md, the review of the fresh-cell reading).
- The feasibility check of section 5 enclosed the exact gap at lam > 0 on fast-relaxing two-drug cells (delta 0.72)
  before this cell file was fixed, and found it close to G2 there; that bears on H1 and H2 in the fastest rung.
What carries risk: H1 and H2 at the slower rungs, where G2's error is larger; the certified zero's position relative to
G2's root, which no one has computed; H3b, if powered, which is M >= 3 away from lam = 0.

## 4. Prior work, and what this adds

Every source below is unpromoted gatherer output in inbox/ or is cited from the note's 14.1 (unopened); none may be cited
in a draft until the owner promotes it.
- Beardmore and Pena-Miller 2010, Math Biosci Eng 7(3):527-552 (inbox/2026-11-30-claim-s-improvement-lit.md, read in
  full): "The 50-50 mixing protocol for Problem 1 is defined by taking a constant value for the treatment protocol fa,
  namely fa(t) = 1/2 for all t ≥ 0." Random allocation is the mean by definition, so no draw-versus-mean gap exists there.
- Pena-Miller and Beardmore 2010, Math Biosci Eng 7(4):923-933 (same file, read in full): "the value c = 1/2 corresponds
  to the so-called '50-50' or random mixing protocol"; its Theorem B.1 is the deterministic limit in which fast cycling
  converges to the mix.
- Bergstrom, Lo and Lipsitch 2004, PNAS 101(36):13285-13290 (inbox/2026-12-07-cycling-results-named-papers.md, section
  6): "is greater for cycling of any period than for 50-50 mixing"; a deterministic compartmental model in which mixing
  is a patient fraction, so a per-period draw and its gap from the mean cannot arise.
- Beardmore, Pena-Miller, Gori and Iredell 2017, Mol Biol Evol 34(4):802-817, the closest framing named by the note
  (inbox/2026-11-29-claim-s-cross-resistance-lit.md): mixing is "a stochastically fluctuating, knowledge-free strategy"
  with constant bias; its analysed toy model assumes "no AB cross resistance"; its agent-based model includes multidrug
  resistance. The inbox file records no comparison of a fluctuating protocol with its constant bias; the paper and its
  supplement have not been read end to end in this project.
- Blanquart, Lehtinen and Fraser 2017, Proc R Soc B 284:20170679 (inbox/2026-11-29-sampling-effect-lit.md): resistance
  integrates past selection with an exponential memory kernel, linearised around constant use; the first-order,
  memory-kernel analogue, whose mean shift is zero by construction (the gatherer's reading).
- Reluga 2005, Math Med Biol 22(2):187-208 (same file): "the population's asymptotic growth rate is a monotonically
  increasing function of the oscillation period", a linear model in which temporal variation hurts; no randomised
  ward-level schedule.
- Montenegro, Mussi, Metelli and Papini, ICML 2024 (inbox/2026-11-29-claim-s-rl-novelty.md, "the closest RL work"):
  |J_D - J_A| <= L sqrt(d_A) sigma_A, a first-order, unsigned bound on executing a stochastic policy against its mean.
- Jia, Ouyang and Zhang 2025, arXiv 2503.09981 (same file): sampled execution converges to aggregated execution at a
  first-order rate in the mesh; "no closed form, no sign and no action-memory structure" (the gatherer's reading).
- Xu 2015, arXiv 1506.02342 (inbox/2026-11-29-sampling-effect-lit.md): in a white-noise SIS SDE, "the stochastic
  prevalence is bigger than the deterministic prevalence" above a threshold, the opposite sign in a related model. Not
  reconciled here; the note's causal timing (D1, D2) is the candidate reason, unproved.
- Colour reversal in ecology (the note's 14.1, unopened: Ripa and Lundberg 1996; Ruokolainen et al. 2009): the sign or
  size of a fluctuation effect changes with noise colour. This is the qualitative content of "memory sets the sign", and
  it is why addition (a) below is stated as a certificate on instances, not as a new phenomenon.
- An individual-prescription cycling and mixing model (Math Biosci 2017, bioRxiv 081067) was named by one proposer from a
  search snippet; not opened, and whether it draws per period is not known.

What this step adds, each with the check that would show it false:
- (a) On named two-drug instances of a product-failure, filtered-pressure model with cross-resistance, a certified
  bracket for a zero of the exact gap in lam, and its position relative to the second-order root. False as an addition
  if the colour-reversal or random-coefficient autoregression literature (the note's 14.1: Kesten 1973, Vervaat 1979,
  Brandt 1986, Ripa and Lundberg 1996, Ruokolainen et al. 2009; none opened) already gives the sign of
  E[1 - prod_j (1 - C_aj r_j)] under coloured input in such a model; false as a result if the certification gives an
  H1 or H2 fail.
- (b) Strict positivity of the exact lam = 0 gap on one named M = 3 instance with a three-mechanism drug outside
  Proposition 8.6 (H3); and, if H3b is powered, the sign at a lam away from 0. False if the rational value is <= 0, or
  H3b disagrees.
- Not an addition: the association tools, enumeration, interval bounds, or the existence of a sign change on a two-drug
  instance, which the note's Theorem 8.2 (iv) and Corollary 8.3 nearly give already.

## 5. Feasibility check on seen cells (not evidence)

runs/sampling/claim_s_certify_check_20261207_015202_57866.json (sha256
b6c805aae543ee66dae5293504367c6632c483759f4cf5f0d66879dbd1fec1c4), written by an earlier version of the script's `check`
on a dirty tree (recorded in the file): enclosures at depth 22 of the six seen D cells of the fresh-cell run, against
the Monte Carlo intervals of runs/sampling/claim_s_fresh_20261207_010400_28742.json. Every enclosure lies inside its
Monte Carlo interval and every resolution ratio is at least 126.9; the Monte Carlo intervals are the file's
monte_carlo_interval fields, and their widths are much larger than the enclosures', so "inside" is agreement within the
Monte Carlo's resolution only. The D cells relax faster (kappa 0.25, delta 0.72) than any rung of the ladder.

An earlier `check` call crashed while writing and left a truncated file,
runs/sampling/claim_s_certify_check_20261207_014943_56653.json. runs/ is not edited by agents, so it stays; the owner
may remove it. The script now serialises before it creates a file.

## 6. Candidate wording, for the owner, by outcome

Each is a candidate only; each instance is "a fast-relaxing corner (kappa 0.45, delta <rung> per quarter)".
- H1 pass on an instance, with a zero bracket [a, b]: "On this two-drug instance a computer-assisted enclosure of the
  open-loop mean-field model shows the exact long-run gap of drawing one drug per quarter positive at lam = x and
  negative at lam = y, with at least one zero in [a, b], which is c1 to c2 times the second-order root."
- H1 fail at the low point: "On instance X the exact gap is already negative at half the second-order root; with
  G(0) > 0, its sign changes below that point, so the second-order root misplaces the change by more than a factor of 2."
- H1 fail at the high point: "On instance X the exact gap is still positive at twice the second-order root."
- H1 fail by an unresolved powered point: "On instance X the exact gap is smaller than the second-order form by more than
  a factor of 20 at lam = x."
- H2: "On these instances the exact gap is negative (positive) at the second-order root, so a zero lies below (above) it."
- H3 pass: strict positivity at lam = 0 for one named M = 3 instance; 14.3's class item "strict positivity for M >= 3"
  stays.
- None of these says anything about measured C, closed loop, the 40-quarter objective, agents or line B. "Verified",
  "first" and "memory sets the sign" stay banned; any lam window for the exact gap is stated for a named instance only,
  after a dated addendum narrows 14.3.

## 7. Follow-on recorded, not started

The arena's second-ranked proposal (a lam -> 1 theorem for the exact gap) becomes stronger than its proposer stated: the
judge derived, and a scratch check this session agreed, that G2's lam -> 1 limit is (1 - lam) Q / (2 (1 + lam)) with
Q <= 0 on every instance (Proposition 9.4 in the limit). A proved remainder for G at lam -> 1 would give a sign change in
lam for every M = 2 instance with h_12 > 0, kappa_1 kappa_2 > 0 and Sigma_12 < 0. Its gate is a written remainder
argument passing the theory-checker.

## 8. Owner steps

1. Commit experiments/claim_s_certify.py, tests/test_claim_s_certify.py, experiments/cells/2026-12-07-claim-s-certify-
   cells.json, this addendum, the predictions file under runs/sampling/ and the decisions and arena files.
2. Then, from a clean worktree at that commit (one thread; an estimated hour of CPU at most, not measured):
       .venv/bin/python experiments/claim_s_certify.py certify --predictions runs/sampling/<predictions>.json
       .venv/bin/python experiments/claim_s_certify.py score runs/sampling/<report>.json
3. The run-auditor and the adversarial reviewer read the scored report before any sentence; any 14.2 or 14.3 change is a
   new dated addendum, not an edit of the note.
