# Arena outcome: the next step that most strengthens Claim S (2026-12-07)

Criteria: arena/2026-12-07-claim-s-next-criteria.md, written at 01:05 before any proposer was spawned, with the owner's
criterion 1 (closest published work on random per-period assignment against fixed mixing, what Claim S adds beyond
it, and a check that would show each addition false). Three arena-proposer agents received one identical brief in one
batch; their reports are filed verbatim (repository paths made relative) as proposal-1, -2 and -3, numbered in an order
unrelated to arrival. One blind arena-judge read the criteria, the three files and the repository files they cite.

## Judge's ranking

1. **Proposal 2: certify the exact gap by enumerating draw histories, with a proved truncation bound; no seeds, no
   Monte Carlo.** Most honest and most feasible; moves "memory sets the sign" from unstatable to an instance-limited
   statement backed by a computer-assisted bound; carries one untested hypothesis (H2: the exact root lies below G2's
   root) and one instance-level M >= 3 certificate (H3). Its cost: the result holds only on a fast-relaxing corner
   (delta >= 0.55 per quarter, which the proposal calls clinically implausible), forced by the truncation error.
2. **Proposal 1 (close behind): prove the lam -> 1 limit of the exact gap (G ~ (1 - lam) Q / (2 (1 + lam))), hence a
   sign change in lam for a class, plus a dev scaling test at lam 0.90 to 0.98.** Worth more if the proof holds (a class
   statement), but its test is weaker than claimed and the remainder proof is an open risk.
3. **Proposal 3: family E on the three committed measured extractions.** Fatal as written: lazar-2013 (every source
   cell is collateral sensitivity, clipped to 0) and podnecky-2018 (no measured cell enters C) are block diagonal, so
   their rows have single support, the sign is proved (Theorem 6.2, Corollary 5.2), G = 0 at lam = 0 and G2 has no
   root. Its dev source is one of them; only maltas-wood-2019 can carry risk. The proposal also uses "first", on the
   proof note's 14.3 list, and its predict step computes exact lam = 0 values on the reserved sources before their test.

Scores (0-5; criteria 1-6): proposal 1: 4, 3, 4, 4, 3, 4. Proposal 2: 3, 3, 5, 4, 4, 4. Proposal 3: 4, 2, 4, 3, 3, 3. The
judge said the criteria separate proposal 3 clearly but do not cleanly separate 1 from 2; what would: whether the
theory-checker passes proposal 1's remainder argument, proposal 2's own one-minute feasibility check (|G2| / B_n >= 20
at the H1 points), and how the owner weighs a class theorem against named-instance certificates.

## The judge's derivation note on proposal 1, checked here

The judge derived that G2's limit as lam -> 1 is term by term (1 - lam) Q / (2 (1 + lam)), so that Proposition 9.4
(G2 <= 0 for lam >= 1/(2 + min a)) forces Q <= 0 on every instance under P1-P3. A scratch derivation check this
session (random instances with M 2 or 3 and A 2 to 4, drawn from a dev-range generator seed; finite-difference Hessian
of Phi; no simulation; scratchpad only; no value quoted) agreed: the scaled G2 at lam = 0.9999 matched Q on every
instance within the expected finite-difference and O(1 - lam) error, and no instance had Q > 0. Consequences, all for proposal 1: its planned Q > 0 instance and its census class
"ends agree positive" are empty; its sign prediction at lam near 1 cannot fail; Q is G2's limit, not a new predictor; and,
if Theorem A's remainder is proved, Corollary B covers every M = 2 instance with h_12 > 0, kappa_1 kappa_2 > 0 and
Sigma_12 < 0 (subject to 9.4's strictness condition), which is stronger than proposal 1 states.

## Factual errors the judge found

- Proposal 1: "the largest fresh cell was lam 0.8" (A03 is at 0.85); attributes "not sampled from any population" to the
  reviewer (it is the session's own pre-review wording); "14.3 forbids" computing on measured matrices (14.3 restricts
  statements, not computation); omits that the 2017 Mol Biol Evol paper's agent-based model includes multidrug
  resistance while asserting its fetched text has no draw-versus-mean comparison.
- Proposal 2: its 2004 PNAS sentence is attributed to a file that does not contain it (unchecked web snippet); "lam_c
  from proof note 9.5's closed form" holds only for p = (1/2, 1/2) with equal rates, not its p = (0.65, 0.35) cells; it
  names the 2017 Math Biosci paper as closest in framing and does not analyse the 2017 Mol Biol Evol paper the proof note
  names; it attributes the pathwise contraction to Lemma 2.1 (the coupling form is Lemma 2.2 (i)); rho = 0.85 reuses a
  seen matrix and p = (1/2, 1/2) is the mix the fresh-cell rule excluded; its step numbering for owner acts is
  inconsistent.
- Proposal 3: defect A above; plans a clipped-CS share "from each source CSV" (podnecky has none; lazar's holds binary
  calls); "two measured cross-resistance extractions" in its pass sentence (at most one has measured cross-resistance);
  "first".

## Disagreements between the proposals

- Reading data/instances in Claim S code now: proposal 3 yes; proposal 1 says it is an owner stop; proposal 2 defers it.
- A test-tier preregistration: proposals 1 and 3 draft one; proposal 2 says none is needed because nothing is seeded.
- Closest prior work: the 2017 Mol Biol Evol mixing paper (proposals 1 and 3, and the proof note) against the 2017 Math
  Biosci individual-prescription model (proposal 2).
- Whether the 2017 Mol Biol Evol paper is fully read: proposal 1 asserts no comparison in its fetched text; proposal 3
  flags an unread tail and supplement.
- Whether Q is a predictor distinct from G2 (proposal 1 yes; the judge's algebra and the check above, no).
- Route: a class theorem (1), certificates on named instances (2), evidence on matrices the session did not design (3).

## What all three missed

- From the judge: criterion 2 in full (no proposal has a powered, high-risk test as its central evidence); criterion 1
  in full (each leaves a source its additions depend on unread, and says so); the sampled-versus-mean execution work
  already in inbox/2026-11-29-claim-s-rl-novelty.md (discretely sampled relaxed controls, 2025) and the first-order
  memory-kernel analogue in inbox/2026-11-29-sampling-effect-lit.md (seasonal use, 2017).
- From this session: none reconciles the opposite sign reported for a white-noise continuous-time SIS model
  (inbox/2026-11-29-sampling-effect-lit.md) with Claim S's discrete-time causal timing; none addresses the R-28 unread
  novelty sources (Loginov 2008, Markov-jump first-moment theory, population-genetics Jensen results) beyond naming one;
  none touches the 40-quarter episodic objective, where the proof note gives signs but no magnitude; none takes up the
  line B relevance recorded on 2026-11-29 (a mechanism-entropy advantage could partly be this sampling effect, which a
  sampled-against-mixed execution control would separate).

## Decision (session, under the owner's delegation of Claim S decisions; logged in decisions/2026-12-07-claim-s.md)

Adopt proposal 2, with the judge's corrections built in:
- the prior-work section of its note analyses the 2017 Mol Biol Evol mixing paper as the closest framing and drops the
  unverifiable PNAS snippet;
- the root of G2 for every cell comes from the committed bisection (claim_s_fresh.lam_root), not from 9.5's symmetric
  closed form;
- freshness by distance: no rho, mix or rate within 0.05 of a seen value, which rules out rho = 0.85 and
  p = (1/2, 1/2);
- the truncation bound cites Lemma 2.2 (i);
- the feasibility check on a seen instance runs first and counts as no evidence.
Proposal 1 is recorded as the follow-on, conditional on the theory-checker passing a written remainder argument for
Theorem A; with the identity checked above, that would be a class-level sign change in lam. Proposal 3's surviving core
(maltas-wood-2019 under two mixes) waits for the owner's scope decision on reading data/instances in Claim S code.
Certification itself runs only after the owner commits the script, tests and cell file, from a clean worktree, as the
fresh-cell run did.

## Correction after the design review (2026-12-07, about 10:00)

The decision above says "no rho, mix or rate within 0.05 of a seen value". The cell file uses 0.04, because a value
exactly 0.05 from a seen one fails a floating-point ">= 0.05" test, and it does not check mixes (both are 0.05 from a
seen mix). The design review also replaced the fixed delta 0.5 with a ladder {0.2, 0.3, 0.5}, made the float bound
rigorous, and moved the question from the existence of a sign change (nearly given by Theorem 8.2 (iv) and continuity)
to the certified position of a zero relative to G2's root. Details: decisions/2026-12-07-claim-s.md, step 4.
