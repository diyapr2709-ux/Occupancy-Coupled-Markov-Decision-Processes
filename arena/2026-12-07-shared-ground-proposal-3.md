# Proposal: reproduce the 2015 equilibrium-steering tables first, then measure the exact closed-loop optimum against them

Criteria file read: `arena/2026-12-07-shared-ground-criteria.md`.
Material read: the inventory and the three gatherer files, the external-code review, the 2024 DQN verdict, the 2026-12-05 results-programme outcome, `pending/2026-12-06-owner-items.md` (the item the brief calls O-4.5 is **O-4 item 5**, "The 2015 drug-ordering targets"; there is no `O-4.5` string in that file).

One procedural note before the proposal: a web search I attempted for a novelty cross-check on closed-loop steering over these landscapes was refused by a safety classifier, so this proposal rests on repository material only. That gap is named as a required owner-visible step in section 5 and section 4 below (a lit-scout PRE-EMPTS pass before any wording), not papered over.

---

## 1. The option I recommend

**Reproduce, first and only, Tables 1 and 3 of PLoS Comput Biol 11(9): e1004493 (2015), doi:10.1371/journal.pcbi.1004493 — the equilibrium-steering tables — by reimplementation from its Eqs 3, 4, 6 and 7 in exact rational arithmetic, on the growth-rate landscape of PLoS ONE 10(5): e0122283 (2015), doi:10.1371/journal.pone.0122283, Table 4, parsed from the source XML. Then, only if the reproduction verdict is "reproduced", compute the exact finite-horizon closed-loop optimum on the identical model and compare it cell by cell with the published open-loop optima.**

### 1a. The exact reported quantities that are the targets

Primary target set, in three classes (cells as filed in `inbox/2026-12-05-nichol-2015-reproduction-targets.md`, all "reported by" the source):

- **Class B (exact integers / bit strings).** Table 1 columns "# of Peaks" and "Fittest peak genotype", 15 rows each.
- **Class A (two printed decimals).** Table 1 columns "Prob. (no steering)", and the probability beside the best single, best ordered pair and best ordered triple, for the 15 final drugs, excluding the cells printed "-" (a shorter steering set already reaches 0) and the "*" cells of the single-peaked SAM row.
- **Class C (exact integers).** Table 3, the six count columns ("better"/"worse" for singles, pairs, triples) for the 15 per-drug rows: 90 cells.

Reported-only, **not** part of the verdict: Table 3's printed percentages (derived from the counts; our percentages are recomputed from our own counts and printed beside the source's), Table 3's two "Overall" rows (checked as the sum of our per-drug counts, see the tie-breaking of source inconsistency 3 below), the r = 1 and r → ∞ sentences, and **the whole of Table 2** — Table 2 reached this repository only as a fetch-tool transcription (`inbox/2026-12-07-cycling-results-named-papers.md` says "verify before use"), so it cannot carry a verdict.

### 1b. Why this one, before everything else in the inventory

Only two inventory entries give exact, tabulated, deterministic, seed-free targets on openly licensed data, and both sit on the same landscape table. Of the two, the steering tables are the stronger first target:

- Its model rules are **stated in the paper** (Eq 3 with r = 0; Eq 4's self-loop at a local optimum; the uniform prior; "drugs are prescribed for sufficiently long for evolution to proceed to equilibrium"), and the one rule the paper omits (the tie bucket of Table 3) has **documented** reference-code behaviour recorded in `pending/2026-12-07-external-code-review.md` item 7. The companion planner, doi:10.1371/journal.pone.0122283, states neither a tie rule nor the self-loop at a local optimum (both are inferences in the gatherer file), and its target tables are tool transcriptions with one internally contradictory cell (EPM 1111 at k = 4 printed below the abstract's own stated EPM minimum).
- 90 exact-integer count cells make the test severe: counts are not rounded, so any error in the parse, the bit order, the peak rule, the limit matrix or the tie bucket shows up.
- Article CC0, landscape article CC BY 4.0, computation exact and seconds of CPU, no seeds, no external code installed or executed, no cluster, no commercial solver.
- It is the target the 2026-12-05 results-programme arena already named for rung 1 once the targets were filed; they are now filed.

Why not each of the others, in one line apiece: the 2024 DQN result (PNAS 121(16): e2303165121, doi:10.1073/pnas.2303165121) is closed — no target could be fixed (`experiments/repro/weaver2024/VERDICT.md`, blockers 1-5); the 2019 and 2025 collateral-sensitivity MDPs (doi:10.1371/journal.pbio.3000515, doi:10.1371/journal.pbio.3002970) have no tabulated number, only a figure ratio; the risk-averse and risk-neutral time-machine planners (arXiv 2501.10769, doi:10.1016/j.mbs.2024.109191) need a commercial MILP solver plus unreleased scenario generation; the 2011 ward-switching and 2004 mixing studies (doi:10.1371/journal.pcbi.1001094, PNAS 101(36): 13285) are figure-only targets; the 2026 ward PPO (arXiv 2611.38426) is one unseeded training run behind unlicensed code and reports no training-run variance, so no tolerance can separate "reproduced" from "one more draw"; the 2026 Gymnasium simulator's hosted report (SoftwareX 35: 102872; arXiv 2603.11369) has medians without intervals behind scenario configurations and hyperparameters that are not in the repository at the reviewed commit.

**Named follow-on, not part of this proposal's commitment:** the one-substitution-per-drug planner, doi:10.1371/journal.pone.0122283 Tables 6, 7 and 12, reusing the same parsed landscape and the same harness, after those tables are read directly from the source rather than from a transcription. Its EPM is the same move rule as r = 0, so almost all code is shared.

### 1c. Route: reimplementation from the paper's equations, and every open choice fixed now

Files (new): `experiments/repro/steering2015/SPEC.md`, `build_landscape.py`, `steering.py`, `tables.py`, `VERDICT.md`; `tests/test_steering2015.py`; outputs to `runs/repro/steering2015/` as new files with a SHA-256 manifest. Exact arithmetic via `fractions.Fraction` (stdlib); no new dependency. No `train*`/`compare*`/`sweep*` launch, so no tier budget is consumed and no seed tier is touched.

Open choices, each resolved **from the paper first, the reference code's documented behaviour second**, and each written into the decision file and `SPEC.md` before any run:

1. **Data provenance.** Code reads a parsed copy of Table 4 produced by `build_landscape.py` from the JATS XML of PMC4422678, committed as `data/external/landscape-2015/growth_rates.csv` with its SHA-256 in `SPEC.md`. Code never reads any file under `inbox/`. (Resolution source: paper; CLAUDE.md "Gathered material".)
2. **Bit order and column mapping.** Genotype bits are M69L, E104K, G238S, N276D as the source's Table 2 gives them; the integer index is the bit string read as binary, first bit most significant, matching the reference code's documented indexing. (Paper for the bit names; reference-code review for the index convention, disclosed as such.)
3. **Numeric precision.** The printed three-decimal values at the stated ×10⁻³ scale are used as exact rationals. Because r = 0 enters Eq 3 only through the strict ordering of neighbour fitness, the scale is irrelevant and only ties matter; this is asserted in a test, not assumed. (Paper.)
4. **Eq 3 at r = 0.** Uniform over strictly fitter Hamming-distance-1 neighbours. Equal fitness is neutral and cannot fix, so an equal-fitness neighbour enters neither numerator nor denominator; it also does not block peak status. (Paper, quoted sentence on neutral mutations; the same behaviour is recorded for the reference code.)
5. **Eq 4.** A genotype with no strictly fitter neighbour has self-transition 1. (Paper.)
6. **The limit matrix P\*.** Every transition strictly increases fitness, so the chain is acyclic apart from self-loops at peaks and P^t is constant for t ≥ 2^N. P\* is computed as P^16 in exact rationals, with an assertion that P^16 = P^17 exactly for all 15 landscapes. The paper's licence for this is "this limit is reached after only finitely many matrix multiplications"; the reference code instead squares to float equality, which is disclosed as the rejected alternative. (Paper first.)
7. **Composition.** A steering sequence X₁…X_k before final drug x gives μ P\*_{X₁} … P\*_{X_k} P\*_x from the uniform prior 1/16. Steering drugs may repeat and may equal the final drug, per Table 3's footnote. (Paper.)
8. **"Highest peak of the landscape".** The target genotype is the argmax of the landscape row. Whether that argmax is a peak is asserted, not assumed; the alternative reading (argmax over peaks only) is recorded and, if the two ever differ on this data, the run stops and both are reported rather than one being chosen.
9. **Table 1's optimum, not its named sequence.** The comparison is on the attained minimum probability. The published named sequence is checked only for "the published sequence attains our computed optimum", because the reference code's tie order (drug order AMP…FEP, lexicographic, strict `<` against a running best initialised at 1.0) is an artefact of the implementation, not a stated rule. Named-sequence agreement is reported, never a verdict cell.
10. **The "-" and "*" conventions.** Implemented as a consistency check (a longer set is omitted iff a shorter one already attains 0; SAM is single-peaked and pinned), with its agreement reported; the review records that these entries are editorial and not printed by the reference code.
11. **Table 3's tie bucket (the rule the paper does not state).** Primary reading, fixed now: exact rational comparison; "better" strictly smaller, "worse" strictly greater, equal is a third, unprinted bucket. This is the reading the paper's own exact model implies, and it explains why "better + worse" falls short of the denominator in most rows. One **pre-declared** sensitivity, reported beside the verdict and never able to change it: the reference code's documented |difference| < 1e-15 in float64. Declaring it now is what keeps it from being a post-hoc switch.

Tests in `tests/test_steering2015.py`: row sums of P and P\* are exactly 1; P\* idempotent; peaks are exactly the self-absorbing states; P^16 = P^17; the parse round-trips 15 × 16 cells; a hand-built 3-locus landscape with a known answer; the r = 0 scale-invariance assertion of choice 3.

### 1d. Tolerance and the reproduction rule, fixed before any run

- Class B: **exact** match required, 15 of 15 for both columns.
- Class A: |computed − printed| ≤ **0.005** per cell (half of the printed precision, which is the tightest tolerance the two-decimal printing permits; there is no sampling error to add, since the computation is exact).
- Class C: **exact integer** match per cell, 90 cells. No tolerance; counts are not rounded.
- **Flagged source inconsistencies, reported and never matched by adjustment.** The three recorded in the targets file: (i) the CXM triples-better percentage, (ii) the TZP pairs-better percentage, (iii) the per-drug triples-worse cells summing to 33191 against the printed Overall 33200. (i) and (ii) fall outside the verdict automatically because percentages are not targets; our recomputed percentage is printed beside the source's. For (iii) the verdict uses the 15 per-drug cells only; our own column sum is reported against **both** printed readings, with neither selected. No constant, rule or rounding is altered to reach either.
- **Verdict definitions** (fixed now, never changed after):
  - **Reproduced** — zero mismatches across class B, class A and the 90 class-C cells.
  - **Partly reproduced** — class B exact and every class A cell within 0.005, and the class-C mismatches number at most 3 of 90 cells and each differs by at most 1 count (the signature of a tie-bucket boundary). Verdict file states each mismatch, its row, its column and its direction.
  - **Not reproduced** — anything else.
- The verdict is written to `experiments/repro/steering2015/VERDICT.md` in the shape of the existing `weaver2024/VERDICT.md`, with a per-cell table of theirs / ours / tolerance / status, and left uncommitted for the owner.

### 1e. The beat attempt (runs only on a "reproduced" verdict)

**What "better on their ground" means.** A strictly lower probability of the fittest peak after the final drug, under the identical model (Eq 3 at r = 0, Eq 4, P\* per drug), identical landscapes, identical uniform prior over the 16 genotypes, identical final drug run to equilibrium, identical set of 15 drugs, and an identical budget of k ∈ {1, 2, 3} steering stages. Exactly one thing changes.

**The mechanism, named.** The published cells are optima over *open-loop* sequences. The one changed ingredient is **information**: the policy observes the realised genotype after each steering stage and chooses the next steering drug as a function of it. Nothing else — not the objective, not the data, not the prior, not the horizon, not the action set.

**Computation.** Exact backward induction on a finite-horizon MDP with state = genotype (16), action = drug (15), transition = P\*_X, terminal value = (P\*_x)[g, peak(x)]: V₀(g) = (P\*_x)[g, peak(x)]; V_j(g) = min_X Σ_h (P\*_X)[g, h] · V_{j−1}(h); the reported value is (1/16) Σ_g V_k(g). Rationals throughout; 15 × 16 × 16 per stage; milliseconds. No seeds, no sampling, no estimation error — so the honest statement of uncertainty here is "exact, zero estimation error", and that phrasing, not an interval, is what goes in the decision file and in any wording.

**The comparator is the strongest published version by construction**, and it is strengthened further: the open-loop side is the *exhaustive* optimum recomputed by our own code over 15^k sequences, with the published cell serving as the external check on it. There is nothing to tune — no hyperparameters, no seeds, no budget — so no under-tuning is possible on either side.

**Floor and ceiling exclusions, fixed before any gap is inspected** (CLAUDE.md), and writable now because the published cells are already filed: the SAM row is excluded entirely (single-peaked; the source's footnote pins it, reported by the source, at 1.0 under all steering), and for each final drug every k at or beyond the first k whose published open-loop optimum is 0.0 is excluded as a floor — which is exactly the source's own "-" convention. The resulting comparable-cell list, with its count, is written into the decision file before the first D is computed.

**Primary quantity and decision rule, written before any value is seen.** For each comparable cell, D(x, k) = P_open\*(x, k) − P_closed\*(x, k), computed exactly from our own code on both sides.
- The beat **succeeds** iff D(x, k) ≥ 0.005 for at least one comparable cell at k = 1 — i.e. the improvement is visible at the published table's own printed resolution. The licensed sentence then names the number of cells, the maximum and the median gap, at each k, and no more.
- The beat **fails (null)** iff D(x, k) < 0.005 for every comparable cell at every k ≤ 3. Reported as a null, in those words: on the published equilibrium-steering ground, feedback between drugs buys nothing visible at the table's resolution. No instance, threshold or metric is searched to convert it.
- D(x, k) < 0 is impossible by construction (the closed-loop optimum dominates the open-loop optimum at equal horizon). A negative D is a **bug** and halts the work, exactly as a learned temperature clamp is treated as a bug under CLAUDE.md.

**Yes, the beat can fail, and here is the concrete way.** At r = 0 each drug is held to equilibrium, so after one steering drug the distribution is supported on that drug's peak set, which the published "# of Peaks" column (reported by the source) puts between 1 and 5. Where a landscape has one or two peaks there is almost nothing to condition on, and a closed-loop policy collapses onto the open-loop one. The null is a live outcome, not a formality.

**Claim width.** Capped at: "On the model and landscapes of doi:10.1371/journal.pcbi.1004493, the exact closed-loop optimum lowers the probability of the fittest peak relative to the published open-loop optimum by *g* in *n* of the comparable cells." Nothing about clinical value, nothing about resistance mechanisms, nothing transferred to this project's own claim. The added information (a genotype assay between drugs) is disclosed in the same sentence as a requirement the published setting does not assume.

### 1f. If the reproduction does not match

Report the size of the discrepancy, per cell, and **stop** (CLAUDE.md, rung 1). Specifically:
- Write `VERDICT.md` with theirs / ours / tolerance / status for every cell, and with the diagnosis attempted for each mismatch — but **do not alter** the tie rule, the P\* route, the fitness-tie handling, the argmax reading, the precision or the parse to close any gap.
- The beat does not run. Rungs 2 and 3 on this ground are not claimed.
- If, while diagnosing, the paper itself turns out to say something that contradicts one of the eleven resolutions (a misread sentence, not a preference), that is a **new dated decision file** recording what was discovered and a rerun under the new fixed rule; the first verdict stays and both are reported. The old file is never edited.
- Project wording stays "outperforms the strongest baselines that could be constructed, tuned at parity", as the 2024 DQN verdict already set it.

---

## 2. Criterion by criterion

**1. Shared ground and fidelity.** Every verdict quantity is a cell the authors printed, computed under their own stated model: Eq 3 at r = 0, Eq 4, the uniform prior, drugs to equilibrium, their landscape table parsed from its own source. Agreement or disagreement is legible to a reader of that paper without any translation. The beat changes exactly one ingredient — the information structure — and holds model, data, objective, prior, horizon and action set fixed, so its gap is also legible on their table. Table 2 is excluded precisely because its transcription is not yet fidelity-grade.

**2. A reproduction rule fixed now that can fail.** Tolerances are tied to the printed precision (0.005 for two decimals) or to the fact that counts are exact (zero tolerance, 90 cells). Three verdict bands are defined before any run, and the "partly reproduced" band is numeric, not rhetorical. All eleven open modelling choices are resolved before any run, from the paper first and the documented reference-code behaviour second, each tagged with which source resolved it. The three flagged source inconsistencies are reported, with both readings of inconsistency (iii) printed and neither chosen. The one place the paper is silent and the choice could move counts — the tie bucket — carries a pre-declared sensitivity so the alternative reading cannot be adopted after seeing the outcome. The rule can fail in all three directions: a wrong bit order kills class B, a wrong P\* route kills class A, a wrong tie bucket kills class C.

**3. An honest beat.** Authors' model, data, objective, prior, initial condition and horizon all held; the single change is named as the mechanism and disclosed in the claim sentence. The comparator is the exhaustive open-loop optimum — the strongest possible version, with nothing tunable on either side, so no reviewer can say the baseline was weakened. The rule is numeric and pre-written, with a null defined and a mechanistic reason the null is plausible. Exclusions are fixed from the published table before any gap is seen. The known prior work for the same mechanism is named in section 5 and in the write-up: closed-loop drug choice beating fixed schedules is already shown by doi:10.1073/pnas.2303165121 (2024, on these same landscapes), doi:10.1371/journal.pbio.3000515 (2019), doi:10.1371/journal.pbio.3002970 (2025), doi:10.1371/journal.pcbi.1001094 (2011) and arXiv 2501.10769 (2025). The claim is therefore worded as an exact per-cell measurement against a published exhaustive optimum, not as a new mechanism.

**4. Connection to the project's claims.** Stated plainly, including where it is negative.
- **Rung 1:** this is the rung-1 attempt. It stands on it or fails it, with a verdict file either way.
- **Rung 2 (control, tie expected):** the ground *does* admit one, as a 16-state, 15-action, (k+1)-horizon finite MDP; OC-SAC and SAC should both reach the exact closed-loop optimum, and a tie is the correct result. But two honest caveats: the ground is degenerate for either agent (16 states, no occupancy, no delay, no treatment cost), so a tie there is weak evidence worth at most one sentence; and the repository's own observation assertion ("the observation must carry the pending occupancy") has nothing to assert here, because there is no occupancy. Running it needs an equivalence band fixed first (for example both agents within 0.005 of the exact optimum at every comparable cell) and a preregistration, which is an **owner decision**, not this arena's.
- **Rung 3 (bridge, published setup plus occupancy coupling): this ground cannot host it, and I recommend not claiming rung 3 here.** All 15 drugs are beta-lactams acting against one enzyme family (TEM variants); the landscape source gives three chemical drug groups (2 / 10 / 3) and **no resistance-mechanism classes**; there is no population, no prescribing occupancy, no delay and no cost. Mechanism classes would be ours, not the source's, so a "bridge" built here would compare against prior work on ground we invented — the one thing rung 3 exists to avoid. The entropy-over-mechanisms-versus-drugs claim therefore cannot be tested on this ground at all.
- Consequently the project's rung-3 candidate should stay the 2026 Gymnasium stewardship simulator (SoftwareX 35: 102872; arXiv 2603.11369), which does carry an accumulate-and-leak prescribing pressure — but on the evidence in `pending/2026-12-07-external-code-review.md` it can host only a *comparison* (against its own greedy rule and a PPO we tune ourselves at parity), never a *reproduction*, since the hosted report's scenario configurations, hyperparameters, seeds and budgets are not in the repository at the reviewed commit. Executing it and admitting it as a comparator are both owner decisions.

**5. Cost and auditability.** One working day for `build_landscape.py`, `steering.py`, `tables.py` and the tests; the beat is a few hours on top, sharing all of it. CPU only, seconds of compute, no seeds, no cluster, no commercial solver, no new dependency, no external code installed or executed. Owner actions needed: exactly one before any code runs — promote the two sources named in `pending/2026-12-06-owner-items.md` O-4 item 5 (the steering targets, CC0; and the landscape table, CC BY 4.0), or decline, in which case nothing is built and no stub appears. Licences permit what is done: CC0 for the targets, CC BY 4.0 with DOI attribution for the committed parsed table, and the reference code (MIT) is only *read*, never imported or run. Every step reruns from this repository: the parse has a recorded SHA-256, arithmetic is exact so outputs are bit-identical on any machine, and outputs land as new files under `runs/repro/steering2015/` with a manifest; nothing under `runs/` is edited.

**6. Severity.** High. 90 exact-integer cells plus 15 exact peak counts plus 15 exact bit strings leave almost no room for a wrong implementation to pass: the bit order, the column mapping, the neutral-mutation rule, the peak rule, the limit matrix and the tie bucket each have their own detectable signature. Class A at 0.005 is the weakest part and is backed by the exact classes. A null beat is informative rather than empty: it would bound the value of the closed-loop mechanism this literature assumes, on the published model, exactly, with no seeds to blame — "on this ground, between-drug feedback is worth less than the table's own resolution" is a reportable sentence.

The criteria are not internally contradictory. One tension is worth flagging rather than resolving silently: "intervals always, point estimates never alone" (CLAUDE.md, Reporting) was written for estimates over seeds, and here every quantity is an exact rational. The resolution adopted above is to state "exact; zero estimation error" wherever an interval would otherwise go, and to say so in the decision file, so that no reader mistakes a bare number for an unreported interval.

---

## 3. The strongest objection to my own proposal, and whether it is fatal

**The objection.** The beat is intellectually thin and the ground is irrelevant to the project's actual claim. Closed-loop beats open-loop by construction; D ≥ 0 before anything is computed; a closed-loop learner has already been run on these very landscapes by doi:10.1073/pnas.2303165121 (2024); and the ground has one enzyme family, no mechanism classes, no occupancy, no cost and no population, so it can never speak to "entropy over resistance mechanisms versus entropy over drugs". So the whole exercise buys one sentence of exact measurement and a rung-1 tick, at the price of a session, and tempts the project into dressing a guaranteed-sign arithmetic identity as a result.

**Is it fatal?** Not to the reproduction, which is the load-bearing half: rung 1 must be stood on before any method work, it is the cheapest honest target in the inventory by a wide margin, the previous rung-1 attempt closed without a target, and this one has a rule that can fail. That part survives the objection untouched.

It is **partly fatal to the beat as a headline**, and I accept the demotion rather than argue: the beat is specified above as a bounded exact measurement with a pre-declared null and a capped claim, not as a method contribution, and section 4 names the measurement that would tell us it is not worth doing. Two guards follow from the objection and are part of the proposal: (a) a lit-scout PRE-EMPTS pass on closed-loop or adaptive steering over these 15-drug TEM landscapes **before any wording**, since a hit stops the work (the inventory's own passes found none, but my novelty cross-check was blocked, so this is unresolved); (b) the beat is capped at the same working day and may not become a comparator or a scope on any preregistered claim — if anyone wants that, it is an owner decision.

---

## 4. What I would measure to find out I was wrong

1. **Peaks per landscape, before the beat.** Our computed peak count per drug (and the size of the support of μP\*_X from the uniform prior). If most landscapes have one or two peaks, there is almost nothing to condition on and the beat is predicted null; measuring this first, and recording the prediction before computing any D, converts a possible disappointment into a pre-registered expectation. If I claimed room and the peak sets are trivial, I was wrong about the beat being worth the hours.
2. **Class-C exact agreement, 90 cells.** If agreement is not 90/90 but the mismatches are ±1, my primary tie reading is the wrong reconstruction of what the authors computed. The pre-declared float-1e-15 sensitivity settles it: if that reading matches exactly where the rational one does not, the published counts encode the reference implementation's float tolerance, and my "paper first" ordering was the wrong call on this one choice. The verdict still stands on the primary reading; the finding is reported.
3. **P^16 = P^17 exactly, all 15 landscapes.** If this fails anywhere, my acyclicity argument for the limit matrix is wrong and the P\* route must be re-derived (and reported, not patched to match).
4. **Row argmax is a peak, and equals the printed fittest peak, 15 of 15.** A mismatch points at the bit order, the column mapping or the parse, not at the authors. Note this is a verdict cell (class B), so it is deliberately *not* also used as a parse gate; the parse gate is the independent re-parse plus the 15 × 16 cell-count and SHA-256 check.
5. **Whether "-" and "*" reconstruct.** If our minima do not reproduce the source's editorial omissions, one of choices 8, 9 or 10 is misread.
6. **Rung-2 feasibility, before promising it.** Count the distinct states and actions and check whether this repository's agents can be instantiated on a 16-state MDP with no occupancy block at all — the observation assertion has nothing to assert. If they cannot without a shim, rung 2 on this ground is **absent**, not stubbed, and I was wrong to offer it.
7. **The novelty check I could not run.** A lit-scout pass on exact closed-loop / adaptive steering over these landscapes. A PRE-EMPTS hit means the beat half of this proposal was wrong to propose, and the work stops and is reported.

---

## 5. Prior work that has already tried this

Within the repository's gathered material (all "reported by" the cited source; none recomputed here):

- **The target itself.** PLoS Comput Biol 11(9): e1004493 (2015), doi:10.1371/journal.pcbi.1004493 — exhaustive open-loop steering optima at lengths 1-3 on the 15-drug, 16-genotype landscape, with MIT reference code (reviewed read-only in `pending/2026-12-07-external-code-review.md`) and the article under CC0.
- **The landscape and the companion open-loop planner.** PLoS ONE 10(5): e0122283 (2015), doi:10.1371/journal.pone.0122283, with correction PLoS ONE 10(9): e0139387 — exhaustive one-substitution-per-drug sequences, k ≤ 6, Tables 6, 7 and 12; the EPM move rule is the r = 0 rule of the steering paper, while composition differs (one step per drug rather than the limit matrix), so numbers from the two are not comparable.
- **The same mechanism, already demonstrated elsewhere — which is why the beat's claim is capped.** Closed-loop drug choice beating fixed schedules: PNAS 121(16): e2303165121 (2024), doi:10.1073/pnas.2303165121 (a DQN on these same landscapes; its own numbers are not reproducible from released material per `experiments/repro/weaver2024/VERDICT.md`); PLoS Biol 17(10): e3000515 (2019), doi:10.1371/journal.pbio.3000515, and PLoS Biol 23(1): e3002970 (2025), doi:10.1371/journal.pbio.3002970 (exact value-iteration policies against random and fixed collateral-sensitivity cycles); PLoS Comput Biol 7(3): e1001094 (2011), doi:10.1371/journal.pcbi.1001094 (test-informed switching against cycling and mixing); arXiv 2501.10769 (2025), journal version doi:10.1016/j.cor.2026.107629, and Math Biosci 372: 109191 (2024), doi:10.1016/j.mbs.2024.109191 (dynamic versus static planning on the related 23-drug landscape).
- **Closest thing to this proposal's beat that I can find in the material.** None of the above computes the exact closed-loop optimum against the 2015 steering table cell by cell; the inventory's own PRE-EMPTS passes report no hit, with the caveat that my independent novelty search was blocked, so item 7 of section 4 stays open.
- **What is not prior work for the project's real claim.** No source in the inventory compares entropy over resistance mechanisms with entropy over drugs, and none couples the kernel to a delayed occupancy of past prescribing in this project's sense. That is consistent with my section-4 conclusion that this ground cannot host rung 3.

---

## Files a decision file would be written from

- Criteria: `arena/2026-12-07-shared-ground-criteria.md`
- Targets and data (unpromoted; owner action O-4 item 5 in `pending/2026-12-06-owner-items.md`): `inbox/2026-12-05-nichol-2015-reproduction-targets.md`
- Inventory: `inbox/2026-12-07-published-results-to-beat.md`; extraction detail in `inbox/2026-12-07-cycling-results-named-papers.md` and `inbox/2026-12-07-cycling-results-2024-2026.md`
- Read-only external review (the source of every reference-code behaviour cited above): `pending/2026-12-07-external-code-review.md`
- Precedent for the verdict file's shape: `experiments/repro/weaver2024/VERDICT.md`
- Proposed new paths: `experiments/repro/steering2015/{SPEC.md,build_landscape.py,steering.py,tables.py,VERDICT.md}`, `tests/test_steering2015.py`, `data/external/landscape-2015/growth_rates.csv`, outputs under `runs/repro/steering2015/`

Nothing in this proposal has been implemented, and no file was created or edited.
