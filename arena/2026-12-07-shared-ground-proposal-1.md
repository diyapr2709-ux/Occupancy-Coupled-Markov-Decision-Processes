# Proposal: reproduce the 2015 steering tables exactly, then measure what observing the genotype between drugs adds to them

Criteria file: arena/2026-12-07-shared-ground-criteria.md. All numbers below are "reported by" the cited source. None is a result of this project. Nothing here was computed.

## Where the criteria contradict each other or the rules (flagged, not resolved)

1. **Rung 1 says "RL", but no RL result can be reproduced.** CLAUDE.md words rung 1 as "Reproduce a published **RL** drug-cycling result". The target the 2026-12-05 arena named, and the only exact target in the inventory, is a planning result. No learned-policy result in the inventory can be reproduced from released material:
   - DQN24 is blocked (VERDICT.md).
   - PPOW26 is one unseeded training draw.
   - ABX26 gives medians behind unreleased configurations.
   
   So a match on STEER15 meets rung 1 only if the owner reads rung 1 as "a published drug-cycling result". That is an owner ruling. This proposal does not assume it.
2. **The beat cannot come out negative.** Criterion 3 asks for a beat that "could come out null or negative". On exact planning ground, the closed-loop optimum is a minimum over a superset of the open-loop policies, so it is never worse. It can come out null; it cannot come out negative. Below I say how it fails.
3. **Rung 3 is not available on this ground.** Criterion 4 asks for a rung-3 bridge. The ground has no mechanism classes, no population occupancy, no delay and no cost, so a bridge a reader of the paper would recognise does not exist (section 1.5).

## 1. Recommended option

### 1.1 Target

The target is STEER15: PLoS Comput Biol 11(9): e1004493 (2015), doi:10.1371/journal.pcbi.1004493. Model: r = 0, uniform prior, landscapes from PLoS ONE 10(5): e0122283, doi:10.1371/journal.pone.0122283, Table 4. Reported quantities, by tier:

**Tier A (the verdict rests on these): Table 1, every printed cell in all 15 rows.**
- "# of Peaks".
- "Fittest peak genotype".
- "Prob. (no steering)".
- "Best single / ordered pair / ordered triple" probabilities: for example CPD 0.81 / 0.74 / 0.57 / 0.50, and TZP 0.80 / 0.72 / 0.72 / 0.68.
- The value of each printed named sequence.
- What the "-" entries assert (the shorter optimum is exactly 0).
- What the "*" entries assert (the SAM landscape has one peak, so every sequence gives exactly 1).

**Tier B (also in the verdict): Table 3 per-drug counts.** These are the 15 x 6 cells of better and worse for singles (out of 15), pairs (out of 225) and triples (out of 3375). Three cells are flagged (section 1.3).

**Tier C (reported, not in the verdict):**
- Table 3 percentages and the Overall rows: 67 / 129 of 225, 960 / 2162 of 3375, 13933 / 33200 of 50625.
- The abstract's 57.3% / 29.8%, 64.1% / 28.4% and 65.6% / 27.5%.
- The text count of 3, 6 and 7 final drugs steerable to probability 0.
- The AMP unsteered 0.62.
- The r → ∞ percentages: 56.0 / 68.1 / 71.2 increased, 22.2 / 20.0 / 19.2 decreased.
- Table 2, only if a gatherer files a direct read of it before the preregistration is frozen. The present copy is a tool transcription, and it is excluded otherwise.

**Why this target before the others in the inventory:**
- It is the only one whose targets are exact (no seeds) and were checked identical in two renderings (PMC HTML and Europe PMC XML).
- Its licences are open: article CC0, data CC BY 4.0, reference code MIT.
- Its reference code has already been read line by line (pending/2026-12-07-external-code-review.md). That review settles every choice the paper leaves open, from the code's documented behaviour, without running it.

**Why not the others:**
- PLAN15 shares the data, but its Tables 6, 7 and 12 are partial tool transcriptions with a contradiction: EPM 0.33 against the abstract's 0.38. Its local-optimum self-loop is not stated, and its Maple code has not been reviewed. It is the natural second reproduction once read directly. It is not part of this decision.
- MDP19 and MDP25 give figure-only targets.
- RATM25 and SPTM24 need a commercial solver and unreleased scenario generation.
- ISW11 and CYC04 give figure-only targets.
- PPOW26 is a single unseeded training draw and its code has no licence.
- ABX26's configurations are unreleased.

### 1.2 Route: reimplement from the equations, with every open choice fixed before any run

The code computes in exact rational arithmetic (Python `fractions.Fraction`, standard library). Nothing external is installed or run.

| # | Open choice | Fixed as | Source of the fix |
|---|---|---|---|
| C1 | Genotype bit order | M69L, E104K, G238S, N276D, as in PLAN15 Table 2. Genotype strings are compared as printed in STEER15 Table 1. | PLAN15 Table 2; the reference code's integer order agrees |
| C2 | Neutral neighbours (equal growth rate) | No transition. A peak is a genotype with no strictly fitter neighbour. | Paper: "the mutation is neutral and ... cannot fix"; strict f(j) > f(i) in Eq 3 |
| C3 | Self-transition | 1 at a peak, 0 elsewhere | Eq 4 and Eq 3's normalisation |
| C4 | Limit matrix P* | Square P exactly until two successive powers are equal as rationals. Assert idempotence (P*P* = P*) and that every row sums to 1. Fitness strictly increases along any path, so the walk always ends at a peak and the powers settle. | Eq 6 |
| C5 | Composition of a sequence | μ P*_{X1} ... P*_{Xk} P*_{final} | Implied by Eq 7 applied repeatedly; the cycling condition is printed in this form; the code agrees |
| C6 | Target genotype | The unique argmax of growth rate under the final drug. Assert it is unique; if it is not, stop (the source does not cover the case). | Table 1 caption "highest peak"; the code's getGlobalPeak |
| C7 | Steering sets | All 15^k ordered sequences, repeats and the final drug included | Table 3 footnote, quoted in G1 |
| C8 | Baseline for "better" and "worse" | Unsteered μ P*_final | Table 3 footnote |
| C9 | Tie rule for Table 3 | Primary: exact rational equality counts as "same", strictly lower as "better", strictly higher as "worse". Diagnostic only: a float64 reimplementation (written in this repository) of the reference code's documented rule, which squares until the float matrices are equal and counts \|diff\| < 1e-15 as the same. Differences between the two readings are reported per cell. | The paper is silent. Exact equality is the paper's model; the code's 1e-15 is a float stand-in for it. |
| C10 | Growth-rate values | Read as exact decimals from the strings in the promoted Table 4 XML, never as floats | The source prints three decimals |
| C11 | Table 1 named sequences | Judged only as "the printed sequence's value lies within tolerance of the printed probability". Whether it is also the first optimum in the code's scan order is reported, not judged. | The code's strict-< scan in drug order (review item 5) |
| C12 | r → ∞ (tier C) | Equal split among the neighbours with the largest fitness gain (the limit of Eq 3 at fixed fitness). Denominators include SAM, as the r = 0 headline 129/225 does. | Eq 3 |
| C13 | Drug abbreviations | AMX (STEER15) = AM (PLAN15) | Both tables |

**Data checks before any run.**
- Both XMLs are parsed directly: PMC4422678 for Table 4 and PMC4567305 for Tables 1 and 3. The inbox notes are not used.
- Table 4 is compared cell by cell with the inbox transcription. A disagreement stops the run.
- A short read-only look compares the 13 hard-coded reference rows not yet checked against Table 4. Any difference is written into the preregistration as a source discrepancy. The run still uses Table 4, the source the paper cites.

**Structural tests**, in tests/ and run before the targets are read:
- V(d, k) does not increase in k, because a repeated drug X, X equals X.
- The steering pair (d, d) equals unsteered d.
- SAM has exactly one peak.
- Every P* row sums to 1.
- The best k = 1 value under closed loop equals the open-loop value (needed for the beat's negative control).

**Severity mutants**, computed in the same run under the same rule, never adopted, reported:
- M1: r = 1.
- M2: one-step matrices instead of P* (PLAN15's composition).
- M3: reversed bit order.
- M4: neutral moves allowed, split equally.
- M5: prior on 0000 only.

Each mutant should come out "not reproduced". A mutant that passes is reported as a blind spot of the rule.

### 1.3 Tolerance and reproduction rule (fixed now)

**Tier A, per cell:**
- Printed probability p against computed exact value q: match if |q − p| ≤ 0.005. The cells printed "0.0" and "1.0" get the same tolerance. 0.005 is the precision of the two-decimal column, inclusive, so either rounding convention at an exact half passes.
- A named sequence matches if its own exact value lies within 0.005 of p.
- "# of Peaks" and the fittest-peak genotype match only if exactly equal.
- A "-" entry matches if the shorter-length optimum is exactly 0.
- A "*" entry matches if SAM has a single peak and every sequence gives exactly 1.

**Tier B, per cell:** the printed count against the computed count under C9, exact integer equality.

**Flagged source cells** are reported with all printed readings and the computed value. They are counted neither as matches nor as mismatches, and nothing is adjusted to meet them.
1. CXM triples better, printed "1486 (43.5%)": 1486 is a tier-B target, because the column sums to the printed Overall with it. The 43.5% is flagged. If the computed count is 1468, it is reported as "agrees with the printed percentage, not the printed count".
2. TZP pairs better, printed "11 (5.9%)": the count 11 is a target and the 5.9% is flagged.
3. Overall triples worse, printed 33200: the per-drug cells sum to 33191. The computed total is reported against both numbers, and the Overall cell is flagged.

**Verdict, computed by the script:**
- **Reproduced:** every tier-A cell matches and every non-flagged tier-B cell matches.
- **Partly reproduced:** every tier-A cell matches and at least one tier-B cell does not. Each such cell is listed with its signed count difference and with whether the float diagnostic gives the printed count. The diagnostic is an explanation only; it never changes the label.
- **Not reproduced:** any tier-A cell fails. There is no slack for "probably a typo".

Tier C is reported against its printed precision: 0.05 percentage points for one-decimal percentages, exact for counts. It never changes the label.

### 1.4 The beat (stage 2 of the same preregistration, run only if tier A matches in full)

**"Better on their ground".** Hold fixed:
- the Table 4 landscapes;
- Eqs 3, 4 and 6 at r = 0;
- the uniform prior;
- the final drug;
- the number of steering drugs k;
- the objective, P(the final genotype is the fittest peak of the final drug).

**What changes: information, disclosed as the whole mechanism.** Primary policy CL-a observes the realised genotype after each steering drug has reached equilibrium. The first steering drug is still chosen under the uniform prior. CL-b, which also observes the initial genotype, is a secondary result and is labelled as a larger information change.

**Computation.** Exact backward induction over 16 genotypes:
- V_k(g) = P*_final(g, peak_d).
- V_j(g) = min_X Σ_{g'} P*_X(g, g') V_{j+1}(g').
- CL-a value = min_X μ P*_X V_1.

**Comparator.** The strongest published version is the exhaustive open-loop optimum, which is Table 1 as reproduced in stage 1.

**Metric.** Δ(d, k) = V_open(d, k) − V_CLa(d, k), in exact rationals.

**Eligible cells**, fixed now from the printed table before any gap is seen. Cells whose printed optimum is 0.0, "-" or "*" are floor cells, where Δ = 0 by construction, and are excluded and listed.
- k = 2: AMX, ZOX, CXM, CRO, AMC, CPD, TZP, FEP (8 cells).
- k = 3: AMX, ZOX, CXM, AMC, CPD, TZP, FEP (7 cells). CRO is excluded at k = 3, where its printed value is 0.0.
- k = 1 under CL-a must give Δ = 0 in all 14 non-SAM drugs. This is the negative control; a non-zero value is a bug and stops the stage.

**Decision rule, written now:**
- The per-cell table of all 15 eligible Δ values is the result. There is no pooled headline.
- A cell counts as "closed loop beats the published optimum" only if Δ ≥ 0.005 (visible at the table's precision). Cells with 0 < Δ < 0.005 are reported as "strictly lower, below the published precision".
- If no cell reaches 0.005, the result reads: "null at the published precision: observing the genotype between steering drugs lowers no eligible Table 1 optimum by 0.005 or more at k ≤ 3". It is reported as the outcome.
- No other k, prior, r, metric or threshold is run to change that reading.

**How it fails.** It can fail as null in every cell, or as visible in no cell. It cannot be negative, and the report says so. That makes it a measurement of the value of information on the published table, not a contest a method could lose.

**Claim wording, no wider than what is new:** "On the published model and landscapes, a policy that observes the genotype after each steering drug lowers the probability of the fittest peak by Δ in the listed cells of Table 1." It does not say "RL beats", "closed loop beats cycling", or anything about OC-SAC. The mechanism (feedback) is not new; see section 5.

### 1.5 Connection to rungs 2 and 3

**Rung 2 (OC-SAC and SAC on the unmodified setup, a tie expected) is possible but has almost no evidential value.**
- The unmodified setup is open loop. An episodic environment would use observation = steps remaining plus the final drug, transitions sampled from P*_X rows, and reward −1{g = peak_d} at the end. Any trained policy's value can be computed exactly from μ and P*, so evaluation has no noise and only training needs seeds.
- OC-SAC's distinguishing part, the pushforward entropy over a drug → mechanism map, has no input here. All 15 drugs are beta-lactams against one TEM enzyme, and the source gives no mechanism classes.
- **Reading (i), one class:** the pushforward entropy is identically 0, so H_floor = H_max = 0. A learned-temperature target cannot lie strictly inside the range, which CLAUDE.md classes as a bug. With fixed temperatures OC-SAC collapses to SAC at α = 0, so the tie is a code-path identity, not evidence.
- **Reading (ii), the source's three drug groups as classes** (aminopenicillin 2, cephalosporin 10, penicillin derivative plus inhibitor 3): these are chemistry groups, not resistance mechanisms. Adopting them adds a scope, which is an owner decision.
- The agent also assumes the quarter-level occupancy observation layout (`occupancy_feature_index` in ocmdp/agents/oc_sac.py), so an adapter is needed.
- I do not recommend running rung 2 here unless the owner picks reading (ii) and accepts that it tests a proxy class map.

**Rung 3 (the published setup plus occupancy coupling) is not available on this ground.**
- The source has no population, no prescribing occupancy, no delay and no cost. Any rule for how past prescribing alters P*_X would be this project's invention.
- The only part a reader of the paper would recognise is the zero-coupling member, which reproduces Table 1.
- Even a coupled family would test occupancy coupling, not entropy over mechanisms against entropy over drugs, because there are no mechanisms.
- So this proposal claims no rung 3. The shared-ground rung 3 stays open: ABX26 is blocked by unreleased configurations, and DQN24 by VERDICT.md. Until one opens, the project's wording stays "outperforms the strongest baselines that could be constructed, tuned at parity".

**What it does connect to:**
1. CLAUDE.md says the planner-only Claim A test launch "waits for this rung's verdict, whichever way it goes". The stage-1 verdict releases that wait.
2. The stage-2 measurement is a value-of-feedback quantity, which is Claim A's theme. Citing it as support for Claim A would add a scope, which is an owner decision. It is not proposed.

### 1.6 If the reproduction does not match

1. The script writes runs/repro_steer2015/reproduce_<timestamp>.{json,txt}. These hold, per cell: the printed value, the computed exact fraction and its decimal, |diff|, the tolerance and the status. They also hold the tier tallies, the float-diagnostic and mutant readings (labelled "diagnostic, not adopted"), the input SHA-256s and the commit.
2. The session writes experiments/repro/steer2015/VERDICT.md in the format of the weaver2024 one, giving the size of the discrepancy: the number of tier-A and tier-B cells off and the largest |diff|.
3. Then it stops. Stage 2 is not run. No open choice is revisited, no mutant is adopted, and nothing is tuned.
4. Rung 1 is recorded as "not reproduced, discrepancy of size X".
5. Whether to run the reference code (MIT, Python 2) to locate the discrepancy is the owner's decision alone.
6. The same stop applies after "partly reproduced" (CLAUDE.md: stop on a reproduction that does not match). Stage 2 waits for the owner even though tier A passed.
7. Even after "reproduced", declaring the rung is wording a claim, so the session stops before stage 2 in every case.

### 1.7 Files and order

**Owner first:**
- Promote G1 (inbox/2026-12-05-nichol-2015-reproduction-targets.md) and PLAN15 Table 4. This is item O-4.5, item 5 under O-4 in pending/2026-12-06-owner-items.md, with the flagged-cell, tie and tolerance rules above.
- Rule on the rung-1 wording.
- Optionally, ask a gatherer for a direct read of Table 2.

**Session:**
- Store both article XMLs under data/repro/steer2015/ with SHA-256 hashes. Both are open-licensed data.
- Write experiments/repro_steer2015.py (stage 1), experiments/closed_loop_steer2015.py (stage 2) and tests/test_repro_steer2015.py.
- Stage 2 refuses to run unless the stage-1 JSON says tier A matched in full.
- Draft pending/2026-12-07-steer2015-reproduction-prereg-draft.yaml with sections 1.2 to 1.6 verbatim.
- Add a line in decisions/.

**Owner commits the preregistration. Then:** stage 1 runs, the session stops and reports, the owner acknowledges, and stage 2 runs.

## 2. Criterion by criterion

1. **Shared ground and fidelity.** Every tier-A and tier-B quantity is a printed cell of the source, computed under its stated equations, parameters (r = 0) and prior, on the data it cites. A reader of that paper would read agreement or disagreement directly.
2. **A rule fixed now that can fail.**
   - Per-cell tolerances follow the printed precision (0.005, or exact for counts).
   - All 13 open choices are fixed from the paper first and the code's documented behaviour second, and each is disclosed.
   - The three flagged cells are reported and never matched by adjustment.
   - The rule can fail: there is no slack in tier A, and the five mutants measure whether it would catch a wrong model.
3. **An honest beat.**
   - Model, data, objective, prior, final drug and k are held fixed. The only change is the information, named as the mechanism.
   - The comparator is the exhaustive open-loop optimum, which is the strongest published version.
   - Floor cells and the 0.005 threshold are fixed from printed values before any Δ exists.
   - A null is reported as the result. That it cannot be negative is stated, not hidden.
   - The claim is worded per cell and names prior work on the same mechanism.
4. **Connection to the project's claims.** Stated plainly: rung 2 is a near-identity under reading (i), or an owner scope decision under (ii); rung 3 does not exist on this ground, because the mechanism classes and occupancy the source lacks would have to be invented. The real connection is that the verdict gates Claim A's launch.
5. **Cost and auditability.**
   - About 2 to 3 working days, CPU only. The triples need about 3375 × 15 dot products of length 16 in rationals, which takes seconds.
   - No seeds, no external code.
   - Owner actions: promotion, the preregistration commit, the rung-1 ruling.
   - Everything reruns from this repository on hashed inputs.
   - Licences: article CC0, data CC BY 4.0. The reference code is read only.
6. **Severity.**
   - Tier B is 90 integer counts, each summarising up to 3375 sequences, so a wrong tie, peak, composition or bit-order choice should shift some of them. The mutants measure whether they do.
   - Tier A tests the absorption logic. At r = 0 it depends only on the fitness order, and M1 measures what that leaves untested.
   - A null beat would still say something: the published open-loop optima would be optimal even with feedback at k ≤ 3, which bounds the value of genotype surveillance on these landscapes.

## 3. Strongest objection, and whether it is fatal

**The objection.** The work spends the rung on something that cannot reach the OC-SAC claim:
- The target is not RL, so it may not count for rung 1 as CLAUDE.md words it.
- The beat cannot be negative, and its mechanism (feedback beats open loop) is textbook and already shown on the same landscapes by DQN24's genotype-observing agent.
- The ground has no mechanisms, no occupancy, no cost and no learning.

**Not fatal for this decision.** No learned-policy result in the inventory can be reproduced from released material, so the real alternative is no rung 1 at all. This one costs 2 to 3 days, can fail, can be audited, and releases Claim A's wait. The beat is sized as a value-of-information measurement per published cell, not sold as a method win.

**Fatal for any use of this ground as rung 3 for OC-SAC, or as evidence about entropy spaces.** This proposal makes no such use. If the owner rules that rung 1 must be RL, the reproduction still stands as an audited planning reproduction, but rung 1 stays open.

**A secondary objection.** At r = 0 the probabilities depend only on fitness order, so a match does not validate the growth-rate magnitudes. It is measured by M1 and the r → ∞ tier-C checks, not assumed away.

## 4. What I would measure to find out I was wrong

1. **A mutant passes.** If any of M1 to M5 is classed "reproduced" or "partly reproduced", the rule is blind to that modelling choice and the target is less severe than claimed.
2. **The tie readings disagree.** If the exact and float-1e-15 readings give different Table 3 counts in any cell, the tie rule decides outcomes, and making exact equality primary may be the wrong reading of what produced the table.
3. **The authors' data differ from the cited table.** If the 13 unchecked reference rows differ from Table 4, the tables were not computed from the data the paper cites.
4. **The beat has no room.** If Δ < 0.005 in all 15 eligible cells, the ground has no room for a beat at published precision, and choosing it for the beat was wrong (though the reproduction stands).
5. **The rung-1 ruling.** If the owner rules that rung 1 requires an RL result, this does not stand on rung 1.
6. **Effort.** Elapsed effort over 3 working days, or any step that needs external code to finish.
7. **Prior work.** A gatherer pass on papers citing doi:10.1371/journal.pcbi.1004493 that finds closed-loop values already published for Table 1. The beat would then be a reproduction, not new.

## 5. Prior work

- **STEER15**, PLoS Comput Biol 11(9): e1004493, doi:10.1371/journal.pcbi.1004493. Reference code MIT, Zenodo doi:10.5281/zenodo.27481, reviewed read-only in pending/2026-12-07-external-code-review.md. It reports open-loop optima only.
- **PLAN15**, PLoS ONE 10(5): e0122283, doi:10.1371/journal.pone.0122283 (correction e0139387). Exhaustive open-loop plans on the same landscapes. The gathered reading notes that it does not compare closed-loop policies with fixed sequences.
- **arXiv 1505.02694** (2015), "Antibiotics Time Machine is NP-hard". The abstract says the PLAN15 problem "is a variation of the Markov decision process" and is "NP-hard in general". A search summary says the full text calls the observed single-bacterium case a dynamic-programming MDP. I could not read the PDF to verify this, so it is unverified. If it is true, it is the closest statement of the closed-loop versus open-loop contrast on this ground. RELATED; it would need gatherer filing before any citation.
- **DQN24**, PNAS 121(16): e2303165121, doi:10.1073/pnas.2303165121. A genotype-observing RL agent on the same landscapes, under a different model (one-step SSWM, fitness reward). It is the closest prior work for the same mechanism, and it could not be reproduced (experiments/repro/weaver2024/VERDICT.md).
- **MDP19**, PLoS Biol 17(10): e3000515, doi:10.1371/journal.pbio.3000515, and **MDP25**, PLoS Biol 23(1): e3002970, doi:10.1371/journal.pbio.3002970. Exact closed-loop MDP policies against fixed cycles on other data.
- **ISW11**, PLoS Comput Biol 7(3): e1001094, doi:10.1371/journal.pcbi.1001094. Informed switching against cycling and mixing at ward level.
- **Prior reproductions:** none of the STEER15 tables found in the gathered material. This was not searched exhaustively.

**Files read for this proposal:** the criteria file above; inbox/2026-12-07-published-results-to-beat.md; inbox/2026-12-05-nichol-2015-reproduction-targets.md; inbox/2026-12-07-cycling-results-named-papers.md; pending/2026-12-07-external-code-review.md; experiments/repro/weaver2024/VERDICT.md; arena/2026-12-05-results-programme-outcome.md; pending/2026-12-06-owner-items.md (O-4, item 5); ocmdp/agents/oc_sac.py.

Sources:
- [arXiv 1505.02694, Antibiotics Time Machine is NP-hard](https://arxiv.org/abs/1505.02694)
- [PLoS ONE 2015, PMC4422678](https://pmc.ncbi.nlm.nih.gov/articles/PMC4422678)
- [PNAS 2024, PMC11032439](https://pmc.ncbi.nlm.nih.gov/articles/PMC11032439)