## Proposal: reproduce the 2015 steering tables first, then measure what closed-loop steering adds on the same ground

Read before writing:
- arena/2026-12-07-shared-ground-criteria.md
- the four inbox files and pending/2026-12-07-external-code-review.md
- experiments/repro/weaver2024/VERDICT.md
- arena/2026-12-05-results-programme-outcome.md
- pending/2026-12-06-owner-items.md (O-4.5)

I made one read-only fetch of the 2015 steering article's text, PMC4567305 JATS XML, to settle the drug-order notation and the r → ∞ sentence.

**One conflict to flag first.** The criteria do not contradict each other. They do conflict with CLAUDE.md's wording of rung 1, which says to "reproduce a published RL drug-cycling result". The inventory shows that no published RL result on this ground can currently be reproduced:
- DQN24: no target can be fixed (G5).
- PPOW26: a single unseeded training draw, and its code has no licence.
- ABX26: the configurations are not released and the report gives medians without intervals.

Every exact, tabulated target is a planning result. Whether a planning reproduction counts as rung 1 is the owner's call. decisions/2026-12-05.md already lists it as an open owner item, and nothing below settles it.

---

### 1. The recommended option

#### 1.1 Target

The target is STEER15: PLoS Comput Biol 11(9): e1004493 (2015), doi:10.1371/journal.pcbi.1004493. The article is CC0. Its landscape data are PLAN15 Table 4 (PLoS ONE 10(5): e0122283, doi:10.1371/journal.pone.0122283, CC BY 4.0).

**Primary quantities (they decide the verdict).** All are at r = 0 with a uniform prior.
- **Table 1**, all 15 rows:
  - "# of Peaks" (integer)
  - "Fittest peak genotype" (4-bit string)
  - "Prob. (no steering)"
  - "Prob." for the best single, the best ordered pair and the best ordered triple
  - a name check: the printed best sequence reaches the computed optimum
  - the meaning of the "-" and "*" entries, scored as defined in 1.3
- **Table 3**, all 15 per-drug rows × 6 integer count columns (better or worse; singles of 15, pairs of 225, triples of 3375), plus the "Overall" and "Overall (Without steering for SAM)" count cells.

**Secondary quantities (scored and reported; they do not change the verdict).**
- Table 2 (lowest peak), parsed from the XML. This replaces the tool transcription.
- The r → ∞ percentages. My fetch returned both halves as quoted fragments: "56.0%, 68.1% and 71.2% of singles, doubles and triples (respectively) of steering drugs increased the likelihood of the most highly resistant genotype being found" and "whereas only 22.2%, 20.0% and 19.2% of singles, pairs and triples (respectively) decreased it." A gatherer should file this second fragment as verbatim before any code reads it.
- The r = 1 sentence, "each of these values are changed by less than 2% for r = 1". It is reported only, because "2%" could mean percentage points or a relative change.

**Why this target before the others in the inventory.** It is the only target that meets all of these at once: the numbers are tabulated cell by cell, exact and deterministic (no seeds, no training variance); the model is fully stated by Eqs 3, 4, 6 and 7 plus the footnotes; the data are openly licensed and machine-readable; the reference code has been read line by line (R1), so its documented behaviour can settle what the paper leaves open without running it; and it costs seconds of CPU.

| Source | Why it is not first |
|---|---|
| PLAN15, same landscape | Second in line. Its self-loop and "halting" rule is unstated; Tables 6, 7 and 12 exist only as partial tool transcriptions; one EPM cell (0.33) sits below the abstract's 0.38. Its CPM (r = 1) tables would test growth-rate magnitudes, which STEER15 at r = 0 does not (see 6), so it is the natural second target under its own preregistration. |
| DQN24 | Closed by G5. |
| MDP19, MDP25, ISW11, CYC04 | Targets exist only in figures or as a single ratio. |
| RATM25, SPTM24 | Gurobi, unreleased scenario generation, no code. |
| PPOW26 | One unseeded training draw; unlicensed code. |
| ABX26 | Configurations and hyperparameters not released (R1); medians only; running it needs external code. |
| CELL20 | Not the same kind of problem (continuous dosing of a single patient). |

The 2026-12-05 arena already named this target ("Rung 1: Nichol 2015 with exact targets once filed").

#### 1.2 Route: reimplementation from the equations; every open choice fixed before the run

Data and targets are read only from the source XML, never from the inbox notes:
- `data/repro/steer2015/`: the JATS XML of PMC4422678 (CC BY 4.0, with an attribution README) and of PMC4567305 (CC0), each with its SHA-256 recorded.
- Code fetches these files only after the owner promotes both sources (O-4.5).
- Parser: `experiments/repro/steer2015/parse.py`. It extracts PLAN15 Table 4 (15 × 16 growth rates, kept as `Fraction`s of the printed three-decimal strings) and STEER15 Tables 1, 2 and 3 into `targets.json`.
- Parse checks use no target: shape, every value positive, 240 cells. The inbox transcription is diffed against the parsed values only as a transcription check.

| # | Open choice | Resolution | Authority |
|---|---|---|---|
| 1 | Data values and precision | PLAN15 Table 4 as printed (×10⁻³, three decimals), as exact rationals | STEER15 data statement cites PLAN15; reference code hard-codes the same values (two rows agree, R1) |
| 2 | Drug naming | PLAN15 "AM" = STEER15 "AMX" | Both papers' tables |
| 3 | Genotype identity | Keyed by binary string; bit order M69L, E104K, G238S, N276D | PLAN15 Table 2 |
| 4 | Move rule | r = 0: uniform over Hamming-1 neighbours that are strictly fitter; equal fitness cannot fix | STEER15 Eq 3 and text ("neutral and ... cannot fix") |
| 5 | Diagonal | 1 if no neighbour is strictly fitter (a peak), otherwise 0 | Eq 4; rows sum to 1; code lines 68-74 and 109-130 agree |
| 6 | Limit P* | Exact: square P until two successive powers are exactly equal; assert this happens by P¹⁶ (the chain cannot revisit a state, because fitness strictly rises) | Eq 6, "finitely many matrix multiplications" |
| 7 | Order of composition | Leftmost drug applied first, final drug last: μ P*_{X1} … P*_{Xk} P*_{final} | Text: "applied in order before it"; "apply Amp to the population primed by Sam → Cpr" |
| 8 | Prior | Uniform, 1/16 each | Table 1 and 3 footnotes |
| 9 | Target genotype | Global argmax of the final drug's printed values; assert it is unique | "most resistant genotype"; code `getGlobalPeak` |
| 10 | Search space | All 15^k sequences, repeats allowed, final drug allowed as a steering drug | Table 3 footnote |
| 11 | Table 1 optimum | Exact minimum over the space. Secondary: the number of optimal sequences per cell, and whether the printed one comes first in the code's documented scan order (AMP, AM, CEC, …, lexicographic) | Paper (minimum); R1 item 5 (scan order) |
| 12 | Better, worse or same (Table 3) | Primary: exact rational comparison; strictly lower is better, strictly higher is worse, equal is same. Secondary, computed in the same run: float64 with \|d\| < 1e-15 as "same" (the code's documented rule). Also reported: the largest \|float − exact\| and the smallest nonzero exact \|d\|. If the first is below 5e-16 and the second above 1e-15, the two rules provably give the same counts. | Paper first: the model is exact and the footnote says "improve or worsen". Code second, as the stated secondary. |
| 13 | Denominator for the text percentages | With SAM: 225, 3375, 50625 | The r = 0 text values (57.3, 29.8, …) equal the Overall row that includes SAM |
| 14 | r → ∞ | The limit of Eq 3: uniform over the neighbours with the largest fitness increase | Limit of the paper's own formula |
| 15 | Table 2 target | The least-fit peak (argmin of fitness over peaks); maximise its probability | Table 2 caption; code lines 152-229 |
| 16 | "-" and "*" entries | "-": the shorter-length optimum is exactly 0. "*": the landscape has one peak and every sequence gives 1. | Table 1 footnotes |

**Safeguards against fitting the code to the answer.**
- Unit tests use only hand-built landscapes with N = 2 and N = 3, whose P* and steering values are computed by hand.
- No test or script touches the real landscape before the preregistration is committed.
- The preregistration records the code commit. `reproduce.py` refuses to run if `experiments/repro/steer2015/` differs from that commit.
- There is exactly one run. Any change to the code afterwards means a new dated preregistration.

#### 1.3 Tolerance and reproduction rule (fixed now, in the preregistration)

**Per quantity:**
- **Table 1 probabilities printed with two decimals:** pass if |exact − printed| ≤ 0.005, compared in exact arithmetic with the bound included. Inclusion matters because values such as 5/8 sit exactly on a rounding boundary.
- **Cells printed "0.0" or "1.0":** must be exactly 0 or 1. The footnotes define "-" as "a shorter set already reaches probability 0" and "*" as "steering cannot change it", which only makes sense for exact values. A nonzero value below 0.005 in a "0.0" cell fails and is reported as such.
- **Peaks, fittest genotype, the "-" and "*" meanings:** exact.
- **Name check:** the printed sequence's exact value equals the computed optimum.
- **Table 3 counts:** exact integer match.
- **Table 3 percentages:** recomputed from our counts and printed beside the source. They are not scored, except for the flagged cells below.
- **Secondary percentages:** within ±0.05 percentage points of the printed value, bound included.

**The three flagged inconsistencies.** They are scored against every reading that is arithmetically possible, never matched by adjustment. The ranges below are arithmetic on the printed cells, not results.
- **CXM, triples better:** the printed count 1486 and the printed 43.5% disagree; 43.5% is consistent with counts 1467 to 1469. Our count either agrees with the count reading, agrees with the percentage reading, or agrees with neither. Only "neither" counts as a mismatch.
- **TZP, pairs better:** no integer out of 225 rounds to 5.9%, so 11 is the only feasible target. A mismatch with 11 counts as a mismatch.
- **Overall triples worse:** the printed 33200 against 33191, the sum of the printed per-drug cells. Our total must agree with one of the two; which one is reported. Each per-drug cell is scored on its own.

**Verdict:**
- **Reproduced:** every primary cell passes, and every flagged cell agrees with at least one feasible reading.
- **Partly reproduced:** exactly one of Table 1 and Table 3 passes in full; or every value cell passes and only name checks fail. A sub-label, "matches only under the reference code's documented tie rule", applies if counts pass under float64 with 1e-15 but not under the exact rule. That case stays "partly", never "reproduced".
- **Not reproduced:** both tables have at least one failing cell.

**Output.** `runs/repro/steer2015/reproduce_<timestamp>.{json,txt}` and `experiments/repro/steer2015/VERDICT.md`. For every cell: ours, theirs, the signed difference and pass or fail. Then: the number of failing cells per table, the largest absolute difference, the tie-rule diagnostics, and the secondary scores.

#### 1.4 Beat attempt (only if the verdict is "reproduced")

**What "better on their ground" means.**
- Held fixed: the landscapes, SSWM with r = 0, each drug run to equilibrium, the uniform prior over an initial genotype nobody observes, the final drug, the number of steering drugs k, and the objective (minimise P(fittest peak of the final drug)).
- The one change is information. After each steering drug reaches equilibrium, the policy observes the population's genotype (by genotyping, which the paper itself raises: "unless we first measure the population genotype"; "through bacterial genotyping"). It then chooses the next steering drug.
- This is named as the mechanism in every sentence that reports the result. Nothing else changes.

**Comparator.** The exhaustive open-loop optimum over all 15^k sequences with repeats, i.e. the reproduced Table 1 values. This is the strongest published version; it is exact, so there is nothing to tune.

**Computation.** Exact backward induction in `experiments/repro/steer2015/closed_loop.py`:
- V_0(g) = P*_final[g, peak].
- V_j(g) = min over X of Σ_{g'} P*_X[g, g'] · V_{j−1}(g').
- The first drug is chosen against the prior: CL*_{d,k} = min over X1 of μ P*_{X1} V_{k−1}.

Because P* is idempotent, "at most k drugs" and "exactly k drugs" are the same problem, so there is no early-stopping choice to make.

**Checks built into the run:**
- At k = 1, CL* must equal OL* exactly, because there is no observation before the first drug. Any difference is a bug and stops the run.
- A negative gap is a bug and stops the run.
- The DP value must equal a forward exact evaluation of the DP's own policy.

**Reference (labelled as a reference, not a comparator).** A full-information oracle that also observes the initial genotype. The report gives the fraction of the oracle's gap that closed-loop steering recovers.

**Exclusions, fixed before any gap is seen.** SAM (single peak), and any (d, k) whose reproduced open-loop optimum at k or at a shorter length is exactly 0.

**Metric.** For each eligible final drug d and k ∈ {2, 3}: gap_{d,k} = OL*_{d,k} − CL*_{d,k}, exact.

**Decision rule, written now:**
- **"Beaten at printed precision"** if gap ≥ 0.01 (one unit of the table's printed resolution).
- **"Strictly better, below printed precision"** if 0 < gap < 0.01.
- **"No gain"** if gap = 0.

No result is aggregated over cells. The single sentence it licenses: "On the 2015 steering ground, observing the equilibrium genotype between steering drugs lowers the minimum probability of the final drug's fittest peak by at least 0.01 in N of M eligible (final drug, length) cells, largest reduction Y; in the others it does not." If N = 0, the sentence is: "Closed-loop steering gives no improvement at printed precision on this ground." Either sentence is reported.

**Can the beat fail?** It can come out null: N = 0, or every gap below 0.01. It cannot come out negative, because the open-loop policies are a subset of the closed-loop policies. I say this plainly rather than presenting it as a two-sided test. Exact computation means there are no seeds, so the tier rules do not apply; the rule is still written first.

#### 1.5 Connection to rungs 2 and 3, said plainly

**Rung 2 (OC-SAC against SAC, tie expected) is possible on the closed-loop version of this ground, but only after an owner decision.**
- **The setting:** an episode of k = 3 steering choices; the observation is a one-hot genotype, the steps remaining and the final drug; the terminal reward is −P*_final[g, peak].
- **What makes it a clean control:** the exact DP optimum from 1.4 is a true upper bound (σ = 0), and the closed-loop gap measured in 1.4 is this ground's headroom. That is a ceiling measured before any learned run, which the 2026-12-05 arena found missing.
- **Blocker 1, the class map.** OC-SAC needs a map from drugs to mechanisms, and the source gives none. All 15 drugs act against one TEM enzyme. The honest single-class map makes mechanism entropy identically 0, so H_floor = H_max and, under CLAUDE.md's protocol, the learned-temperature target is a bug. OC-SAC cannot be run with that map.
- **The two options, both owner decisions under "adding scope", and in my view needing an arena:**
  - PLAN15's three drug groups (aminopenicillin 2, cephalosporin 10, inhibitor combination 3), disclosed as drug groups, not mechanisms.
  - A substitution-level partition: extended-spectrum substitutions (E104K, G238S) against inhibitor-resistance substitutions (M69L, N276D), with drugs mapped to them. This would need a sourced reference that is not in the inventory.
- **Blocker 2, things the source does not have.** There is no treatment cost (so no "equal treatment cost"), and no delay (so the pending-occupancy assertion is vacuous at delay 0).

**Rung 3 (published setup plus occupancy coupling) is not meaningfully available here.** STEER15 has one isogenic population, drugs held to equilibrium, and no prescribing population. A bridge would need all of these, none of which the source gives:
- a population of patients;
- an occupancy of prescribing shares with a time scale and delay;
- a coupling rule, for example the landscape a lineage faces being an occupancy-weighted mix of drug landscapes;
- a cost;
- a mechanism map.

The result would share only the landscape and the SSWM kernel. I recommend recording that shared ground on this source stops at rung 1 plus the closed-loop measurement. Rung 3 goes back to the owner, with ABX26 as the alternative home; ABX26 needs external code run and has unreleased configurations, both owner decisions.

#### 1.6 If the reproduction does not match

- Write VERDICT.md with every cell's signed difference, the count of failing cells, the largest difference, and the tie-rule diagnostics computed in the same run. Then stop.
- No change to the tie rule, the composition order, the data parse, the peak definition or the tolerance. No second run.
- The beat does not run under "partly" or "not reproduced".
- The owner may choose to run the MIT reference code (Python 2, b87a5cf) as a diagnosis. That is installing external code, so it is their decision, and it would be a new dated preregistration.
- Rung 1 stays unclaimed, as with DQN24.

**Files the session leaves in the working tree for the owner:**
- the preregistration draft `pending/<date>-steer2015-reproduction.yaml` (the owner freezes it into `preregistrations/`)
- `experiments/repro/steer2015/{SPEC.md, parse.py, steer.py, reproduce.py, closed_loop.py}`
- `tests/test_steer2015.py`
- a line in `decisions/`

---

### 2. Criterion by criterion

1. **Shared ground and fidelity.** Every primary quantity is a printed cell of Table 1 or Table 3. Each is computed under the paper's stated model (Eqs 3, 4, 6 and 7, r = 0, uniform μ, repeats allowed, "applied in order before it") from the paper's cited data. A reader of the paper can check each cell directly.
2. **A rule fixed now that can fail.** All 16 choices are settled from the paper first and the reference code's documented behaviour second, and each is disclosed. Tolerances follow the printed precision. The three source inconsistencies are scored against every feasible reading. The verdict has three outcomes, and a single wrong count moves it. The code is frozen by commit hash before the one run.
3. **An honest beat.** Model, data, objective, prior and number of steps are held fixed; only the observation is added, and it is named. The comparator is the published exhaustive optimum. Exclusions and materiality are fixed before any gap is seen. The result can be null and is worded per cell, with prior work cited (section 5). The impossibility of a negative result is stated, not hidden.
4. **Connection to the project's claims.** Rung 2 is possible on the closed-loop version, with an exact ceiling, but needs an owner-approved class map; the honest single-enzyme map makes OC-SAC undefined under protocol. Rung 3 needs five things the source lacks, so the shared-ground claim stops before it.
5. **Cost and auditability.**
   - About 2 to 3 working days: about 1 for parsing, the exact chain and synthetic tests; about 0.5 for the preregistration and the reviewer agents; about 1 for the closed-loop DP and the verdict.
   - CPU only, seconds of compute (15³ sequences × 15 final drugs, 16-state rational vectors).
   - Owner actions: promote STEER15's targets and PLAN15 Table 4 (O-4.5); rule on whether planning counts as rung 1; commit the preregistration. No external code is run.
   - Licences: CC0 and CC BY 4.0 permit storing and processing the data, with attribution. The MIT code is read only.
   - Everything reruns from the repository using the hashed XML.
6. **Severity.**
   - Any misreading of composition order, P* versus one-step matrices, the peak definition, the neutral rule or the prior changes many of the 90 count cells. Any sign error in the 480 neighbour differences changes peak counts and probabilities.
   - The tie-rule diagnostic shows whether the published counts could depend on float error.
   - A null beat is informative: it would mean the published open-loop sequences are already closed-loop optimal, which also caps what any learned agent could gain on this ground.

### 3. Strongest objection, and whether it is fatal

**The objection.** This is a low-severity, low-relevance rung 1.
- It recomputes a deterministic exhaustive search whose authors' code exists, so it mainly shows that we can read equations.
- At r = 0 the tables depend only on the signs of neighbour fitness differences, so a data error that keeps the signs is invisible.
- The beat cannot be negative, and closed-loop beating open-loop is already known on related ground.
- The ground has no mechanisms, no occupancy and no cost, so it says almost nothing about OC-SAC.

**My answer: not fatal for this decision, but it limits what rung 1 can mean.**
- It is the only published target that can be judged against a fixed tolerance at all.
- Its failure modes are real: Table 3 is internally inconsistent, the tie rule is unstated, and float ties are possible.
- The r → ∞ secondary, and PLAN15's CPM tables next, add sensitivity to growth-rate magnitudes.
- It is fatal to any hope that this ground carries the OC-SAC claim, and the proposal says so (1.5) rather than inventing a mechanism map to make it fit.

### 4. What would show I was wrong

- The tie diagnostics show a float error near 1e-15, or exact differences between distinct values below 1e-15. In that case the exact-primary rule could produce an artefactual "partly". That outcome would be measured in the run, not argued.
- A Table 1 cell printed "0.0" turns out to be nonzero but below 0.005. That would mean my footnote-based exactness rule was the wrong reading.
- Every eligible closed-loop gap is 0. The beat is then uninformative about the mechanism, and this ground has no headroom for rungs 2 and 3.
- The owner approves no class map. Then criterion 4 is met only for rung 1.
- The work takes more than 3 working days, or promotion is refused. Then my cost and route estimates were wrong.
- The reproduction is "reproduced" while PLAN15's CPM tables later fail. Then r = 0 was too weak a test of the data.

### 5. Prior work

- **The targets:** STEER15, PLoS Comput Biol 11(9): e1004493 (2015), doi:10.1371/journal.pcbi.1004493. Its data source is PLAN15, PLoS ONE 10(5): e0122283, doi:10.1371/journal.pone.0122283; correction e0139387.
- **Closed-loop drug choice on the same 15-drug TEM landscapes:** DQN24, PNAS 121(16): e2303165121 (2024), doi:10.1073/pnas.2303165121. It has a genotype-