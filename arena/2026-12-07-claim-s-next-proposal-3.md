Arena proposal 3 for arena/2026-12-07-claim-s-next-criteria.md. Filed verbatim from the proposer's report; the only
change is that absolute repository paths are written relative to the repository root.

# Proposal: family E, run blind on measured matrices, with the held-out sources reserved for a test-tier draft

## 1. The step

The next step is a sign-and-root test of the exact mean-field gap on the three committed measured extractions (data/instances/{lazar-2013-ecoli-24drug, maltas-wood-2019-efaecalis-15drug, podnecky-2018-ecoli-17drug}). All design choices are fixed before any prediction exists, and the sources are split.

- **Build:** a new script, experiments/claim_s_measured.py, with predict, simulate and score modes, plus tests.
  - It reuses claim_s_fresh.py's machinery by import. Neither pinned script and nothing under ocmdp/ is touched.
  - It asserts that C is in [0, 1], because MeanFieldModel does not check this (decisions/2026-11-30.md).
- **Fixed in the script before predict runs** (all content-blind):
  - Mixes: (m1) uniform over drugs; (m2) uniform over classes, then uniform within a class.
  - Rates: one scalar kappa and one scalar delta. Freshness is by distance: neither may be within ±25% of any value in the seen lists in decisions/2026-12-07-claim-s.md, "Seen cells".
  - Delay: 1 only. R2.3 makes delay irrelevant, so there are no copies under common random numbers.
  - lam points: 0 (exact reference), {0.3, 0.6}, and, wherever G2 has a root below 1/(2 + min a), 0.5x and 2x that root as brackets.
  - Split: the alphabetically first source (lazar-2013) is dev. Maltas-Wood and Podnecky stay unsimulated and are reserved for the test-tier draft.
- **Predict, on all three sources (deterministic, no seeds; output hashed into runs/sampling/):**
  - A structure table: drugs whose rows carry 2 or more, and 3 or more, positive mechanisms; pairs with h_jk > 0 and Sigma_jk < 0 under each mix; whether per-drug comonotonicity (Theorem 6.2) or the negative-association condition (Proposition 8.6) holds.
  - The clipped collateral-sensitivity share, from each source CSV.
  - G2 and its roots, and the lam = 0 exact gap from the Proposition 8.4 closure. The closure is restricted to subsets of each row's support, which keeps M = 10 cheap.
  - Per-cell windows from linear-noise variance.
- **Simulate on dev seeds 0-99, on the dev source only.** This is a diagnostic. It calibrates the observed-to-predicted noise ratio, which is fixed by rule as the window inflation for the draft.
- **Draft for the owner:** pending/2026-12-07-claim-s-measured-prereg-draft.yaml, with the two reserved sources, the rules in section 3, and the dev inflation factor.

## 2. Closest prior work, and what Claim S adds

All URLs below were accessed 2026-12-07 unless noted.

**Beardmore, Peña-Miller, Gori and Iredell 2017, Mol Biol Evol 34(4):802-817** ([PMC5400377](https://pmc.ncbi.nlm.nih.gov/articles/PMC5400377/)). This is the closest work: it does draw at random.
- It relies on: "each patient receives a random drug each day", and "a stochastically fluctuating, knowledge-free strategy that can fluctuate in time".
- It also says: "we assume no AB cross resistance and no AB-combination treatments are given".
- What Claim S adds: the gap between the draw and its mean under cross-resistance, with a sign set by structure (Theorem 8.2, Proposition 8.6) and, through this step, its behaviour on measured C.
- Check that would falsify the addition: the last 8,295 characters of the page and the supplement were not read. A noisy-versus-mean comparison with cross-resistance there would remove it.

**Bergstrom, Lo and Lipsitch 2004, PNAS 101(36):13285-13290** (https://pmc.ncbi.nlm.nih.gov/articles/PMC516561/, as quoted in inbox/2026-12-07-cycling-results-named-papers.md section 6; I did not re-fetch it).
- It relies on: "We find that cycling is unlikely to reduce either the evolution or the spread of antibiotic resistance", and resistance "is greater for cycling of any period than for 50-50 mixing".
- The model is deterministic and compartmental, so mixing is a patient fraction. A per-period draw and its gap from the mean cannot arise in it.
- What Claim S adds: the draw-versus-mean comparison itself.
- Check that would falsify the addition: a stochastic version of that model comparing a per-period draw with its mean.

**Beardmore and Peña-Miller 2010, Math Biosci Eng 7(3):527-552** (https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.527; access date 2026-11-30, per inbox).
- It relies on Definition 2.1: "fa(t) = 1/2 for all t ≥ 0 ... corresponds to the random allocation of the two drugs per infected patient."
- Random allocation equals the mean by definition there.

**Peña-Miller and Beardmore 2010, Math Biosci Eng 7(4):923-933** (https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.923; access date 2026-11-30).
- It relies on: "the value c = 1/2 corresponds to the so-called '50-50' or random mixing protocol". Its Theorem B.1 is the deterministic limit in which fast cycling converges to the mix.

**What Claim S adds beyond both 2010 papers:** the finite-period stochastic correction to that limit, its exact form at lam = 0, and its sign.
- Check that would falsify the addition: Loginov 2008 or Markov-jump first-moment theory (both still unopened) containing the correction.

**Uecker and Bonhoeffer 2021, J R Soc Interface 18:20210308** ([PMC8385374](https://pmc.ncbi.nlm.nih.gov/articles/PMC8385374/)).
- It defines mixing as "the random assignment of drugs to different patients (mixing)".
- On Kouyos et al.: "They find that this brings an advantage over mixing only when stochasticity is taken into account."
- No sentence in it compares a draw with its fixed share. It is the review in which a contrary result would most likely be listed.

**Montenegro et al. 2024 (ICML)**, per inbox/2026-11-29-claim-s-rl-novelty.md: a signless first-order bound on stochastic versus mean execution. Claim S adds the sign.

**Not reconciled.** inbox/2026-11-29-sampling-effect-lit.md records one source with the opposite sign. I did not read it, and the draft must address it.

**Two newer searches found no pre-emption.** Both were extended searches for 2024-2026 work on random per-period drug draws against a fixed mix ([random peptide mixtures, PLoS Biol 2024](https://journals.plos.org/plosbiology/article?id=10.1371%2Fjournal.pbio.3002692); [scoping review, arXiv 2601.02308](https://arxiv.org/pdf/2601.02308)). Neither compares a draw with its mean.

**What this step itself adds** is the first statement of the gap's sign on matrices not designed by the session. The falsifying check is H-E1 or H-E2 below.

## 3. The test

**Hypotheses:**
- **H-E1:** at every resolved cell, sign(G) = sign(G2).
- **H-E2:** wherever G2 has a root, G > 0 at 0.5x the root and G < 0 at 2x.
- **H-E0** (a consistency check only): the simulated G at lam = 0 matches the Proposition 8.4 closure within ±0.15 relative. Windows are sized for this band, not for sign. It can fail only through a code or proof error, so it carries no evidential weight.

**Cells:** 2 reserved sources × 2 mixes × the lam points above. On the reserved sources, cells are scored only at test tier.

**Rules** (each interval is a family-Bonferroni 99% interval):
- **Pass:** every resolved H-E1 cell agrees, every H-E2 bracket resolves at the predicted sign, and at least 80% of the powered cells resolve.
- **Fail:** any resolved H-E1 cell at the opposite sign, or any bracket resolved at the wrong sign. One disagreement is enough. This is stricter than the earlier V3 rule, which tolerated 6.
- **Inconclusive:** fewer than 80% of powered cells resolve. Unresolved cells are never support.
- **Predicted-harm clause, scored independently of H-E1:** if any cell has G2 > 0, at least one such cell must resolve above 0.
- **No predicted harm and no root anywhere:** H-E1 becomes a one-sided test and is labelled as such.

**Power:**
- Each window comes from the linear-noise variance times the dev noise-inflation factor, targeting |G2| / predicted half-width ≥ 4.
- Cells that cannot reach this at the CPU cap are listed as unpowered in the hashed predictions and are not scored.

**What would fail it:** a dense measured row with three or more mechanisms, at lam away from 0, where the terms in G − G2 above the pairwise ones flip the sign.

**New risk beyond what has been seen:**
- M up to 10 against at most 4 so far.
- Drugs carrying three or more mechanisms at lam away from 0. This was the reviewer's unmet design lesson, and here it comes from data rather than design.
- Instances that no session designed, so there is no selection toward regimes where G2 is accurate.
- No exact gap at lam > 0 has been observed on any of these matrices.

## 4. Licensed sentences

**On a pass:** "On two measured cross-resistance extractions (mechanism = drug class; collateral sensitivity clipped to 0; selection assumed proportional to protection), under two prespecified mixes and one prespecified rate pair, the exact mean-field gap's sign matched its second-order form at every resolved cell, and where that form changed sign in lam the exact gap changed sign within a factor-of-4 window of its root; these instances only."
- This changes the 14.3 item "anything about measured cross-resistance matrices" only in this qualified form. The owner would need a new dated addendum to the note, not an edit.
- It states no threshold in lam for G, does not say "memory sets the sign", does not say "fixed sign for general C", and does not say "strict positivity for M ≥ 3". The bracket is a statement about named instances, not a threshold.

**On a fail:** "On measured extraction X, the exact gap's sign differed from its second-order form at [cells]; the second-order form does not predict the sampling effect's sign on measured cross-resistance under this mapping."
- The 14.2 items stand unchanged, because they are proved.

**From predict alone:** if Theorem 6.2's condition holds on a matrix, the licensed sentence is that matrix's 14.2 Proposition (ii) instance. Again this applies only under the mapping.

## 5. Plan and cost

1. **Structure table only (seconds).** This is the cheapest check; see section 7.
2. **Script and tests (session work, no CPU of note).**
3. **Predict on all three sources and hash (minutes).**
4. **Dev simulate on lazar-2013, 100 dev seeds.** The cost is of the same order as the 39-cell run recorded in decisions/2026-12-07-claim-s.md, scaled by M·A. This is an estimate, not a measurement.
5. **Run-auditor and adversarial reviewer on the dev diagnostic.**
6. **Write the draft preregistration under pending/.**

What this session can do without an owner act: steps 1-3, 5 and 6.

What stops for the owner:
- **Step 4, if the owner treats reading data/instances in Claim S as a scope addition.** CLAUDE.md lists "adding ... any scope" as a stop. The 2026-11-30 delegation of Claim S decisions may or may not cover it. I recommend asking for one line before simulating.
- Commit, freeze, approvals/<slug>.ok, and any change to the note's 14.2 and 14.3 lists.

## 6. Known defects

- **Mapping:** the committed extraction in each data/instances/*/README.md. Mechanism = drug class, own class = 1, off-block entries are the median over the class's mutants, clipped below at 0 and divided by the saturation constant. This is not the extension design's M1 or M2.
- **Collateral sensitivity:** clipped to 0. The clipped share per matrix is computed from source_collateral_*.csv into the runs/ file. Every sentence says "collateral sensitivity ignored".
- **Selection proportional to protection:** assumed. The same C drives mu @ C and failure_probability (mean_field.py lines 69 and 73). No source measures it.
- **Normalisation defect** (decisions/2026-12-06.md): it does not touch this step. MeanFieldModel uses the raw C; the defect is in OC-SAC's row-normalised pushforward entropy space. I did not read R-28.
- **Within-class cells forced to 1:** within-class measured spread is discarded.

## 7. Cheapest falsifying check

My central bet is that measured matrices make the test able to fail. The structure table settles this from instance.json alone, in seconds and without seeds.

If, under both mixes, every source satisfies per-drug comonotonicity (Theorem 6.2) or has no drug with two or more positive mechanisms, the sign is already proved and the simulation cannot fail. The proposal then reduces to a predict-only scope note, and a proof completion should take this slot instead.

On the literature side, the check is the unread tail of the Beardmore et al. 2017 paper and its supplement.

## 8. Strongest objection

"Measured" is a veneer. The mapping (class as mechanism, collateral sensitivity clipped, selection proportional to protection) strips out the biology that makes the data interesting. What remains is a test of G2 against G on matrices with real-looking numbers, and only two reserved sources, effectively four instances under common random numbers, carry the test.

This is not fatal. The claim concerns the model. What it lacks most is evidence on C that the session did not design, and this step supplies exactly that, with every qualifier in the licensed sentence. It is fatal only if section 7 shows the structure already settles the sign. The step is built to find that out first and cheaply.

Files read: arena/2026-12-07-claim-s-next-criteria.md, decisions/2026-12-07-claim-s.md, runs/sampling/score_claim_s_fresh_20261207_010400_28742.txt, pending/2026-11-30-claim-s-proof-note.md (sections 0, 8, 9, 14), ocmdp/theory/mean_field.py, data/instances/maltas-wood-2019-efaecalis-15drug/README.md.
