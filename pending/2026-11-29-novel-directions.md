# Novel directions the occupancy coupling uniquely enables (memo, 2026-11-29)

Status: proposal only. Nothing here was run, launched or committed. No file under runs/ was opened, and no outcome of any
run informed it. It contains no measured number. Sources are in inbox/2026-11-29-novel-directions-lit.md (not yet
promoted). Every item that would add a comparator, an evaluation mode, an instance family or an edit to ocmdp/envs/,
ocmdp/core/, ocmdp/eval/, ocmdp/baselines/ or ocmdp/theory/ is the owner's decision and is marked GATE.

## Structural facts this memo uses (read from code, not from runs)

1. The occupancy is a linear filter of the quarterly prescribing share: mu' = lam mu + (1 - lam) d, applied D quarters
   late (ocmdp/core/occupancy.py). As a transfer function in z = e^{i w}: G(z) = (1 - lam) z^{-D} / (z - lam), up to the
   one-step indexing of the update order in ocmdp/envs/toy.py.
2. Resistance is bilinear: r_j' = r_j + kappa_j pi_j (1 - r_j) - delta_j r_j with pi = C^T mu
   (ocmdp/core/selection.py). Linearised at a stationary mix p it is first order per mechanism, pole
   a_j = 1 - delta_j - kappa_j pi*_j, gain b_j = kappa_j (1 - r*_j).
3. Failure is multilinear in r and depends on the drug only through its row of C.
4. Under a stationary p, mu tends to p whatever lam and D are (ocmdp/theory/two_drug.py docstring), so the stationary
   analysis already in the repo cannot see lam or D. Only time-varying prescribing can.
5. The learned agents choose one drug per quarter for every patient in it (ocmdp/agents/oc_sac.py docstring). Their
   quarterly share is one-hot, so the policy's randomness is not averaged within a quarter. It enters the kernel. The
   mixed-schedule prediction in experiments/predict_entropy_gap.py names this as one of its approximations.

Facts 1 to 3 make the whole linearised loop a small rational transfer function, closed form in (lam, D, kappa, delta, C).
That is what this setting has and a generic MDP lacks. Ideas 1, 2 and 4 are built on it.

## Ranked ideas (novelty x importance x feasibility in two weeks)

### 1. The self-coupling spectrum: a closed-form test for when the optimal policy cycles

Claim to prove. Perturb the best stationary mix p* by a zero-sum periodic share eps_t = Re(v e^{i w t}). The second
variation of long-run failure is a Hermitian form v* Pi(w) v. It has three parts:
- a use-when-low term, Re[v* J T(w) v], where T(w) = diag(H(w)) C^T G(w) and J = dF/dr;
- a bilinear term: the mean shift of r caused by kappa * Cov(pi, r);
- the curvature of the failure law.
Pi(w) is rational in e^{i w} with poles lam and a_j and the factor e^{-i w D}. Then:
- (i) The π test: p* is beaten by small cycles if and only if Pi(w) has a negative direction on the zero-sum subspace for
  some w, and the predicted period is 2 pi / argmin. This is local only.
- (ii) Pi(w) v = 0 for every within-class zero-sum v.
- (iii) Conjecture, not derived: delay adds phase lag e^{-i w D}, so a band where using a drug "before its own past use
  shows up" wins opens beyond a threshold D_c(lam, kappa, delta). The bilinear term has the opposite sign, and which term
  dominates is open.
- (iv) A quadratic storage function, if one exists, makes mixing globally optimal (strict dissipativity).

Closest prior work.
- The π test (IEEE TAC 1980) and periodic dissipativity (IEEE TAC 2017; arXiv 1911.09908).
- The π test applied to self-induced drug tolerance, one drug (DYCOPS 2004).
- Cycling against mixing: PNAS 2004 (mixing wins), MBE 2010 and MBE 2017. The 2017 paper says "neither ... is a priori
  better" and computes optimal controls numerically. None gives a criterion, and none models a memory term.

Verdict: novel result built with a known tool.

Why it matters. It replaces a 20-year numerical dispute with a criterion and a predicted period for this model class. It
also gives a noise-free boundary (cycle or mix) beside Claim A's noise boundary.

Cost. Derivation 1 to 2 weeks for general C and D. The global certificate may not fit. Numerical check: CPU-minutes on
the existing MeanFieldModel, with finite-difference sinusoids plus the oracle's rotation bank and Adam polish (theory-checker).

Falsifier. On dev cells fixed beforehand:
- the planner finds a periodic schedule that beats the best mixture by more than a tolerance where Pi > 0 at every w and
  the storage function certifies; or
- no cycle beats the mixture where Pi has a negative band; or
- the best cycle's period is outside a pre-set factor of 2 pi / argmin.

A result where Pi > 0 everywhere on the family ("mixing is optimal here") is a result too.

### 2. Policy entropy is self-injected process noise, priced in closed form by the same spectrum

Claim. Fact 5 makes eps_t = e_{a_t} - q_t white noise with covariance diag(q) - q q^T. So sampling costs, against applying
q_t as a mix, about (1/2 pi) ∫ tr(Pi(w) Sigma_q) dw to second order. Consequences:
- Randomness inside a class is free (idea 1, point ii). Randomness across classes has a price.
- The price shrinks with lam (|G| falls) and depends on D through the phase.
- Where Pi has a negative band, random sampling partly realises cheap cycling, so a positive temperature can help even
  in the noise-free mean-field limit.
- With equal class sizes it predicts no gap between class entropy and drug entropy at matched class marginals.

Closest prior work. Sampled stochastic policies converge to the relaxed dynamics, with rates in the time mesh (arXiv
2503.09981). Entropy as robustness (arXiv 2607.03168, ICLR 2022). Round-robin and steering policies replace
randomisation (Operations Research 1989, 1993). None prices entropy through the agent's own kernel.

Verdict: novel.

Why it matters. It gives a closed-form correction to predict_entropy_gap.py's mixed-schedule approximation. It also
predicts the sign of the temperature preference before any val table is read. It can only be blind on fresh seeds and
cells, because the existing val tables may already have been seen.

Cost. Corollary of idea 1, a few days. Check with CPU-minutes of toy rollouts of fixed soft schedules, sampled against
mixed, on dev seeds. No training.

Falsifier. On pre-fixed dev cells, the measured sampled-minus-mixed gap has the wrong sign, or misses the prediction by
more than the closure tolerance, or does not shrink with lam.

### 3. A lagged-intervention probe: has the agent learned the coupling?

Method. Take twin observations that differ only by a class-mass shift in pending row k (k = 1..D) or in mu. Record the
policy's class-probability response and the critic's response, averaged over the agent's own visited states. The
reference profile comes from the noise-free every-quarter replanner by finite differences. The myopic greedy policy reads
r only, so its pending profile is exactly zero. The index is the agent's profile regressed on the replanner's.

Closest prior work. Memory length and credit-assignment length (NeurIPS 2023). Counterfactual credit assignment (seen in
search only). No published test for self-coupled kernels was found.

Verdict: incremental method, novel use.

Why it matters. It turns any win, loss or tie between OC-SAC and SAC into a stated mechanism. Either the agent
anticipates its committed future pressure, or it behaves like greedy-plus-mixing.

Cost. 1 to 2 days of code. Evaluation only, on existing dev checkpoints. GATE if it goes into ocmdp/eval/.

Falsifier. The probe fails to separate the replanner from greedy on dev cells, or, across agents at fixed tuning, the
index does not track efficacy.

### 4. Noise-shaped execution: sigma-delta realisation of the soft policy

Method. Keep a zero-sum class accumulator e and choose argmax(q_t + e). Update e <- q_t + e - onehot. The class shares
then track q_t, and the sampling error is pushed toward high w, where Pi is small if it is positive. With a loop filter
designed from Pi, the error can instead be put into a negative band, which is a designed cycle.

Closest prior work. Balanced sequences (JACM 2000). Steering and time-sharing policies (Operations Research 1989, 1993).
Coloured exploration noise (ICLR 2023). The search for RL use of sigma-delta, error diffusion or herding found none.

Verdict: incremental.

Why it matters. It separates entropy for learning from randomness at execution, and so removes idea 2's confound from
any entropy comparison. A balanced sequence of the best stationary mix is also the cheap heuristic a reviewer will set
against both agents.

Cost. About a day for an evaluation wrapper. CPU-minutes on dev checkpoints. GATE: a new evaluation mode or comparator.

Falsifier. Where the spectrum predicts a sampling cost, noise-shaped execution does not beat sampled execution on paired
dev seeds, or argmax already matches it.

### 5. Class entropy as robustness to mechanism-level shifts: a directional test of Claim B

Claim. Entropy of the pushforward depends on pi only through the class masses. Its conjugate is therefore a class-wise
log-sum-exp of within-class maxima, and its robust set holds class-level perturbations only. Drug entropy's robust set
holds drug-level perturbations.

Prediction. Any OC-SAC advantage appears under per-mechanism shifts of (kappa_j, delta_j) and not under drug-level cost
or contraindication shifts.

Closest prior work. Policy regularisers as adversaries (TMLR 2022). MaxEnt as robust RL (ICLR 2022).

Verdict: incremental.

Why it matters. It is a severe test that can fail in a stated direction.

Cost. Theory 2 to 3 days. The experiment needs a new dated preregistration and shift families fixed first. GATE: scope,
instances and budget.

Falsifier. Under mechanism shifts the two agents tie within the preregistered margin, or the advantage is as large under
drug shifts.

Extension, not ranked. Signed (collateral-sensitivity) matrices from references/2026-11-29-ocmdp-v2-data.md give a blind
per-organism prediction of cycle or mix from the sign of Pi. Closest prior: the MDP on measured profiles in PLoS Biol
2019 (filed). GATE: C < 0 is rejected by ocmdp/core/coupling.py.

## Did not survive (exist)

- Regret lower bounds with self-coupled memory: OCO with unbounded memory (NeurIPS 2023) has matching bounds.
- Value expansion through the occupancy recursion: MPC with a learned terminal value (ICLR 2021). It is a BASELINE, not
  a contribution.
- Planning-as-inference with the mean-field prior, or cloning the planner: QDagger, TD3+BC and behaviour priors (filed).
- A critic factored over mechanisms: the repo already embeds drugs by their C row.
- Entropy of the in-state mechanism occupancy as a bonus: ORPO (filed) and the clinical equal-use index (filed).
- A bound on feedback against open loop: the cost is linear in d, so feedback gains first order in sigma and an LQG
  ceiling does not apply. Claim A's closure already covers this.

## The bet

Ideas 1 and 2 together, the self-coupling spectrum. It is the object only this setting has. It answers an open question
the stewardship literature states (MBE 2017). It predicts where entropy costs and where it helps, so it survives a null on
Claim B. It can be checked in days with the existing planner and mean-field model, without training or test seeds.

Risks:
- The π test is local, and the global certificate may not be provable in two weeks.
- Pi may come out positive everywhere. Then the result is negative but exact: mixing is locally optimal across the family
  and entropy has a computable price.

Per CLAUDE.md, before anything is written down: run the theory-checker on the derivation and the adversarial-reviewer on
the claim. Log the choice of direction in decisions/. This memo did not write that line, because its brief limited writes
to two files.
