# Cycling / sequencing / stewardship control: published quantitative results (named papers)

Gatherer: lit-scout extraction pass. Access date for every URL below: 2026-12-07.
Scope: extraction of the reproducible numbers in papers already named by earlier inbox files. This is not a novelty search.

Method note: every page was read through a fetch tool that returns quoted fragments (capped at about 125 characters) and its own table transcriptions. Text in quotation marks is the fragment the tool returned as verbatim. Tables marked "tool transcription" were rebuilt cell by cell by the tool and must be checked against the source before promotion. Where the tool paraphrased, the text says so. Nothing was cloned, downloaded for use or executed. Two PDFs (the JMLR paper and a bioRxiv mirror) were cached automatically by the fetch tool but could not be read as text.

---

## 1. Mira et al. 2015, PLoS ONE 10(5): e0122283, "Rational Design of Antibiotic Treatment Plans: A Treatment Strategy for Managing Evolution and Reversing Resistance"

URLs opened:
- https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4422678/fullTextXML (both halves, offsets 0 and 100000)
- Correction: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4581688/fullTextXML

Setting: 16 TEM beta-lactamase genotypes (4 binary substitution sites, 0000 = TEM-1 wild type, 1111 = TEM-50 per Table 2) by 15 beta-lactam drugs. Growth rates are measured (Table 4, "Average Growth Rates (x 10–3): the rows are the fitness landscapes."). Each drug gives a 16x16 one-step transition matrix. Fixed-length drug sequences (k = 1..6) are searched exhaustively for the maximum probability of ending at a target genotype.

Transition rule, as given:
- Adjacency: "M(f)u,v = 0 unless u and v are vectors in {0,1}4 that differ in at most one coordinate."
- EPM: "M(f)u,v is 1/N if genotype u has N outgoing arrows and there is an arrow from u to v." Also "The Equal Probability Model (EPM) assumes that beneficial substitutions are equally likely".
- CPM: "the Correlated Probability Model (CPM) allows probabilities to be based upon the actual growth rates". Eq 3, as relayed by the tool (not a verbatim string): p_{u,v} = (f_v - f_u) / sum_j (f_{u_j} - f_u), summed over the neighbours u_j of u that are fitter than u. The text derives it from ln(W_v/W_u) ~ W_v/W_u - 1. This is the r = 1 case of Nichol et al. Eq 3, and EPM is the r = 0 case.
- Composition: "The combined effect of a sequence a1,…,ak of k antibiotics is described by a new transition matrix" / "obtained as the product of the transition matrices for each drug." Each drug contributes ONE substitution step (matrix M), not the limit P* that Nichol et al. use.
- Ties and neutral moves: the text I read does not say how they are handled. Self-loops at local optima are not stated explicitly. The rows are stated to be nonnegative and to sum to 1, which implies a self-loop where there is no outgoing arrow; that is my inference, not a stated rule. "Halting means that adjacent genotypes in a mutational pathway coincide, which is undesirable."
- How steps are chosen: exhaustive enumeration of all 15^k sequences (tool paraphrase), run for k = 2..6. The tool reports that the text says running time grows exponentially and that no efficient algorithm for larger k is known (paraphrase).
- Path length limit: k <= 6 (Tables 6-11 have columns for 1-6 steps).

Exact quantitative claims:
- Abstract: "For the CPM model, the optimized probabilities ranged between 0.6 and 1.0."
- Abstract: "For the EPM model, the optimized probabilities ranged between 0.38 and 1.0."
- Abstract: "For cyclical CPM treatment plans in which the starting and ending genotype was the wild type" ... "the probabilities were between 0.62 and 0.7."
- Results (Fig 16 discussion, text and figure): "when starting at genotype 1010 the graph shows that the probability for ending at 0000 is 0.71for the sequence ZOX-TZP"
- Results: "When starting at 1111 the probability for ending at 0000 is 0.62 for the sequence CEC-CAZ-TZP-AM."
- Results: "whereas the probability for ending at 0000 for the sequence AMC-CRO-AM" ... "is at least 0.96·0.62 = 0.6."
- Results: "from a starting point 0000, the probability for ending at 0000 is 0.62 for the sequence: CEC-CTX-ZOX-CPD-CPR-CAZ-TZP-AM"
- The tool reports that the Results text gives the EPM range as 0.375-1.0 and the Discussion gives "> 3/8" for EPM and "> 0.6" for CPM. Paraphrase; the exact sentence was not obtained.
- Table 6, "Maximum Probability and Number of Paths Using CPM." (tool transcription; cells are probability, number of paths, for k = 1..6):
  - 1000: 1.0,1 | 1.0,3 | 1.0,7 | 1.0,15 | 1.0,31 | 1.0,63
  - 0100: 0.617,1 | 0.617,6 | 0.617,36 | 0.617,219 | 0.617,1360 | 0.617,8568
  - 0010: 0.715,1 | 0.715,2 | 0.715,3 | 0.715,4 | 0.715,5 | 0.715,6
  - 0001: 0.287,1 | 0.287,1 | 0.592,2 | 0.592,8 | 0.726,2 | 0.726,4
  - 1111: - | - | - | 0.617,4 | 0.617,72 | 0.617,906
  - Rows 1100, 1010, 1001, 0110, 0101 etc. are present in the source but were not transcribed.
- Table 7, "Maximum Probability and Number of Paths Using EPM." (tool transcription):
  - 1000: 1.0 at every k, path counts 1, 3, 7, 15, 31, 63
  - 0001: 0.50,1 | 0.50,1 | 0.66,4 | 0.66,8 | 0.66,14 | 0.66,24
  - 1111: - | - | - | 0.33,4 | 0.38,4 | 0.46,4
  - Check against the source: the EPM 1111 value of 0.33 at k = 4 is below the abstract's EPM lower bound of 0.38. Either the abstract refers to a different k, or the transcription is wrong.
- Table 12, "Cyclical Treatment Paths showing Substitutions and Associated β-lactam Antibiotics." (tool transcription): 0000 -> 0000 cycles at 2 steps 0.70, 4 steps 0.62, 6 steps 0.62. A separate tool pass gave these as 0.704, 0.617, 0.617.
- Where the numbers are: the maximum probabilities and path counts are TABULATED (Tables 6, 7, 12). Named best sequences with probabilities are in the body text, in Fig 16 and in Tables 8-12 (CPM/EPM additions and reversions from optimal six-step plans). The growth-rate landscape is tabulated (Table 4).

Correction PMC4581688, exact content as relayed:
- "There is an error in the caption for Fig 1, “AMP: Ampicillin 256 μg/ml.” Please see the corrected Fig 1 here." Corrected caption: "AMP: Ampicillin 2,048 μg/mL."
- "There are errors in the caption for Fig 14, “TZP: Pipercillin / Tazobactam 8.12μg/ml and 8 μg.ml.”" Corrected caption: "Pipercillin 12 μg/mL Tazobactam 8 μg/mL."
- It contains no table and changes no Table 4 growth-rate value. Only drug concentrations in two figure captions change.

Code: "Time Machine" software implemented in Maple, supplied as Supporting Information S1-S8 (EPM/CPM Prepare, Run, Out, Cycling Out). Licence: not stated separately, so these files fall under the article licence.
Data: "All relevant data are within the paper and its Supporting Information files." (Table 4 growth rates.) Licence: same as the article.
Article licence: CC BY 4.0 ("distributed under the terms of the Creative Commons Attribution License").

Tag: BASELINE. Reason: an exact open-loop sequence planner on a tabulated 16-genotype by 15-drug landscape; the landscape is the shared ground for Nichol et al.

To reproduce: equations are given (EPM fully; CPM Eq 3). Parameters are tabulated (Table 4). The computation is exact (matrix products), so no seeds are needed. Unclear points are tie handling (equal growth rates), the local-optimum self-loop, and which growth-rate precision is used. Maple code is in the supplementary files and is not reviewed here. Tables 6, 7 and 12 are the reproduction targets.

To compete: on their own ground the objective is max P(end at 0000 | start genotype) over drug sequences of length <= 6 under one substitution per drug. Exhaustive search is optimal for open-loop sequences of fixed length, so a learned open-loop policy cannot beat these values. A closed-loop policy that observes the genotype after each step can exceed open-loop maxima in principle, because it conditions on the realised path. The paper does not compare closed-loop against fixed sequences.

---

## 2. Nichol et al. 2015, PLoS Comput Biol 11(9): e1004493, "Steering Evolution with Sequential Therapy to Prevent the Emergence of Bacterial Antibiotic Resistance"

URLs opened:
- https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4567305/fullTextXML (offsets 0 and 100000)
- https://zenodo.org/records/27481
- https://github.com/Daniel-Nichol/EvolutionarySteering
- https://api.github.com/repos/Daniel-Nichol/EvolutionarySteering
- https://api.github.com/repos/Daniel-Nichol/EvolutionarySteering/commits/master

Tables 1 and 3 are not re-extracted here; they are already filed.

(a) Transition rule and P*:
- Eq 3, as relayed by the tool: for i != j, P(i->j) = (f(j) - f(i))^r / sum over fitter neighbours g of (f(g) - f(i))^r when f(j) > f(i) and Hamming distance 1, else 0. "Here the parameter r ≥ 0 determines the extent to which the fitness increase of a mutation" [affects its likelihood]. The tool relays r = 0 as random move, r -> infinity as steepest ascent and r = 1 as proportional.
- Ties: "In the case f(i) = f(j) the mutation is neutral and, under the assumptions of SSWM, cannot fix."
- Local optima, Eq 4: "for mathematical convenience we define the probability of a local optimum population genotype remaining unchanged as 1."
- P*: Eq 6 defines P* = lim_{t->inf} P^t (tool relay of the equation). "this limit is reached after only finitely many matrix multiplications." Eq 7: mu* = mu^(0) P*.
- Time steps: "These time steps t are an abstraction which discretely measure events of beneficial mutations" [occurring and fixing]. The population "will converge to a stationary distribution μ* after a finite number of steps in our model." The paper does not quantify the number of steps or the real time.
- r used for the main results: "In the following we take the parameter r in Eq (3), which determines how the probability of a mutation fixing is biased" / "by the fitness increase it confers, to be zero." So the main results use r = 0, which is the same rule as Mira EPM.

(b) Composition of sequences:
- Single drug: "the distribution after drug X is prescribed is given by" mu' = mu P*_X.
- Cycling: "will constitute a cycling strategy precisely when" mu_i P*_X1 ... P*_Xk = mu_i.
- Methods: "we can explore the effects of applying multiple drugs sequentially by considering the matrices P* for the associated fitness landscapes." No sentence I read states the general product mu P*_1 P*_2 ... in words. The product appears only in the cycling condition; the general form is implied by applying mu' = mu P*_X repeatedly.
- Each drug is held to equilibrium: "drugs are prescribed for sufficiently long for evolution to proceed to equilibrium".

(c) Other quantitative results (not Tables 1 and 3):
- "the most highly resistant genotype 1111 can arise in the population with probability 0.62" (AMP from a uniform start).
- Steering, Table 1 text: "We found that for 3 of the 15 drugs there exists another which steers the initial population" / "This number rose to 6 when pairs of drugs applied sequentially are used to steer the population" / "and to 7 when triples were applied in sequence."
- Table 2 text: "If pairs of drugs are used to steer there are 3 such drugs" / "if triples of steering drugs are considered there remains only 3."
- Random sequences: "steering with a single drug increased the likelihood of the most resistant genotype emerging in 57.3% of cases" / "and decreased the likelihood in 29.8% of cases". "Steering with pairs of drugs increased the likelihood in 64.1% of cases" / "and decreased it in 28.4% of cases". "steering with triples increased the likelihood in 65.6% of cases" / "and decreased it in 27.5%".
- r -> infinity: "For r → ∞ we found that 56.0%, 68.1% and 71.2% of singles, doubles and triples (respectively) of steering drugs" [increased it] / "whereas only 22.2%, 20.0% and 19.2% of singles, pairs and triples (respectively) decreased it".
- r = 1: the tool relays that changes were under 2% (paraphrase; exact sentence not obtained).
- Commutativity: "We found that 0.132% of the landscape pairs generated had limit matrices which commuted" (10^6 random NK landscape pairs, N = 5, per tool paraphrase). The tool relays that no pair of the 15 beta-lactam landscapes commutes (paraphrase).
- "the majority, approximately 70%, of sequential drug treatments with 2–4 drugs promote resistance to the final antibiotic"
- "for Piperacillin+Tazobactam and Ceftizoxime we found that a random steering combination will increase the probability of the most highly resistance genotype" ... "occurring in more than 80% of cases". Also: "has an increased likelihood of resistance when prescribed after a pair or triple of others drugs in over 90% of cases".
- Table 2, "Steering sequences which maximize the probability of evolution to the lowest peak of the landscape." Tool transcription; verify before use. Columns: final drug | #peaks | least-fit peak | P(no steering) | best single, P | best pair, P | best triple, P.
  - AMP | 3 | 0110 | 0.19 | CPR 0.51 | SAM→CPR 1.0 | -
  - AMX | 2 | 0010 | 0.25 | CTX 0.38 | SAM→CPR 0.49 | AMP→SAM→CPR 0.49
  - CEC | 3 | 0100 | 0.41 | TZP 0.70 | CXM→AMC 0.78 | AMC→CXM→AMC 0.87
  - CTX | 4 | 1010 | 0.21 | FEP 0.27 | CTX→FEP 0.43 | SAM→CEC→CRO 0.50
  - ZOX | 2 | 1001 | 0.14 | AMX 0.19 | SAM→AMX 0.25 | AMP→SAM→AMX 0.25
  - CXM | 2 | 0100 | 0.44 | AMC 0.67 | CXM→AMC 0.81 | AMC→CXM→AMC 0.89
  - CRO | 4 | 0100 | 0.30 | CXM 0.59 | AMC→CXM 0.76 | CXM→AMC→CXM 0.86
  - AMC | 2 | 0100 | 0.33 | CXM 0.61 | AMC→CXM 0.77 | CXM→AMC→CXM 0.87
  - CAZ | 3 | 0011 | 0.26 | FEP 0.28 | CAZ→CEC 0.40 | CAZ→AMX→FEP 0.45
  - CTT | 5 | 1101 | 0.19 | AMX 0.75 | SAM→AMX 1.0 | -
  - SAM | 1 | 1111 | 1.0 | * | * | * (single peak; steering cannot change it)
  - CPR | 3 | 0011 | 0.25 | ZOX 0.26 | CAZ→CEC 0.34 | CAZ→CEC→FEP 0.43
  - CPD | 2 | 1010 | 0.19 | CRO 0.26 | CTX→FEP 0.43 | SAM→CEC→CRO 0.50
  - TZP | 2 | 1000 | 0.20 | CTT 0.28 | CTT→CTT 0.28 | CTX→FEP→CTT 0.32
  - FEP | 4 | 0000 | 0.14 | FEP 0.14 | TZP→CEC 0.18 | CXM→AMC→CXM 0.20
  - Footnote (tool paraphrase): "-" means a shorter set already reached probability 1.
- Figure-only numbers: none were identified beyond the above. The Fig 3 caption uses N = 3 and r = 0 for illustration.

(d) Code and data:
- Statement: "An implementation of the model presented here, along with the code used to generate the results, is available from" https://github.com/Daniel-Nichol/EvolutionarySteering (doi: 10.5281/zenodo.27481).
- Zenodo 10.5281/zenodo.27481: Software, v1.0, 2015-08-11, licence "MIT License", file EvolutionarySteering-v1.0.zip (8.1 kB), linked to the GitHub tag v1.0.
- GitHub API: language "Python"; license key "mit", spdx_id "MIT"; default_branch "master"; created 2015-06-08; pushed 2015-09-14; archived false; 2 stars. Root files: LICENSE.md, README.md, commutativity_test.py, markovModel.py, results.py. 10 commits.
- Default branch head: b87a5cf11c94905d6695098e6b6be84b38fd3593, 2015-09-14T12:02:48Z, "Update README.md".
- Data: "The authors confirm that all data underlying the findings are fully available without restriction." / "Data are available from the study" "Rational Design of Antibiotic Treatment Plans" (doi: 10.1371/journal.pone.0122283), i.e. Mira et al. Table 4.
- Article licence: CC0 public domain (https://creativecommons.org/publicdomain/zero/1.0/).

Tag: BASELINE. Reason: an exact equilibrium-steering planner with MIT-licensed Python reference code on the shared Mira landscape.

To reproduce: equations are given (Eq 3, 4, 6, 7). Parameters are the tabulated Mira Table 4. The computation is exact (no stochasticity, no seeds). With r = 0 for the main results, the growth-rate values matter only through the ordering of fitness. A reimplementation should match Table 2 cell by cell. The reference code exists (MIT) but was not cloned or reviewed.

To compete: on their ground the objective is max P(least-fit peak, or not the most resistant genotype) after a sequence of <= 3 steering drugs, each run to equilibrium. Exhaustive search over 15^3 sequences is optimal for open-loop sequences. Several entries already reach 1.0 (AMP, CTT) or are fixed at 1.0 (SAM), so there is no room to improve on them. A closed-loop policy observing the genotype between drugs could beat open-loop values where the optimum is below 1. The paper does not evaluate closed-loop policies. This setting has no treatment-cost or occupancy dimension.

---

## 3. Maltas and Wood 2019, PLoS Biol 17(10): e3000515, "Pervasive and diverse collateral sensitivity profiles inform optimal strategies to limit antibiotic resistance"

URLs opened:
- https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6834293/fullTextXML (timed out)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC6834293/ (offsets 0, 100000 and 200000)

Setting:
- "we provide collateral sensitivity and resistance profiles for 60 strains evolved to 15 different antibiotics" and "we restrict our calculations to a representative subset of six drugs" (DAP, AMP, FOF, TGC, LZD, RIF per tool relay).
- State: resistance level per drug, "Resistance to each drug is characterized by 11 discrete levels ranging from −1 (least resistant) to 9 (most resistant)". Robustness was tested with 4, 6, 8 and 10 levels (S4 Fig). The paper does not state a state-space size; 11^6 follows if the state is the full vector, which is my arithmetic.
- Action: "The action a∈A≡{1,2,…,n_d} is the choice of drug at the current step".
- Transition: the state is shifted additively by "C̄ is one of the four collateral profiles (see Fig 1) measured following selection by that drug." Exposure "leads to an increase/decrease of 0, 1, or 2 resistance levels."
- Reward: "The instantaneous reward function R_a(s) is chosen to be the (negative of the) resistance to the currently applied drug".
- Discount: "The parameter γ (0≤γ<1) is a discount factor that determines the timescale for the optimization". Policies are shown for gamma = 0, 0.7, 0.99 and one intermediate value. Two tool passes disagree on that value (0.78 vs 0.9), and laboratory policies use 0.78 and 0.9 per the tool. Verify before use.
- Solver: "The MDP problem was solved using value iteration, a standard dynamic programming algorithm for MDP models." The horizon is infinite (discounted). Evaluations ran "for 100 time steps of each cycle". Fig 5B used "10^3 independent simulations" (rendered "103") / "1,000 independent realizations".

Exact quantitative claims:
- "All MDP policies perform better than random drug cycling for the first 10–20 time steps" (Fig 5B). The resistance trajectories are figure only.
- "The long-term policy (γ = 0.99, blue) is able to maintain low-level resistance indefinitely". The short-term policy (gamma = 0) "eventually gives rise to high-level (almost saturating) resistance." Figure only.
- Versus the best collateral-sensitivity cycles (Fig 5F; cycles LZD-RIF, AMP-RIF-LZD and AMP-RIF-TGC-LZD; "best" means the lowest mean resistance over the last 10 of 100 steps): "maintains resistance at a lower average value than for all of the collateral sensitivity cycles". The values are figure only.
- S10 Fig: "10/23 permutations (0.43) are expected to perform better" than the experimentally chosen four-drug cycle.
- S11 Fig (laboratory adaptation rates): MDP-optimised cycles have lower mean adaptation rate than one-, two- and four-drug cycles, with one-sided t-test p = 0.003, 0.004 and 0.002 (tool relay).
- No numeric mean resistance for MDP versus random or versus cycles appears in the text. All of it is figure only, with source data in S1 Data.

Code: no code availability statement, no repository and no licence. The text mentions "Hierarchical clustering was performed in Matlab". No MDP code is released.
Data: "All relevant data are within the paper and its Supporting Information files." S1 Data is "Figure source data and list of sequence variants." The data fall under the article licence.
Article licence: CC BY 4.0.

Tag: BASELINE. Reason: a closed-loop MDP (value iteration) drug-selection policy compared against random cycling and fixed collateral-sensitivity cycles, built on released collateral-profile data.

To reproduce: the MDP is fully specified in words (state, action, reward, gamma, transitions sampled from 4 measured profiles per drug). The collateral profiles are in S1 Data, which was not opened here. Rollouts are stochastic and no seeds are given. There are no numeric targets, so a reproduction can only be judged against figure curves (Fig 5B, 5F) or against digitised S1 Data, with a tolerance fixed in advance.

To compete: value iteration is exact on the discretised MDP, so a learned policy with full state observation cannot beat it in expected discounted reward. At best it can match. Room exists only if the setting changes (partial observation, treatment cost, population-level occupancy). The paper already compares closed-loop (MDP) against fixed schedules (random cycling, CS cycles).

---

## 4. Engelhardt 2020, JMLR 21(203):1-30, "Dynamic Control of Stochastic Evolution: A Deep Reinforcement Learning Approach to Adaptively Targeting Emergent Drug Resistance"

URLs opened:
- https://jmlr.org/papers/v21/19-546.html
- https://www.jmlr.org/papers/volume21/19-546/19-546.pdf (returned binary streams; the text could not be extracted)
- https://ar5iv.labs.arxiv.org/html/1903.11373 (arXiv 1903.11373, offsets 0 and 100000)

Caveat: the numbers below come from the arXiv/ar5iv version. They were not checked against the JMLR version of record, whose PDF text could not be read.

Setting: "CelluDose" uses DDPG (not DQN) with target networks, a replay buffer of 10^6 and mini-batches of 128 (Appendix B, tool relay). The environment is a stochastic logistic-growth SDE with demographic noise (Euler-Maruyama, dt 0.01) and "Up to four cell types with different dose responses were permitted to occur in each training scenario". Treatment is single-drug or two-drug (first-line and last-line). Actions are continuous doses in [0, I_max]. Episodes last up to 7 days with "dosing decision steps of 4 hours". The reward combines a terminal success reward, a failure penalty, potential-based shaping and a dose penalty. The training mutation rate is P_step,mut = 10^-6.

Exact quantitative claims (arXiv version, Section 4):
- "On a test set of 1000 episodes simulated randomly with training parameters" ... "a 100% success rate was obtained in both the single-drug and dual-drug cases".
- "100% success was recorded for testing of the single-drug policy for up to" [a mutation rate of 10^-1]. The dual-drug policy held 100% up to 10^-3 (tool relay).
- "The dual-drug policy exhibited degraded performance beyond a 1000-fold increase over the training value" (47% success at 10^-2, tool relay). Testing used "200 mutation-occurrence simulated episodes per value."
- "In 200 simulations across above-training mutation rate values only one simulation exhibited" [a brief last-line dose increase].
- Training: "Single-drug training converged after about 50,000 episodes or" (about 1M samples). "Dual-drug training converged after about 130,000 episodes, or" (about 2.6M samples).
- Fig 6: "The mean total dosage in an episode (purple) increases significantly with increases in the mutation rate". Figure only.
- Comparators: the paper reports no quantitative comparison against a fixed-dose, maximum-dose or other baseline policy. Constant uniform dosing is used only to set the network bias.

Code: no code availability statement and no repository were found (arXiv HTML, JMLR landing page). Reference [45] cites PyTorch.
Article licence: the JMLR landing page shows "© JMLR 2020". A CC BY licence line was not confirmed because the PDF text was unreadable.

Tag: RELATED. Reason: deep RL for adaptive dosing and switching in a within-host SDE. It does not do population-level cycling or stewardship, reports no comparator numbers and releases no code.

To reproduce: SDE equations are given (Eq 2, Appendix A) along with reward Eqs 5-10 and DDPG hyperparameters in Appendix B. The dose-response parameters per scenario were not extracted here. Simulation is stochastic and no seeds are reported. No code is available.

To compete: the only targets are success rates of 100% (at the training mutation rate) and 47% (dual-drug at 10^-2). With no comparator in the paper, a fair comparison would need the authors' scenario parameters and a tuned fixed-dose or rule-based baseline built from scratch. This is not shared ground with the cycling literature.

---

## 5. Kouyos, Abel zur Wiesch, Bonhoeffer 2011, PLoS Comput Biol 7(3): e1001094, "Informed switching strongly decreases the prevalence of antibiotic resistance in hospital wards"

URLs opened:
- https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3048378/fullTextXML (offsets 0 and 100000)

Setting: a stochastic (Gillespie Direct Algorithm) ward model. Patients are susceptible, colonized or infected, by strain (00, A0, 0B, AB) and treatment status. Table 2 lists 13 event classes. Strategies (Table 3) are Mixing, Cycling, negative frequency-dependent ISS, Mixing-like ISS, ISS_K (K = 4, 7, 14, 30, 60, 90) and ISS_Last. ISS is a closed-loop rule that switches on observed resistance frequencies from tests.

Exact quantitative claims:
- "We find that informed switching clearly outperforms both mixing and periodic cycling" (Fig 2).
- "the overall best results can be achieved for ISS_Last and for the ISS_K with K = 7 or 14"
- The effect persists "even if the frequency of the doubly resistant strain is as high as 5% among colonized and infected patients."
- Population size: there is "a slight increase in the magnitude when increasing the population from 20 to 50", but "as soon as the population size exceeds 100 the magnitude of the effect decreases strongly". The effect "becomes negligible at population sizes of 500 and beyond." In the Discussion: "the magnitude of the effect becomes negligibly small as soon as the population size is above 500–1000".
- Fig 2 caption: "Relative change in prevalence of resistance mutations and of inappropriately treated patients" / "compared to mixing for different snapshot-based alternative strategies." / "Points correspond to the mean over 10^4 simulations, error-bars correspond to the 95% confidence interval" / "of the mean, inferred through 1000 bootstrap samples." / "(black: 2% green: 10% blue: 20%)" incoming resistant prevalence.
- The relative reductions against mixing and cycling are FIGURE ONLY (Figs 2 and 3). No percentage reduction appears in the text I read.
- Table 1, "Default model parameters of the model." (tool transcription): pS 80%; pc 20%; pi 5%; pAB 0%; pA0 5%; p0B 5%; p00 = 1-pAB-p0B-pA0; tR 0.5/d; beta 0.05/d; a 2/d; c 1/5 per d; T 30x365 d; cA0 10%; c0B 10%; cAB 20%; rcl 2 days; rp 1/7 per d; pr 90 d (cycling period); N 20; l 1/7 per d; li 1/21+1/7 per d. Environmental extension: cE = 1/10, lE = 1/30 per d, betaE = beta*lE/cE. The Discussion gives fitness cost "s = 0.1" as an upper bound.

Code: no code or software availability statement in the text I read.
Data: simulation study; no data statement found.
Article licence: CC BY 4.0.

Tag: BASELINE. Reason: a closed-loop, test-informed switching rule (ISS_K, ISS_Last) that beats mixing and cycling in a stochastic ward model with fully tabulated parameters. It is the natural heuristic comparator for a learned stewardship policy.

To reproduce: parameters are tabulated (Table 1), events and rates are tabulated (Table 2) and strategies are defined (Table 3). The ODE for the environmental reservoir is an image in the XML. Simulation is stochastic (10^4 runs per point), no seeds are given and no code is released. Targets are figure-only relative changes against mixing, so digitising Figs 2 and 3 and fixing a tolerance in advance would be required.

To compete: on their ground (20-bed ward, 30-year horizon, prevalence of resistance and of inappropriate treatment, relative to mixing), a learned closed-loop policy would need to beat ISS_7 and ISS_Last, not only mixing and cycling. The paper already shows closed-loop informed switching beating fixed schedules, but only for small wards. A learned policy has room where ISS is a hand-set rule, not an optimised one.

---

## 6. Bergstrom, Lo, Lipsitch 2004, PNAS 101(36):13285-13290, "Ecological theory suggests that antimicrobial cycling will not reduce antimicrobial resistance in hospitals"

URLs opened:
- https://www.ebi.ac.uk/europepmc/webservices/rest/PMC516561/fullTextXML (HTTP 500)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC516561/

Setting: a deterministic compartmental hospital model with two drugs. It tracks susceptible, single-resistant and (in an extension) dual-resistant colonisation. Admission of colonised patients is set by m, m1 and m2. Drug use rates are tau1 and tau2, and alpha is compliance with the indicated drug. Cycling (periods of 365, 90 and 14 days) is compared with 50-50 mixing.

Exact quantitative claims:
- Abstract: "We find that cycling is unlikely to reduce either the evolution or the spread of antibiotic resistance."
- "is greater for cycling of any period than for 50-50 mixing" (total resistance).
- "we randomly selected 100 parameter sets to provide broad coverage of parameter space, as follows." "The β values were selected from a log uniform distribution on [0.001,1]," and costs of resistance "selected independently from a uniform distribution on [0, 0.5]". The total drug use rate is "a uniform distribution on [0,1]" and the supercolonization rate "a uniform distribution on [0,1]."
- "In all 100 parameter sets, we observed the qualitative pattern illustrated in Fig. 4:"
- "Across parameter sets, the magnitude of this increase ranged from negligible to an additional 30%" / "incidence of resistant colonization as a result of cycling."
- "For only 4 of these 100 parameter sets did cycling periods of 2 weeks or longer reduce the rate" [of dual-resistance emergence].
- Fig 2 parameters: "Strain frequencies over time, for a cycling program with a drug switch every 90 days and 80% compliance (α = 0.8)." / "Parameter values: β = 1, c = 0, γ = 0.03, m = 0.7," / "m1 = .05, m2 = .05, τ1 + τ2 = 0.5, μ = 0.1, σ = 0.25, and α = 0.8."
- Fig 6: "Parameters are as before, but with m1 = 0.19, m2 = 0.01, and m = 0.6."
- Prevalence trajectories (Figs 2-4, 6, 7) are FIGURE ONLY.

Parameter table: none. The values are inline in the figure captions (Fig 2, Fig 6). The equations are rendered as images in the PMC HTML.
Code: no statement. Data: none (theory paper).
Article licence: "Copyright © 2004, The National Academy of Sciences". This is a PMC free-access article with no CC licence stated.

Tag: BASELINE. Reason: it defines the mixing comparator, which is the strategy any cycling or learned policy must beat. Its default parameter set is fully given in captions.

To reproduce: the equations are in the paper (images) and the Appendix, and the default parameters are in the Fig 2 caption. The model is deterministic ODE, so no seeds are needed, except for the 100 random parameter sets, whose distributions are given but whose draws are not. Targets are qualitative or figure only, apart from "up to an additional 30%" and "4 of 100".

To compete: on their ground the measure is the fraction of patients carrying resistant bacteria under cycling versus 50-50 mixing at the Fig 2 parameters. A closed-loop policy is not considered in the paper. A learned policy must at least match mixing, which the paper shows dominates cycling of any period.

---

## 7. Yoon, Vander Velde, Marusyk, Scott 2018, Bull Math Biol 80(7):1776-1809, "Optimal Therapy Scheduling Based on a Pair of Collaterally Sensitive Drugs" (doi 10.1007/s11538-018-0434-2; bioRxiv 10.1101/196824)

URLs opened:
- https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22Optimal%20therapy%20scheduling%20based%20on%20a%20pair%20of%20collaterally%20sensitive%20drugs%22&format=json&resultType=core
- https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:29736596%20AND%20SRC:MED&format=json&resultType=core
- https://www.biorxiv.org/content/10.1101/196824v3.full (HTTP 403), https://www.biorxiv.org/content/10.1101/196824v4 (HTTP 403)
- https://www.ebi.ac.uk/europepmc/webservices/rest/PPR11657/fullTextXML (HTTP 500)
- https://link.springer.com/article/10.1007/s11538-018-0434-2 (redirect to login; subscription)
- https://storage.prod.researchhub.com/uploads/papers/2025/11/22/196824v4_rbho31W.full.pdf (third-party mirror; only the metadata was readable)

Setting (abstract only, tool paraphrase): an ODE model of a tumour with two subpopulations, each resistant to one drug and collaterally sensitive to the other. The optimal schedule has two stages: one drug first, then switching or combination with the drug ratio held at a critical value where the two drugs are equally effective. A stochastic individual-based model is used for extinction times. Fragment: "the optimal treatment strategy consists of two stages."

Exact quantitative claims: NOT EXTRACTED. The full text was not readable by any route tried (bioRxiv 403, Europe PMC preprint full text 500, publisher paywall, PDF mirror text not extractable). The abstract contains no numbers.

Code: none found. Data: none (theory). Licence: the journal version is subscription and not open access per Europe PMC ("isOpenAccess":"N"). Europe PMC lists the bioRxiv preprint licence as "cc by".

Tag: RELATED. Reason: an optimal-control schedule for two collaterally sensitive cancer drugs. Its objective is tumour size or extinction time, not antibiotic stewardship.

To reproduce: equations and parameters are not verified here; the full text needs to be read by another route.

To compete: not assessed, because the numbers were not read.

---

## 8. Lee and Blumberg, hosted report (6 May 2026), "Reinforcement Learning for Antibiotic Stewardship: Optimizing Prescribing Policies Under Antimicrobial Resistance Dynamics"

URL opened: https://019dad20-3915-9e7c-382c-36ba60262202.share.connect.posit.cloud/ (loaded)

Setting: the abx_amr_simulator environment, with single-antibiotic, two-antibiotic without cross-resistance (CR) and two-antibiotic with CR scenarios. Policies are hierarchical PPO (HRL PPO), HRL recurrent PPO, flat PPO and an "Expected Reward - Greedy" fixed prescribing rule. The metric is overall episode reward. "Each experiment trained 20 agent copies" with distinct seeds and 3 evaluation rollouts each, giving 60 evaluation runs. "The fixed prescribing rule was rolled across 60 seeds per scenario."

Exact quantitative claims:
- Section 4.2: for the single-antibiotic scenario the fixed rule "stabilizes AMR near an equilibrium of approximately 0.327."
- Table 3, "Overall reward (ensemble median across 60 evaluation runs) for HRL agents under Experiment Set 2 conditions". Columns are Single-abx | Two-abx (no CR) | Two-abx (CR):
  - "HRL PPO (perfect observability, baseline)": -209.4 | -95.5 | -126.4
  - "HRL PPO (delayed/noisy/biased AMR)": -215.2 (-2.8%) | -102.7 (-7.6%) | -138.9 (-9.9%)
  - "HRL recurrent PPO (delayed/noisy/biased AMR)": -206.2 (+1.5%) | -100.4 (-5.0%) | -126.8 (-0.3%)
- Table 4, "Overall reward (ensemble median across 60 evaluation runs) for 'Expected Reward - Greedy' fixed prescribing rule and HRL PPO". Experiment Set 3, same columns:
  - Fixed rule, baseline (Exp Set 1): -218.5 | -123.8 | -154.4
  - Fixed rule, accurate stratification: -269.8 (-23.5%) | -129.4 (-4.5%) | -175.7 (-13.8%)
  - Fixed rule, exaggerated stratification: -205.8 (+5.8%) | -40.5 (+67.3%) | -81.6 (+47.2%)
  - Fixed rule, compressed stratification: -270.8 (-24.0%) | -138.2 (-11.6%) | -185.7 (-20.2%)
  - HRL PPO, baseline (Exp Set 1): -209.4 | -95.5 | -126.3
  - HRL PPO, accurate: -179.3 (+14.4%) | +14.8 (+114.5%) | -32.9 (+74.0%)
  - HRL PPO, exaggerated: -174.8 (+16.5%) | +33.4 (+135.0%) | -19.5 (+84.6%)
  - HRL PPO, compressed: -184.4 (+11.9%) | -9.9 (+89.6%) | -38.0 (+70.0%)
- Internal inconsistency: the HRL PPO two-abx (CR) baseline is -126.4 in Table 3 and -126.3 in Table 4.
- Flat PPO: NO numbers are tabulated. It appears only in Fig 6 (image) and in qualitative text in Section 4.3. Table 1 (conditions) and Table 2 ("Experimental conditions for perceived vs. true patient heterogeneity in Experiment Set 3.") contain no results.
- Intervals: none tabulated. The text says boxplots show the median and IQR (figure only). No training-timestep count is stated.

Code: abx_amr_simulator v0.2.0, Zenodo https://doi.org/10.5281/ZENODO.18969700 (opened via https://zenodo.org/doi/10.5281/zenodo.18969700). Licence "BSD 3-Clause "New" or "Revised" License". GitHub source https://github.com/jl56923/abx_amr_simulator (not opened). Software dated 2026-03-20.
Report licence: no licence statement on the page.

Tag: BASELINE. Reason: HRL PPO and a greedy fixed rule in a published, BSD-licensed stewardship simulator, with tabulated medians over 60 evaluation runs.

To reproduce: the simulator is released (BSD-3). The tables give the median of 20 seeds x 3 rollouts, without intervals. The PPO hyperparameters and training budget were not found on the page. The training seeds are stated to be distinct but are not listed.

To compete: a fair comparison would run on abx_amr_simulator v0.2.0 with the authors' scenarios and reward, and compare against HRL PPO and the Expected Reward - Greedy rule at the same number of seeds and rollouts. The paper already compares a learned closed-loop policy (HRL PPO) against a fixed rule. In the baseline condition HRL PPO beats the greedy rule by about 9 to 29 reward units per scenario, which is my subtraction from the table values above.

---

## 9. Lee and Liu, arXiv 2611.38426 (v1, 28 Nov 2026, q-bio.QM)

URLs opened:
- https://arxiv.org/abs/2611.38426 (the export.arxiv.org API returned 429, then timed out)
- https://arxiv.org/html/2611.38426v1
- https://api.github.com/repos/dukee1213/amr

Setting: a virtual 200-bed (200-slot) hospital ward over 30 days. A PPO prescriber chooses among 3 antibiotics that differ in kill rate, cost and residual activity against resistance. The comparator is random prescribing. Table 1 footnote: "(N=200,L=50)".

Verification of the requested numbers (verbatim, confirmed):
- Abstract: "the PPO policy had a lower mean terminal ward-averaged resistant fraction than random prescribing (48.24% versus 62.63%)".
- Section 3 (Results): "The trained agent holds the ward's terminal resistant fraction at about 48.24%" / "a reduction of 14.39 percentage points relative to the 62.63% of the random baseline".
- Section 3: "Across the 50 evaluation episodes, the terminal resistant fraction was 48.24±5.27%" / "(95% CI [46.74,49.73]) for PPO and 62.63±6.29%" / "([60.84,64.41]) for the random baseline, a standardized difference of d=−2.48". "A two-sample t-test confirms that the difference in the resistant fraction is statistically significant (p<0.001)."
- Table 1, "Global stewardship outcomes." Footnote: "Average of 50 independent evaluation episodes under the fixed trained policy (N=200,L=50)." and "P-values are from two-sample t-tests."
  - Random: Mean Reward -152.83 | Resist. 62.63% | Cure 32.85% | Drug 0/1/2 33.20/33.31/33.50%
  - PPO (Ours): Mean Reward -79.22 | Resist. 48.24%*** | Cure 48.18%*** | Drug 0/1/2 40.06/3.33/56.61%
- Evaluation: 50 episodes per policy from one trained policy. "The reported uncertainty reflects variation across evaluation episodes for the fixed trained policy, and it does not quantify variability across independent training runs." "We did not fix a global random seed during training, so the training runs are not exactly reproducible." The main policy was "fine-tuned from an earlier baseline checkpoint for four million steps."

Code: "The simulation code and the trained model checkpoints are available at https://github.com/dukee1213/amr.git". GitHub API: language Python, license null (no licence file detected), default branch main, created 2026-10-24, pushed 2026-11-09. Code licence: none stated, so no reuse rights are granted by default.
Article licence: CC BY 4.0.

Tag: BASELINE. Reason: a PPO stewardship policy with released code and checkpoints. Its only comparator is random prescribing.

To reproduce: code and checkpoints exist but carry no licence. Training is not seeded and is a single run, so the training-run variance is unknown. Re-evaluating the released checkpoint over 50 episodes against the 95% CIs above would be the reproduction test.

To compete: random is a weak comparator. A fair comparison on their ward needs tuned heuristics (fixed best drug, greedy, mixing, cycling) and several PPO training seeds. Their 48.24% is from one training run, so a learned policy has clear room against the baseline set that is reported, but not necessarily against a strong heuristic.

---

## Cross-paper notes

- Mira EPM and Nichol r = 0 use the same move rule. Mira CPM is Nichol r = 1. Mira applies one substitution per drug (product of M), while Nichol runs each drug to equilibrium (product of P*). Numbers from one cannot be compared with numbers from the other.
- The only papers with exact, tabulated, deterministic reproduction targets are Mira (Tables 6, 7, 12) and Nichol (Tables 1-3). Both are open-loop and exhaustively optimal at their sequence lengths. Maltas, Kouyos and Bergstrom targets are figure only. Lee and Blumberg and Lee and Liu report learned-policy numbers in tables, with code under BSD-3 and with no licence respectively.
