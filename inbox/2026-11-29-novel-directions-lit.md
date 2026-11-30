# Sources for the novel-directions memo (pending/2026-11-29-novel-directions.md)

Access date for every entry: 2026-11-29. Works are cited by title, venue and URL only. Pages were opened through a
fetch tool that returns a model-written extraction; quotes are as returned and short. PDFs could not be rendered on
this machine, so for the entries marked "search-summary only" only the search engine's summary was read; check them
against the original before promotion. Nothing was downloaded for use, cloned or run. No file under runs/ was opened.
Numbers are "reported by" the cited authors, never results of this project. Nothing here is imported or cited until the
owner promotes it.

Not refiled: everything in inbox/2026-11-16 to 2026-11-29 and references/ (DCMDP, the UAI 2024 gradually-shifting
model, MinRed, ORPO, QDagger, TD3+BC, RLPD, JSRL, the stewardship PPO preprint, the PLoS Biology 2019 collateral-sensitivity MDP, the PNAS 2024 drug-cycling DQN, the
rebounding, recovering and memory bandits, the information-relaxation entries, the filed open-loop/CE papers, and the
rest).

## PRE-EMPTS

None. No opened source gives a frequency-domain or second-variation criterion for cycling against mixing under a
delayed, exponentially weighted use-to-selection coupling, and none prices policy entropy as noise injected into the
agent's own kernel.

## Idea 1: a closed-form cycling-versus-mixing criterion (the self-coupling spectrum)

### Optimal periodic control of a drug delivery system (IFAC Proceedings Volumes 37(9):989-994, DYCOPS 2004)
- URL: https://experts.umn.edu/en/publications/optimal-periodic-control-of-a-drug-delivery-system-2/ (abstract page opened;
  the PDF https://skoge.folk.ntnu.no/prost/proceedings/dycops04/pdffiles/papers/67.pdf was fetched but not readable)
- Exact claim: "Administration of certain drugs at a steady rate results in a deterioration of the drug effect"; a
  "simple pharmacokinetic-pharmacodynamic model of a system exhibiting tolerance is considered"; the parameter regions
  where periodic infusion beats steady infusion are "characterized using the so-called π test."
- Tag: RELATED. The closest use of the π test on a self-induced (tolerance) coupling. One drug, one tolerance state; no
  occupancy filter, no cross-resistance, no learned agent and no entropy question.

### Optimal Periodic Control: The π Test Revisited (IEEE Transactions on Automatic Control, 1980)
- URL: https://deepblue.lib.umich.edu/items/f486e0f9-cb8f-4b43-a930-71b0b6913cd0 (HTTP 403; search-summary only)
- Exact claim (search summary): second-order conditions for steady-state and dynamic optimality in periodic control;
  the π test checks whether small periodic variations around the optimal steady state improve on it ("local
  properness").
- Tag: RELATED. The tool idea 1 applies. It is local: failing the test does not exclude large-amplitude cycles.

### Dissipativity in economic model predictive control: beyond steady-state optimality (arXiv 1911.09908, 2019, survey chapter)
- URL: https://arxiv.org/abs/1911.09908 (abstract opened)
- Exact claim: it "provides a concise survey on different dissipativity conditions" and "discusses their decisive role".
- Tag: RELATED. Strict dissipativity is the standard global certificate that steady-state operation is optimal; a
  quadratic storage function for the occupancy-coupled model would turn idea 1's local test into a global one.

### Periodic optimal control, dissipativity and MPC (IEEE TAC 2017; Bayreuth preprint)
- URL: https://epub.uni-bayreuth.de/2024/1/Zanon_Gruene_Diehl_periodic_2015.pdf (fetched, not readable; search-summary only)
- Exact claim (search summary): introduces P-periodic dissipativity, from which optimal P-periodic operation follows,
  with the steady state as a special case.
- Tag: RELATED.

### Antibiotic Cycling and Antibiotic Mixing: Which One Best Mitigates Antibiotic Resistance? (Molecular Biology and Evolution 34(4):802-817, 2017)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC5400377 (first 100 000 of 108 295 characters read)
- Exact claims: "prior support for the theoretical optimality of mixing was misplaced"; "neither cycling or mixing is a
  priori better than the other". Optimal controls are computed numerically (HJB, dynamic programming); no frequency-domain
  or second-variation criterion appears in the part read; no memory term is modelled; cycling cadence has a "sweet spot"
  in an individual-based model.
- Tag: RELATED. It states the open question idea 1 would answer for this model class, and shows the field has no
  closed-form criterion.

### Antibiotic cycling versus mixing: the difficulty of using mathematical models to definitively quantify their relative merits (Mathematical Biosciences and Engineering 7(4):923-933, 2010)
- URLs: https://doaj.org/article/9ef16cfd7cdf4f37af2722d7d278b996 and https://core.ac.uk/download/12827477.pdf (search-summary only);
  companion https://www.aimspress.com/aimspress-data/mbe/2010/4/PDF/1551-0018_2010_4_905.pdf (fetched; only figure labels
  readable: "optimal mixing", "optimal periodic cycling", "adaptive therapy" against period)
- Exact claim (search summary): the performance distributions of mixing and periodic cycling overlap; random per-patient
  allocation is optimal only in "numerically rare, non-generic" cases.
- Tag: RELATED.

### Ecological theory suggests that antimicrobial cycling will not reduce antimicrobial resistance in hospitals (PNAS 101(36):13285-13290, 2004)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC516561 (search-summary only; the record page was listed, not opened)
- Exact claim (search summary): "mixing imposes greater heterogeneity than does cycling", so cycling is unlikely to
  reduce resistance.
- Tag: RELATED. The classical "mixing wins" result idea 1 must reproduce as a special case (no delay, fast memory).

## Idea 2: policy entropy as self-injected process noise

### Accuracy of Discretely Sampled Stochastic Policies in Continuous-time Reinforcement Learning (arXiv 2503.09981, v2 Oct 2025)
- URL: https://arxiv.org/abs/2503.09981 (abstract opened)
- Exact claims: sampling actions from a stochastic policy at discrete times makes "the controlled state process
  converge weakly to the dynamics with coefficients aggregated according to the stochastic policy"; "optimal first-order
  convergence rate for sufficiently regular coefficients"; "1/2-order" rates otherwise.
- Tag: RELATED. The nearest analysis of the gap between executing sampled actions and the relaxed (mixed) control. It
  gives rates in the time mesh, not a cost spectrum through a delayed memory kernel, and does not price entropy.

### Entropy Regularization Improves Policy Robustness in Continuous-Time Reinforcement Learning (arXiv 2607.03168, Jul 2026)
- URL: https://arxiv.org/abs/2607.03168 (abstract opened)
- Exact claims: "the first robustness guarantees for entropy-regularized continuous-time Markov decision processes";
  the robust sets "expand monotonically with the regularization strength"; guarantees "invariant to action frequency".
- Tag: RELATED. The benefit side of entropy; the abstract states no cost of the policy's own randomness entering the
  dynamics.

### Randomized and Past-Dependent Policies for Markov Decision Processes with Multiple Constraints (Operations Research 37(3):474-477, 1989)
- URL: https://econpapers.repec.org/RePEc:inm:oropre:v:37:y:1989:i:3:p:474-477 (search-summary only)
- Exact claim (search summary): randomisation is never needed in more than K states; for one constraint "a round-robin
  type policy is optimal", and the same is conjectured for "a steering policy that depends on the entire past history".
- Tag: RELATED. Deterministic history-dependent policies that reproduce a randomised policy's frequencies are classical.

### Time-Sharing Policies for Controlled Markov Chains (Operations Research 41(6):1116-1124, 1993)
- URL: https://econpapers.repec.org/RePEc:inm:oropre:v:41:y:1993:i:6:p:1116-1124 (search-summary only)
- Exact claim (search summary): alternate between several stationary deterministic policies, switching on reaching a
  predetermined state.
- Tag: RELATED.

## Idea 4: noise-shaped (sigma-delta) execution of a soft policy

### Balanced Sequences and Optimal Routing (Journal of the ACM 47(4):752-775, 2000)
- URL: https://core.ac.uk/download/50488142.pdf (search-summary only); preprint hal-00005853
- Exact claim (search summary): "the optimal deterministic routing in stochastic event graphs is such a sequence"
  (a balanced sequence), under multimodularity.
- Tag: BASELINE. A balanced (minimal-discrepancy) deterministic sequence realising the best stationary class mixture is
  the cheap heuristic a reviewer can set against any entropy-regularised agent in this kernel. Construction template, no
  code.

### Pink Noise Is All You Need: Colored Noise Exploration in Deep Reinforcement Learning (ICLR 2023, spotlight)
- URLs: https://iclr.cc/virtual/2023/poster/11515 (search-summary only; the OpenReview page served a bot check)
- Exact claim (search summary): pink action noise "significantly outperforms white noise, OU noise" across continuous
  control environments for MPO and SAC.
- Tag: RELATED. Shaping the spectrum of action noise is established for exploration; shaping it to the kernel's cost
  spectrum at execution is not found.

A search for RL use of sigma-delta modulation, error diffusion or herding to execute a stochastic policy returned no
such work (query and results in the memo's idea 4).

## Idea 3: a lagged-intervention probe of coupling awareness

### When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment (NeurIPS 2023, oral; arXiv 2307.03864)
- URL: https://arxiv.org/abs/2307.03864 (abstract opened)
- Exact claims: it introduces "formal definitions of memory length and credit assignment length"; Transformers "can
  enhance the memory capability" but "do not improve long-term credit assignment".
- Tag: RELATED. The closest evaluation method: separate what an agent remembers from what it credits. Idea 3 asks the
  narrower question of whether the policy responds to its own committed, not-yet-visible occupancy.

## Idea 5: class entropy as robustness to mechanism-level shifts

### Your Policy Regularizer is Secretly an Adversary (TMLR 2022; arXiv 2203.12592)
- URL: https://arxiv.org/abs/2203.12592 (abstract opened)
- Exact claim: "robustness arises from hedging against worst-case perturbations of the reward function"; convex duality
  characterises the robust set under KL and alpha-divergence regularisation.
- Tag: RELATED. The general duality idea 5 specialises to the pushforward entropy.

### Maximum Entropy RL (Provably) Solves Some Robust RL Problems (ICLR 2022; arXiv 2103.06257)
- URL: https://arxiv.org/abs/2103.06257 (abstract opened)
- Exact claim: "maximum entropy (MaxEnt) RL maximizes a lower bound on a robust RL objective", robust to "some
  disturbances in the dynamics and the reward function".
- Tag: RELATED.

## Checked and found existing (memo section "Did not survive")

### Online Convex Optimization with Unbounded Memory (NeurIPS 2023; arXiv 2210.09903)
- URL: https://arxiv.org/abs/2210.09903 (abstract opened)
- Exact claim: losses may depend on "the entire history of decisions"; a "p-effective memory capacity" that "quantifies
  the maximum influence of past decisions on present losses"; O(sqrt(H_p T)) policy regret with a "matching (worst-case)
  lower bound".
- Tag: RELATED. Regret bounds with self-coupled memory exist in this form; a regret lower bound for the occupancy kernel
  would be incremental.

### Blending MPC & Value Function Approximation for Efficient Reinforcement Learning (ICLR 2021; arXiv 2012.05909)
- URL: https://arxiv.org/abs/2012.05909 (search-summary of the arXiv page)
- Exact claim (search summary): MPC is treated as a sequence of local Q-function estimates blended with learned value
  estimates through a lambda parameter, with an analysis of model error against value error.
- Tag: BASELINE. Value expansion through a known model with a learned terminal critic exists; with the mean-field model
  as the model, it is the structured comparator a reviewer will name for "use the known coupling".

## Seen in search only, not opened, no tag
- https://www.alphaxiv.org/abs/2306.16803 (counterfactual contribution analysis for long-term credit assignment).
- https://arxiv.org/abs/1803.03201 and https://arxiv.org/abs/1911.06425 (periodic presence of antimicrobial and
  resistance evolution; half-period against extinction time).
- https://pmc.ncbi.nlm.nih.gov/articles/PMC4072793/ (cycling empirical antibiotic therapy in hospitals: meta-analysis
  and models; redirect not followed).
- A 2016 Fourier analysis of periodic resistance trends, listed in a search summary without a URL I could open.

## Null queries
- Web: optimal periodic control or π test applied to antibiotic cycling: none found; the only π-test drug application is
  the tolerance paper above.
- Web: an optimal rotation period tied to the delay between use and resistance: none found.
- Web, extended: deterministic execution of a stochastic RL policy by sigma-delta, error diffusion or herding: none found.
- Web, extended: entropy-regularised policy randomness analysed as process noise with a cost: none found (results were
  robustness and optimisation-landscape papers).
- Web, extended: a counterfactual-state test of whether an RL agent uses delayed consequences of its own past actions:
  no standardised test found.
