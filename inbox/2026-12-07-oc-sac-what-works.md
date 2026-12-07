# OC-SAC: what works, targeted 2023-2026 pass (abstraction entropy, temperature rules, SAC degradation, class-level exploration, constrained RL)

Gathered 2026-12-07 in five parallel passes for the dedicated OC-SAC session; access date 2026-12-07 for every entry.
Not repeated: anything in inbox/2026-12-06-oc-sac-strategies-2025-2026.md. Nothing here is imported by code or cited in
a draft until the owner promotes it. Nothing was downloaded, cloned or run. Quotes are short extracts of what was
opened; read depth stated per entry. Numbers are "reported by" the source. Papers are named by title and identifier.
The passes' full notes, with every query and gap, are in the session's scratch folder (lit2-a to lit2-e).

## Verdict

- **PRE-EMPTS: none found** in any of the five questions. No opened source compares entropy over a grouping or
  abstraction of actions against entropy over raw actions at a tuned temperature, in any setting, or regularises a
  prescribing policy by class-level entropy, or does either under a cost constraint.
- **The open item WZ88blgtwX is probably identified:** "Maximum Next-State Entropy for Efficient Reinforcement
  Learning" (MNSE), IEEE RA-L 10(7):6896-6903, 2025, https://doi.org/10.1109/lra.2025.3572822 (abstract via OpenAlex;
  found among MinRed's citers): "maximizes next-state entropy through an action mapping layer following the inner
  policy"; "experiments on various continuous control tasks". Continuous control, no treatment setting, tuning of the
  baseline's temperature not seen. Tag: RELATED (closest neighbour). Match with the OpenReview snippet is likely but not
  confirmed; the full text is closed access and still needs a reading before any novelty sentence.
- **The project's learned-temperature rule has a published source:** "Decoupling regularization from the action space"
  (arXiv 2406.05953, listed at ICLR 2024 by a search result; full text read): "the effective temperature is
  tau/log|A(s)|"; a dynamic form requires H(pi(.|s)) >= alpha H(uniform) + (1 - alpha) H(min-entropy policy), "We chose
  alpha≈0.77". This is CLAUDE.md's H_floor + c (H_max - H_floor) with c = 0.77, scaled by the number of actions but not by
  redundancy. Tag: TECHNIQUE (and the citation the protocol should carry). Code github.com/SobhanMP/decoupled-soft-RL.

## (a) When does entropy over an abstraction beat action entropy?

- No opened paper measures such a gain against a plain-entropy baseline whose temperature was tuned; in the two read in
  full the baseline used a fixed coefficient.
- https://arxiv.org/abs/2509.03493 (AEnt; ICLR 2026 per the arXiv comment; about 100k of 120k characters): a clamped
  entropy over a re-normalised top-probability token subset; the full-space baseline uses "a fixed entropy coefficient of
  0.002", the gain appears after GRPO's entropy collapse ("after around 175 steps"), no seeds or intervals. RELATED.
- https://arxiv.org/abs/2501.14543 (CEE, full text, already filed as BASELINE): fixed entropy coefficients, no tuned
  baseline, gains "around 300k steps" on MiniGrid, five seeds, several ties. Fact added: no redundancy ratio reported.
- Abstract or listing only, RELATED: DCT action embeddings (2306.15913), macro-action abstractions (2410.15184, ICLR
  2025), and applied hybrid, hierarchical or parameterised SAC papers (listed in lit2-a).

## (b) Temperature and target-entropy rules

- https://arxiv.org/abs/2611.05666 (full text; filed before for its critic result): discrete target entropy
  0.89 sigma_t log|A| with sigma_t annealed linearly from 1 to 0.1 over training (Remark D.3), log alpha learned from
  0.2, temperature learning rate searched in [5e-5, 3e-3]; discrete results on Gymnax and MinAtar. TECHNIQUE (an annealed
  target is outside CLAUDE.md's candidate set: owner decision).
- DSAC-E (arXiv 2511.11592, full text): temperature loss L = -alpha(-log pi + Q_e - H_budget), H_budget = rho H_0/(1 -
  gamma), H_0 = -dim(A); MuJoCo only. AES (arXiv 2601.19624, about 100k of 240k characters): lambda_t =
  clip(sqrt(C1/C2) sqrt(A_t/t)), A_t a running drift proxy from the critics' TD errors; no discrete result in what was
  read; code github.com/WtxwNs/AES. Both TECHNIQUE, both change the temperature protocol (owner decision).
- RELATED: QED, state-dependent temperature from critic disagreement (2605.21214, abstract); SAC-BBF, discrete SAC with
  alpha 0 and an actor bonus annealed 0.01 -> 0 (2407.11044, full text).
- Gap: no 2024-2026 work sets the target entropy relative to an action abstraction or says how it should scale with
  redundant actions.

## (c) Why SAC-family agents degrade with training under transition noise, and fixes

- No opened source shows discrete SAC degrading with longer training under transition noise while DQN-type agents do
  well; every degradation result opened is continuous or does not say whether transitions are stochastic.
- "When Maximum Entropy Misleads Policy Optimization" (arXiv 2506.05615, ICML 2025, about 100k of 106k characters):
  the failure "is the end result at the convergence of MaxEnt algorithms", not exploration; soft Q includes later
  entropy bonuses, so at critical states an action toward a high-entropy next state can outscore the return-greedy one.
  Fix SAC-AdaEnt: learn Q_soft and Q_plain and use Q_plain in the actor update when their landscapes disagree (cosine
  similarity below a threshold). Continuous, deterministic toy. TECHNIQUE (owner decision: it moves the actor off the
  max-entropy objective). Bears on stage 1's actor-critic gap, and the project's decoupled critic (critic_entropy 0)
  is the cheap version of its Q_plain.
- "Dissecting Discrete SAC" (2509.09838; main text): "all objectives, including DSAC, suffer from a sharp drop in policy
  entropy and degraded performance"; more actor gradient steps per iteration alleviate it for their KL-regularised
  objectives but not for DSAC. Discrete; stochasticity not stated. Appendix E.11 still unread.
- Plasticity in stochastic environments (2610.42100, abstract and HTML): "TD instability rather than gradual
  plasticity loss becomes the dominant failure mode"; SAC's Q-values "diverge dramatically under high observation noise";
  resets every 200k steps (longer than this project's whole budget). Continuous. TECHNIQUE (with its scale caveat).
- "Overestimation, Overfitting, and Plasticity in Actor-Critic: the Bitter Lesson" (2403.00514, ICML 2024): "Periodical
  network resetting is the most robust intervention"; general network regularisers beat most RL-specific fixes; clipped
  double Q hurts on MetaWorld. Continuous. TECHNIQUE; consistent with stage 2 (single critic-component switches did not
  help).
- CHAIN (2409.04792, NeurIPS 2024, abstract): "output predictions can churn", including "greedy action deviation";
  plug-in churn reduction. TECHNIQUE; the closest match to "the actor lags its own critic's greedy choice".

## (d) Exploration over classes of near-equivalent actions

- In every grouped-bandit paper opened, the gain comes from pooling information across a group (tying values) against a
  learner that ignores groups: Thompson sampling with clustered arms (2109.01656, IJCAI 2021, full text: two-level
  sampling, regret O(sqrt((A* + K(1 + gamma)) T log T)); "worse then TS" when the clustering is bad); bandits with groups
  of similar arms (NeurIPS 2021: regret "q times smaller", q the smallest group); mixed-effect Thompson sampling
  (AISTATS 2023). TECHNIQUE or RELATED.
- Inference across the papers (the pass's, not any paper's claim): a class-level exploration advantage should be largest
  when values are not already tied (this project's no-c condition) and the literature gives no expectation of a gain on
  top of value tying (the c-given condition, where tied embeddings already pool within class).
- Symbolic priors on action-sequence equivalences (2110.10632, abstract): an exploration strategy "calibrated to
  minimize collisions", replacing epsilon-greedy in DQN, with no value tying. RELATED; the closest RL example of
  randomising over classes.
- Gap: no result below a few thousand samples.

## (e) Constrained MDPs and entropy

- State-augmented constrained RL (2102.11941, NeurIPS 2021, abstract): "neither regularized nor classical primal-dual
  methods yield optimal policies"; augmenting the state with the multipliers "provably samples actions from the optimal
  policy". TECHNIQUE: an entropy-regularised Lagrangian agent at a fixed temperature does not by itself recover the
  randomised constrained optimum, for either entropy space.
- Entropy-regularised primal-dual (2306.11700, NeurIPS 2023, abstract): entropy buys last-iterate convergence "to a
  regularized saddle point"; plain primal-dual suffers "oscillation of policy iterates ... violation of constraints".
  Also 2408.11513 (TMLR) and 2610.39524. TECHNIQUE.
- Primal-dual instability in slowly non-stationary constrained MDPs (2610.23788, listing only): a resonance-driven
  instability suppressed by a PID term; the closest analysis for a kernel that shifts with the agent's own policy.
  RELATED, worth a full read.
- How much a constrained optimum randomises (listing text only): 2609.07563 ("at most K+1 deterministic ... components"),
  2403.16855, 2511.19849; 2311.05511 (deterministic once cumulative cost is in the state). The classical bound (number of
  randomised states at most the number of constraints) was not opened.
- SAC-Lagrangian reference (OmniSafe benchmark page): continuous only, mean costs near or above the limit of 25 with wide
  spread (reported); no discrete tuned configuration found. BASELINE (continuous).
- RELATED: CORD role entropy under constraints (2501.02221); offline safe RL for treatment (2505.16242).

## Not reached

MNSE full text; Appendix E of 2509.09838; three OpenReview PDFs behind a browser check (listed in lit2-a); SAC-AdaEnt's
threshold and code; OmniSafe's SAC-Lag multiplier settings; the classical constrained-MDP randomisation theorem; direct
browsing of OpenReview, PMLR and NeurIPS proceedings for discrete constrained max-entropy work.
