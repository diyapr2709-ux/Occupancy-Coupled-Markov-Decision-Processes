# Claim S: RL and control novelty scan

Access date for every source below: 2026-11-29.

Claim under scan (Claim S): in an MDP whose transition depends on a delayed,
exponentially filtered occupancy of the agent's own past actions (memory lam) acting on
saturating per-mechanism states r' = r + kappa pi (1 - r) - delta r, executing a
stationary stochastic policy by sampling one action per period, rather than applying its
mean as a mixed action, shifts the long-run cost by
-sum_m q_m kappa Cov(pi_m, r_m) / (delta + kappa q_m); the shift is non-positive at every
order by Harris/FKG when kappa + delta <= 1; it is exactly zero at lam = 0, independent of
delay, and depends only on class masses; to second order it is a Jensen correction times
lam(1 - a)/(1 - a lam). Implication: policy entropy acts on the dynamics, not only on
exploration.

No source below was tagged PRE-EMPTS. No source was tagged BASELINE or DATA.

## Performative RL and performative prediction

- https://arxiv.org/abs/2207.00046 (Mandal, Triantafyllou, Radanovic, Performative
  Reinforcement Learning). Claim: the deployed policy changes the reward and transition
  dynamics; repeated retraining of a regularised objective converges to a performatively
  stable policy. Tag: RELATED. Reason: the environment responds to the policy itself, which
  is the mean-action regime; there is no sampled-versus-mean comparison.
- https://arxiv.org/html/2402.09838v2 (Rank, Triantafyllou, Mandal, Radanovic, Performative
  RL in Gradually Shifting Environments, UAI 2024). Claim: P_t = P(pi_t, P_{t-1}, r_{t-1}),
  and the response is defined through the occupancy measure d. Tag: RELATED. Reason: this
  has stateful memory, but the response is to the policy's occupancy measure, not to the
  sampled actions, so the Claim S covariance is zero by construction.
- https://arxiv.org/abs/2609.06467 and https://arxiv.org/html/2609.06467 (Mandal, Local and
  Global Stability in Performative RL, 2026). Claim: when a policy mixture is drawn per
  episode, "the environment then responds to the realised pi"; a 50/50 mixture can be
  locally stable but globally unstable. Tag: RELATED. Reason: the environment map is
  instantaneous with no memory (stateful settings are listed as future work), and the
  paper does not compare the mixture with its mean policy.
- https://arxiv.org/abs/2602.24207 and https://arxiv.org/html/2602.24207 (Farina,
  Perdomo, The Stability of Online Algorithms in Performative Prediction, 2026). Claim:
  no-regret learning gives mixed performative stability with no assumption on the
  response; the population responds "to the specific prediction ... not the mixture";
  Section 5 allows D_t to depend on the whole history of deployed models. Tag: RELATED.
  Reason: this is the closest performative work. It has a realised-sample response and
  history dependence, but it does not compare sampling with deploying the mean and gives
  no covariance term or sign.
- https://arxiv.org/abs/2609.14065 (Farina, Perdomo, Stabilizing Performative Feedback
  Loops with Minimal Model Deployments, 2026). Claim: randomised performatively stable
  predictors can be found with near-minimal deployments, and can be derandomised under
  well-conditioned loss and weak performative effects. Tag: RELATED. Reason: this is
  derandomisation for stability, not a cost gap from the dynamics.
- https://arxiv.org/abs/2512.20576 (Basu, Das, Driss, Mukherjee, Performative Policy
  Gradient). Claim: performative policy gradient theorem; with softmax policies, with or
  without entropy regularisation, it converges to performatively optimal policies. Tag:
  RELATED. Reason: the environment depends on the policy, and entropy is not analysed as
  acting through realised actions.
- https://arxiv.org/abs/2204.08281 (Ray, Ratliff, Drusvyatskiy, Fazel, Decision-Dependent
  Risk Minimization in Geometrically Decaying Dynamic Environments, AAAI 2022). Claim: the
  data distribution evolves under geometric decay driven by the deployed decision; a fixed
  decision is held per epoch. Tag: RELATED. Reason: this has exponential-filter memory of
  decisions, but no randomised execution or comparison with the mean is treated in the
  abstract.
- https://arxiv.org/abs/2011.03885 (Brown, Hod, Kalemaj, Performative Prediction in a
  Stateful World). Claim: the population responds to the classifier and to its own current
  state; convergence conditions are given for retraining. Tag: RELATED. Reason: stateful,
  with a single deterministic deployment.
- https://arxiv.org/abs/2112.07042 (Izzo, Ying, Zou, How to Learn when Data Gradually
  Reacts to Your Model, AISTATS 2022). Claim: Stateful PerfGD for populations that adjust
  gradually. Tag: RELATED. Reason: gradual response, no randomisation comparison.

## Sampled execution versus mean or relaxed control (RL and control)

- https://arxiv.org/abs/2405.02235 and https://arxiv.org/html/2405.02235v2 (Montenegro,
  Mussi, Metelli, Papini, Learning Optimal Deterministic Policies with Stochastic Policy
  Gradients, ICML 2024). Claim: Theorem 5.2 bounds |J_D(theta) - J_A(theta)| <= L
  sqrt(d_A) sigma_A, where J_A is the action-noise stochastic policy and J_D is its
  deterministic mean; a lower bound of 0.28 L sqrt(d_A) sigma_A holds on an instance; the
  bound is first order and unsigned. Tag: RELATED. Reason: this is the closest RL work. It
  already establishes that executing a stochastic policy rather than its mean changes the
  return in general MDPs, at first order and with no sign. The Claim S novelty that
  survives is the exact covariance form, the vanishing first-order term and the signed
  second-order term for this class, and the memory factor.
- https://arxiv.org/abs/2503.09981 (Jia, Ouyang, Zhang, Accuracy of Discretely Sampled
  Stochastic Policies in Continuous-time RL, 2025). Claim: actions sampled on a grid and
  held piecewise constant give a state process that converges weakly to the dynamics with
  policy-aggregated coefficients, at an optimal first-order rate in the mesh. Tag:
  RELATED. Reason: this quantifies the gap between sampled and aggregated (mean) execution
  as a vanishing rate, with no closed form, no sign and no action-memory structure.
- https://arxiv.org/abs/2504.21793 (Carmona, Lauriere, Reconciling Discrete-Time Mixed
  Policies and Continuous-Time Relaxed Controls in RL and Stochastic Control, 2025).
  Claim: mixed strategies implemented by per-step sampling converge strongly to the
  relaxed control as the mesh goes to zero when only the drift is controlled. Tag:
  RELATED. Reason: this is a qualitative convergence result in the vanishing-mesh limit,
  with no discrepancy formula and no memory.
- https://arxiv.org/abs/2409.17200 (Bender, Thuan, A random measure approach to RL in
  continuous time). Claim: a grid-sampling limit SDE driven by white-noise random measures
  can stand in for the exploratory and sample SDEs. Tag: RELATED. Reason: it constructs
  the sampled-execution limit and gives no cost-gap formula in the abstract.
- https://arxiv.org/abs/2011.12946 (Firoozi, Jaimungal, Exploratory LQG Mean Field Games
  with Entropy Regularization). Claim: actions are extended to action distributions in
  entropy-regularised LQG MFGs, with an epsilon-Nash result for finite populations. Tag:
  RELATED. Reason: the abstract does not say how sampled actions enter the dynamics.
- https://arxiv.org/abs/2202.01511 (Mutti, De Santi, De Bartolomeis, Restelli,
  Challenging Common Assumptions in Convex RL, NeurIPS 2022). Claim: optimising F of the
  expected occupancy in place of the expected F of the finite-trial empirical occupancy
  gives a Jensen-type approximation error. Tag: RELATED. Reason: this is a Jensen gap
  between the mean and the realised occupancy at the objective level, not through the
  dynamics. Read via search snippets only; the abstract page was not opened.

## Randomisation in POMDPs, CMDPs and history-dependent objectives

- https://arxiv.org/abs/1503.07206 (Montufar, Ghazi-Zahedi, Ay, Geometry and Determinism
  of Optimal Stationary Control in POMDPs). Claim: POMDPs generally need stochastic
  memoryless policies, and an optimal memoryless policy of limited stochasticity always
  exists. Tag: RELATED. Reason: randomisation helps through aliasing, not through the
  dynamics.
- https://arxiv.org/abs/2311.05511v2 (McMahan, Zhu, Anytime-Constrained RL). Claim:
  deterministic cost-augmented policies are optimal, and a derandomisation lemma holds.
  Tag: RELATED. Reason: randomisation gives no advantage once the policy is augmented.
- https://arxiv.org/pdf/1104.5601 (Mean-Variance Optimization in Markov Decision
  Processes). Claim, as given in the search-result summary: randomised or history-based
  policies can improve mean-variance objectives. Tag: RELATED. Reason: the abstract was not
  opened, so this is listed for completeness only.

## Mean-field control with common noise

- https://arxiv.org/abs/2207.12738 (Motte, Pham, Quantitative propagation of chaos for
  mean field MDP with common noise). Claim: the N-agent value converges to the CMKV-MDP
  value over randomised open-loop controls, at rate M_N^gamma. Tag: RELATED. Reason: no
  covariance correction from sampled versus mean actions.

## Antibiotic stewardship RL

- https://pmc.ncbi.nlm.nih.gov/articles/PMC11032439 (Weaver, King, Maltas, Scott, PNAS
  2024). Claim: RL drug-cycling policies on measured fitness landscapes approach the
  optimal policy; random cycling is a negative control. Tag: RELATED. Reason: the paper
  does not analyse how the agent's stochasticity affects the evolutionary dynamics.
- https://arxiv.org/html/2603.11369 (Lee, Blumberg, abx_amr_simulator, 2026). Claim:
  per-antibiotic leaky-balloon resistance pressure that rises with prescribing frequency
  and decays without selection; Gymnasium-compatible. Tag: RELATED. Reason: the paper does
  not discuss how sampling a stochastic policy, or the entropy setting, affects
  resistance. The update equation is not given in the fetched text.
