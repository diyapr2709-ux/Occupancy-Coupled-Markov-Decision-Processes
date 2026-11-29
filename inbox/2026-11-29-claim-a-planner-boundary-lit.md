# Claim A literature scan: noise-crossing of committed planning vs myopic feedback; test design; rate data

Accessed 2026-11-29. Claim under test: a blind mean-field model with a Gaussian moment closure predicts the process-noise
level sigma* at which committed open-loop planning stops beating myopic feedback, in an MDP whose kernel depends on the
agent's own exponentially weighted, delayed prescribing occupancy (antibiotic resistance); tested on held-out (kappa,
delta) settings against a theory-free null that carries a dev map's crossings over.

No PRE-EMPTS hit among the pages opened. Searching was stopped early at the coordinator's request; coverage is partial
(arXiv API and web search; NeurIPS/ICML/ICLR proceedings not searched directly).

## 1. Open-loop or certainty-equivalent planning vs feedback under noise or delay

- https://pmc.ncbi.nlm.nih.gov/articles/PMC12478939/ (PLoS Comput Biol 2025, "Optimal algorithms for controlling
  infectious diseases in real time using noisy infection data"). Claim: predefined cyclic (time-triggered) intervention
  schedules can outperform MPC feedback under mean case-reporting delays of about 10.5-14 days or more, depending on
  delay dispersion, and under very low reporting rates with high variance; renewal (history-dependent) transmission model.
  Tag: RELATED. Closest prior found: an empirical crossing on a history-dependent kernel, but on observation delay and
  under-reporting (not process noise), with open-loop winning at the high end, and with no reduced theory predicting the
  crossing.
- https://arxiv.org/abs/2004.01041 ("On the Feedback Law in Stochastic Optimal Nonlinear Control", arXiv 2020, v9 2024).
  Claim: repeatedly re-solving the deterministic open-loop problem (MPC-type) is O(eps^4) near-optimal in a small-noise
  parameter, and stays good at high noise in their experiments. Tag: RELATED. It is a small-noise expansion with no stated
  crossing, Markov dynamics, and a comparison of replanning against stochastic DP, not planned-once against greedy.
- https://arxiv.org/abs/1909.08585 ("Decoupling stochastic optimal control problems for efficient solution: insights from
  experiments across a wide range of noise regimes", 2019). Claim: an open-loop nominal plus linear feedback is near-optimal
  to second order in noise, and empirically across a wide noise range. Tag: RELATED. No crossing is stated.
- http://export.arxiv.org/api/query listing for arXiv 1902.01389 (T-PFC, 2019). Claim, from the abstract: it decouples an
  open-loop plan from feedback gains and is near-optimal to medium noise. Tag: RELATED.
- https://arxiv.org/abs/1805.01367 ("Open Loop Execution of Tree-Search Algorithms", IJCAI 2018). Claim: it decides when
  to reuse sub-trees open-loop or to replan, and bounds the probability of a suboptimal action. Tag: RELATED. It addresses
  a compute trade-off, not a noise crossing.
- https://arxiv.org/abs/2207.00046 ("Performative Reinforcement Learning", 2022; abstract via the arXiv API). Claim: in an
  MDP whose transitions and rewards depend on the deployed policy, repeated retraining converges to a performatively
  stable policy. Tag: RELATED. The dependence is on the current policy, not on a delayed exponentially weighted occupancy,
  and there is no open-loop/feedback comparison.
- https://arxiv.org/abs/1406.6957 ("The value of monitoring to control evolving populations", 2014, before the 2018 window).
  Claim: stochastic optimal control of a drug-resistance model shows that high-resolution monitoring is needed to reach a
  control objective. Tag: RELATED.
- arXiv 2611.16617 and 2504.09616 (abstracts via the arXiv API: One Health mean-field AMR control; single-drug control of
  AMR). Tag: RELATED. Neither compares open-loop with feedback control, nor treats noise.

## 2. Designs for testing a mechanistic prediction against a null

- https://ideas.repec.org/a/wly/japmet/v35y2020i4p391-409.html (J Appl Econometrics 2020, "Comparing predictive accuracy
  in small samples using fixed-smoothing asymptotics"). Claim: the Diebold-Mariano test on the loss differential, under
  fixed-smoothing asymptotics, is correctly sized with few out-of-sample points; applied to forecasts against a simple
  random walk. Tag: RELATED. The random walk is a no-change forecast, the analogue of a carry-over null; it supports a
  paired per-line loss-differential statistic.
- https://arxiv.org/abs/1309.4652 ("Robust T-optimal discriminating designs", Ann Stat 2013). Claim: T-optimal
  discriminating designs are sensitive to misspecified parameters; Bayesian and standardized maximin versions are proposed.
  Tag: RELATED. It supports choosing the family by power that is robust to the closure's own error, not by power under the
  point prediction.
- https://arxiv.org/abs/1709.10320 ("A design criterion for symmetric model discrimination based on nominal confidence
  sets", Biometrical J 2020). Claim: a symmetric criterion that does not presume either rival model is true. Tag: RELATED.
- https://arxiv.org/abs/2207.00464 ("Assessing replicability with the sceptical p-value: Type-I error control and sample
  size planning", 2022/23). Claim: a recalibrated sceptical p-value controls overall Type-I error under a joint null and
  gives more project power than the two-trials rule. Tag: RELATED. It is an alternative to the Bonferroni pair, but pooling
  is barred by the adopted design.

## 3. Rate data for kappa and delta (search results only, pages NOT opened; tags provisional until opened)

- https://elifesciences.org/articles/47088 (eLife 2019, phenotypic reversion of resistance in antibiotic-free evolution).
  Snippet claim: resistance frequently declined within 480 generations in 23 E. coli strains. Provisional tag: DATA
  (reversion, delta).
- https://pmc.ncbi.nlm.nih.gov/articles/PMC6131505 (Nat Commun 2018, collateral susceptibility networks, 10 clinical
  E. coli strains, 16 drugs). Snippet claim: 141 instances of collateral resistance against 92 of collateral sensitivity.
  Provisional tag: DATA (class coupling).
- https://www.nature.com/articles/s41564-019-0410-0 (Nat Microbiol 2019, nonlinear time-series thresholds between
  population antibiotic use and resistance, five European populations). Provisional tag: DATA (use-resistance response,
  lags).
