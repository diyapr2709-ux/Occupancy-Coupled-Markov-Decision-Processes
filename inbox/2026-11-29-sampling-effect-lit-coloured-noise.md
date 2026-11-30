# Sampling effect: follow-up on coloured-noise SIS and logistic models, and random-switching averaging

Access date for every source below: 2026-11-29.

This follow-up adds to inbox/2026-11-29-sampling-effect-lit.md. It is a separate file so that the existing file is not rewritten.

Claim searched: the same as the parent file. Temporal randomisation of the ward drug at fixed mean q lowers long-run treatment failure in r' = r + kappa*pi*(1-r) - delta*r, where pi is an exponential average of use with memory lam. The second-order gain is zero at lam = 0 and hump-shaped in lam.

PRE-EMPTS test: a source states that coloured-noise fluctuations at a fixed mean lower mean prevalence, with a correlation-time dependence that is zero at zero correlation time. No source met this test.

## Sources opened

1. https://arxiv.org/abs/2307.06866 (full text read via https://ar5iv.labs.arxiv.org/html/2307.06866, first 100000 of 116906 characters)
   Mamis, Farazmand 2023, "Modeling correlated uncertainties in stochastic compartmental models". The arXiv page lists related DOI 10.1016/j.mbs.2024.109226.
   - Claim, white noise: the contact rate is driven by white noise. The abstract says white noise "leads to significant underestimation of the disease severity".
   - Claim, threshold at R0 = 2: the paper reports the mode of the stationary density, not its mean.
     - For R0 < 2, the mode moves below the deterministic equilibrium toward zero. Remark 1: white noise "always results in less severe predictions".
     - For R0 > 2, the mode moves above equilibrium.
     - The same threshold holds under Stratonovich.
   - Claim, OU noise: the contact rate follows an OU process with relative correlation time a = tau*(lambda_bar - gamma). "Correlations in contact rate suppress the drift of the PDF mode towards zero."
   - Claim, sign change: at R0 = 1.7 with a = 0.5, the transition type changes from downward drift (white) to upward drift (OU). The SEIR section says OU "exhibits the opposite trend in peak drift compared to the PDFs for white noise".
   - Claim, tau -> 0 limit: as tau -> 0 the OU density reduces to the Stratonovich white-noise density, so the shift does not vanish. The noise is parameterised by intensity sigma^2, with covariance sigma^2/(2 tau) exp(-|t-s|/tau). This is my inference from Eq. (9), not a statement in the paper. No hump in tau is reported.
   - Tag: RELATED. It is the closest source on correlation time, but it is about the mode, not the mean. The shift is nonzero at zero correlation time under its normalisation, and its sign depends on R0 and correlation time.

2. https://arxiv.org/abs/2504.13215
   Tanweer, Mamis, Khasawneh 2025, "Use of Topological Data Analysis for the Detection of Phenomenological Bifurcations in Stochastic Epidemiological Models".
   - Claim: for low reproduction rates, "the distribution peak shifts towards zero ... for all three noises" (white, OU, logOU). Under logOU, distributions "stay close to the endemic deterministic equilibrium". The abstract does not discuss correlation-time dependence.
   - Tag: RELATED.

3. https://arxiv.org/abs/0801.0842
   Loginov 2008, "Time dependence of moments of an exactly solvable Verhulst model under random perturbations".
   - Claim: gives explicit one-point moments of a Verhulst model driven by Markovian coloured dichotomous noise. The abstract does not compare the stationary mean with the noise-free value and gives no correlation-time statement. Full text not read.
   - Tag: RELATED. Dichotomous noise is structurally the two-drug random-switching case, so the full text could contain the mean-versus-switching-rate formula.

4. http://export.arxiv.org/api/query?search_query=all:%22Ornstein-Uhlenbeck%22%20AND%20all:SIS&sortBy=submittedDate&sortOrder=descending&max_results=50 (entry 2105.07437)
   Lanconelli, Percin 2021, "On a new method for the stochastic perturbation of the disease transmission coefficient in SIS Models".
   - Claim: perturbs SIS transmission with noise modelled as the derivative of an OU process. The reproduction-number threshold for extinction versus persistence is preserved.
   - Tag: RELATED. A threshold result, not a mean-shift result.

5. http://export.arxiv.org/api/query?search_query=(all:%22mean-reverting%22%20OR%20all:%22colored%20noise%22%20OR%20all:%22coloured%20noise%22)%20AND%20(all:epidemic%20OR%20all:logistic%20OR%20all:SIS)&sortBy=submittedDate&sortOrder=descending&max_results=50 (entry 2603.23675)
   Khammich, Kiouach 2026, "Dynamical behaviors of a stochastic SIS epidemic model with mean-reverting inhomogeneous geometric brownian motion".
   - Claim: gives an extinction threshold and an ergodic stationary distribution. The arXiv comment says the paper has significant errors needing revision.
   - Tag: RELATED.

6. Same listing as item 5 (entry 2606.16752)
   Corso, Busiello 2026, "Refining Unified Colored-Noise Approximation".
   - Claim: next-to-leading-order corrections in the vanishing and infinite correlation-time limits, tested on stochastic logistic growth. Mean-versus-correlation-time statements were not checked.
   - Tag: RELATED.

7. https://arxiv.org/abs/1702.03089
   Benaim, Strickler 2017/2018, "Random Switching between Vector Fields Having a Common Zero".
   - Claim: in a piecewise deterministic Markov process switching between vector fields with a common zero, long-run behaviour is set by the growth rates of the linearised process. Below zero, the state converges to the common zero; above zero, it converges to an invariant measure away from it. Applied to epidemic models in a fluctuating environment. No mean-versus-averaged-field comparison in the abstract.
   - Tag: RELATED.

8. http://export.arxiv.org/api/query?search_query=all:Benaim%20AND%20all:Lobry%20AND%20all:switching&max_results=10 (entry 1412.1107)
   Benaim, Lobry 2014, "Lotka Volterra in fluctuating environment or 'how switching between beneficial environments can make survival harder'".
   - Claim: random switching between two environments that both favour the same species can lead to that species' extinction, or to coexistence.
   - Tag: RELATED. A precedent that random switching changes outcomes relative to each constant environment, through nonlinearity. Not a mean-shift formula.

9. Same listing as item 8 (entry 2111.12633)
   Benaim, Lobry, Sari, Strickler 2021, "Untangling the role of temporal and spatial variations in persistance of populations".
   - Claim: under random switching, "inflation" (positive growth from sinks) occurs when the switching rate is low and dispersal is small.
   - Tag: RELATED.

10. Same listing as item 8 (entry 1810.00954)
    Hening, Nguyen 2018, "The competitive exclusion principle in stochastic environments".
    - Claim: random switching among environment states lets all species coexist even with linear resource dependence. White noise with linear dependence does not.
    - Tag: RELATED. Random switching and white noise give different outcomes.

## Searches with no relevant results

- arXiv API, Markov jump / randomly switched / random switching AND bilinear AND averaging: 0 results.
- arXiv API, piecewise deterministic Markov AND switching AND averaged/mean field AND linear/affine: only items 7 and Goreac 2015 (1505.07557), which is not relevant.

## Not searched or not finished

- Web searches on stochastic SIS models with mean-reverting transmission were refused by the search tool twice, so non-arXiv journal literature on this was not searched.
- Markov jump linear system first-moment theory was not searched beyond the two empty or irrelevant arXiv queries.
