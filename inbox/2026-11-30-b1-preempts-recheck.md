# B1 pre-emption re-check: full text of "Equivalent Optima, Different Policies" and MinRed

Access date for every item: 2026-11-30. Gatherer: lit-scout. This file follows
inbox/2026-11-26-claimA-B1-B2-prior-art-2.md, which tagged the item PRE-EMPTS (partial),
and inbox/2026-11-27-arxiv-claim-a-and-strategies.md, which tagged it RELATED. Both tags
rested on the abstract only. It replaces neither file.

Claim B1 checked: in maximum-entropy RL over a discrete action set whose actions fall
into exactly interchangeable classes, entropy over actions equals entropy over classes
plus a reward bonus alpha * log(class size). Hence at a fixed temperature the
soft-optimal policies differ, the action-entropy agent is pulled toward larger classes,
and the resulting loss in task performance is predicted in closed form (on a mean-field
model of antibiotic resistance under delayed, exponentially weighted prescribing
occupancy) and confirmed on trained agents at fixed temperatures on held-out class
structures.

## 1. Wright, "Equivalent Optima, Different Policies: Certified Distribution-Preserving Reformulations for AI Decision Systems"

AI Engineering 2(2), article 20, published 21 Oct 2026, DOI 10.53941/aieng.2026.100020.

- URLs:
  - https://www.sciltp.com/journals/aieng/articles/2610005408 (article page)
  - https://media.sciltp.com/articles/2610005408/2610005408.pdf (publisher PDF)
- Full text read: yes, all 26 pages. Route: the publisher PDF was fetched once, and the
  saved copy was read page by page with the PDF reader, text and figures included. The
  supplementary file (https://media.sciltp.com/articles/others/2610191531246193/AIEng-26090251_S1.pdf)
  and the Zenodo archive (https://doi.org/10.5281/zenodo.23253837) were not opened in
  this pass, because the main text answers every question below.
- A web search for the exact title (2026-11-30) found no preprint or alternative version.
  Only the publisher page came up.

### Setting

- The setting is one-shot. A finite set X of physical decisions is encoded into a finite
  set Z, with a deterministic decoder d: Z -> X. The fibres Z_x = d^{-1}(x) are the
  classes of interchangeable encodings.
- Policies are finite log-linear. The objectives are J_X = E_p c + tau KL(p||mu) and
  J_Z = E_q[c o d] + tau KL(q||nu), at a fixed coefficient tau.
- The "six-period scheduling" problem is a single joint distribution over whole integer
  schedules x in X, with dynamic programming used only to compute partition functions.
  There is no state transition, no MDP and no RL agent.
- "Learning" means deterministic L-BFGS or BFGS/CG fits of log-linear parameters (Sections
  3.6, 4.5-4.7). The contextual study fits by full-distribution cross-entropy on 128
  training and 64 held-out contexts.
- Section 5, limitation (5): "The finite guarantees do not extend automatically to ...
  stateful reinforcement learning". The closing paragraph of Section 5: "Extending these
  finite tests to richer continuous or stateful consumers remains an open problem."

### Chain-rule identity: stated, in KL form

- Eq. (22), proof of Proposition 4: KL(q||nu) = KL(p||mu) + sum_x p_x KL(q(.|x)||K_x).
  With uniform references this is the entropy chain rule, H(actions) = H(classes) +
  E[H(within-class)].
- The paper never writes the identity as "class entropy plus alpha log(class size) as a
  reward bonus". The equivalent statements it does make are listed below.

### Class-size bias: stated explicitly, one-shot

- Section 1: listing x=1 twice gives Dq(1) = 2/(2+e) against p(1) = 1/(1+e). Weighting
  each copy by 1/2 restores the law.
- Proposition 1 and the text after it: the encoded Gibbs law matches the physical one iff
  W_x/mu_x is constant. Inverse-multiplicity weights are the correction.
- Eq. (28): uniform weighting over encodings gives q+(x) ∝ m(x) e^{-beta c(x)}, i.e. a
  log m(x) bonus that favours larger fibres.
- Section 4.5 fits a policy with "physical scores plus log m(x)".
- Example 3, unequal fibres m=(1,2), takes the opposite case: a canonical representative
  with an unrebased reference gives penalty p_2 log 2 and optimum (2/3, 1/3). The text
  says the per-fibre penalty log m(x) "is constant only when the relevant multiplicities
  are equal."
- Proposition 2 (replicas) gives a closed-form tempered optimum with temperature
  (k+1)tau. Example 1 gives sigmoid(-a/((k+1)tau)).

### Performance cost: not as task performance, not sequential, no RL agents

- The measured quantity is policy distortion: TV and KL to the intended physical Gibbs
  law. These are reported-by numbers, not ours.
  - Table 4: median TV 0.10848 for uniform encoded weighting.
  - Table 8: median TV 0.24468 for 4 tied bits at tau=1.
  - Tables 9-12: further distortion results.
- No table reports the expected-cost (task-performance) loss of the distorted policy.
- The closed forms (Eqs. 14, 15, 28; Example 3) give the distorted policy, not a
  predicted loss in task return.
- No sequential decision problem, no environment dynamics and no RL agent (SAC or soft Q)
  appears anywhere.

### Tag

- Tag: RELATED for B1 as a whole. It is not PRE-EMPTS, because it does not predict or
  measure a task-performance cost in a sequential problem with learned agents.
- The identity and the larger-class bias are prior art in one-shot form and must be cited,
  not claimed:
  - the identity: Eq. (22)
  - the larger-class bias: Eq. (28), the Section 1 example and Example 3
  - the fact that soft-optimal policies differ at a fixed temperature: Proposition 2,
    Example 1 and Theorem 4(2)
- What remains new for B1: for a sequential problem (mean-field antibiotic resistance
  under delayed, exponentially weighted prescribing occupancy), the task-performance loss
  of the action-entropy soft-optimal policy against the class-entropy one at a fixed
  temperature is predicted in closed form from the class structure before measurement,
  and that prediction is confirmed on trained RL agents at fixed temperatures on held-out
  class structures.

## 2. Baram, Tennenholtz, Mannor, "Action Redundancy in Reinforcement Learning" (MinRed), UAI 2021

- URLs:
  - https://ar5iv.labs.arxiv.org/html/2102.11329 (full text, read)
  - http://arxiv.org/abs/2102.11329v2 (seen in the arXiv API listing)
- Known-class form:
  - The action redundancy score (Definition 2) is eta^pi(s,a) = E_{a'~pi} 1_{R(s,a)}(a'),
    where R(s,a) = {a' != a : f(s,a') = f(s,a)}. It needs the transition function f.
  - Proposition 2, for a deterministic MDP, gives g_pi(s,a) = -log(pi(a|s) +
    eta^pi(s,a)). The paper reads this as maximising "the action entropy of a modified
    action space in which all redundant actions are unified" (Section 4.1). For exact
    classes that is class entropy.
- Chain rule with a log(class size) bonus: not written. The paper decomposes transition
  entropy into model entropy plus a KL redundancy term (Eq. 3).
- Bias toward duplicated actions:
  - Qualitative only. The Figure 1 caption: "Maximizing the action entropy would bias
    transitions toward" the shared successor state.
  - The four-room experiment duplicates "Right" n times. Figure 3 caption: "As n
    increases, the SAC agent fails to reach the goal."
- Performance cost:
  - Measured only qualitatively, as reward curves in the four-room gridworld. The
    temperature for that experiment is not stated (no hyperparameter table covers it).
    Nothing is predicted in closed form.
  - For MuJoCo, alpha is fixed per environment (Table 7), taken from a SAC baseline, and
    results are figures only.
  - The Atari arm uses DQN with epsilon-greedy, not an entropy-regularised agent.
- Does the known-class form report the fixed-temperature performance cost: no. The four-room
  result does show qualitatively that redundancy hurts action-entropy SAC in a sequential
  problem with learned agents. B1 therefore cannot claim that qualitative effect as new.
- Tag: RELATED (as filed before). Reason: it gives no closed-form prediction of the
  return gap, no stated fixed temperature for the gridworld, and no matched
  class-entropy comparison at fixed temperatures on held-out class structures.

## 3. Additional arXiv queries (abstract field, 2026-11-30)

- Query: "maximum entropy" AND "redundant actions".
  http://export.arxiv.org/api/query?search_query=abs:%22maximum%20entropy%22%20AND%20abs:%22redundant%20actions%22&sortBy=submittedDate&sortOrder=descending&max_results=50
  Result: one hit, 2102.11329 (MinRed, above).
- Query: entropy AND ("duplicate actions" OR "equivalent actions" OR "action equivalence"
  OR "interchangeable actions").
  Result: four hits, all physics or ergodic theory, none on RL. Tag: RELATED (no RL
  relevance).
- Query: ("soft actor-critic" OR "maximum entropy reinforcement") AND (redundancy OR
  redundant OR aliased).
  Result: eight hits. None concerns duplicated discrete actions inflating action entropy.
  Judged on abstracts only. The closest is 2503.18234 (KEA), on redundant sample
  collection, not action classes. Tag: RELATED.
