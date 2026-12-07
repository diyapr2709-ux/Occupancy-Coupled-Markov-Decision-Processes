# DRAFT, not frozen: is OC-SAC's large-temperature advantage the class-size pull, and nothing else?

Written 2026-12-06 from dev diagnostics only (decisions/2026-12-05-oc-sac-vs-sac.md). Nothing here is a result.
Contingent on the dev cells ZA and ZB (equal classes at matched alpha 1 and 0.3, 40 seeds, 24k) being run and read under
the pre-fixed readings logged there; if their intervals contain zero this draft is the natural confirmatory test, and if
they do not, the draft is withdrawn and the explanation below is wrong.

What the diagnostics showed (dev, descriptive, each read under a rule fixed before the run):
- At the val-selected temperatures and at matched alpha 0.1, at 12k (10 seeds, local) and 24k (40 seeds, Zaratan), the
  paired OC-SAC minus SAC interval contains zero: no sample-efficiency advantage (lever i).
- Checkpoints trained at the tuned temperatures show no interval excluding zero on 10 perturbed instances (within-class
  cross-resistance, kappa and delta scaled, dynamics noise, observation noise, delayed surveillance): no robustness or
  partial-observability advantage (levers ii, iii). Empirical only; entropy regularisation is not a kernel-robustness
  method (arXiv 2506.07085, Theorem 4.1).
- OC-SAC fails less only at large matched alpha (1, and 0.3 under noise 0.2), where drug-entropy SAC is pulled toward the
  8-drug class by its alpha sum_c q_c log n_c bonus and, at alpha 1, no longer learns (0 of 40 runs at noise 0, 24k).
- Mechanism-level SAC (class actor, uniform inside the class) ties OC-SAC on exact classes, as predicted.

Hypothesis (two cells, one claim). H: the paired gap at matched alpha 1 is a class-size effect. On (8,5,4,2,1) OC-SAC
fails less than SAC (as on dev); on (4,4,4,4,4), where sum_c q_c log n_c = log 4 is constant and the two objectives
differ by a constant, the two are equivalent within m = 0.01. The claim licensed if both hold: "At a large matched entropy
weight, class-entropy SAC's advantage over drug-entropy SAC on unequal classes is the drug-entropy pull toward large
classes; with equal classes the two are equivalent." Not licensed under any outcome: any sentence about tuned agents, or
"OC-SAC is better than SAC" (line B's equivalence at the tuned temperatures stands).

Instance: the toy at line B's parameters (kappa 0.1, delta 0.05, lam 0.8, delay 1, horizon 40, 25 decisions per quarter,
r0 0.05, r0_spread 0.04, mu0_spread 0.5), c-given, noise 0 primary, noise 0.2 descriptive; both class structures with one
mechanism per class. Both agents at fixed alpha 1, coupled critic, L* = 48000 (line B's), 10 evaluation episodes.

Metric: the stochastic policy's expected failure rate (line B's primary). Decision rule: cell U (8,5,4,2,1): one-sided
paired t-test of d < 0 at 0.05; cell E (4,4,4,4,4): equivalence within m = 0.01 by two one-sided tests (the 90%
t-interval of d inside (-m, m)). Both must hold for the claim; "lower on U, not equivalent on E" and "equivalent on E, not
lower on U" are reported as they fall. Runs that did not learn are counted, not excluded (at alpha 1 SAC may not learn;
that is part of the finding and is reported as runs learned beside the means). No exclusions, no top-ups.

Seeds: 10 per cell, from an unused test block the owner assigns (line B used 1000-1029; the B1 drafts name 1010-1019 and
are the owner's; nothing here may reuse them). Power: with the 24k dev paired SD at alpha 1 (0.0011 at noise 0, 40 seeds),
10 seeds resolve d = -0.0046 many times over on U; on E the equivalence margin 0.01 is about 9 dev SDs. These SDs are
dev numbers and are to be recomputed from the ZA/ZB reports before any freeze.

Open items for the owner before this can be frozen: the DAC PRE-EMPTS ruling does not bear on this draft (it uses the
policy-form entropy only); a lit-scout pass on MinRed (UAI 2021) and the one-shot identity paper is cited in the B1 draft
and applies here too; the val-commit question: this draft uses no new code path, so it can run from committed code.
