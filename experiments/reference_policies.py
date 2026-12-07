"""Non-learning reference policies beside those in ocmdp.baselines.heuristics.

    uniform_over_mechanisms(classes, n_drugs)   uniform over the mechanism classes, then uniform inside the class:
                                                p(a) = 1 / (K n_class(a)); the null in mechanism space, as the
                                                uniform-over-drugs policy is the null in drug space
"""

import numpy as np

from ocmdp.baselines.heuristics import StationaryMixing


def uniform_over_mechanisms(classes: list[tuple[int, ...]], n_drugs: int) -> StationaryMixing:
    members = sorted(a for c in classes for a in c)
    if members != list(range(n_drugs)):
        raise ValueError("classes must partition the drugs")
    probs = np.zeros(n_drugs)
    for c in classes:
        probs[list(c)] = 1.0 / (len(classes) * len(c))
    return StationaryMixing(probs, name="uniform-over-mechanisms")
