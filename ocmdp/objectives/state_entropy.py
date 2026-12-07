"""A k-nearest-neighbour novelty reward over state features, for the state-entropy comparator.

The k-nearest-neighbour (particle) estimator of the entropy of visited states credits
each sample with the log of its distance to its k-th nearest neighbour. The reward here,
log(1 + d_k(s')) for each next state s' of a sampled batch, is the RE3 form of that idea:
the 1 keeps it finite when neighbours coincide, and for distances well below 1, as
between the probability vectors the occupancy features are, it behaves like d_k itself,
a neighbour-distance novelty bonus rather than a calibrated entropy estimate. When the
batch is drawn from a replay of the whole run, as in ocmdp.agents.oc_sac, the neighbours
are past behaviour's states, not the current policy's: it is a state-novelty bonus after
the state-entropy regulariser of arXiv 2506.07085, not that paper's estimator.
"""

import torch


def knn_log_distance(features: torch.Tensor, k: int) -> torch.Tensor:
    """(B, F) features -> (B,) log(1 + distance to the k-th nearest other row of the batch)."""
    if features.ndim != 2:
        raise ValueError(f"features must be (B, F), got shape {tuple(features.shape)}")
    if not 1 <= k < features.shape[0]:
        raise ValueError(f"k must lie in [1, B - 1] for a batch of {features.shape[0]}, got {k}")
    # the matrix-multiply path of cdist leaves a nonzero self-distance; each row's own distance 0 is the first of the k + 1 smallest
    distances = torch.cdist(features, features, compute_mode="donot_use_mm_for_euclid_dist")
    return torch.log1p(distances.topk(k + 1, dim=-1, largest=False).values[:, k])
