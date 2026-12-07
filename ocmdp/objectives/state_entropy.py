"""A particle estimate of state entropy, for the state-entropy comparator (arXiv 2506.07085).

The entropy of the distribution of visited states is estimated from a sample of their
features by the k-nearest-neighbour (particle) estimator: up to constants, each sample
contributes the log of its distance to its k-th nearest neighbour. Used as an intrinsic
reward, log(1 + d_k(s')) for each next state s' of a sampled batch, it pays the agent
for reaching states far from the others it reaches, which is state-entropy
regularisation over the chosen features. The 1 inside the log keeps the reward finite
when neighbours coincide.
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
