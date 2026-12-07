"""Paired seed-by-episode arrays: variance components, the crossed-design interval, and paired t-test power.

Every agent of a report is evaluated on the same evaluation episodes, so the paired differences of two agents form a
crossed array D (seeds x episodes): d_ij = mu + a_i + b_j + e_ij, with a seed effect a, an episode effect b shared by
every seed, and a residual e. The t-interval over the seed means treats the episodes as fixed: it is exact for those
episodes and says nothing about others. The interval for the mean over seeds and episodes both needs

    Var(mean) = s_a^2 / I + s_b^2 / J + s_e^2 / (I J),

estimated without bias by (MS_seed + MS_episode - MS_residual) / (I J) from the two-way mean squares, with
Satterthwaite's degrees of freedom. The two-level bootstrap in the training reports resamples seeds and episodes
independently; its variance is about s_a^2 / I + s_b^2 / J + 3 s_e^2 / (I J), so it counts the residual twice more
than it should and is conservative where the residual is large (resistance noise above 0).

Power is that of the two-sided paired t-test at the 95% level, computed exactly from the noncentral t by integrating
over the sample standard deviation's distribution; the equivalence power is that of "the 90% t-interval lies inside
(-m, m)", the rule line B's preregistration uses. Standard library and numpy only.
"""

import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import t_quantile  # noqa: E402

GRID = 20_001  # integration points over the scaled sample standard deviation; discretisation error below 1e-6
_PHI = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)))


def components(differences) -> dict:
    """Two-way (seeds x episodes) method-of-moments variance components and the crossed-design 95% interval."""
    d = np.asarray(differences, dtype=float)
    seeds, episodes = d.shape
    if seeds < 2 or episodes < 2:
        raise ValueError(f"need at least two seeds and two episodes, got {d.shape}")
    mean = float(d.mean())
    rows, cols = d.mean(axis=1), d.mean(axis=0)
    ms_seed = episodes * float(((rows - mean) ** 2).sum()) / (seeds - 1)
    ms_episode = seeds * float(((cols - mean) ** 2).sum()) / (episodes - 1)
    residual = d - rows[:, None] - cols[None, :] + mean
    ms_residual = float((residual**2).sum()) / ((seeds - 1) * (episodes - 1))
    combined = ms_seed + ms_episode - ms_residual
    out = {
        "seeds": seeds, "episodes": episodes, "mean": mean,
        "ms_seed": ms_seed, "ms_episode": ms_episode, "ms_residual": ms_residual,
        # moment estimates; a negative one means that component is not distinguishable from 0
        "var_seed": (ms_seed - ms_residual) / episodes, "var_episode": (ms_episode - ms_residual) / seeds, "var_residual": ms_residual,
        "seed_only_se": float(rows.std(ddof=1) / math.sqrt(seeds)),
    }  # fmt: skip
    if combined <= 0.0:  # every difference equal (identical runs) or a degenerate array: no spread to report
        return {**out, "crossed_se": 0.0 if combined == 0.0 else None, "df": None, "half_width": None, "interval": None}
    df = combined**2 / (ms_seed**2 / (seeds - 1) + ms_episode**2 / (episodes - 1) + ms_residual**2 / ((seeds - 1) * (episodes - 1)))
    se = math.sqrt(combined / (seeds * episodes))
    half = t_quantile(0.975, max(df, 1.0)) * se
    return {**out, "crossed_se": se, "df": df, "half_width": half, "interval": [mean - half, mean + half]}


def chi2_quantile(probability: float, df: float) -> float:
    """Wilson-Hilferty approximation to the chi-square quantile; within about 1% of the exact value for df >= 3."""
    z = NormalDist().inv_cdf(probability)
    return df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3


def episode_variance_upper(parts: dict, level: float = 0.8) -> float:
    """One-sided upper `level` bound on the episode variance, from MS_episode's chi-square law with episodes - 1 df.

    The episode term is estimated from as few episodes as the report evaluates (ten), so its point estimate is the
    least certain of the three; sizing at this bound keeps a planned count from resting on a lucky small estimate.
    """
    df = parts["episodes"] - 1
    upper_ms = parts["ms_episode"] * df / chi2_quantile(1.0 - level, df)
    return max((upper_ms - parts["ms_residual"]) / parts["seeds"], 0.0)


def _scaled_sd_density(df: float) -> tuple[np.ndarray, np.ndarray]:
    """Grid u and normalised weights for u = sqrt(V / df), V chi-square with df degrees of freedom."""
    upper = max(8.0, 1.0 + 12.0 / math.sqrt(df))
    u = np.linspace(upper / GRID, upper, GRID)
    v = df * u * u
    log_chi2 = (df / 2.0 - 1.0) * np.log(v) - v / 2.0 - (df / 2.0) * math.log(2.0) - math.lgamma(df / 2.0)
    density = 2.0 * df * u * np.exp(log_chi2)
    weights = density * (u[1] - u[0])
    return u, weights / weights.sum()


def t_test_power(ncp: float, df: float, level: float = 0.95) -> float:
    """Power of the two-sided t-test at `level` when the statistic is noncentral t with noncentrality `ncp`."""
    if df < 1:
        raise ValueError(f"need df >= 1, got {df}")
    crit = t_quantile(0.5 + level / 2.0, df)
    u, w = _scaled_sd_density(df)
    return float(w @ (_PHI(ncp - crit * u) + _PHI(-ncp - crit * u)))


def equivalence_power(theta: float, sd: float, n: int, margin: float) -> float:
    """Probability that the 90% paired t-interval over n seeds lies inside (-margin, margin) when the true mean is theta."""
    df = n - 1
    crit = t_quantile(0.95, df)
    u, w = _scaled_sd_density(df)
    root = math.sqrt(n) / sd
    inside = _PHI((margin - theta) * root - crit * u) - _PHI((-margin - theta) * root + crit * u)
    return float(w @ np.clip(inside, 0.0, None))


def seeds_for_power(effect: float, sd: float, target: float = 0.8, most: int = 100_000) -> int | None:
    """Smallest seed count whose paired t-test detects a true mean `effect` with power `target`; None if above `most`."""
    if sd <= 0.0 or effect == 0.0:
        return None
    lo, hi = 2, 2
    while t_test_power(abs(effect) * math.sqrt(hi) / sd, hi - 1) < target:
        if hi >= most:
            return None
        lo, hi = hi, min(2 * hi, most)
    while lo < hi:  # power rises with n, so bisect for the first n that reaches the target
        mid = (lo + hi) // 2
        if t_test_power(abs(effect) * math.sqrt(mid) / sd, mid - 1) >= target:
            hi = mid
        else:
            lo = mid + 1
    return hi


def seeds_for_equivalence(theta: float, sd: float, margin: float, target: float = 0.8, most: int = 100_000) -> int | None:
    """Smallest seed count whose 90% interval lies inside (-margin, margin) with probability `target`; None if unreachable."""
    if sd <= 0.0 or abs(theta) >= margin:
        return None
    n = 2
    while equivalence_power(theta, sd, n, margin) < target:
        n = n + 1 if n < 64 else int(n * 1.25)
        if n > most:
            return None
    if n > 64:  # the coarse steps above overshoot; walk back to the first count that reaches the target
        while n > 2 and equivalence_power(theta, sd, n - 1, margin) >= target:
            n -= 1
    return n


def crossed_seeds_for_power(effect: float, parts: dict, episodes: int, target: float = 0.8, most: int = 100_000) -> int | None:
    """Seeds needed at a fixed episode count when the target is the mean over seeds and episodes both.

    Uses the components (negative estimates set to 0) and Satterthwaite's degrees of freedom from the expected mean
    squares at that design; None when even `most` seeds miss the target, i.e. the episode term alone is too wide.
    """
    va, vb, ve = (max(parts[k], 0.0) for k in ("var_seed", "var_episode", "var_residual"))
    if effect == 0.0 or va + vb + ve == 0.0:
        return None

    def power(n: int) -> float:
        ms_a, ms_b, ms_e = episodes * va + ve, n * vb + ve, ve
        combined = ms_a + ms_b - ms_e
        df = combined**2 / (ms_a**2 / (n - 1) + ms_b**2 / (episodes - 1) + ms_e**2 / ((n - 1) * (episodes - 1)))
        return t_test_power(abs(effect) / math.sqrt(combined / (n * episodes)), max(df, 1.0))

    if power(most) < target:
        return None
    lo, hi = 2, most
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power(mid) >= target else (mid + 1, hi)
    return hi
