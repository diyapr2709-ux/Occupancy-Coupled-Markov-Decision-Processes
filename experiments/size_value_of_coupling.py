"""Seeds and evaluation episodes for the value-of-coupling test, sized from dev ablation reports by crossed components.

    .venv/bin/python experiments/size_value_of_coupling.py runs/value_of_coupling/ablation_<launch>.json [...]

Reads experiments/train_mdp_ablation.py reports (dev diagnostics). For each agent and coupled cell at noise 0 (the
primary family of pending/2026-12-07-value-of-coupling-test-draft.yaml) the paired array d = plain minus full, seeds by
evaluation episodes, is split into seed, episode and residual variance by the method of moments
(experiments/crossed_design.py). Sizing follows the draft's rule, fixed before any 48 000-decision dev cell was read:

- margin m_c = 0.05 x the mean over the report's episodes of (uniform minus the every-quarter replanner) at that cell
  and noise level (the material size of decisions/2026-12-07-value-of-coupling.md, addendum 1, A2 and B2);
- each hypothesis is H0: d <= m_c against H1: d > m_c, one-sided, at the Bonferroni level 0.025 / 4 (Holm's first step
  over the four primary hypotheses, the least favourable);
- the design alternative is d1 = 3 m_c (a loss of 15% of the replanner's gain), fixed now; the observed d is printed
  for scale only, since it was picked from the cells read;
- the seed and episode variances enter at their one-sided upper 80% bounds (chi-square laws of MS_seed and MS_episode),
  the residual at its estimate, negative estimates at 0;
- seeds needed for power 0.8 at 10, 20 and 40 evaluation episodes; the draft's count N is the smallest multiple of ten
  at or above the largest need at 20 episodes over the four hypotheses and every report given, at least 20 and at most
  60; a need above 60 (or unreachable) sets N to 60 and labels that hypothesis underpowered at the cap;
- the control (lam 0, delay 0) is an equivalence check, its 90% crossed interval inside (-m_ctrl, m_ctrl): its power
  at d = 0 is printed at N and 20 episodes (normal approximation with the crossed standard error at the design).

Noise 0.2 is printed descriptively with the same quantities. Writes runs/test_prep/vc_sizing_<time>.txt and .json
(new files only) and prints the text.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import chi2_quantile, components, episode_variance_upper, t_test_power  # noqa: E402
from stats import t_quantile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPLANNER = "oracle[replans every quarter]"
AGENTS = ("oc-sac", "sac")
COUPLED = ((0.8, 1), (0.9, 3))
CONTROL = (0.0, 0)
SHARE = 0.05  # material size, a share of the replanner's gain over uniform (value-of-coupling addendum 1, A2)
DESIGN_MULTIPLE = 3.0  # the design alternative d1 = 3 m_c
HYPOTHESES = len(AGENTS) * len(COUPLED)
ALPHA_ONE_SIDED = 0.025 / HYPOTHESES
POWER = 0.8
UPPER = 0.8
EPISODES = (10, 20, 40)
DESIGN_EPISODES = 20
FLOOR, CAP = 20, 60


def cell_key(cell: tuple[float, int]) -> str:
    return f"{float(cell[0])}:{int(cell[1])}"


def per_episode(report: dict, variant: str, view: str, cell: tuple[float, int], sigma: float) -> dict[int, np.ndarray]:
    """Seed -> per-episode expected failure rate of one agent and view, finished runs only."""
    lam, delay = cell
    return {r["seed"]: np.asarray(r["expected_failure_rate"], dtype=float) for r in report["runs"]
            if (r["variant"], r["view"], r["lam"], r["delay"], r["sigma"]) == (variant, view, lam, delay, sigma) and "diverged" not in r}  # fmt: skip


def gap_array(report: dict, variant: str, cell: tuple[float, int], sigma: float) -> tuple[np.ndarray, list[int]]:
    """Plain minus full, seeds by episodes, over the seeds where both views finished."""
    full, plain = per_episode(report, variant, "full", cell, sigma), per_episode(report, variant, "plain-mdp", cell, sigma)
    seeds = sorted(set(full) & set(plain))
    return np.stack([plain[s] - full[s] for s in seeds]), seeds


def margin(report: dict, cell: tuple[float, int], sigma: float) -> float:
    base = report["baselines"][str(sigma)][cell_key(cell)]
    return SHARE * float(np.mean(np.asarray(base["uniform"]["expected_failure_rate"]) - np.asarray(base[REPLANNER]["expected_failure_rate"])))


def upper_parts(parts: dict) -> tuple[float, float, float]:
    """Seed and episode variances at their one-sided upper UPPER bounds; residual at its estimate; negatives at 0."""
    df_seed = parts["seeds"] - 1
    ms_seed_upper = parts["ms_seed"] * df_seed / chi2_quantile(1.0 - UPPER, df_seed)
    va = max((ms_seed_upper - parts["ms_residual"]) / parts["episodes"], 0.0)
    return va, episode_variance_upper(parts, UPPER), max(parts["var_residual"], 0.0)


def design_se_df(va: float, vb: float, ve: float, n: int, episodes: int) -> tuple[float, float]:
    """Crossed standard error of the mean and its Satterthwaite df at a design of n seeds by `episodes` episodes."""
    ms_a, ms_b, ms_e = episodes * va + ve, n * vb + ve, ve
    combined = ms_a + ms_b - ms_e
    if combined <= 0.0:
        return 0.0, float("inf")
    df = combined**2 / (ms_a**2 / (n - 1) + ms_b**2 / (episodes - 1) + ms_e**2 / ((n - 1) * (episodes - 1)))
    return math.sqrt(combined / (n * episodes)), max(df, 1.0)


def power_beyond_margin(effect: float, va: float, vb: float, ve: float, n: int, episodes: int) -> float:
    """Power of the one-sided test of d > m at ALPHA_ONE_SIDED when d - m = effect (the two-sided form's far tail is negligible)."""
    se, df = design_se_df(va, vb, ve, n, episodes)
    if se == 0.0:
        return 1.0 if effect > 0 else 0.0
    return t_test_power(effect / se, df, level=1.0 - 2.0 * ALPHA_ONE_SIDED)


def seeds_needed(effect: float, va: float, vb: float, ve: float, episodes: int, most: int = 10_000) -> int | None:
    if effect <= 0.0:
        return None
    if power_beyond_margin(effect, va, vb, ve, most, episodes) < POWER:
        return None
    lo, hi = 3, most
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power_beyond_margin(effect, va, vb, ve, mid, episodes) >= POWER else (mid + 1, hi)
    return hi


def equivalence_power_at_zero(m: float, va: float, vb: float, ve: float, n: int, episodes: int) -> float:
    """P(the 90% crossed interval lies inside (-m, m)) at a true d of 0, treating the standard error as known."""
    se, df = design_se_df(va, vb, ve, n, episodes)
    if se == 0.0:
        return 1.0
    reach = m / se - t_quantile(0.95, df)
    return max(0.0, 2.0 * NormalDist().cdf(reach) - 1.0)


def size_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    sigmas = [float(s) for s in report["baselines"]]
    rows = []
    for sigma in sigmas:
        for variant in AGENTS:
            for cell in (*COUPLED, CONTROL):
                d, seeds = gap_array(report, variant, cell, sigma)
                parts = components(d)
                va, vb, ve = upper_parts(parts)
                m = margin(report, cell, sigma)
                row = {"sigma": sigma, "agent": variant, "cell": cell_key(cell), "seeds": len(seeds), "episodes": d.shape[1],
                       "d_mean": parts["mean"], "crossed95": parts["interval"], "m": m,
                       "components": {k: parts[k] for k in ("var_seed", "var_episode", "var_residual")},
                       "components_upper80": {"var_seed": va, "var_episode": vb, "var_residual": ve}}  # fmt: skip
                if cell == CONTROL:
                    row["control_equivalence_power"] = {str(n): equivalence_power_at_zero(m, va, vb, ve, n, DESIGN_EPISODES) for n in (20, 30, 40, 60)}
                else:
                    effect = (DESIGN_MULTIPLE - 1.0) * m
                    row["design_alternative"] = DESIGN_MULTIPLE * m
                    row["seeds_needed_at_design"] = {str(e): seeds_needed(effect, va, vb, ve, e) for e in EPISODES}
                    observed = parts["mean"] - m
                    row["seeds_needed_at_observed_for_scale"] = {str(e): seeds_needed(observed, va, vb, ve, e) for e in EPISODES}
                rows.append(row)
    return {"file": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name, "sha256": sha,
            "tier": report.get("tier"), "decisions": report["args"]["quarters"], "rows": rows}  # fmt: skip


def count_rule(sized: list[dict]) -> dict:
    needs, capped = [], []
    for block in sized:
        for row in block["rows"]:
            if row["sigma"] != 0.0 or "seeds_needed_at_design" not in row:
                continue
            need = row["seeds_needed_at_design"][str(DESIGN_EPISODES)]
            label = f"{block['file']} {row['agent']} {row['cell']}"
            if need is None or need > CAP:
                capped.append(label)
            else:
                needs.append(need)
    largest = max(needs) if needs else FLOOR
    # a need beyond the cap (or unreachable) sets N to the cap: the capped hypotheses keep their Holm slot at the cap
    n = CAP if capped else min(CAP, max(FLOOR, int(math.ceil(largest / 10.0)) * 10))
    return {"N": n, "largest_need_within_cap": largest, "underpowered_at_cap": capped}


def render(sized: list[dict], rule: dict, script_sha: str) -> str:
    lines = [
        "Value-of-coupling test sizing from dev ablation reports (experiments/size_value_of_coupling.py); dev diagnostics only",
        f"script sha256 {script_sha}",
        f"rule: m_c = {SHARE} x mean(uniform - replanner) per cell and noise; H0 d <= m_c one-sided at {ALPHA_ONE_SIDED:.5f} "
        f"(0.025 / {HYPOTHESES}); design alternative d1 = {DESIGN_MULTIPLE:g} m_c; power {POWER}; seed and episode variances at "
        f"their upper {UPPER:.0%} bounds; N = multiple of 10 at or above the largest need at {DESIGN_EPISODES} episodes, in [{FLOOR}, {CAP}]",
    ]  # fmt: skip
    for block in sized:
        lines.append(f"\n{block['file']}  sha256 {block['sha256']}  tier {block['tier']}  {block['decisions']} decisions")
        for row in block["rows"]:
            ci = row["crossed95"]
            ci_text = f"[{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else "[none]"
            c, u = row["components"], row["components_upper80"]
            head = (f"  noise {row['sigma']} {row['agent']:6} cell {row['cell']:6} n {row['seeds']} x {row['episodes']}: d {row['d_mean']:+.5f} "
                    f"crossed95 {ci_text}, m {row['m']:.5f}; s2 seed/episode/residual {c['var_seed']:.2e}/{c['var_episode']:.2e}/{c['var_residual']:.2e}, "
                    f"upper80 {u['var_seed']:.2e}/{u['var_episode']:.2e}")  # fmt: skip
            if "seeds_needed_at_design" in row:
                need = ", ".join(f"{e} ep {row['seeds_needed_at_design'][str(e)]}" for e in EPISODES)
                scale = ", ".join(f"{e} ep {row['seeds_needed_at_observed_for_scale'][str(e)]}" for e in EPISODES)
                lines.append(f"{head}; seeds at d1 = {row['design_alternative']:.5f}: {need}; at the observed d (scale only): {scale}")
            else:
                eq = ", ".join(f"n {n} {p:.3f}" for n, p in row["control_equivalence_power"].items())
                lines.append(f"{head}; control: power of the 90% interval inside +/- m at d = 0, {DESIGN_EPISODES} episodes: {eq}")
    lines.append(f"\nN by the rule (noise-0 coupled cells only): {rule['N']} seeds x {DESIGN_EPISODES} episodes; largest need within the cap "
                 f"{rule['largest_need_within_cap']}; underpowered at the cap: {rule['underpowered_at_cap'] or 'none'}")  # fmt: skip
    lines.append("Dev SDs size a later preregistration only; the reports were read before this rule was written only as far as "
                 "decisions/2026-12-07.md and the value-of-coupling log record.")  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "test_prep")
    args = parser.parse_args()
    sized = [size_report(p.resolve()) for p in args.reports]
    rule = count_rule(sized)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = render(sized, rule, script_sha)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"vc_sizing_{time.strftime('%Y%m%d_%H%M%S')}"
    for suffix, body in ((".txt", text), (".json", json.dumps({"script_sha256": script_sha, "rule": rule, "reports": sized}, indent=2))):
        with open(args.out / f"{stem}{suffix}", "x", encoding="utf-8", newline="\n") as handle:
            handle.write(body)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
