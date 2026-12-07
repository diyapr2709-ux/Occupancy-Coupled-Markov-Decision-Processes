"""Read the equal-class critic control (ZB0) under the rules fixed before it ran, side by side, choosing none after it.

    .venv/bin/python experiments/read_equal_class_control.py runs/train/train_<ZB0>.json

ZB0 is ZB (classes 4 4 4 4 4, both agents at fixed alpha 0.3) with critic_entropy 0. Rules fixed before any ZB0 outcome:
- the governing rule (decisions/2026-12-07.md, about 10:05: the OC-SAC agent adopted the analyst's C-14 rule, the ZA0
  rule for the same construction), at each noise level: both the 95% t-interval over seeds and the 95% moments crossed
  interval of d = OC-SAC minus SAC contain 0 -> "identity holds"; either excludes 0 -> "defect in the equal-class
  identity; ZB is not read until it is explained". Joint reading at noise 0 with ZB: ZB excludes 0 and ZB0 contains 0
  -> ZB's difference comes from the critic's entropy term, not the actor's entropy space;
- the superseded 09:40 rule (decisions/2026-12-06-oc-sac-improvement.md, ZB0), printed for the record only: at noise 0,
  "the offset explains ZB" if the two agents' runs learned differ by at most 4 of 40 and d's crossed 90% interval lies
  inside (-m, m); "not explained by the offset" if OC-SAC learns on at most 28 of 40 while SAC learns on at least 36;
  "undetermined" otherwise.
Beside them: runs learned per agent with the exact McNemar test on the seeds where exactly one agent learned, and each
agent's per-seed share of the every-quarter replanner's gain (quantiles), since "runs learned" thresholds that share at
0.5 and ZB's OC-SAC sat on the threshold (C-14).
Crossed intervals are the method-of-moments ones of experiments/crossed_design.py. Output: a new text file under
runs/results_critique/, headed by the SHA-256 of the report and of this script.
"""

import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import components  # noqa: E402
from stats import t_interval, t_quantile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MARGIN = 0.01
REPLANNER = "oracle[replans every quarter]"


def agent_rule(learned_oc: int, learned_sac: int, crossed90: list[float] | None) -> str:
    if abs(learned_oc - learned_sac) <= 4 and crossed90 is not None and -MARGIN < crossed90[0] and crossed90[1] < MARGIN:
        return "the offset explains ZB"
    if learned_oc <= 28 and learned_sac >= 36:
        return "not explained by the offset"
    return "undetermined"


def analyst_rule(t95: list[float], crossed95: list[float] | None) -> str:
    contains = [lo <= 0.0 <= hi for lo, hi in (t95, crossed95 if crossed95 is not None else t95)]
    if all(contains):
        return "identity holds: ZB's gap is carried by the critic's entropy term"
    return "defect in the equal-class identity; ZB is not read until it is explained"


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value: the binomial test of the discordant seeds against one half."""
    n, k = only_first + only_second, min(only_first, only_second)
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n)


def cell(report: dict, sigma: float) -> dict:
    runs = {v: {r["seed"]: np.asarray(r["expected_failure_rate"], dtype=float) for r in report["runs"]
                if r["variant"] == v and float(r["sigma"]) == sigma and "diverged" not in r} for v in ("oc-sac", "sac")}  # fmt: skip
    seeds = sorted(set(runs["oc-sac"]) & set(runs["sac"]))
    d = np.array([runs["oc-sac"][s] - runs["sac"][s] for s in seeds])
    t = t_interval(d.mean(axis=1))
    parts = components(d)
    crossed90 = None
    if parts["df"] is not None:
        half = t_quantile(0.95, max(parts["df"], 1.0)) * parts["crossed_se"]
        crossed90 = [parts["mean"] - half, parts["mean"] + half]
    summary = report["summary"][str(sigma)]
    base = report["baselines"][str(sigma)]
    uniform, replanner = (float(np.mean(base[k]["expected_failure_rate"])) for k in ("uniform", REPLANNER))
    per_seed_share = {v: {s: (uniform - float(np.mean(x))) / (uniform - replanner) for s, x in runs[v].items()} for v in runs}
    shares = {v: np.quantile(list(per_seed_share[v].values()), [0, 0.25, 0.5, 0.75, 1]) for v in runs}
    only_oc = sum(per_seed_share["oc-sac"][s] > 0.5 and not per_seed_share["sac"][s] > 0.5 for s in seeds)
    only_sac = sum(per_seed_share["sac"][s] > 0.5 and not per_seed_share["oc-sac"][s] > 0.5 for s in seeds)
    return {
        "seeds": len(seeds), "mean": float(d.mean()), "t95": [t["mean"] - t["half_width"], t["mean"] + t["half_width"]],
        "crossed95": parts["interval"], "crossed90": crossed90,
        "learned": {v: summary[v]["runs_learned"] for v in ("oc-sac", "sac")}, "runs": {v: summary[v]["runs"] for v in ("oc-sac", "sac")},
        "shares": shares, "mcnemar": {"only_oc_sac": only_oc, "only_sac": only_sac, "p": mcnemar_exact(only_oc, only_sac)},
    }  # fmt: skip


def interval(ci: list[float] | None) -> str:
    return "[no spread]" if ci is None else f"[{ci[0]:+.5f}, {ci[1]:+.5f}]"


def main(argv: list[str]) -> int:
    path = Path(argv[0])
    raw = path.read_bytes()
    report = json.loads(raw)
    args = report.get("args", {})
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lines = ["Equal-class critic control read under the pre-fixed rules (experiments/read_equal_class_control.py); "
             "dev diagnostic, not a result; no rule is chosen after the outcome",
             f"script sha256 {script}", f"{path.name} sha256 {hashlib.sha256(raw).hexdigest()}",
             f"class sizes {args.get('class_sizes')}, settings {' '.join(args.get('set') or [])}, decisions {args.get('quarters')}"]  # fmt: skip
    for sigma in sorted(float(s) for s in report["summary"]):
        c = cell(report, sigma)
        shares = "; ".join(f"{v} " + " ".join(f"{q:.3f}" for q in c["shares"][v]) for v in ("oc-sac", "sac"))
        lines.append(f"noise {sigma}: d = OC-SAC minus SAC {c['mean']:+.5f} over {c['seeds']} seeds; t95 {interval(c['t95'])}, "
                     f"crossed95 {interval(c['crossed95'])}, crossed90 {interval(c['crossed90'])}; runs learned OC-SAC "
                     f"{c['learned']['oc-sac']}/{c['runs']['oc-sac']}, SAC {c['learned']['sac']}/{c['runs']['sac']} (learned by one agent "
                     f"only: OC-SAC {c['mcnemar']['only_oc_sac']}, SAC {c['mcnemar']['only_sac']}; exact McNemar p {c['mcnemar']['p']:.3g}); "
                     f"share of the replanner's gain quantiles {shares}")  # fmt: skip
        lines.append(f"  governing rule (C-14, adopted about 10:05): {analyst_rule(c['t95'], c['crossed95'])}")
        label = "" if sigma == 0.0 else " (it read noise 0 only; descriptive here)"
        lines.append(f"  superseded 09:40 rule, for the record{label}: {agent_rule(c['learned']['oc-sac'], c['learned']['sac'], c['crossed90'])}")
    out = ROOT / "runs" / "results_critique"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"equal_class_control_{path.stem}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    text = "\n".join(lines) + "\n"
    with open(target, "x", encoding="utf-8") as handle:  # never overwrite anything under runs/
        handle.write(text)
    sys.stdout.write(text + f"written {target.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
