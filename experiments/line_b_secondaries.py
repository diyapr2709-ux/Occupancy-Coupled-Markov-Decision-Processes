"""Line B's preregistered secondaries that experiments/score_line_b.py does not print, from the same test reports.

    python experiments/line_b_secondaries.py --selection runs/val_selection/selection_48000.txt \
        --prereg preregistrations/2026-11-29-line-b-primary.yaml \
        --predictions runs/predict/<one file per arm>.json ... --reports runs/train/<test report>.json ...

The frozen scorer prints the primary verdict, the noise-0.2 contrast, each agent's share of the
replanner's gain and the matched arms' Holm reading. The preregistration's secondary_metrics name
further quantities that it does not print; this script prints them from the same reports, with the
scorer's own report checks (score_line_b.check_reports), pairing and imputation, and changes no
verdict:
  - the argmax policy's expected failure rate per agent, and its paired OC-SAC minus SAC difference,
    a diverged run at the pooled worst of the argmax values (max(uniform, the worst completed argmax
    run of either agent));
  - runs learned per agent with a Clopper-Pearson 95% interval, and the exact two-sided McNemar test
    on the seeds where exactly one agent learned ("learned": more than half the every-quarter
    replanner's gain over uniform; a diverged run has not learned);
  - the paired contrast among the seeds where both agents learned;
  - the realised entropy share alpha (mean evaluation entropy - H_floor) / reward_scale per agent, in
    the agent's own entropy space, beside its bias bound alpha (H_max - H_floor) / reward_scale;
  - the paired difference as a share of the uniform-to-replanner gap U - R of the arm's baselines;
  - the mean-field prediction of the difference at noise 0: experiments/predict_entropy_gap.py run at
    the agents' evaluation temperatures (--from-report), one prediction file per arm, accepted only
    when its recorded commit is clean and holds the predictor at the preregistration's pinned SHA-256,
    and "not computed" for an arm whose agents use a critic without entropy (the predictor does not
    model one).
It also prints what the adversarial review of the verdict asked to see under runs/ before any draft
uses it: each agent's headroom above every planner reference the reports evaluate at noise 0, where
OC-SAC's mean would have to sit for d to reach -m, the smallest true difference the primary paired
t-test detects with 80% power at the test's own spread (post hoc, descriptive), and each agent's
share of the replanner's gain in discounted failure.

Every value is descriptive. The printout starts with this script's SHA-256, lists every input's,
and ends with the result as one JSON line; it is written to a new file under --out and never
overwrites one.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_dev_protocol import _own_entropy  # noqa: E402
from score_line_b import check_reports, clopper_pearson, selection_result  # noqa: E402
from stats import t_interval, t_quantile  # noqa: E402
from train_agent import REPLANNER, VARIANTS, iqm, probability_of_improvement  # noqa: E402
from val_selection import MARGIN, SIGMAS, _cell, paired_values  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREDICTOR = "experiments/predict_entropy_gap.py"
POWER = 0.80  # the power at which the smallest detectable difference is stated
LEVEL = 0.05  # the primary test's two-sided level
PLANNER_PREFIX = "oracle"  # every planner reference the reports evaluate: once-planned, one drug per quarter, every-quarter replanner
ALPHA_TOLERANCE = 1e-9  # a prediction's temperatures must equal the report's evaluation temperatures to this


def _interval(values: list[float], level: float = 0.95) -> list[float]:
    ci = t_interval(values, level)
    return [ci["mean"] - ci["half_width"], ci["mean"] + ci["half_width"]]


def summary(values: list[float]) -> dict:
    """Mean, two-sided 95% and 90% t-intervals and the interquartile mean of a list of per-seed values (n >= 2)."""
    return {"n": len(values), "mean": float(np.mean(values)), "ci95": _interval(values), "ci90": _interval(values, 0.90), "iqm": iqm(values)}


def _rates(report: dict, sigma: float) -> tuple[float, float]:
    base = report["baselines"][str(sigma)]
    return float(np.mean(base["uniform"]["expected_failure_rate"])), float(np.mean(base[REPLANNER]["expected_failure_rate"]))


def argmax_values(report: dict, sigma: float, seeds: list[int]) -> tuple[list[float], list[float]]:
    """Per seed, each agent's argmax-policy expected failure rate; a diverged run takes the pooled worst of the argmax values."""
    done = {variant: {run["seed"]: float(np.mean(run["argmax"]["expected_failure_rate"])) for run in report["runs"]
                      if run["variant"] == variant and run["sigma"] == sigma and "diverged" not in run} for variant in VARIANTS}  # fmt: skip
    uniform, _ = _rates(report, sigma)
    worst = max([uniform, *done["oc-sac"].values(), *done["sac"].values()])
    oc, sac = ([done[variant].get(seed, worst) for seed in seeds] for variant in VARIANTS)
    return oc, sac


def mcnemar(oc_only: int, sac_only: int) -> float:
    """Exact two-sided McNemar p from the discordant counts: twice the smaller binomial(b + c, 1/2) tail, at most 1; 1 when no seed is discordant."""
    n = oc_only + sac_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(oc_only, sac_only) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def learned_table(report: dict, sigma: float, seeds: list[int]) -> dict:
    """Runs learned per agent with Clopper-Pearson intervals, the discordant seeds and the McNemar p; None where U - R has no scale."""
    uniform, replanner = _rates(report, sigma)
    if not uniform > replanner:
        return None
    learned = {variant: _cell(report, variant, sigma)[1] for variant in VARIANTS}
    oc_only = sum(learned["oc-sac"][s] and not learned["sac"][s] for s in seeds)
    sac_only = sum(learned["sac"][s] and not learned["oc-sac"][s] for s in seeds)
    out = {variant: {"learned": sum(learned[variant][s] for s in seeds), "of": len(seeds),
                     "ci95": clopper_pearson(sum(learned[variant][s] for s in seeds), len(seeds))} for variant in VARIANTS}  # fmt: skip
    return out | {"oc_sac_only": oc_only, "sac_only": sac_only, "mcnemar_p": mcnemar(oc_only, sac_only),
                  "both": [s for s in seeds if learned["oc-sac"][s] and learned["sac"][s]]}  # fmt: skip


def learned_only(report: dict, sigma: float, seeds: list[int], both: list[int]) -> dict | None:
    """The paired primary-metric difference over the seeds where both agents learned; None below two such seeds."""
    if len(both) < 2:
        return None
    oc, sac = paired_values(report, report, sigma, seeds)
    d = [a - b for seed, a, b in zip(seeds, oc, sac) if seed in both]
    return summary(d) | {"seeds": len(both)}


def _alpha(report: dict, variant: str, sigma: float) -> float:
    """The agent's temperature: its fixed alpha, or for a learned temperature the mean over completed runs of the one at evaluation."""
    config = report["sac_config"][variant]
    if config["temperature"] == "fixed":
        return float(config["alpha"])
    at = [run["alpha_at_evaluation"] for run in report["runs"] if run["variant"] == variant and run["sigma"] == sigma and "diverged" not in run]
    return float(np.mean([a["q50"] if isinstance(a, dict) else a for a in at]))


def entropy_share(report: dict, variant: str, sigma: float) -> dict | None:
    """alpha (mean evaluation entropy - H_floor) / reward_scale in the agent's own entropy space, and the bias bound alpha (H_max - H_floor) / reward_scale."""
    runs = [run for run in report["runs"] if run["variant"] == variant and run["sigma"] == sigma and "diverged" not in run]
    if not runs:
        return None
    floor, maximum = runs[0]["entropy_range"]["floor"], runs[0]["entropy_range"]["maximum"]
    scale, alpha = report["sac_config"][variant]["reward_scale"], _alpha(report, variant, sigma)
    spent = [_own_entropy(run, variant) for run in runs]
    entropy = t_interval(spent) if len(spent) >= 2 else {"mean": spent[0], "half_width": float("nan")}
    return {"alpha": alpha, "mean_entropy": entropy["mean"], "entropy_ci95": [entropy["mean"] - entropy["half_width"], entropy["mean"] + entropy["half_width"]],
            "floor": floor, "maximum": maximum, "realised_share": alpha * (entropy["mean"] - floor) / scale,
            "bound": alpha * (maximum - floor) / scale, "completed": len(spent)}  # fmt: skip


def gap_share(contrast: dict, report: dict, sigma: float) -> dict | None:
    """The paired difference and its intervals divided by the arm's U - R, one constant over seeds (the baselines share the evaluation episodes)."""
    uniform, replanner = _rates(report, sigma)
    if not uniform > replanner:
        return None
    gap = uniform - replanner
    return {"u_minus_r": gap, "mean": contrast["mean"] / gap, "ci95": [x / gap for x in contrast["ci95"]], "ci90": [x / gap for x in contrast["ci90"]]}


def headroom(report: dict, sigma: float, seeds: list[int]) -> dict:
    """Per agent, its mean failure minus each planner reference's mean on the same episodes, with the agent's 95% interval carried over."""
    base = report["baselines"][str(sigma)]
    planners = {name: float(np.mean(base[name]["expected_failure_rate"])) for name in base if name.startswith(PLANNER_PREFIX)}
    out = {}
    for variant in VARIANTS:
        values = [_cell(report, variant, sigma)[0][s] for s in seeds]
        lo, hi = _interval(values)
        mean = float(np.mean(values))
        out[variant] = {name: {"mean": mean - rate, "ci95": [lo - rate, hi - rate], "in_units_of_m": (mean - rate) / MARGIN} for name, rate in planners.items()}
    sac_mean = float(np.mean([_cell(report, "sac", sigma)[0][s] for s in seeds]))
    out["oc_sac_mean_for_d_at_minus_m_minus_replanner"] = sac_mean - MARGIN - planners[REPLANNER]
    return out


def detectable(d: list[float]) -> dict:
    """The smallest true mean difference a two-sided paired t-test at LEVEL detects with POWER, at the observed spread (post hoc, descriptive)."""
    n, sd = len(d), float(np.std(d, ddof=1))
    multiplier = t_quantile(1.0 - LEVEL / 2.0, n - 1) + t_quantile(POWER, n - 1)
    return {"n": n, "sd": sd, "difference": multiplier * sd / math.sqrt(n), "in_units_of_m": multiplier * sd / math.sqrt(n) / MARGIN}


def discounted_share(report: dict, variant: str, sigma: float, seeds: list[int]) -> dict | None:
    """Mean over seeds of (U - agent) / (U - R) in discounted failure; a diverged run takes max(uniform, the agent's own worst completed run)."""
    base = report["baselines"][str(sigma)]
    uniform, replanner = (float(np.mean(base[name]["discounted_failure_rate"])) for name in ("uniform", REPLANNER))
    if not uniform > replanner:
        return None
    runs = {run["seed"]: run for run in report["runs"] if run["variant"] == variant and run["sigma"] == sigma}
    done = {s: float(np.mean(r["discounted_failure_rate"])) for s, r in runs.items() if "diverged" not in r}
    worst = max([uniform, *done.values()])
    shares = [(uniform - done.get(s, worst)) / (uniform - replanner) for s in seeds]
    return {"mean": float(np.mean(shares)), "ci95": _interval(shares), "iqm": iqm(shares), "runs": len(shares)}


def evaluation_temperatures(report: dict) -> dict[str, float]:
    """Each agent's evaluation temperature averaged over its runs, as experiments/predict_entropy_gap.py reads it from a report."""
    out = {}
    for variant, mode in (("oc-sac", "class entropy"), ("sac", "drug entropy")):
        at = [r["alpha_at_evaluation"] for r in report["runs"] if r["variant"] == variant and "alpha_at_evaluation" in r]
        out[mode] = float(np.mean([a["q50"] if isinstance(a, dict) else a for a in at]))
    return out


def match_prediction(prediction: dict, report: dict) -> str | None:
    """Why a prediction file does not belong to a report (None if it does): its source report, class sizes, temperatures and clean commit."""
    source = Path(str(prediction.get("args", {}).get("from_report") or "")).name
    if source != Path(report["_path"]).name:
        return f"made from {source or 'no report'}, not {Path(report['_path']).name}"
    if list(prediction["class_sizes"]) != list(report["class_structure"]["class_sizes"]):
        return "its class sizes differ from the report's"
    if len(prediction["predictions"]) != 1:
        return "it holds more than one prediction"
    alphas = prediction["predictions"][0]["alphas"]
    if any(abs(alphas[mode] - alpha) > ALPHA_TOLERANCE for mode, alpha in evaluation_temperatures(report).items()):
        return "its temperatures are not the report's evaluation temperatures"
    if prediction.get("git", {}).get("dirty") is not False or not prediction.get("git", {}).get("commit"):
        return "it was not made from a clean commit"
    return None


def predictor_sha256_at(commit: str) -> str | None:
    """SHA-256 of the predictor script as committed at `commit`, or None if the commit or file is not in this repository."""
    shown = subprocess.run(["git", "show", f"{commit}:{PREDICTOR}"], cwd=ROOT, capture_output=True)
    return hashlib.sha256(shown.stdout).hexdigest() if shown.returncode == 0 else None


def _decoupled(report: dict) -> bool:
    return any(report["sac_config"][variant]["critic_entropy"] == 0.0 for variant in VARIANTS)


def secondaries(selection: dict, reports: list[dict], predictions: list[dict], predictor_pin: str, sha_at=predictor_sha256_at) -> tuple[list[str], dict]:
    """The printout lines and the result for every launched arm, after score_line_b.check_reports."""
    arms = check_reports(reports, selection)
    seeds_of = {arm["arm"]: list(arm["seeds"]) for arm in selection["arms"] if arm["launched"]}
    lines, result = [], {"margin": MARGIN, "arms": {}}
    for name, report in arms.items():
        seeds = seeds_of[name]
        arm = {"report": Path(report["_path"]).name, "seeds": [seeds[0], seeds[-1]], "by_noise": {}}
        lines.append(f"arm {name} ({arm['report']}, seeds {seeds[0]}-{seeds[-1]}), descriptive:")
        for sigma in SIGMAS:
            oc, sac = paired_values(report, report, sigma, seeds)
            d = [a - b for a, b in zip(oc, sac)]
            primary = summary(d)
            oc_arg, sac_arg = argmax_values(report, sigma, seeds)
            arg_d = summary([a - b for a, b in zip(oc_arg, sac_arg)]) | {"probability_oc_sac_fails_less": probability_of_improvement(oc_arg, sac_arg),
                                                                         "seeds_oc_sac_lower": int(sum(a < b for a, b in zip(oc_arg, sac_arg)))}  # fmt: skip
            table = learned_table(report, sigma, seeds)
            row = {"argmax": {"oc-sac": summary(oc_arg), "sac": summary(sac_arg), "difference": arg_d}, "learned": table,
                   "learned_only": learned_only(report, sigma, seeds, table["both"]) if table else None,
                   "entropy_share": {v: entropy_share(report, v, sigma) for v in VARIANTS}, "gap_share": gap_share(primary, report, sigma),
                   "discounted_share": {v: discounted_share(report, v, sigma, seeds) for v in VARIANTS}}  # fmt: skip
            if sigma == 0.0:
                row |= {"headroom": headroom(report, sigma, seeds), "detectable": detectable(d)}
            arm["by_noise"][str(sigma)] = row
            lines.extend(_noise_lines(sigma, row, primary))
        arm["mean_field_prediction"] = _prediction(report, predictions, predictor_pin, sha_at, arm["by_noise"]["0.0"], seeds)
        lines.append(_prediction_line(arm["mean_field_prediction"]))
        result["arms"][name] = arm
    return lines, result


def _prediction(report: dict, predictions: list[dict], pin: str, sha_at, row: dict, seeds: list[int]) -> dict:
    if _decoupled(report):
        return {"status": "not computed: an agent's critic carries no entropy, which the predictor does not model"}
    reasons = {p["_path"]: match_prediction(p, report) for p in predictions}
    matching = [p for p in predictions if reasons[p["_path"]] is None]
    if len(matching) != 1:
        return {"status": f"not computed: {len(matching)} prediction files match this report"}
    prediction = matching[0]
    script = sha_at(prediction["git"]["commit"])
    if script != pin:
        return {"status": f"refused: the predictor at {prediction['git']['commit'][:12]} has SHA-256 {script}, not the pinned {pin}"}
    predicted = float(prediction["predictions"][0]["class entropy minus drug entropy"])
    oc, sac = paired_values(report, report, 0.0, seeds)
    measured = summary([a - b for a, b in zip(oc, sac)])
    return {"status": "computed", "file": Path(prediction["_path"]).name, "commit": prediction["git"]["commit"], "alphas": prediction["predictions"][0]["alphas"],
            "predicted": predicted, "measured_mean": measured["mean"], "measured_ci95": measured["ci95"],
            "inside_measured_ci95": measured["ci95"][0] <= predicted <= measured["ci95"][1]}  # fmt: skip


def _f(x: float) -> str:
    return f"{x:+.4f}"


def _ci(ci: list[float]) -> str:
    return f"[{_f(ci[0])}, {_f(ci[1])}]"


def _noise_lines(sigma: float, row: dict, primary: dict) -> list[str]:
    out = [f"  noise {sigma:g}:"]
    for variant in VARIANTS:
        a = row["argmax"][variant]
        out.append(f"    argmax policy, {variant}: mean expected failure rate {a['mean']:.4f}, 95% interval [{a['ci95'][0]:.4f}, {a['ci95'][1]:.4f}] "
                   f"over {a['n']} seeds, IQM {a['iqm']:.4f}")  # fmt: skip
    a = row["argmax"]["difference"]
    out.append(f"    argmax policy, OC-SAC minus SAC: mean {_f(a['mean'])}, 95% interval {_ci(a['ci95'])}, 90% interval {_ci(a['ci90'])}, IQM {_f(a['iqm'])}, "
               f"P(an OC-SAC run fails less than a SAC run) {a['probability_oc_sac_fails_less']:.3f}, OC-SAC lower on {a['seeds_oc_sac_lower']} of {a['n']} seeds")  # fmt: skip
    t = row["learned"]
    if t is None:
        out.append("    runs learned: not computed, the replanner does not fail less than uniform mixing at this noise level")
    else:
        for variant in VARIANTS:
            out.append(f"    runs learned, {variant}: {t[variant]['learned']} of {t[variant]['of']} (95% interval [{t[variant]['ci95'][0]:.3f}, {t[variant]['ci95'][1]:.3f}])")
        out.append(f"    exact McNemar test: seeds where only OC-SAC learned {t['oc_sac_only']}, only SAC {t['sac_only']}, two-sided p = {t['mcnemar_p']:.4f}")
        lo = row["learned_only"]
        out.append("    contrast among seeds where both learned: " + (f"fewer than two such seeds ({len(t['both'])})" if lo is None else
                   f"mean {_f(lo['mean'])}, 95% interval {_ci(lo['ci95'])}, IQM {_f(lo['iqm'])}, over {lo['seeds']} seeds"))  # fmt: skip
    for variant in VARIANTS:
        e = row["entropy_share"][variant]
        out.append(f"    entropy, {variant}: " + ("no completed run" if e is None else
                   f"alpha {e['alpha']:g}, mean evaluation entropy in its own space {e['mean_entropy']:.4f} nats (95% interval "
                   f"[{e['entropy_ci95'][0]:.4f}, {e['entropy_ci95'][1]:.4f}]), H_floor {e['floor']:.4f}, H_max {e['maximum']:.4f}; realised share "
                   f"alpha (entropy - H_floor) / reward_scale = {e['realised_share']:.4f}, bias bound alpha (H_max - H_floor) / reward_scale = {e['bound']:.4f}"))  # fmt: skip
    g = row["gap_share"]
    out.append("    difference as a share of U - R: " + ("not computed, U - R has no scale here" if g is None else
               f"U - R = {g['u_minus_r']:.4f}; mean {_f(g['mean'])}, 95% interval {_ci(g['ci95'])}, 90% interval {_ci(g['ci90'])} "
               f"(the primary metric's mean {_f(primary['mean'])} divided by U - R)"))  # fmt: skip
    for variant in VARIANTS:
        s = row["discounted_share"][variant]
        out.append(f"    share of the replanner's gain in discounted failure, {variant}: " + ("not computed" if s is None else
                   f"mean {s['mean']:.3f}, 95% interval [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}], IQM {s['iqm']:.3f} over {s['runs']} seeds"))  # fmt: skip
    if "headroom" in row:
        h = row["headroom"]
        for variant in VARIANTS:
            for name, x in h[variant].items():
                out.append(f"    headroom, {variant} mean minus {name}: {_f(x['mean'])}, 95% interval {_ci(x['ci95'])}, {x['in_units_of_m']:+.2f} m")
        out.append(f"    for d = -m, OC-SAC's mean would sit {_f(h['oc_sac_mean_for_d_at_minus_m_minus_replanner'])} relative to the every-quarter replanner "
                   f"(negative: below it)")  # fmt: skip
        m = row["detectable"]
        out.append(f"    smallest true difference the primary paired t-test detects at two-sided {LEVEL:g} with {POWER:.0%} power, at this arm's own "
                   f"spread (SD {m['sd']:.5f}, n {m['n']}; post hoc, descriptive): {m['difference']:.4f} ({m['in_units_of_m']:.2f} m)")  # fmt: skip
    return out


def _prediction_line(p: dict) -> str:
    if p["status"] != "computed":
        return f"  mean-field prediction of the noise-0 difference: {p['status']}"
    return (f"  mean-field prediction of the noise-0 difference (experiments/predict_entropy_gap.py at {p['commit'][:12]}, {p['file']}; alphas class "
            f"{p['alphas']['class entropy']:g}, drug {p['alphas']['drug entropy']:g}): predicted {_f(p['predicted'])}; measured mean {_f(p['measured_mean'])}, "
            f"95% interval {_ci(p['measured_ci95'])}; the prediction lies {'inside' if p['inside_measured_ci95'] else 'outside'} that interval (descriptive)")  # fmt: skip


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) | {"_path": str(path)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True, help="the primary arm's preregistration")
    parser.add_argument("--predictions", type=Path, nargs="*", default=[], help="experiments/predict_entropy_gap.py --from-report files, one per arm")
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/line_b"))
    args = parser.parse_args()
    try:
        selection = selection_result(args.selection.read_text(encoding="utf-8"))
        prereg_text = args.prereg.read_text(encoding="utf-8")
        reports = [_load(p) for p in args.reports]
        predictions = [_load(p) for p in args.predictions]
        pin = re.findall(rf"^\s*{re.escape(PREDICTOR)}\s+([0-9a-f]{{64}})\s*$", prereg_text, re.M)
        if len(pin) != 1:
            raise ValueError(f"{args.prereg} must pin {PREDICTOR} once")
        named = {r["prereg_sha256"] for r in reports}
        if _sha256(args.prereg) not in named:
            raise ValueError(f"no report names {args.prereg} (SHA-256 {_sha256(args.prereg)})")
        lines, result = secondaries(selection, reports, predictions, pin[0])
    except (OSError, ValueError, KeyError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    own = _sha256(Path(__file__))
    inputs = [args.selection, args.prereg, *args.reports, *args.predictions]
    header = [f"script experiments/line_b_secondaries.py sha256 {own}",
              "line B's preregistered secondaries the frozen scorer does not print, and the review's derived quantities; every line is descriptive "
              "and changes no verdict; d = OC-SAC minus SAC, lower means OC-SAC fails less"]  # fmt: skip
    footer = [f"input {p.name} sha256 {_sha256(p)}" for p in inputs]
    result |= {"script_sha256": own, "inputs": {p.name: _sha256(p) for p in inputs}}
    text = "\n".join(header + lines + footer + [json.dumps(result)]) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"secondaries_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(text, end="")
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
