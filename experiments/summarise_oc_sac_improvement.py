"""Read the 2026-12-06 OC-SAC strengthening launches under the rules fixed in decisions/2026-12-06-oc-sac-improvement.md.

    python experiments/summarise_oc_sac_improvement.py bakeoff --off runs/oc_sac_vs_sac/train_20261205_155023_44580.json \\
        --on runs/oc_sac_improvement/comparators_<id>.json --option n_step=3
    python experiments/summarise_oc_sac_improvement.py table --off runs/oc_sac_vs_sac/train_20261205_155023_44580.json \\
        --on runs/oc_sac_improvement/comparators_<id>.json

bakeoff: one shared option on (--on, a train_comparators.py report with oc-sac and sac) against off (--off, L1, a
train_agent.py report), per agent, paired by seed at noise 0. d_F is the per-seed expected failure rate (the mean over
the evaluation episodes) on minus off; d_S the mean of learning-curve windows 1-6 (the first 150 training episodes)
on minus off; each with its 95% t-interval. Final "better" / "worse" / "neutral" and sample efficiency "faster" /
"slower" / "neutral" follow the interval's side of 0; the option is kept only if, for both agents, it is neither worse
nor slower and is better or faster, and no run diverged with it on. Validity: equal platform fingerprints, and equal
initial weight hashes unless the option adds parameters (critic_norm). Beside it, descriptive: the IQM of the
differences, the probability that the option-on run fails less, runs learned and the OC-SAC minus SAC difference with
the option on and off.

table: the comparator launch (--on, reference oc-sac) with SAC's row taken from L1 (--off) by seed. Check (a): every
oc-sac run of --on has L1's per-seed failure rate and final weight hash. Rows: mean with its 95% t-interval, IQM, runs
learned (more than half the replanner's gain over uniform, the baselines of --on) and diverged runs, in the sampled
and the most-probable-drug evaluation; each comparator's paired difference from oc-sac with its 95% t-interval, IQM
and probability of improvement, in both modes; mech-sac minus oc-sac also as two one-sided tests at margin 0.01 (line
B's m), "equivalent within m" or "not shown equivalent"; and state-sac minus sac, its control at the same action
temperature. Descriptive only.

Each reading is written as a new text file and a JSON file under runs/oc_sac_improvement/ (scripts add files there;
nothing is rewritten), headed by the SHA-256 of every report it read.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_agent import REPLANNER, iqm, probability_of_improvement  # noqa: E402

from ocmdp.eval.vv import aggregate  # noqa: E402
from stats import equivalent  # noqa: E402

AGENTS = ("oc-sac", "sac")
EQUIVALENCE_MARGIN = 0.01  # line B's m, the margin of the only equivalence test this project has preregistered
EARLY_WINDOWS = 6  # learning-curve windows 1-6: training episodes 1-150, the first 6000 decisions at 40 quarters an episode
OUT = Path("runs/oc_sac_improvement")


def interval(values) -> list[float]:
    agg = aggregate(values)
    half = agg["ci95"] if agg["ci95"] is not None else float("nan")
    return [agg["mean"] - half, agg["mean"] + half]


def side(ci: list[float], below: str, above: str) -> str:
    if ci[1] < 0:
        return below
    if ci[0] > 0:
        return above
    return "neutral"


def runs_by_seed(report: dict, variant: str, sigma: float = 0.0) -> dict[int, dict]:
    return {r["seed"]: r for r in report["runs"] if r["variant"] == variant and r["sigma"] == sigma}


def rate(run: dict) -> float:
    return float(np.mean(run["expected_failure_rate"]))


def argmax_rate(run: dict) -> float:
    return float(np.mean(run["argmax"]["expected_failure_rate"]))


def paired(runs: dict[int, dict], reference: dict[int, dict]) -> dict | None:
    """runs minus reference by seed, over the seeds where neither diverged, in both evaluation modes."""
    seeds = sorted(s for s in set(runs) & set(reference) if "diverged" not in runs[s] and "diverged" not in reference[s])
    if len(seeds) < 2:
        return None
    d = [rate(runs[s]) - rate(reference[s]) for s in seeds]
    d_argmax = [argmax_rate(runs[s]) - argmax_rate(reference[s]) for s in seeds]
    return {"mean": float(np.mean(d)), "ci95": interval(d), "iqm": iqm(d), "n": len(d), "per_seed": d,
            "probability_fails_less": probability_of_improvement([rate(runs[s]) for s in seeds], [rate(reference[s]) for s in seeds]),
            "argmax": {"mean": float(np.mean(d_argmax)), "ci95": interval(d_argmax), "iqm": iqm(d_argmax)}}  # fmt: skip


def learned(rates, uniform: float, replanner: float) -> int:
    return int(np.sum((uniform - np.asarray(rates)) / (uniform - replanner) > 0.5))


def baselines(report: dict, sigma: float = 0.0) -> tuple[float, float]:
    b = report["baselines"][str(sigma)]
    b = b.get("baselines", b)
    return float(np.mean(b["uniform"]["expected_failure_rate"])), float(np.mean(b[REPLANNER]["expected_failure_rate"]))


def bakeoff(off: dict, on: dict, option: str) -> dict:
    out = {"option": option, "fingerprints_equal": off["platform_fingerprint"] == on["platform_fingerprint"], "agents": {}}
    uniform, replanner = baselines(on)
    diverged_on = 0
    for agent in AGENTS:
        off_runs, on_all = runs_by_seed(off, agent), runs_by_seed(on, agent)
        diverged_on += sum(1 for r in on_all.values() if "diverged" in r)
        on_runs = {s: r for s, r in on_all.items() if "diverged" not in r}
        seeds = sorted(set(off_runs) & set(on_runs))
        d_final = [rate(on_runs[s]) - rate(off_runs[s]) for s in seeds]
        d_early = [float(np.mean(on_runs[s]["learning_curve"][:EARLY_WINDOWS]) - np.mean(off_runs[s]["learning_curve"][:EARLY_WINDOWS])) for s in seeds]
        final_ci, early_ci = interval(d_final), interval(d_early)
        out["agents"][agent] = {
            "seeds": seeds,
            "initial_weights_equal": all(on_runs[s]["parameter_sha256"]["initial"] == off_runs[s]["parameter_sha256"]["initial"] for s in seeds),
            "off_mean": float(np.mean([rate(off_runs[s]) for s in seeds])), "on_mean": float(np.mean([rate(on_runs[s]) for s in seeds])),
            "d_final": {"mean": float(np.mean(d_final)), "ci95": final_ci, "iqm": iqm(d_final), "per_seed": d_final},
            "d_early": {"mean": float(np.mean(d_early)), "ci95": early_ci, "iqm": iqm(d_early), "per_seed": d_early},
            "final": side(final_ci, "better", "worse"), "sample_efficiency": side(early_ci, "faster", "slower"),
            "probability_on_fails_less": probability_of_improvement([rate(on_runs[s]) for s in seeds], [rate(off_runs[s]) for s in seeds]),
            "runs_learned_off": learned([rate(off_runs[s]) for s in seeds], uniform, replanner),
            "runs_learned_on": learned([rate(on_runs[s]) for s in seeds], uniform, replanner),
            "diverged_on": sum(1 for r in on_all.values() if "diverged" in r),
        }  # fmt: skip
    gains = [a["final"] == "better" or a["sample_efficiency"] == "faster" for a in out["agents"].values()]
    harms = [a["final"] == "worse" or a["sample_efficiency"] == "slower" for a in out["agents"].values()]
    out["keep"] = all(gains) and not any(harms) and diverged_on == 0
    for label, report in (("off", off), ("on", on)):
        oc, sa = runs_by_seed(report, "oc-sac"), runs_by_seed(report, "sac")
        seeds = sorted(s for s in set(oc) & set(sa) if "diverged" not in oc[s] and "diverged" not in sa[s])
        d = [rate(oc[s]) - rate(sa[s]) for s in seeds]
        out[f"oc_sac_minus_sac_{label}"] = {"mean": float(np.mean(d)), "ci95": interval(d), "iqm": iqm(d), "n": len(d)}
    return out


def table(off: dict, on: dict) -> dict:
    reference = runs_by_seed(on, "oc-sac")
    l1_oc = runs_by_seed(off, "oc-sac")
    check_a = all(s in l1_oc and rate(r) == rate(l1_oc[s]) and r["parameter_sha256"]["final"] == l1_oc[s]["parameter_sha256"]["final"]
                  for s, r in reference.items())  # fmt: skip
    uniform, replanner = baselines(on)
    rows = {"oc-sac": reference, "sac (from L1)": runs_by_seed(off, "sac")}
    rows.update({v: runs_by_seed(on, v) for v in on["variants"] if v != "oc-sac"})
    out = {"check_a_oc_sac_reproduces_L1": check_a, "uniform": uniform, "replanner": replanner, "rows": {}}
    for name, runs in rows.items():
        done = {s: r for s, r in runs.items() if "diverged" not in r}
        if not done:
            out["rows"][name] = {"runs": len(runs), "diverged": len(runs), "runs_learned": 0, "minus_oc_sac": None}
            continue
        rates, argmax_rates = [rate(r) for r in done.values()], [argmax_rate(r) for r in done.values()]
        out["rows"][name] = {
            "mean": float(np.mean(rates)), "ci95": interval(rates), "iqm": iqm(rates), "runs_learned": learned(rates, uniform, replanner),
            "argmax_mean": float(np.mean(argmax_rates)), "argmax_ci95": interval(argmax_rates),
            "argmax_runs_learned": learned(argmax_rates, uniform, replanner), "runs": len(runs), "diverged": len(runs) - len(done),
            "minus_oc_sac": None if name == "oc-sac" else paired(runs, reference),
        }  # fmt: skip
    mech = out["rows"].get("mech-sac", {}).get("minus_oc_sac")
    out["mech_sac_equivalence"] = None if mech is None else equivalent(mech["per_seed"], EQUIVALENCE_MARGIN)
    if "state-sac" in rows:
        out["state_sac_minus_sac"] = paired(rows["state-sac"], rows["sac (from L1)"])
    return out


def _fmt(ci: list[float]) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def lines_for(kind: str, result: dict, sources: list[str]) -> list[str]:
    lines = [f"OC-SAC strengthening, {kind} reading (rule: decisions/2026-12-06-oc-sac-improvement.md); dev diagnostic, not a result", *sources]
    if kind == "bakeoff":
        lines.append(f"option {result['option']}; platform fingerprints equal: {result['fingerprints_equal']}")
        for agent, a in result["agents"].items():
            lines.append(f"  {agent}: off {a['off_mean']:.4f}, on {a['on_mean']:.4f}; d_final {a['d_final']['mean']:+.4f} {_fmt(a['d_final']['ci95'])}"
                         f" IQM {a['d_final']['iqm']:+.4f} -> {a['final']}; d_early {a['d_early']['mean']:+.4f} {_fmt(a['d_early']['ci95'])}"
                         f" -> {a['sample_efficiency']}; P(on fails less) {a['probability_on_fails_less']:.2f}; learned off {a['runs_learned_off']}"
                         f" on {a['runs_learned_on']}/{len(a['seeds'])}; diverged on {a['diverged_on']}; initial weights equal {a['initial_weights_equal']}")  # fmt: skip
        for label in ("off", "on"):
            d = result[f"oc_sac_minus_sac_{label}"]
            lines.append(f"  oc-sac minus sac, option {label}: {d['mean']:+.4f} {_fmt(d['ci95'])} IQM {d['iqm']:+.4f} (n {d['n']})")
        lines.append(f"  keep: {result['keep']}")
    else:
        lines.append(f"check (a) oc-sac reproduces L1: {result['check_a_oc_sac_reproduces_L1']}")
        lines.append(f"  uniform {result['uniform']:.4f}, replanner {result['replanner']:.4f}")
        for name, r in result["rows"].items():
            if "mean" not in r:
                lines.append(f"  {name:16} every run diverged ({r['diverged']}/{r['runs']})")
                continue
            line = (f"  {name:16} sampled {r['mean']:.4f} {_fmt(r['ci95'])} IQM {r['iqm']:.4f} learned {r['runs_learned']}/{r['runs']}"
                    f" diverged {r['diverged']}; argmax {r['argmax_mean']:.4f} {_fmt(r['argmax_ci95'])} learned {r['argmax_runs_learned']}")
            if r["minus_oc_sac"]:
                m = r["minus_oc_sac"]
                line += (f"; minus oc-sac {m['mean']:+.4f} {_fmt(m['ci95'])} IQM {m['iqm']:+.4f} P(fails less) {m['probability_fails_less']:.2f},"
                         f" argmax {m['argmax']['mean']:+.4f} {_fmt(m['argmax']['ci95'])}")
            lines.append(line)
        eq = result["mech_sac_equivalence"]
        if eq is not None:
            lines.append(f"  mech-sac minus oc-sac, two one-sided tests at margin {eq['margin']}: 90% interval {_fmt(eq['ci90'])} ->"
                         f" {'equivalent within m' if eq['equivalent'] else 'not shown equivalent'}")
        d = result.get("state_sac_minus_sac")
        if d:
            lines.append(f"  state-sac minus sac (L1), same action temperature: {d['mean']:+.4f} {_fmt(d['ci95'])} IQM {d['iqm']:+.4f},"
                         f" argmax {d['argmax']['mean']:+.4f} {_fmt(d['argmax']['ci95'])}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("bakeoff", "table"))
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--option", help="the option the on report sets, as KEY=VALUE (bakeoff only)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.kind == "bakeoff" and not args.option:
        parser.error("bakeoff needs --option")
    off, on = json.loads(args.off.read_text()), json.loads(args.on.read_text())
    result = bakeoff(off, on, args.option) if args.kind == "bakeoff" else table(off, on)
    sources = [f"{p.as_posix()} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}" for p in (args.off, args.on)]
    result["sources"] = sources
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{args.kind}_{args.option.replace('=', '-')}_{stamp}" if args.kind == "bakeoff" else f"table_{stamp}"
    args.out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines_for(args.kind, result, sources)) + "\n"
    for suffix, body in ((".txt", text), (".json", json.dumps(result, indent=2))):
        path = args.out / f"{name}{suffix}"
        if path.exists():
            raise FileExistsError(f"{path} exists; a reading is never rewritten")
        path.write_text(body, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
