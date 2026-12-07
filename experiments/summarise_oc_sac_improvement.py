"""Read the 2026-12-06 OC-SAC strengthening launches under the rules fixed in decisions/2026-12-06-oc-sac-improvement.md.

    python experiments/summarise_oc_sac_improvement.py bakeoff --off runs/oc_sac_vs_sac/train_20261205_155023_44580.json \\
        --on runs/oc_sac_improvement/comparators_<id>.json --option n_step=3
    python experiments/summarise_oc_sac_improvement.py table --off runs/oc_sac_vs_sac/train_20261205_155023_44580.json \\
        --on runs/oc_sac_improvement/comparators_<id>.json

bakeoff: one shared option on (--on, a train_comparators.py report with oc-sac and sac) against off (--off, L1, a
train_agent.py report), per agent, paired by seed at noise 0. d_F is the expected failure rate on minus off per seed and
evaluation episode, with the crossed seeds-and-episodes 95% interval (experiments/crossed_design.py components:
method-of-moments variance components, Satterthwaite df; adopted 2026-12-07 before E1b's outcome, the session's
instruction from the analyst's coverage check); d_S the mean of learning-curve windows 1-6 (the first 150 training
episodes) on minus off, with the 95% t-interval over seeds (training episodes are per seed, not crossed). Final "better" / "worse" / "neutral" and sample efficiency "faster" /
"slower" / "neutral" follow the interval's side of 0; the option is kept only if, for both agents, it is neither worse
nor slower and is better or faster, and no run diverged with it on. Validity: equal platform fingerprints, and equal
initial weight hashes unless the option adds parameters (critic_norm). Beside it, descriptive: the IQM of the
differences, the probability that the option-on run fails less, runs learned and the OC-SAC minus SAC difference with
the option on and off.

table: the comparator launch (--on, reference oc-sac) with SAC's row taken from L1 (--off) by seed. Check (a): every
oc-sac run of --on has L1's per-seed failure rate and final weight hash. Rows: mean with its 95% t-interval over seeds, IQM,
runs learned (more than half the replanner's gain over uniform, the baselines of --on) and diverged runs, in the
sampled and the most-probable-drug evaluation; each comparator's paired difference from oc-sac with its crossed
seeds-and-episodes 95% interval, IQM and probability of improvement, in both modes; mech-sac minus oc-sac also as an
equivalence reading at margin 0.01 (line B's m) on the crossed 90% interval, "equivalent within m" or "not shown
equivalent"; and state-sac minus sac, its control at the same action temperature. Descriptive only.

stage1: the stage-1 output of experiments/evaluate_critic_greedy.py (--on, its JSON) read under the rule in
decisions/2026-12-06-oc-sac-improvement.md with the crossed moments interval (--off, the Double-DQN report): per report,
agent and noise level, g = critic-greedy minus sampled actor and gap = sampled actor minus Double-DQN, per seed and
episode; "actor-limited" if g's 95% interval lies below 0 and mean g <= -0.5 mean gap, "critic-limited" if it contains 0
or lies above 0, "partly actor-limited" otherwise.

stage2: one stage-2 switch on (--on, a train_agent.py report with oc-sac and sac at the val selections) against the
same agents off (--off, Z10), with Double-DQN (--dqn, ZC1c) for the gap, per agent and noise level over the seeds the
on report trained: d = on minus off per seed and episode, gap = off minus Double-DQN, and h = d + gap / 2 = on minus the
midpoint of off and Double-DQN, all with the crossed moments 95% interval (rule revised 2026-12-07 before any stage-2
run, the analyst's critique C-13). At noise 0.2: "closes the gap" if h's interval lies below 0 (half the gap closed,
read with its interval, not at the point estimate); "helps, half not shown" if d's interval lies below 0 but h's does
not; "worse" if d's interval lies above 0; "no evidence" otherwise. At noise 0, non-inferiority: "non-inferior" if the
upper end of d's interval is below +0.001 (NONINFERIORITY_BOUND); otherwise "not shown non-inferior", which bars
adoption whatever noise 0.2 shows. The switch is adopted on a seed block only if it closes the gap for both agents, is
non-inferior at noise 0 for both, and no run diverged. Because seven switches are screened, an adopted switch is rerun
alone on dev seeds 20-39 with the same command and read by the same rule; it enters a draft only if it is adopted
there too. Beside it: OC-SAC minus SAC with the switch on at both noises.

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

from crossed_design import components  # noqa: E402
from ocmdp.eval.vv import aggregate  # noqa: E402
from stats import t_quantile  # noqa: E402

AGENTS = ("oc-sac", "sac")
NONINFERIORITY_BOUND = 0.001  # stage 2 at noise 0: the upper crossed bound of on minus off must lie below this
EQUIVALENCE_MARGIN = 0.01  # line B's m, the margin of the only equivalence test this project has preregistered
EARLY_WINDOWS = 6  # learning-curve windows 1-6: training episodes 1-150, the first 6000 decisions at 40 quarters an episode
OUT = Path("runs/oc_sac_improvement")


def crossed(differences) -> dict:
    """Mean of a (seeds, episodes) array of paired differences with its crossed 95% and 90% intervals (None if degenerate)."""
    parts = components(differences)
    out = {"mean": parts["mean"], "ci95": parts["interval"], "ci90": None, "df": parts["df"], "crossed_se": parts["crossed_se"]}
    if parts["interval"] is not None:
        half90 = t_quantile(0.95, max(parts["df"], 1.0)) * parts["crossed_se"]
        out["ci90"] = [parts["mean"] - half90, parts["mean"] + half90]
    return out


def episodes(run: dict, mode: str = "sampled") -> np.ndarray:
    return np.asarray(run["expected_failure_rate"] if mode == "sampled" else run["argmax"]["expected_failure_rate"], dtype=float)


def interval(values) -> list[float]:
    agg = aggregate(values)
    half = agg["ci95"] if agg["ci95"] is not None else float("nan")
    return [agg["mean"] - half, agg["mean"] + half]


def side(ci: list[float] | None, below: str, above: str) -> str:
    if ci is None:  # identical runs: no spread, the difference is exactly the mean
        return "neutral"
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
    grid = np.array([episodes(runs[s]) - episodes(reference[s]) for s in seeds])
    grid_argmax = np.array([episodes(runs[s], "argmax") - episodes(reference[s], "argmax") for s in seeds])
    sampled, argmax = crossed(grid), crossed(grid_argmax)
    return {"mean": sampled["mean"], "ci95": sampled["ci95"], "ci90": sampled["ci90"], "iqm": iqm(d), "n": len(d), "per_seed": d,
            "probability_fails_less": probability_of_improvement([rate(runs[s]) for s in seeds], [rate(reference[s]) for s in seeds]),
            "argmax": {"mean": argmax["mean"], "ci95": argmax["ci95"], "iqm": iqm(list(grid_argmax.mean(axis=1)))}}  # fmt: skip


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
        final_ci, early_ci = crossed(np.array([episodes(on_runs[s]) - episodes(off_runs[s]) for s in seeds]))["ci95"], interval(d_early)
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
        grid = crossed(np.array([episodes(oc[s]) - episodes(sa[s]) for s in seeds]))
        out[f"oc_sac_minus_sac_{label}"] = {"mean": float(np.mean(d)), "ci95": grid["ci95"], "iqm": iqm(d), "n": len(d)}
    return out


def table(off: dict, on: dict, sigma: float = 0.0) -> dict:
    reference = runs_by_seed(on, "oc-sac", sigma)
    l1_oc = runs_by_seed(off, "oc-sac", sigma)
    check_a = all(s in l1_oc and rate(r) == rate(l1_oc[s]) and r["parameter_sha256"]["final"] == l1_oc[s]["parameter_sha256"]["final"]
                  for s, r in reference.items())  # fmt: skip
    uniform, replanner = baselines(on, sigma)
    rows = {"oc-sac": reference, "sac (from L1)": runs_by_seed(off, "sac", sigma)}
    rows.update({v: runs_by_seed(on, v, sigma) for v in on["variants"] if v != "oc-sac"})
    out = {"noise": sigma, "check_a_oc_sac_reproduces_L1": check_a, "uniform": uniform, "replanner": replanner, "rows": {}}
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
    out["mech_sac_equivalence"] = None if mech is None else {
        "margin": EQUIVALENCE_MARGIN, "ci90": mech["ci90"],
        "equivalent": mech["ci90"] is not None and -EQUIVALENCE_MARGIN < mech["ci90"][0] and mech["ci90"][1] < EQUIVALENCE_MARGIN}
    if "state-sac" in rows:
        out["state_sac_minus_sac"] = paired(rows["state-sac"], rows["sac (from L1)"])
    return out


def stage2(off: dict, on: dict, dqn: dict, option: str) -> dict:
    out = {"option": option, "fingerprints_equal": off["platform_fingerprint"] == on["platform_fingerprint"] == dqn["platform_fingerprint"],
           "agents": {}}  # fmt: skip
    for agent in AGENTS:
        for sigma in (0.2, 0.0):
            on_runs, off_runs = runs_by_seed(on, agent, sigma), runs_by_seed(off, agent, sigma)
            dqn_runs = runs_by_seed(dqn, "double-dqn", sigma)
            diverged = sum(1 for r in on_runs.values() if "diverged" in r)
            seeds = sorted(s for s in on_runs if s in off_runs and s in dqn_runs and all("diverged" not in x[s] for x in (on_runs, off_runs, dqn_runs)))
            on_grid = np.array([episodes(on_runs[s]) for s in seeds])
            off_grid = np.array([episodes(off_runs[s]) for s in seeds])
            dqn_grid = np.array([episodes(dqn_runs[s]) for s in seeds])
            d, gap, h = crossed(on_grid - off_grid), crossed(off_grid - dqn_grid), crossed(on_grid - (off_grid + dqn_grid) / 2)
            if sigma == 0.2:
                if h["ci95"] is not None and h["ci95"][1] < 0:
                    verdict = "closes the gap"
                elif d["ci95"] is not None and d["ci95"][1] < 0:
                    verdict = "helps, half not shown"
                else:
                    verdict = side(d["ci95"], "helps", "worse").replace("neutral", "no evidence")
            else:
                upper = d["ci95"][1] if d["ci95"] is not None else d["mean"]
                verdict = "non-inferior" if upper < NONINFERIORITY_BOUND else "not shown non-inferior"
            out["agents"][f"{agent} | noise {sigma}"] = {"seeds": len(seeds), "diverged_on": diverged, "d": d, "gap": gap, "h": h, "reading": verdict,
                                                         "on_mean": float(np.mean([rate(on_runs[s]) for s in seeds])),
                                                         "off_mean": float(np.mean([rate(off_runs[s]) for s in seeds]))}  # fmt: skip
    rows = out["agents"]
    out["seed_block"] = sorted({s for r in on["runs"] for s in [r["seed"]]})
    out["adopt"] = all(rows[f"{a} | noise 0.2"]["reading"] == "closes the gap" and rows[f"{a} | noise 0.0"]["reading"] == "non-inferior"
                       and rows[f"{a} | noise 0.2"]["diverged_on"] == 0 and rows[f"{a} | noise 0.0"]["diverged_on"] == 0 for a in AGENTS)  # fmt: skip
    for sigma in (0.2, 0.0):
        oc, sa = runs_by_seed(on, "oc-sac", sigma), runs_by_seed(on, "sac", sigma)
        seeds = sorted(s for s in set(oc) & set(sa) if "diverged" not in oc[s] and "diverged" not in sa[s])
        out[f"oc_sac_minus_sac_on_noise_{sigma}"] = crossed(np.array([episodes(oc[s]) - episodes(sa[s]) for s in seeds]))
    return out


def _fmt(ci: list[float] | None) -> str:
    return "[no spread]" if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def stage1(results: dict, dqn: dict) -> dict:
    """Stage 1's reading from evaluate_critic_greedy.py's runs, with the crossed moments interval."""
    dqn_runs = {(r["sigma"], r["seed"]): np.asarray(r["expected_failure_rate"], dtype=float) for r in dqn["runs"]
                if r["variant"] == "double-dqn" and "diverged" not in r}  # fmt: skip
    if not all(r["recomputation_ok"] for r in results["runs"]):
        raise ValueError("a sampled actor did not reproduce its report; nothing is read")
    out = {}
    for key in sorted({(r["report"], r["variant"], r["sigma"]) for r in results["runs"]}):
        rows = sorted((r for r in results["runs"] if (r["report"], r["variant"], r["sigma"]) == key), key=lambda r: r["seed"])
        mode = {m: np.array([r[m] for r in rows], dtype=float) for m in ("sampled", "argmax", "critic-greedy")}
        paired_rows = [r for r in rows if (key[2], r["seed"]) in dqn_runs]
        g = crossed(mode["critic-greedy"] - mode["sampled"])
        gap = crossed(np.array([r["sampled"] for r in paired_rows]) - np.array([dqn_runs[(key[2], r["seed"])] for r in paired_rows]))
        if g["ci95"] is not None and g["ci95"][1] < 0 and g["mean"] <= -0.5 * gap["mean"]:
            verdict = "actor-limited"
        elif g["ci95"] is None or g["ci95"][1] >= 0:
            verdict = "critic-limited"
        else:
            verdict = "partly actor-limited"
        out[" | ".join(map(str, key))] = {**{m: float(v.mean()) for m, v in mode.items()}, "critic_greedy_minus_sampled": g,
                                          "argmax_minus_sampled": crossed(mode["argmax"] - mode["sampled"]),
                                          "sampled_minus_double_dqn": gap, "reading": verdict, "seeds": len(rows)}  # fmt: skip
    return out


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
    elif kind == "stage2":
        lines.append(f"option {result['option']}; platform fingerprints equal: {result['fingerprints_equal']}")
        for key, r in result["agents"].items():
            lines.append(f"  {key}: off {r['off_mean']:.5f}, on {r['on_mean']:.5f} ({r['seeds']} seeds, diverged on {r['diverged_on']});"
                         f" d {r['d']['mean']:+.5f} {_fmt(r['d']['ci95'])}; gap to Double-DQN {r['gap']['mean']:+.5f} {_fmt(r['gap']['ci95'])};"
                         f" h {r['h']['mean']:+.5f} {_fmt(r['h']['ci95'])} -> {r['reading']}")  # fmt: skip
        for sigma in (0.2, 0.0):
            d = result[f"oc_sac_minus_sac_on_noise_{sigma}"]
            lines.append(f"  oc-sac minus sac with the switch on, noise {sigma}: {d['mean']:+.5f} {_fmt(d['ci95'])}")
        lines.append(f"  adopt on seeds {result['seed_block'][0]}-{result['seed_block'][-1]}: {result['adopt']}"
                     " (an adoption on seeds 0-19 enters a draft only if seeds 20-39 adopt it too)")
    elif kind == "stage1":
        for key, r in result.items():
            if key == "sources":
                continue
            g, gap = r["critic_greedy_minus_sampled"], r["sampled_minus_double_dqn"]
            lines.append(f"  {key}: sampled {r['sampled']:.5f}, argmax {r['argmax']:.5f}, critic-greedy {r['critic-greedy']:.5f} ({r['seeds']} seeds);"
                         f" g {g['mean']:+.5f} {_fmt(g['ci95'])}; gap to Double-DQN {gap['mean']:+.5f} {_fmt(gap['ci95'])} -> {r['reading']}")  # fmt: skip
    else:
        lines.append(f"noise {result['noise']}; check (a) oc-sac reproduces the --off report: {result['check_a_oc_sac_reproduces_L1']}")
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
    parser.add_argument("kind", choices=("bakeoff", "table", "stage1", "stage2"))
    parser.add_argument("--dqn", type=Path, help="the Double-DQN report (stage2 only)")
    parser.add_argument("--sigma", type=float, default=0.0, help="the noise level a table reads (table only)")
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--option", help="the option the on report sets, as KEY=VALUE (bakeoff only)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.kind in ("bakeoff", "stage2") and not args.option:
        parser.error(f"{args.kind} needs --option")
    if args.kind == "stage2" and not args.dqn:
        parser.error("stage2 needs --dqn")
    off, on = json.loads(args.off.read_text()), json.loads(args.on.read_text())
    result = {"bakeoff": lambda: bakeoff(off, on, args.option), "table": lambda: table(off, on, args.sigma), "stage1": lambda: stage1(on, off),
              "stage2": lambda: stage2(off, on, json.loads(args.dqn.read_text()), args.option)}[args.kind]()  # fmt: skip
    sources = [f"{p.as_posix()} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}" for p in (args.off, args.on, args.dqn) if p]
    result["sources"] = sources
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{args.kind}_{args.option.replace('=', '-')}_{stamp}" if args.kind in ("bakeoff", "stage2") else f"{args.kind}_{stamp}"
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
