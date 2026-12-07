"""Stage 0 of the noise-gap diagnosis (decisions/2026-12-06-oc-sac-improvement.md): readings from existing reports only.

    python experiments/diagnose_noise_gap.py --z1 <24k alpha 0> --z2 <24k 0.1> --z5 <24k selections> --z6 <48k alpha 0> \\
        --z7 <48k 0.1> --z10 <48k selections> --zc1c <48k comparators with double-dqn and m-dqn>

S0a, training length: per agent and cell, the 48k minus the 24k per-seed expected failure rate at noise 0.2 (noise 0
beside it), paired by seed; "degrades with length" if the 95% t-interval lies above 0, "improves" if below, "no
evidence" otherwise. S0b, entropy: the alpha-0 run (both agents are the same run there) minus Double-DQN at noise 0.2,
paired by seed; "the gap does not need the entropy bonus" if the interval lies above 0, otherwise "the bonus stays a
candidate"; beside it the same against Munchausen-DQN and every agent's per-seed rate minus the myopic greedy
heuristic's mean on the same episodes. S0c, sampling: most probable drug minus sampled per seed. Every input must share
the evaluation episodes, the platform fingerprint and the seeds, or the script refuses. Writes a new text and JSON file
under runs/oc_sac_improvement/, headed by the SHA-256 of every report read; nothing here is a result.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocmdp.eval.vv import aggregate  # noqa: E402

NOISE = 0.2


def per_seed(report: dict, variant: str, sigma: float, mode: str = "sampled") -> dict[int, float]:
    out = {}
    for r in report["runs"]:
        if r["variant"] == variant and r["sigma"] == sigma and "diverged" not in r:
            rates = r["expected_failure_rate"] if mode == "sampled" else r["argmax"]["expected_failure_rate"]
            out[r["seed"]] = float(np.mean(rates))
    return out


def interval(values) -> dict:
    agg = aggregate(values)
    return {"mean": agg["mean"], "ci95": [agg["mean"] - agg["ci95"], agg["mean"] + agg["ci95"]], "n": len(values)}


def difference(a: dict[int, float], b: dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    return interval([a[s] - b[s] for s in seeds])


def side(ci: list[float], above: str, below: str, neither: str) -> str:
    return above if ci[0] > 0 else below if ci[1] < 0 else neither


def check_compatible(reports: dict[str, dict]) -> None:
    first = next(iter(reports.values()))
    for name, report in reports.items():
        for key in ("evaluation_episode_seeds", "platform_fingerprint"):
            if report.get(key) != first.get(key):
                raise ValueError(f"{name} differs from the others in {key}")
        if sorted(report["args"]["seeds"]) != sorted(first["args"]["seeds"]):
            raise ValueError(f"{name} trained on other seeds")


def diagnose(reports: dict[str, dict]) -> dict:
    out = {"S0a_length": {}, "S0b_entropy": {}, "S0c_sampling": {}}
    for cell, short, long in (("alpha 0", "z1", "z6"), ("both 0.1", "z2", "z7"), ("val selections", "z5", "z10")):
        for agent in ("oc-sac", "sac"):
            for sigma in (NOISE, 0.0):
                d = difference(per_seed(reports[long], agent, sigma), per_seed(reports[short], agent, sigma))
                d["reading"] = side(d["ci95"], "degrades with length", "improves", "no evidence")
                out["S0a_length"][f"{cell} | {agent} | noise {sigma}"] = d
    alpha0 = per_seed(reports["z6"], "oc-sac", NOISE)
    greedy = float(np.mean(reports["z6"]["baselines"][str(NOISE)]["greedy"]["expected_failure_rate"]))
    for comparator in ("double-dqn", "m-dqn"):
        d = difference(alpha0, per_seed(reports["zc1c"], comparator, NOISE))
        if comparator == "double-dqn":
            d["reading"] = side(d["ci95"], "the gap does not need the entropy bonus", "alpha-0 SAC fails less", "the bonus stays a candidate")
        out["S0b_entropy"][f"alpha-0 SAC minus {comparator}"] = d
    out["S0b_entropy"]["greedy_mean"] = greedy
    rows = {"alpha-0 SAC (z6)": alpha0, "oc-sac 0.03 (z10)": per_seed(reports["z10"], "oc-sac", NOISE),
            "sac 0.1 (z10)": per_seed(reports["z10"], "sac", NOISE), "double-dqn (zc1c)": per_seed(reports["zc1c"], "double-dqn", NOISE),
            "m-dqn (zc1c)": per_seed(reports["zc1c"], "m-dqn", NOISE)}  # fmt: skip
    for name, rates in rows.items():
        out["S0b_entropy"][f"{name} minus greedy"] = interval([v - greedy for v in rates.values()])
    for name, key in (("oc-sac 0.03 (z10)", ("z10", "oc-sac")), ("sac 0.1 (z10)", ("z10", "sac")), ("alpha-0 SAC (z6)", ("z6", "oc-sac"))):
        report, agent = reports[key[0]], key[1]
        out["S0c_sampling"][name] = difference(per_seed(report, agent, NOISE, "argmax"), per_seed(report, agent, NOISE))
    return out


def _fmt(d: dict) -> str:
    return f"{d['mean']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] (n {d['n']})"


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("z1", "z2", "z5", "z6", "z7", "z10", "zc1c"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/oc_sac_improvement"))
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in ("z1", "z2", "z5", "z6", "z7", "z10", "zc1c")}
    reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
    check_compatible(reports)
    result = diagnose(reports)
    lines = ["Noise-gap diagnosis, stage 0 (rules: decisions/2026-12-06-oc-sac-improvement.md); dev diagnostic, not a result"]
    lines += [f"{name}: {p.as_posix()} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}" for name, p in paths.items()]
    lines.append("S0a, 48k minus 24k, paired by seed:")
    lines += [f"  {k}: {_fmt(d)} -> {d['reading']}" for k, d in result["S0a_length"].items()]
    lines.append(f"S0b, noise {NOISE} (myopic greedy mean on these episodes {result['S0b_entropy']['greedy_mean']:.5f}):")
    lines += [f"  {k}: {_fmt(d)}" + (f" -> {d['reading']}" if "reading" in d else "") for k, d in result["S0b_entropy"].items() if k != "greedy_mean"]
    lines.append(f"S0c, noise {NOISE}, most probable drug minus sampled:")
    lines += [f"  {k}: {_fmt(d)}" for k, d in result["S0c_sampling"].items()]
    result["sources"] = {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in paths.items()}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    for suffix, body in ((".txt", text), (".json", json.dumps(result, indent=2))):
        path = args.out / f"noise_gap_stage0_{stamp}{suffix}"
        if path.exists():
            raise FileExistsError(f"{path} exists; a reading is never rewritten")
        path.write_text(body, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
