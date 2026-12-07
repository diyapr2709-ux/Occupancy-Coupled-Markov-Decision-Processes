"""Split a matched-temperature OC-SAC minus SAC difference into an actor-space and a critic-side part (C-27's rule).

    .venv/bin/python experiments/read_critic_split.py --with-critic-entropy runs/train/train_<Z>.json \\
        --without-critic-entropy runs/train/train_<ZK>.json

The two reports are the same cell (instance, temperature, decisions, seeds, noise levels, evaluation episodes), the first
with the critic's entropy term on (critic_entropy 1, the default) and the second with it off (critic_entropy 0). With the
term off the two agents' critic targets carry no entropy bonus, so they differ only in the actor's entropy space:
- A = d_ZK (OC-SAC minus SAC without the critic term): the actor-space effect;
- C = d_Z - d_ZK, per seed and episode: what the critic's entropy term adds, interaction included.
Per noise level, paired by seed and episode, each with its method-of-moments crossed 95% interval (experiments/
crossed_design.py) and the 95% t-interval over seeds beside it; also d_Z, and each agent's change from Z to ZK. Validity,
checked first: equal evaluation episode seeds and platform fingerprints, and equal initial weight hashes on every seed
per agent; otherwise the pair is not read. Non-learning flag: either agent learned on fewer than half its runs in either
report at that noise level -> nothing is attributed. Readings and the joint sentence are those fixed in
decisions/2026-12-07-results-critique.md, C-27. Output: a new text file under runs/results_critique/.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import components  # noqa: E402
from stats import t_interval  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ("oc-sac", "sac")
REPLANNER = "oracle[replans every quarter]"


def per_seed(report: dict, variant: str, sigma: float) -> dict[int, dict]:
    return {r["seed"]: r for r in report["runs"] if r["variant"] == variant and float(r["sigma"]) == sigma and "diverged" not in r}


def side(interval: list[float] | None, below: str, above: str, inside: str) -> str:
    if interval is None:
        return inside
    return below if interval[1] < 0 else above if interval[0] > 0 else inside


def summary(d: np.ndarray) -> dict:
    t = t_interval(d.mean(axis=1))
    parts = components(d)
    return {"mean": float(d.mean()), "t95": [t["mean"] - t["half_width"], t["mean"] + t["half_width"]], "crossed95": parts["interval"]}


def joint(actor: str, critic: str) -> str:
    a, c = not actor.startswith("no "), not critic.startswith("no ")
    if a and c:
        return "both the actor's entropy space and the critic's entropy term contribute"
    if a:
        return "actor-space"
    if c:
        return "critic-side"
    return "neither part shown at this resolution"


def read_pair(with_term: dict, without_term: dict, sigma: float) -> dict:
    runs = {(name, v): per_seed(report, v, sigma) for name, report in (("Z", with_term), ("ZK", without_term)) for v in AGENTS}
    seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
    hashes = {v: sum(runs[("Z", v)][s]["parameter_sha256"]["initial"] == runs[("ZK", v)][s]["parameter_sha256"]["initial"] for s in seeds)
              for v in AGENTS}  # fmt: skip
    rates = {k: np.array([r[s]["expected_failure_rate"] for s in seeds], dtype=float) for k, r in runs.items()}
    d_z, d_zk = rates[("Z", "oc-sac")] - rates[("Z", "sac")], rates[("ZK", "oc-sac")] - rates[("ZK", "sac")]
    learned = {(name, v): report["summary"][str(sigma)][v]["runs_learned"] for name, report in (("Z", with_term), ("ZK", without_term)) for v in AGENTS}
    runs_total = {(name, v): report["summary"][str(sigma)][v]["runs"] for name, report in (("Z", with_term), ("ZK", without_term)) for v in AGENTS}
    shares = {}
    for name, report in (("Z", with_term), ("ZK", without_term)):
        base = report["baselines"][str(sigma)]
        u, rp = (float(np.mean(base[k]["expected_failure_rate"])) for k in ("uniform", REPLANNER))
        for v in AGENTS:
            shares[(name, v)] = np.quantile((u - rates[(name, v)].mean(axis=1)) / (u - rp), [0, 0.25, 0.5, 0.75, 1])
    out = {
        "seeds": len(seeds), "initial_hashes_equal": hashes,
        "d_Z": summary(d_z), "A": summary(d_zk), "C": summary(d_z - d_zk),
        "change": {v: summary(rates[("ZK", v)] - rates[("Z", v)]) for v in AGENTS},
        "learned": learned, "runs": runs_total, "shares": shares,
        "non_learning": any(2 * learned[k] < runs_total[k] for k in learned),
    }  # fmt: skip
    out["A_reading"] = side(out["A"]["crossed95"], "actor-space effect, OC-SAC lower", "actor-space effect, OC-SAC higher",
                            "no actor-space effect shown")  # fmt: skip
    out["C_reading"] = side(out["C"]["crossed95"], "critic-side effect lowers OC-SAC minus SAC", "critic-side effect raises it",
                            "no critic-side effect shown")  # fmt: skip
    out["joint"] = "comparison with a non-learning agent: nothing attributed" if out["non_learning"] else joint(out["A_reading"], out["C_reading"])
    return out


def fmt(block: dict) -> str:
    ci = block["crossed95"]
    return (f"{block['mean']:+.5f} crossed95 " + ("[no spread]" if ci is None else f"[{ci[0]:+.5f}, {ci[1]:+.5f}]")
            + f" (t95 [{block['t95'][0]:+.5f}, {block['t95'][1]:+.5f}])")  # fmt: skip


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-critic-entropy", required=True)
    parser.add_argument("--without-critic-entropy", required=True)
    args = parser.parse_args(argv)
    paths = (Path(args.with_critic_entropy), Path(args.without_critic_entropy))
    raws = [p.read_bytes() for p in paths]
    with_term, without_term = (json.loads(r) for r in raws)
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lines = ["Actor-space and critic-side split of a matched-temperature gap (experiments/read_critic_split.py; rule: C-27); "
             "dev diagnostic, not a result", f"script sha256 {script}"]
    lines += [f"{p.name} sha256 {hashlib.sha256(r).hexdigest()} set {' '.join(json.loads(r)['args'].get('set') or [])}" for p, r in zip(paths, raws)]
    valid = (with_term.get("evaluation_episode_seeds") == without_term.get("evaluation_episode_seeds")
             and with_term.get("platform_fingerprint") == without_term.get("platform_fingerprint"))  # fmt: skip
    lines.append(f"evaluation episodes and platform fingerprint equal: {valid}")
    separated = 0
    for sigma in sorted(set(map(float, with_term["args"]["sigmas"])) & set(map(float, without_term["args"]["sigmas"]))):
        pair = read_pair(with_term, without_term, sigma)
        ok = valid and all(n == pair["seeds"] for n in pair["initial_hashes_equal"].values())
        learned = ", ".join(f"{k[1]} {k[0]} {pair['learned'][k]}/{pair['runs'][k]}" for k in pair["learned"])
        shares = "; ".join(f"{k[1]} {k[0]} " + " ".join(f"{q:.2f}" for q in pair["shares"][k]) for k in pair["shares"])
        lines.append(f"noise {sigma}: {pair['seeds']} seeds; initial hashes equal {pair['initial_hashes_equal']}; runs learned {learned}")
        lines.append(f"  share of the replanner's gain quantiles: {shares}")
        lines.append(f"  d_Z (critic term on) {fmt(pair['d_Z'])}")
        if not ok:
            lines.append("  NOT READ: the validity check failed")
            continue
        lines.append(f"  A = d_ZK (critic term off) {fmt(pair['A'])} -> {pair['A_reading']}")
        lines.append(f"  C = d_Z - d_ZK {fmt(pair['C'])} -> {pair['C_reading']}")
        for v in AGENTS:
            lines.append(f"  {v}, ZK minus Z: {fmt(pair['change'][v])}")
        lines.append(f"  joint: {pair['joint']}")
        separated += sum(not r.startswith("no ") for r in (pair["A_reading"], pair["C_reading"])) if not pair["non_learning"] else 0
    lines.append(f"separated intervals among the attributed quantities: {separated} (unadjusted)")
    out = ROOT / "runs" / "results_critique"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"critic_split_{paths[1].stem}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    text = "\n".join(lines) + "\n"
    with open(target, "x", encoding="utf-8") as handle:  # never overwrite anything under runs/
        handle.write(text)
    sys.stdout.write(text + f"written {target.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
