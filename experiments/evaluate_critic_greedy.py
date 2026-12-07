"""Stage 1 of the noise-gap diagnosis (decisions/2026-12-06-oc-sac-improvement.md): is a SAC agent limited by its actor?

    python experiments/evaluate_critic_greedy.py runs/train/train_<stamp>_<pid>.json [...] --dqn-report runs/train/comparators_<id>.json

Every final checkpoint of the SAC-family runs in the given reports is rebuilt and rolled out three ways on the
evaluation episodes its report records: its sampled actor, its actor's most probable drug, and its critic's greedy
drug (argmax over drugs of min(q1, q2) at the quarter's first decision, given to the whole quarter through the
constraint filter, as every agent gives its drug). The sampled actor must reproduce the report's per-episode failure
rates to 1e-9 before anything else is read, which checks the loader and the harness.

Reading, per report, agent and noise level, fixed before any of it was computed: g = critic-greedy minus sampled actor,
and gap = sampled actor minus the Double-DQN run of --dqn-report, both per seed and evaluation episode and paired;
intervals are the crossed seeds-and-episodes bootstrap (train_agent.two_level_bootstrap_ci95: seeds and episodes
resampled independently, 10 000 resamples at seed 0), since every agent meets the same episodes. "actor-limited" if
g's 95% interval lies below 0 and mean g <= -0.5 mean gap, "critic-limited" if g's interval contains 0 or lies above
0, "partly actor-limited" otherwise. The Double-DQN report must share the seeds, evaluation episodes and platform
fingerprint. Writes a new text and JSON file under --out (default runs/oc_sac_improvement/); a dev diagnostic only.
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_checkpoints import _rollouts, build_env, final_checkpoints  # noqa: E402
from train_agent import two_level_bootstrap_ci95  # noqa: E402

RECOMPUTE_TOLERANCE = 1e-9
MODES = ("sampled", "argmax", "critic-greedy")


def critic_greedy_drug(agent, obs: np.ndarray) -> int:
    """The drug the agent's own critic values most at this observation: argmax of the twin minimum, lowest index on ties."""
    import torch

    with torch.no_grad():
        return int(agent.q(torch.as_tensor(obs, dtype=torch.float32)[None])[0].argmax())


def evaluate(job: tuple) -> dict:
    import torch

    from ocmdp.agents.oc_sac import QuarterlyChoicePolicy, load_checkpoint

    report_name, report, entry, seeds = job
    torch.set_num_threads(1)
    blob = Path(entry["path"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"{entry['path']} does not match the SHA-256 its report records")
    agent, _ = load_checkpoint(blob)
    choosers = {
        "sampled": agent.choose,
        "argmax": lambda obs, rng: agent.choose(obs, rng, greedy=True),
        "critic-greedy": lambda obs, rng: critic_greedy_drug(agent, obs),
    }
    out = {"report": report_name, **{k: entry[k] for k in ("variant", "sigma", "seed")}}
    for mode, choose in choosers.items():
        env = build_env(report, entry["sigma"], "training")
        out[mode] = _rollouts(env, QuarterlyChoicePolicy(choose, env.action_space.n, entry["variant"]), seeds)
    recorded, recomputed = np.asarray(entry["recorded_expected_failure_rate"]), np.asarray(out["sampled"])
    out["recomputation_ok"] = bool(recorded.shape == recomputed.shape and np.abs(recorded - recomputed).max() <= RECOMPUTE_TOLERANCE)
    return out


def interval(per_episode: np.ndarray) -> dict:
    """Mean of a (seeds, episodes) array with its crossed seeds-and-episodes 95% bootstrap interval."""
    per_episode = np.asarray(per_episode, dtype=float)
    return {"mean": float(per_episode.mean()), "ci95": two_level_bootstrap_ci95(per_episode), "n_seeds": per_episode.shape[0]}


def reading(g: dict, gap: dict) -> str:
    if g["ci95"][1] < 0 and g["mean"] <= -0.5 * gap["mean"]:
        return "actor-limited"
    if g["ci95"][1] >= 0:
        return "critic-limited"
    return "partly actor-limited"


def summarise(results: list[dict], dqn: dict) -> dict:
    out = {}
    dqn_rates = {(r["sigma"], r["seed"]): np.asarray(r["expected_failure_rate"], dtype=float) for r in dqn["runs"]
                 if r["variant"] == "double-dqn" and "diverged" not in r}  # fmt: skip
    for key in sorted({(r["report"], r["variant"], r["sigma"]) for r in results}):
        rows = {r["seed"]: r for r in results if (r["report"], r["variant"], r["sigma"]) == key}
        seeds = sorted(rows)
        paired = sorted(s for s in seeds if (key[2], s) in dqn_rates)
        mode = {m: np.array([rows[s][m] for s in seeds], dtype=float) for m in MODES}
        g = interval(mode["critic-greedy"] - mode["sampled"])
        gap = interval(np.array([rows[s]["sampled"] for s in paired]) - np.array([dqn_rates[(key[2], s)] for s in paired]))
        out[" | ".join(map(str, key))] = {
            **{m: {"mean": float(mode[m].mean())} for m in MODES},
            "critic_greedy_minus_sampled": g, "argmax_minus_sampled": interval(mode["argmax"] - mode["sampled"]),
            "sampled_minus_double_dqn": gap, "reading": reading(g, gap),
        }  # fmt: skip
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--dqn-report", type=Path, required=True)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.2])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=Path("runs/oc_sac_improvement"))
    args = parser.parse_args()
    dqn = json.loads(args.dqn_report.read_text())
    jobs, sources = [], [f"{args.dqn_report.as_posix()} sha256 {hashlib.sha256(args.dqn_report.read_bytes()).hexdigest()}"]
    for path in args.reports:
        report = json.loads(path.read_text())
        for key in ("evaluation_episode_seeds", "platform_fingerprint"):
            if report[key] != dqn[key]:
                raise SystemExit(f"{path} differs from the Double-DQN report in {key}")
        sources.append(f"{path.as_posix()} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
        for entry in final_checkpoints(path, report):
            if entry["sigma"] in args.sigmas and entry["variant"] in ("oc-sac", "sac"):
                jobs.append((path.name, report, entry, report["evaluation_episode_seeds"]))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(evaluate, jobs))
    failed = [f"{r['report']} {r['variant']} sigma {r['sigma']} seed {r['seed']}" for r in results if not r["recomputation_ok"]]
    lines = ["Noise-gap diagnosis, stage 1: critic-greedy against the actor (rule: decisions/2026-12-06-oc-sac-improvement.md); dev diagnostic", *sources]
    if failed:
        lines.append("recomputation FAILED, nothing is read: " + "; ".join(failed))
        summary = {}
    else:
        summary = summarise(results, dqn)
        for key, s in summary.items():
            lines.append(f"  {key}: sampled {s['sampled']['mean']:.5f}, argmax {s['argmax']['mean']:.5f}, critic-greedy {s['critic-greedy']['mean']:.5f};"
                         f" g {s['critic_greedy_minus_sampled']['mean']:+.5f} [{s['critic_greedy_minus_sampled']['ci95'][0]:+.5f},"
                         f" {s['critic_greedy_minus_sampled']['ci95'][1]:+.5f}]; gap to Double-DQN {s['sampled_minus_double_dqn']['mean']:+.5f}"
                         f" -> {s['reading']}")  # fmt: skip
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    for suffix, body in ((".txt", text), (".json", json.dumps({"sources": sources, "summary": summary, "runs": results}, indent=2))):
        path = args.out / f"noise_gap_stage1_{stamp}{suffix}"
        if path.exists():
            raise FileExistsError(f"{path} exists; a reading is never rewritten")
        path.write_text(body, encoding="utf-8", newline="\n")
    print(text, end="")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
