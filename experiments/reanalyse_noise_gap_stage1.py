"""Crossed seeds-and-episodes re-analysis of the noise-gap stage-1 output (critic-greedy against the actor).

    .venv/bin/python experiments/reanalyse_noise_gap_stage1.py runs/oc_sac_improvement/noise_gap_stage1_<stamp>.json

Stage 1 (decisions/2026-12-06-oc-sac-improvement.md) classifies each SAC-family agent as actor-limited when its own
critic's greedy drug beats its sampled actor by at least half of the agent's gap to Double-DQN. For every
(report, agent, noise) block of the stage-1 output this prints, all paired by seed and episode against the same
evaluation episodes, with the method-of-moments crossed 95% interval (experiments/crossed_design.py):
- reproduction: the largest per-episode difference between the stage-1 sampled rates and the source report's;
- gap = sampled minus Double-DQN (ZC1c), and whether there is a gap to close (its interval above 0);
- g = critic-greedy minus sampled;
- h = g + gap / 2 = critic-greedy minus the midpoint of sampled and Double-DQN: interval below 0 means "closes at least
  half the gap" is established, above 0 refuted, containing 0 undetermined, the rule's threshold read with its
  uncertainty instead of at the point estimate;
- k = critic-greedy minus Double-DQN: what remains once the actor is bypassed.
Output: a new text file under runs/results_critique/, headed by the SHA-256 of every file read and of this script.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import components  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_AGENT = "double-dqn"


def side(interval: list[float] | None, below: str, above: str, inside: str) -> str:
    if interval is None:
        return "no spread"
    return below if interval[1] < 0 else above if interval[0] > 0 else inside


def fmt(parts: dict) -> str:
    ci = parts["interval"]
    return f"{parts['mean']:+.5f} " + ("[no spread]" if ci is None else f"[{ci[0]:+.5f}, {ci[1]:+.5f}]")


def per_seed(report: dict, variant: str, sigma: float) -> dict[int, np.ndarray]:
    return {r["seed"]: np.asarray(r["expected_failure_rate"], dtype=float) for r in report["runs"]
            if r["variant"] == variant and float(r["sigma"]) == sigma and "diverged" not in r}  # fmt: skip


def main(argv: list[str]) -> int:
    stage1_path = Path(argv[0])
    raw = stage1_path.read_bytes()
    stage1 = json.loads(raw)
    digests = {stage1_path.name: hashlib.sha256(raw).hexdigest()}
    reports = {}
    for source in stage1["sources"]:
        path = ROOT / source.split(" sha256 ")[0]
        data = path.read_bytes()
        digests[path.name] = hashlib.sha256(data).hexdigest()
        if digests[path.name] != source.split(" sha256 ")[1]:
            raise ValueError(f"{path.name} does not hash to the value stage 1 recorded")
        reports[path.name] = json.loads(data)
    comparators = next(r for name, r in reports.items() if name.startswith("comparators_"))
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lines = ["Noise-gap stage 1, crossed re-analysis (experiments/reanalyse_noise_gap_stage1.py); dev diagnostic, not a result",
             f"script sha256 {script}"] + [f"{name} sha256 {digest}" for name, digest in digests.items()]  # fmt: skip
    blocks = {}
    for run in stage1["runs"]:
        blocks.setdefault((run["report"], run["variant"], float(run["sigma"])), {})[run["seed"]] = run
    for (name, variant, sigma), runs in sorted(blocks.items()):
        source = per_seed(reports[name], variant, sigma)
        dqn = per_seed(comparators, REFERENCE_AGENT, sigma)
        seeds = sorted(set(runs) & set(source) & set(dqn))
        sampled = np.array([runs[s]["sampled"] for s in seeds])
        greedy = np.array([runs[s]["critic-greedy"] for s in seeds])
        reference = np.array([dqn[s] for s in seeds])
        reproduced = float(np.max(np.abs(sampled - np.array([source[s] for s in seeds]))))
        gap, g = components(sampled - reference), components(greedy - sampled)
        h, k = components(greedy - (sampled + reference) / 2), components(greedy - reference)
        lines.append(
            f"{name} | {variant} | noise {sigma}: seeds {len(seeds)}, sampled reproduces the report to {reproduced:.1e}; "
            f"gap {fmt(gap)} -> {side(gap['interval'], 'agent ahead of Double-DQN', 'gap to close', 'no gap shown')}; "
            f"g {fmt(g)}; h {fmt(h)} -> half the gap closed: {side(h['interval'], 'established', 'refuted', 'undetermined')}; "
            f"k {fmt(k)} -> {side(k['interval'], 'critic-greedy ahead of Double-DQN', 'critic-greedy still behind', 'level')}"
        )  # fmt: skip
    out = ROOT / "runs" / "results_critique"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"stage1_crossed_{datetime.now():%Y%m%d_%H%M%S}.txt"
    text = "\n".join(lines) + "\n"
    with open(path, "x", encoding="utf-8") as handle:  # never overwrite anything under runs/
        handle.write(text)
    sys.stdout.write(text + f"written {path.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
