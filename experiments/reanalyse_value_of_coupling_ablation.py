"""Crossed seeds-and-episodes re-analysis of a value-of-coupling arm-2 report (full OC-MDP view against the plain view).

    .venv/bin/python experiments/reanalyse_value_of_coupling_ablation.py runs/value_of_coupling/ablation_<id>.json

For every noise level, agent and cell of an experiments/train_mdp_ablation.py report this prints, paired by seed and
episode on the report's evaluation episodes:
- plain minus full with the 95% t-interval over seeds (episodes fixed) and the method-of-moments crossed 95% interval
  over seeds and episodes (experiments/crossed_design.py);
- the change of that gap from the control cell (cell minus control, both paired by seed and episode index), the same
  two intervals;
- each view's per-seed share of the every-quarter replanner's gain over uniform (quantiles) and its runs above 0.5, so a
  gap carried by runs that did not learn is visible;
- the diverged runs per view, and the gap with a diverged run scored as uniform mixing on its episodes (the
  value-of-coupling rules' sensitivity), which equals the main gap when nothing diverged.
Every value comes from the report's runs and baselines. Output: a new text file under runs/results_critique/, headed by
the SHA-256 of the report and of this script.
"""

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
REPLANNER = "oracle[replans every quarter]"
VIEWS = ("full", "plain-mdp")


def canon(lam, delay) -> str:
    """The report's own cell key, as its baselines and summary spell it (lam as a float, delay as an integer)."""
    return f"{float(lam)}:{int(float(delay))}"


def cell_key(run: dict) -> str:
    return canon(run["lam"], run["delay"])


def rates(report: dict, sigma: float, variant: str, cell: str, uniform: list[float]) -> dict[str, dict[int, np.ndarray]]:
    """Per view, seed -> per-episode expected failure rates; a diverged run takes uniform mixing's rates."""
    out = {v: {} for v in VIEWS}
    for run in report["runs"]:
        if float(run["sigma"]) != sigma or run["variant"] != variant or cell_key(run) != cell or run["view"] not in out:
            continue
        values = uniform if "diverged" in run else run["expected_failure_rate"]
        out[run["view"]][int(run["seed"])] = np.asarray(values, dtype=float)
    return out


def interval(ci) -> str:
    return "[no spread]" if ci is None else f"[{ci[0]:+.5f}, {ci[1]:+.5f}]"


def both(d: np.ndarray) -> str:
    t = t_interval(d.mean(axis=1))
    return (f"{d.mean():+.5f} t95 {interval([t['mean'] - t['half_width'], t['mean'] + t['half_width']])} "
            f"crossed95 {interval(components(d)['interval'])}")  # fmt: skip


def main(argv: list[str]) -> int:
    path = Path(argv[0])
    raw = path.read_bytes()
    report = json.loads(raw)
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cells = [canon(*c.split(":")) for c in report["args"]["cells"]]
    control = control_key = canon(0, 0)
    lines = ["Value-of-coupling arm 2, crossed re-analysis (experiments/reanalyse_value_of_coupling_ablation.py); dev diagnostic, not a result",
             f"script sha256 {script}", f"{path.name} sha256 {hashlib.sha256(raw).hexdigest()}", "d = plain minus full; positive: the plain view fails more"]  # fmt: skip
    for sigma in report["args"]["sigmas"]:
        for variant in sorted({r["variant"] for r in report["runs"]}):
            lines.append(f"noise {sigma}, {variant}")
            arrays = {}
            for cell in cells:
                key = cell
                base = report["baselines"][str(float(sigma))][cell]
                uniform = base["uniform"]["expected_failure_rate"]
                u, rp = float(np.mean(uniform)), float(np.mean(base[REPLANNER]["expected_failure_rate"]))
                per = rates(report, float(sigma), variant, key, uniform)
                seeds = sorted(set(per["full"]) & set(per["plain-mdp"]))
                arrays[key] = {s: per["plain-mdp"][s] - per["full"][s] for s in seeds}
                diverged = {v: sum(1 for r in report["runs"] if float(r["sigma"]) == float(sigma) and r["variant"] == variant
                                   and cell_key(r) == key and r["view"] == v and "diverged" in r) for v in VIEWS}  # fmt: skip
                shares = {v: np.array([(u - float(np.mean(per[v][s]))) / (u - rp) for s in seeds]) for v in VIEWS}
                share_text = "; ".join(f"{v} " + " ".join(f"{q:.2f}" for q in np.quantile(shares[v], [0, 0.25, 0.5, 0.75, 1]))
                                       + f" (above 0.5: {int(np.sum(shares[v] > 0.5))}/{len(seeds)})" for v in VIEWS)  # fmt: skip
                d = np.array([arrays[key][s] for s in seeds])
                note = "nothing diverged, so the diverged-as-uniform gap is the main gap" if not any(diverged.values()) else \
                    f"diverged full {diverged['full']}, plain {diverged['plain-mdp']}, scored as uniform in the gap above"
                lines.append(f"  cell {cell}: d {both(d)}; share of the replanner's gain {share_text}; {note}")
            for cell in cells:
                key = cell
                if key == control_key:
                    continue
                seeds = sorted(set(arrays[key]) & set(arrays[control_key]))
                change = np.array([arrays[key][s] - arrays[control_key][s] for s in seeds])
                lines.append(f"  change of the gap {cell} minus {control}: {both(change)}")
    out = ROOT / "runs" / "results_critique"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"vc_crossed_{path.stem}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    text = "\n".join(lines) + "\n"
    with open(target, "x", encoding="utf-8") as handle:  # never overwrite anything under runs/
        handle.write(text)
    sys.stdout.write(text + f"written {target.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
