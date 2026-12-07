"""Claim S adaptive extension: a resistance-feedback policy that draws one drug per quarter from its state-dependent mix,
against the same policy executed as its mix, on the mean-field dynamics.

    python experiments/claim_s_adaptive.py predict  --cells experiments/cells/2026-12-07-claim-s-adaptive-cells.json
    python experiments/claim_s_adaptive.py simulate --predictions runs/sampling/claim_s_adaptive_predictions_<id>.json --tier dev
    python experiments/claim_s_adaptive.py score    runs/sampling/claim_s_adaptive_<id>.json

Design and rules: pending/2026-12-07-claim-s-future-work.md, part 2. Policy: q_a(r) = p_a exp(-beta F_a(r)) / Z, read at
the start of each quarter. The state z = (r, mu, pending) is updated as MeanFieldModel.simulate does (charge, push the
share, pop the share delay quarters old into mu, move r). The update is affine in the share, so the mean execution
(share q(r_t)) is exactly the conditional mean map g(z) of the sampled execution (share e_{a_t}, a_t ~ q(r_t)), and
z' = g(z) + B xi with E[xi | z] = 0, Cov(xi | z) = diag(q) - q q^T.

The gap is G_cl = E_stat[Psi(z)] - Psi(z*), Psi(z) = sum_a q_a(r) F_a(r), z* the mean execution's fixed point (required
unique and stable). Second order (the linear-noise expansion, with the feedback in A, in g's curvature and in Psi):

    A = Dg(z*),  Q = B Sigma_q B^T,  P = A P A^T + Q,  delta_z = (I - A)^{-1} (1/2) D^2 g : P
    G2_cl = grad Psi . delta_z + (1/2) D^2 Psi : P

Derivatives are central differences (FD_JACOBIAN, FD_SECOND); D^2 f : P is sum_k w_k D^2 f[v_k, v_k] over P's
eigenpairs. Their noise floor is about 1e-8 in G2_cl, so |G2_cl| below NUMERIC_FLOOR predicts no sign. At beta = 0 G2_cl must equal claim_s_fresh.second_order_parts' G2 (the test checks it). Power: the window
mean's first-order variance is grad Psi^T S0 grad Psi / W, S0 = (I - A)^{-1} Q (I - A)^{-T}.

Rules (score), at the family level 1 - family_alpha / (number of cells):
  K  beta = 0 controls: one-hot at lam > 0 must be certified below 0 by the interval, one-hot at lam = 0 must contain 0;
     two-drug controls against sign(G2). A failing one-hot control is a code error and stops scoring.
  S  beta != 0, sign-powered: fail if any interval excludes 0 on the side opposite to sign(G2_cl); pass if none does and
     at least resolved_share resolve at the predicted sign; inconclusive otherwise.
  A  beta != 0, accuracy-powered: the interval of (gap - G2_cl) / |G2_cl| against the band; fail if any lies entirely
     outside, pass if all lie inside, inconclusive otherwise.
  reversal  beta != 0 cells whose sign(G2_cl) differs from the nonzero open-loop sign at the same instance and lam,
     listed by predict; reported with their S status.
"""

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claim_s_fresh import check_instance, moments, predictions_match, second_order_parts, sha256  # noqa: E402
from stats import t_interval, t_quantile  # noqa: E402
from train_agent import ROOT, check_seed_file, git_state, launch_arguments, load_tiers, record_launch  # noqa: E402

REPORT_SCHEMA = 1
CELL_BAND = 0.15  # the frozen Claim S cell guard's band
POWER_TARGET = 3.0  # |G2_cl| in predicted Bonferroni half-widths for a sign-powered cell
ACCURACY_TARGET = 20.0  # |G2_cl| in predicted half-widths for an accuracy-powered cell
SEEDS_FOR_POWER = 100
FD_JACOBIAN, FD_SECOND = 1e-6, 1e-4
FIXED_POINT_TOL, FIXED_POINT_STEPS = 1e-14, 200000
NUMERIC_FLOOR = 1e-6  # |G2_cl| below this is inside the finite-difference noise (about 1e-8 here) and predicts no sign


def write_new(path: Path, document: dict) -> None:
    """Serialise, then create (noclobber); a serialisation error leaves no partial file under runs/."""
    text = json.dumps(document, indent=2)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


# ----------------------------------------------------------------------------------------------------------------------
# Model


class Model:
    """One instance at one (beta, lam): the state layout, the quarter update, the policy and the readout."""

    def __init__(self, C, p, kappa, delta, lam: float, delay: int, beta: float):
        self.C = np.asarray(C, dtype=np.float64)
        self.p = np.asarray(p, dtype=np.float64)
        self.A, self.M = self.C.shape
        self.kappa = np.broadcast_to(np.asarray(kappa, dtype=np.float64), (self.M,)).copy()
        self.delta = np.broadcast_to(np.asarray(delta, dtype=np.float64), (self.M,)).copy()
        check_instance(self.C, self.p, self.kappa, self.delta)
        self.lam, self.d, self.beta = float(lam), int(delay), float(beta)
        self.n = self.M + self.A * (1 + self.d)

    def failure(self, r: np.ndarray) -> np.ndarray:
        return 1.0 - np.prod(1.0 - self.C * r[..., None, :], axis=-1)

    def policy(self, r: np.ndarray) -> np.ndarray:
        logits = np.log(self.p) - self.beta * self.failure(r)
        logits -= logits.max(-1, keepdims=True)
        w = np.exp(logits)
        return w / w.sum(-1, keepdims=True)

    def split(self, z: np.ndarray):
        M, A = self.M, self.A
        return z[..., :M], z[..., M : M + A], z[..., M + A :].reshape(*z.shape[:-1], self.d, A)

    def quarter(self, z: np.ndarray, share: np.ndarray) -> np.ndarray:
        """MeanFieldModel.simulate's order: push the share, pop the share delay quarters old into mu, move r."""
        r, mu, pending = self.split(z)
        if self.d == 0:
            popped, pending = share, pending
        else:
            popped = pending[..., 0, :]
            pending = np.concatenate([pending[..., 1:, :], share[..., None, :]], axis=-2)
        mu = self.lam * mu + (1.0 - self.lam) * popped
        pi = mu @ self.C
        r = r + self.kappa * pi * (1.0 - r) - self.delta * r
        return np.concatenate([r, mu, pending.reshape(*z.shape[:-1], self.d * self.A)], axis=-1)

    def mean_map(self, z: np.ndarray) -> np.ndarray:
        return self.quarter(z, self.policy(z[..., : self.M]))

    def psi(self, z: np.ndarray) -> np.ndarray:
        r = z[..., : self.M]
        return (self.policy(r) * self.failure(r)).sum(-1)

    def state(self, r: np.ndarray, share: np.ndarray) -> np.ndarray:
        return np.concatenate([r, share, np.tile(share, self.d)])


def fixed_point(model: Model) -> dict:
    """The mean execution's fixed point from three starts; refuses when they disagree or the point is unstable."""
    cbar, _ = moments(model.C, model.p)
    r_open = model.kappa * cbar / (model.kappa * cbar + model.delta)
    starts = [model.state(r_open, model.p), model.state(np.zeros(model.M), model.p), model.state(np.full(model.M, 0.9) * (1 - model.delta), model.p)]
    ends = []
    for z in starts:
        for _ in range(FIXED_POINT_STEPS):
            z_next = model.mean_map(z)
            if np.max(np.abs(z_next - z)) < FIXED_POINT_TOL:
                z = z_next
                break
            z = z_next
        else:
            raise ValueError("the mean execution did not converge")
        ends.append(z)
    if max(np.max(np.abs(e - ends[0])) for e in ends) > 1e-9:
        raise ValueError("the mean execution has more than one fixed point")
    z_star = ends[0]
    A = jacobian(model.mean_map, z_star)
    radius = float(np.max(np.abs(np.linalg.eigvals(A))))
    if radius >= 1.0:
        raise ValueError("the mean execution's fixed point is not stable")
    return {"z": z_star, "A": A, "spectral_radius": radius}


def jacobian(f, z: np.ndarray) -> np.ndarray:
    cols = []
    for k in range(z.size):
        e = np.zeros_like(z)
        e[k] = FD_JACOBIAN
        cols.append((np.atleast_1d(f(z + e)) - np.atleast_1d(f(z - e))) / (2 * FD_JACOBIAN))
    return np.stack(cols, axis=-1)


def contract_second(f, z: np.ndarray, P: np.ndarray) -> np.ndarray:
    """D^2 f(z) : P = sum_k w_k D^2 f[v_k, v_k] over the eigenpairs of the symmetric P."""
    w, V = np.linalg.eigh(0.5 * (P + P.T))
    base = np.atleast_1d(f(z))
    total = np.zeros_like(base)
    for k in range(len(w)):
        v = V[:, k] * FD_SECOND
        total = total + w[k] * (np.atleast_1d(f(z + v)) - 2 * base + np.atleast_1d(f(z - v))) / FD_SECOND**2
    return total


def lyapunov(A: np.ndarray, Q: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    P = np.linalg.solve(np.eye(n * n) - np.kron(A, A), Q.reshape(-1)).reshape(n, n)
    return 0.5 * (P + P.T)


def second_order_closed_loop(model: Model) -> dict:
    """G2_cl and the quantities the window rule needs (module docstring)."""
    fp = fixed_point(model)
    z, A = fp["z"], fp["A"]
    zero = np.zeros(model.A)
    B = np.stack([model.quarter(z, np.eye(model.A)[a]) - model.quarter(z, zero) for a in range(model.A)], axis=-1)
    q = model.policy(z[: model.M])
    Q = B @ (np.diag(q) - np.outer(q, q)) @ B.T
    P = lyapunov(A, Q)
    I = np.eye(model.n)
    delta_z = np.linalg.solve(I - A, 0.5 * contract_second(model.mean_map, z, P))
    grad = jacobian(model.psi, z)[0]
    G2 = float(grad @ delta_z + 0.5 * contract_second(model.psi, z, P)[0])
    S0 = np.linalg.solve(I - A, np.linalg.solve(I - A, Q).T).T
    return {"G2_cl": G2, "z_star": z.tolist(), "q_star": q.tolist(), "psi_star": float(model.psi(z)), "spectral_radius": fp["spectral_radius"],
            "unit_sd": float(np.sqrt(max(grad @ S0 @ grad, 0.0)))}  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------------
# Predictions


def cells_of(spec: dict) -> list[dict]:
    out = []
    for i, inst in enumerate(spec["instances"]):
        for beta, lam in itertools.product(spec["betas"], spec["lams"]):
            out.append({"id": f"{inst['id']}-b{beta:g}-l{lam:g}", "instance": inst["id"], "instance_index": i, "beta": float(beta), "lam": float(lam)})
    return out


def model_for(spec: dict, cell: dict) -> Model:
    inst = spec["instances"][cell["instance_index"]]
    return Model(inst["C"], inst["p"], spec["kappa"], spec["delta"], cell["lam"], spec["delay"], cell["beta"])


def one_hot(C) -> bool:
    C = np.asarray(C)
    return bool(((C == 0) | (C == 1)).all() and (np.count_nonzero(C, axis=1) == 1).all())


def half_width(unit_sd: float, window: int, n_cells: int, alpha: float) -> float:
    level = 1.0 - alpha / n_cells
    return t_quantile(0.5 + level / 2, SEEDS_FOR_POWER - 1) * unit_sd / np.sqrt(window) / np.sqrt(SEEDS_FOR_POWER)


def predict(cells_path: Path, script_path: Path) -> dict:
    spec = json.loads(cells_path.read_text(encoding="utf-8"))
    cells = cells_of(spec)
    short, long = spec["windows"]
    out = []
    for cell in cells:
        model = model_for(spec, cell)
        inst = spec["instances"][cell["instance_index"]]
        so = second_order_closed_loop(model)
        hw = {w: half_width(so["unit_sd"], w, len(cells), spec["family_alpha"]) for w in (short, long)}
        ratio = {w: abs(so["G2_cl"]) / hw[w] if hw[w] > 0 else 0.0 for w in hw}
        window = short if ratio[short] >= POWER_TARGET else long
        control = cell["beta"] == 0.0
        if control and one_hot(inst["C"]):
            predicted = 0 if cell["lam"] == 0.0 else -1  # Theorem 7.1 and Corollary 5.2 of the proof note
        else:
            predicted = int(np.sign(so["G2_cl"])) if abs(so["G2_cl"]) >= NUMERIC_FLOOR else 0
        out.append(cell | so | {"one_hot": one_hot(inst["C"]), "window": window, "half_width": hw[window], "power_ratio": ratio[window], "control": control,
                                "sign_powered": bool(predicted != 0 and ratio[window] >= POWER_TARGET),
                                "accuracy_powered": bool(not control and predicted != 0 and ratio[window] >= ACCURACY_TARGET),
                                "predicted_sign": predicted})  # fmt: skip
    for cell in out:
        if cell["control"]:
            cell["reversal"] = False
            continue
        base = next(c for c in out if c["instance"] == cell["instance"] and c["lam"] == cell["lam"] and c["control"])
        cell["reversal"] = bool(base["predicted_sign"] != 0 and cell["predicted_sign"] != 0 and cell["predicted_sign"] != base["predicted_sign"])
    return {"predictions_schema": REPORT_SCHEMA, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "cells_file": cells_path.resolve().relative_to(ROOT).as_posix(), "cells_sha256": sha256(cells_path),
            "script": script_path.resolve().relative_to(ROOT).as_posix(), "script_sha256": sha256(script_path), "git": git_state(),
            "family_alpha": spec["family_alpha"], "resolved_share": spec["resolved_share"], "cell_band": CELL_BAND,
            "power_target": POWER_TARGET, "accuracy_target": ACCURACY_TARGET, "cells": out}  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------------
# Simulation


def uniforms(seed: int, instance_index: int, total: int) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3, instance_index))).random(total)


def long_run(model: Model, z_star: np.ndarray, u: np.ndarray, burn_in: int, window: int) -> dict:
    """Per-seed long-run conditional failure of the sampled execution minus that of the mean execution, both from z*."""
    S = u.shape[0]
    z = np.tile(z_star, (S, 1))
    z_mean = z_star.copy()
    acc, acc_mean = np.zeros(S), 0.0
    eye = np.eye(model.A)
    for t in range(burn_in + window):
        r = z[:, : model.M]
        q = model.policy(r)
        if t >= burn_in:
            acc += (q * model.failure(r)).sum(-1)
            acc_mean += float(model.psi(z_mean))
        a = np.minimum((np.cumsum(q, axis=-1) < u[:, t : t + 1]).sum(-1), model.A - 1)
        z = model.quarter(z, eye[a])
        z_mean = model.mean_map(z_mean)
    return {"gap": (acc / window - acc_mean / window).tolist(), "mixed_failure": acc_mean / window}


def simulate(predictions: dict, spec: dict, seeds: list[int], burn_in: int) -> list[dict]:
    results = []
    by_instance = {}
    for cell in predictions["cells"]:
        by_instance.setdefault(cell["instance_index"], []).append(cell)
    for index, cells in by_instance.items():
        total = burn_in + max(c["window"] for c in cells)
        u = np.stack([uniforms(s, index, total) for s in seeds])
        for cell in cells:
            started = time.time()
            out = long_run(model_for(spec, cell), np.asarray(cell["z_star"]), u, burn_in, cell["window"])
            results.append({"id": cell["id"], "window": cell["window"], "gap_values": out["gap"], "mixed_failure": out["mixed_failure"], "seconds": time.time() - started})
            print(f"  {cell['id']:>16} gap {np.mean(out['gap']):+.3e}  ({results[-1]['seconds']:.0f}s)", flush=True)
    return results


# ----------------------------------------------------------------------------------------------------------------------
# Scoring


def status(lo: float, hi: float, predicted: int) -> str:
    if predicted == 0:
        return "contains-0" if lo <= 0.0 <= hi else "excludes-0"
    if (predicted < 0 and hi < 0.0) or (predicted > 0 and lo > 0.0):
        return "agrees"
    if (predicted < 0 and lo > 0.0) or (predicted > 0 and hi < 0.0):
        return "disagrees"
    return "unresolved"


def score(report: dict, predictions: dict) -> dict:
    preds = {c["id"]: c for c in predictions["cells"]}
    if {c["id"] for c in report["cells"]} != set(preds):
        raise ValueError("the report's cells are not the predictions' cells")
    level = 1.0 - predictions["family_alpha"] / len(preds)
    rows = []
    for c in report["cells"]:
        pred = preds[c["id"]]
        g = np.asarray(c["gap_values"], dtype=float)
        ci = t_interval(g, level)
        lo, hi = ci["mean"] - ci["half_width"], ci["mean"] + ci["half_width"]
        row = {"id": c["id"], "beta": pred["beta"], "lam": pred["lam"], "control": pred["control"], "G2_cl": pred["G2_cl"], "gap_mean": ci["mean"],
               "gap_interval": [lo, hi], "predicted_sign": pred["predicted_sign"], "status": status(lo, hi, pred["predicted_sign"]),
               "sign_powered": pred["sign_powered"], "accuracy_powered": pred["accuracy_powered"], "reversal": pred["reversal"], "accuracy": None}  # fmt: skip
        if pred["accuracy_powered"]:
            e = t_interval((g - pred["G2_cl"]) / abs(pred["G2_cl"]), level)
            e_lo, e_hi = e["mean"] - e["half_width"], e["mean"] + e["half_width"]
            band = predictions["cell_band"]
            row |= {"error_interval": [e_lo, e_hi], "accuracy": "accurate" if (-band <= e_lo and e_hi <= band) else ("inaccurate" if (e_hi < -band or e_lo > band) else "unresolved")}
        rows.append(row)
    one_hot_controls = [r for r in rows if r["control"] and preds[r["id"]]["one_hot"]]
    k_fail = [r["id"] for r in one_hot_controls if r["status"] not in ("agrees", "contains-0")]
    if k_fail:
        return {"K": f"CODE ERROR: one-hot controls {k_fail} contradict a proved sign; nothing else is scored", "cells": rows}
    signed = [r for r in rows if not r["control"] and r["sign_powered"] and r["predicted_sign"] != 0]
    if any(r["status"] == "disagrees" for r in signed):
        s = "fail"
    else:
        s = "pass" if signed and sum(r["status"] == "agrees" for r in signed) >= predictions["resolved_share"] * len(signed) else "inconclusive"
    acc = [r for r in rows if r["accuracy"] is not None]
    a = "fail" if any(r["accuracy"] == "inaccurate" for r in acc) else ("pass" if acc and all(r["accuracy"] == "accurate" for r in acc) else "inconclusive")
    controls_td = [{"id": r["id"], "status": r["status"]} for r in rows if r["control"] and r not in one_hot_controls]
    return {"K": "pass", "K_two_drug_controls": controls_td, "S": s, "S_cells": len(signed), "S_agreeing": sum(r["status"] == "agrees" for r in signed),
            "A": a, "A_cells": len(acc), "reversals": [{"id": r["id"], "status": r["status"]} for r in rows if r["reversal"]], "cells": rows}  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------------
# Command line


def cmd_predict(args) -> int:
    document = predict(args.cells, Path(__file__).resolve())
    path = args.out / f"claim_s_adaptive_predictions_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json"
    write_new(path, document)
    for c in document["cells"]:
        print(f"  {c['id']:>16} G2_cl {c['G2_cl']:+.3e} sign {c['predicted_sign']:+d} window {c['window']} ratio {c['power_ratio']:.1f} "
              f"acc {c['accuracy_powered']} reversal {c['reversal']} rho(A) {c['spectral_radius']:.3f}")  # fmt: skip
    print(f"\nPredictions: {path.resolve().relative_to(ROOT).as_posix()}  sha256 {sha256(path)}")
    return 0


def cmd_simulate(args, parser) -> int:
    if args.tier != "dev":
        parser.error("this diagnostic runs on dev seeds only")
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    cells_path = ROOT / predictions["cells_file"]
    script = Path(__file__).resolve()
    if sha256(cells_path) != predictions["cells_sha256"] or sha256(script) != predictions["script_sha256"]:
        parser.error("the cell file or this script differs from the ones the predictions were made from")
    rederived = predict(cells_path, script)
    if not predictions_match([{k: v for k, v in c.items() if k not in ("z_star", "q_star")} for c in rederived["cells"]],
                             [{k: v for k, v in c.items() if k not in ("z_star", "q_star")} for c in predictions["cells"]]):  # fmt: skip
        parser.error("re-deriving the predictions from the cell file gives different values")
    tier = load_tiers(args.seeds_file)[args.tier]
    check_seed_file(parser, args.tier, tier, args.seeds_file)
    git = git_state()
    if git["dirty"] and not args.allow_dirty:
        parser.error("the code differs from HEAD (pass --allow-dirty, recorded)")
    spec = json.loads(cells_path.read_text(encoding="utf-8"))
    seeds = list(tier[: args.replicates])
    launch_id = f"claim_s_adaptive_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    launch_args = launch_arguments(args)
    record_launch(args.out, launch_id, launch_args, git, "local", None, None)
    started = time.time()
    cells = simulate(predictions, spec, seeds, spec["burn_in"])
    report = {"report_schema": REPORT_SCHEMA, "launch_id": launch_id, "tier": args.tier, "platform": args.platform, "args": launch_args, "git": git,
              "allow_dirty": bool(args.allow_dirty), "seeds": seeds, "burn_in": spec["burn_in"],
              "predictions_file": args.predictions.resolve().relative_to(ROOT).as_posix(), "predictions_sha256": sha256(args.predictions),
              "cells_sha256": predictions["cells_sha256"], "script_sha256": predictions["script_sha256"], "seconds": time.time() - started, "cells": cells}  # fmt: skip
    path = args.out / f"{launch_id}.json"
    write_new(path, report)
    print(f"\nReport: {path.resolve().relative_to(ROOT).as_posix()}  sha256 {sha256(path)}")
    return 0


def cmd_score(args) -> int:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    predictions_path = ROOT / report["predictions_file"]
    if sha256(predictions_path) != report["predictions_sha256"]:
        raise SystemExit("the predictions file differs from the one the report was simulated from")
    result = score(report, json.loads(predictions_path.read_text(encoding="utf-8")))
    result |= {"report": args.report.resolve().relative_to(ROOT).as_posix(), "report_sha256": sha256(args.report), "scorer_sha256": sha256(Path(__file__).resolve())}
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    for key in ("K", "S", "A"):
        if key in result:
            print(f"{key}: {result[key]}")
    if "S" in result:
        print(f"sign-powered cells {result['S_cells']}, agreeing {result['S_agreeing']}; accuracy-powered cells {result['A_cells']}")
        print(f"two-drug controls: {result['K_two_drug_controls']}")
        print(f"reversals: {result['reversals']}")
    for r in result["cells"]:
        err = "" if r.get("error_interval") is None else f" error [{r['error_interval'][0]:+.3f}, {r['error_interval'][1]:+.3f}] {r['accuracy']}"
        print(f"  {r['id']:>16} G2_cl {r['G2_cl']:+.3e} gap [{r['gap_interval'][0]:+.3e}, {r['gap_interval'][1]:+.3e}] {r['status']}{err}")
    print(f"report {result['report_sha256']}, scorer {result['scorer_sha256']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--cells", type=Path, required=True)
    pr.add_argument("--out", type=Path, default=Path("runs/sampling"))
    si = sub.add_parser("simulate")
    si.add_argument("--predictions", type=Path, required=True)
    si.add_argument("--tier", default="dev")
    si.add_argument("--platform", default="local", help="label for the machine the run is on, not a personal name")
    si.add_argument("--replicates", type=int, default=100)
    si.add_argument("--seeds-file", type=Path, default=ROOT / "seeds.yaml")
    si.add_argument("--allow-dirty", action="store_true", help="run although the code differs from HEAD; the report records it")
    si.add_argument("--out", type=Path, default=Path("runs/sampling"))
    sc = sub.add_parser("score")
    sc.add_argument("report", type=Path)
    sc.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.mode == "predict":
        return cmd_predict(args)
    if args.mode == "simulate":
        return cmd_simulate(args, parser)
    return cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
