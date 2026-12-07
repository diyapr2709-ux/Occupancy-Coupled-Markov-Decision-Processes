"""Fit the reduced occupancy-selection model to yearly consumption-resistance panels.

    .venv/bin/python experiments/data/calibrate_occupancy.py [--sector community|hospital|both] [--bootstrap 200] [--seed 0]

For each country, pathogen, antimicrobial group and consumption sector with at least MIN_YEARS consecutive
years of both series, the model of ocmdp.core.occupancy and ocmdp.core.selection is run at yearly steps:

    s_t     = consumption share of the matching ATC group among the J01 level-3 groups of that sector
    mu_t    = lam * mu_{t-1} + (1 - lam) * s_{t-d}          (OccupancyMeasure, delay d years, mu_0 = s_0)
    r_{t+1} = r_t + kappa * mu_t * (1 - r_t) - delta * r_t   (resistance_step, r_0 = observed share)

and the trajectory simulated from the first observed resistant share is compared with the observed
shares by unweighted least squares over a fixed grid: lam in LAM_GRID, d in DELAY_GRID, kappa and delta
on geometric grids with kappa + delta <= 1 (check_rates). The occupancy has two actions, "this group" and
"everything else", so the pressure on the group's mechanism is mu_t itself (C = identity on the one
mechanism tracked). Input shares before the first year are taken equal to the first year's share, which is
the steady-state assumption the environment also makes at reset.

Uncertainty is a bootstrap over years: each replicate reweights the fitted years with multinomial
weights (n draws of n years) and refits the whole grid; intervals are the 2.5 and 97.5 percentiles of
the refits, and for lam and d the frequency of each grid value. The near-equivalent set, every grid
point whose squared error is within NEAR_FRACTION of the minimum, is reported with its parameter ranges
because ten yearly points identify the relaxation rate kappa * mean(s) + delta and the fixed point far
better than kappa, delta, lam and d separately.

Output: runs/calibration/calibration_<timestamp>.json (settings, inputs with SHA-256, every panel) and a
flat CSV beside it. Nothing under runs/ is modified; each invocation adds a new pair of files.
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocmdp.core.occupancy import OccupancyMeasure  # noqa: E402
from ocmdp.core.selection import check_rates, resistance_step  # noqa: E402
from pull_common import CALIBRATION_DIR, read_csv, sha256_file  # noqa: E402

EARS_NET_CSV = CALIBRATION_DIR / "ears-net" / "ears_net_resistance.csv"
ESAC_NET_CSV = CALIBRATION_DIR / "esac-net-aer-2022" / "esac_net_consumption.csv"
RUNS_DIR = ROOT / "runs" / "calibration"

MIN_YEARS = 10
MIN_TESTED = 30  # a year's resistant share enters the fit only with at least this many isolates tested
NEAR_FRACTION = 0.05
LAM_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
DELAY_GRID = (0, 1, 2)
RATE_GRID = tuple(float(x) for x in np.round(np.geomspace(1e-3, 1.0, 31), 6))
J01_LEVEL3 = ("J01A", "J01C", "J01D", "J01E", "J01F", "J01M", "J01X")

# EARS-Net (pathogen, antimicrobial group) -> ATC group whose consumption share is the selection pressure,
# and the sectors in which that group is reported. Carbapenem (J01DH) consumption is a hospital-only table.
PRESSURE_MAP = {
    ("Escherichia coli", "Fluoroquinolones"): ("J01M", ("community", "hospital")),
    ("Klebsiella pneumoniae", "Fluoroquinolones"): ("J01M", ("community", "hospital")),
    ("Pseudomonas aeruginosa", "Fluoroquinolones"): ("J01M", ("community", "hospital")),
    ("Acinetobacter spp.", "Fluoroquinolones"): ("J01M", ("community", "hospital")),
    ("Escherichia coli", "Third-generation cephalosporins"): ("J01D", ("community", "hospital")),
    ("Klebsiella pneumoniae", "Third-generation cephalosporins"): ("J01D", ("community", "hospital")),
    ("Escherichia coli", "Aminopenicillins"): ("J01C", ("community", "hospital")),
    ("Streptococcus pneumoniae", "Penicillins"): ("J01C", ("community", "hospital")),
    ("Streptococcus pneumoniae", "Macrolides"): ("J01F", ("community", "hospital")),
    ("Escherichia coli", "Carbapenems"): ("J01DH", ("hospital",)),
    ("Klebsiella pneumoniae", "Carbapenems"): ("J01DH", ("hospital",)),
    ("Pseudomonas aeruginosa", "Carbapenems"): ("J01DH", ("hospital",)),
    ("Acinetobacter spp.", "Carbapenems"): ("J01DH", ("hospital",)),
}


def rate_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Every (kappa, delta) on the grid that check_rates accepts, as two flat arrays."""
    k, d = np.meshgrid(RATE_GRID, RATE_GRID, indexing="ij")
    keep = (k + d) <= 1.0
    kappa, delta = k[keep], d[keep]
    check_rates(kappa, delta)
    return kappa, delta


def occupancy_path(shares: np.ndarray, lam: float, delay: int) -> np.ndarray:
    """mu_t for t = 0..T-1 as the kernel sees it; the input before year 0 is taken as the year-0 share."""
    occ = OccupancyMeasure(2, lam, delay=delay, init=np.array([shares[0], 1.0 - shares[0]]))
    for _ in range(delay):  # pre-sample history at the steady-state share, so mu_0 already reflects s_0
        occ.update(np.array([shares[0], 1.0 - shares[0]]))
    mu = np.empty(len(shares))
    for t, s in enumerate(shares):
        mu[t] = occ.update(np.array([s, 1.0 - s]))[0]
    return mu


def simulate(r0: float, mu: np.ndarray, kappa: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Trajectories r_1..r_{T-1} for every (kappa, delta), shape (T-1, len(kappa)); mu[t] drives the step t -> t+1."""
    r = np.full(kappa.shape, r0)
    out = np.empty((len(mu) - 1, len(kappa)))
    for t in range(len(mu) - 1):
        r = resistance_step(r, mu[t], kappa, delta)
        out[t] = r
    return out


def fit_grid(shares: np.ndarray, resistant: np.ndarray, weights: np.ndarray, kappa: np.ndarray, delta: np.ndarray):
    """Weighted squared error at every grid point; returns (sse[lam, d, pair], trajectories by (lam, d))."""
    sse = np.empty((len(LAM_GRID), len(DELAY_GRID), len(kappa)))
    paths = {}
    for i, lam in enumerate(LAM_GRID):
        for j, d in enumerate(DELAY_GRID):
            mu = occupancy_path(shares, lam, d)
            pred = simulate(resistant[0], mu, kappa, delta)
            sse[i, j] = (weights[:, None] * (pred - resistant[1:, None]) ** 2).sum(0)
            paths[(i, j)] = (mu, pred)
    return sse, paths


def argmin3(sse: np.ndarray) -> tuple[int, int, int]:
    return tuple(int(x) for x in np.unravel_index(int(np.argmin(sse)), sse.shape))


def fit_panel(shares: np.ndarray, resistant: np.ndarray, kappa: np.ndarray, delta: np.ndarray, rng: np.random.Generator,
              n_boot: int) -> dict:
    n_fit = len(resistant) - 1
    sse, paths = fit_grid(shares, resistant, np.ones(n_fit), kappa, delta)
    i, j, k = argmin3(sse)
    best_sse = float(sse[i, j, k])
    sst = float(((resistant[1:] - resistant[1:].mean()) ** 2).sum())
    mu, pred = paths[(i, j)]
    near = np.argwhere(sse <= best_sse * (1.0 + NEAR_FRACTION))
    mean_share = float(shares.mean())

    boot = {"lam": [], "delay": [], "kappa": [], "delta": [], "relaxation_rate": [], "fixed_point": []}
    for _ in range(n_boot):
        w = rng.multinomial(n_fit, np.full(n_fit, 1.0 / n_fit)).astype(float)
        bi, bj, bk = argmin3(fit_grid(shares, resistant, w, kappa, delta)[0])
        boot["lam"].append(LAM_GRID[bi])
        boot["delay"].append(DELAY_GRID[bj])
        boot["kappa"].append(float(kappa[bk]))
        boot["delta"].append(float(delta[bk]))
        boot["relaxation_rate"].append(float(kappa[bk] * mean_share + delta[bk]))
        boot["fixed_point"].append(float(kappa[bk] * mean_share / (kappa[bk] * mean_share + delta[bk])))

    def interval(xs):
        lo, hi = np.percentile(xs, [2.5, 97.5])
        return [float(lo), float(hi)]

    def frequencies(xs, grid):
        return {str(g): float(np.mean(np.asarray(xs) == g)) for g in grid}

    rate = float(kappa[k] * mean_share + delta[k])
    return {
        "n_years": int(len(resistant)), "n_fitted_points": n_fit,
        "mean_share": mean_share, "share_range": [float(shares.min()), float(shares.max())],
        "resistant_share_first": float(resistant[0]), "resistant_share_last": float(resistant[-1]),
        "identified": {"lam": LAM_GRID[i], "delay_years": DELAY_GRID[j], "kappa": float(kappa[k]), "delta": float(delta[k])},
        "derived": {
            "relaxation_rate_per_year": rate,
            "relaxation_rate_per_quarter_if_constant_within_year": float(1.0 - (1.0 - rate) ** 0.25) if rate < 1.0 else 1.0,
            "lam_per_quarter_if_constant_within_year": float(LAM_GRID[i] ** 0.25),
            "fixed_point_at_mean_share": float(kappa[k] * mean_share / (kappa[k] * mean_share + delta[k])),
        },
        "fit": {"sse": best_sse, "rmse": float(np.sqrt(best_sse / n_fit)), "sst_about_mean": sst,
                "r2_about_mean": float(1.0 - best_sse / sst) if sst > 0 else None,
                "rmse_constant_model": float(np.sqrt(sst / n_fit))},
        "near_equivalent_set": {
            "fraction_of_min_sse": NEAR_FRACTION, "size": int(len(near)), "grid_size": int(sse.size),
            "lam": sorted({LAM_GRID[a] for a, _, _ in near}), "delay_years": sorted({DELAY_GRID[b] for _, b, _ in near}),
            "kappa": [float(kappa[near[:, 2]].min()), float(kappa[near[:, 2]].max())],
            "delta": [float(delta[near[:, 2]].min()), float(delta[near[:, 2]].max())],
        },
        "bootstrap": {
            "replicates": n_boot,
            "lam_frequency": frequencies(boot["lam"], LAM_GRID), "delay_frequency": frequencies(boot["delay"], DELAY_GRID),
            "kappa_interval": interval(boot["kappa"]), "delta_interval": interval(boot["delta"]),
            "relaxation_rate_interval": interval(boot["relaxation_rate"]), "fixed_point_interval": interval(boot["fixed_point"]),
        },
        "series": {"shares": [float(x) for x in shares], "occupancy": [float(x) for x in mu],
                   "resistant_observed": [float(x) for x in resistant], "resistant_fitted": [float(x) for x in pred[:, k]]},
    }


def load_shares(rows: list[dict]) -> dict[tuple[str, str, str], dict[int, float]]:
    """(country, sector, atc_group) -> {year: share of the sector's J01 level-3 consumption}."""
    ddd: dict[tuple[str, str, int], dict[str, float]] = {}
    for r in rows:
        ddd.setdefault((r["country_code"], r["sector"], int(r["year"])), {})[r["atc_group"]] = float(r["ddd_per_1000_inh_per_day"])
    shares: dict[tuple[str, str, str], dict[int, float]] = {}
    for (country, sector, year), groups in ddd.items():
        if not all(g in groups for g in J01_LEVEL3):
            continue
        total = sum(groups[g] for g in J01_LEVEL3)
        if total <= 0:
            continue
        for group, value in groups.items():
            shares.setdefault((country, sector, group), {})[year] = value / total
    return shares


def load_resistance(rows: list[dict]) -> dict[tuple[str, str, str], dict[int, tuple[float, int]]]:
    """(country, pathogen, group) -> {year: (resistant share, n_tested)} for years with enough isolates."""
    out: dict[tuple[str, str, str], dict[int, tuple[float, int]]] = {}
    for r in rows:
        n = int(r["n_tested"])
        if n < MIN_TESTED or r["n_resistant"] == "":
            continue
        out.setdefault((r["country_code"], r["pathogen"], r["antimicrobial_group"]), {})[int(r["year"])] = (int(r["n_resistant"]) / n, n)
    return out


def longest_common_run(years_a, years_b) -> list[int]:
    common = sorted(set(years_a) & set(years_b))
    best, run = [], []
    for y in common:
        run = run + [y] if run and y == run[-1] + 1 else [y]
        if len(run) > len(best):
            best = run
    return best


def build_panels(shares, resistance, sectors) -> list[dict]:
    panels = []
    for (country, pathogen, group), by_year in sorted(resistance.items()):
        if (pathogen, group) not in PRESSURE_MAP:
            continue
        atc, atc_sectors = PRESSURE_MAP[(pathogen, group)]
        for sector in atc_sectors:
            if sector not in sectors or (country, sector, atc) not in shares:
                continue
            years = longest_common_run(shares[(country, sector, atc)], by_year)
            if len(years) < MIN_YEARS:
                continue
            panels.append({
                "country_code": country, "pathogen": pathogen, "antimicrobial_group": group, "atc_group": atc,
                "sector": sector, "years": years,
                "shares": np.array([shares[(country, sector, atc)][y] for y in years]),
                "resistant": np.array([by_year[y][0] for y in years]),
                "n_tested": [by_year[y][1] for y in years],
            })
    return panels


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sector", choices=("community", "hospital", "both"), default="both")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ears-net", type=Path, default=EARS_NET_CSV)
    p.add_argument("--esac-net", type=Path, default=ESAC_NET_CSV)
    p.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    a = p.parse_args(argv)
    sectors = ("community", "hospital") if a.sector == "both" else (a.sector,)

    shares = load_shares(read_csv(a.esac_net))
    resistance = load_resistance(read_csv(a.ears_net))
    panels = build_panels(shares, resistance, sectors)
    kappa, delta = rate_pairs()
    rng = np.random.default_rng(a.seed)
    results = []
    for n, panel in enumerate(panels, 1):
        fitted = fit_panel(panel["shares"], panel["resistant"], kappa, delta, rng, a.bootstrap)
        results.append({k: panel[k] for k in ("country_code", "pathogen", "antimicrobial_group", "atc_group", "sector", "years", "n_tested")} | fitted)
        ident = fitted["identified"]
        print(f"[{n}/{len(panels)}] {panel['country_code']} {panel['pathogen']} | {panel['antimicrobial_group']} ({panel['sector']}): "
              f"lam={ident['lam']} d={ident['delay_years']} kappa={ident['kappa']:.4g} delta={ident['delta']:.4g} "
              f"rmse={fitted['fit']['rmse']:.4f} r2={fitted['fit']['r2_about_mean']}", file=sys.stderr)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "inputs": {str(a.ears_net.relative_to(ROOT)): sha256_file(a.ears_net), str(a.esac_net.relative_to(ROOT)): sha256_file(a.esac_net)},
        "settings": {"sectors": sectors, "min_years": MIN_YEARS, "min_tested": MIN_TESTED, "bootstrap_replicates": a.bootstrap,
                     "seed": a.seed, "near_fraction": NEAR_FRACTION, "lam_grid": LAM_GRID, "delay_grid_years": DELAY_GRID,
                     "rate_grid": RATE_GRID, "rate_pairs": int(len(kappa)), "pressure_map": [list(k) + [v[0]] for k, v in PRESSURE_MAP.items()],
                     "share_denominator": J01_LEVEL3},
        "summary": summarise(results),
        "panels": results,
    }
    out = a.out_dir / f"calibration_{stamp}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    write_flat(a.out_dir / f"calibration_{stamp}_panels.csv", results)
    print(f"{len(results)} panels -> {out}")
    return 0


def summarise(results: list[dict]) -> dict:
    if not results:
        return {"panels": 0}
    def med_iqr(xs):
        q = np.percentile(xs, [25, 50, 75])
        return {"median": float(q[1]), "iqr": [float(q[0]), float(q[2])]}
    return {
        "panels": len(results),
        "lam_counts": {str(g): sum(r["identified"]["lam"] == g for r in results) for g in LAM_GRID},
        "delay_counts": {str(g): sum(r["identified"]["delay_years"] == g for r in results) for g in DELAY_GRID},
        "kappa": med_iqr([r["identified"]["kappa"] for r in results]),
        "delta": med_iqr([r["identified"]["delta"] for r in results]),
        "relaxation_rate_per_year": med_iqr([r["derived"]["relaxation_rate_per_year"] for r in results]),
        "r2_about_mean": med_iqr([r["fit"]["r2_about_mean"] for r in results if r["fit"]["r2_about_mean"] is not None]),
        "panels_with_r2_above_0.5": sum(1 for r in results if (r["fit"]["r2_about_mean"] or 0) > 0.5),
        "panels_whose_bootstrap_lam_is_spread": sum(1 for r in results if max(r["bootstrap"]["lam_frequency"].values()) < 0.5),
        "panels_whose_bootstrap_delay_is_spread": sum(1 for r in results if max(r["bootstrap"]["delay_frequency"].values()) < 0.5),
    }


def write_flat(path: Path, results: list[dict]) -> None:
    import csv
    cols = ["country_code", "pathogen", "antimicrobial_group", "atc_group", "sector", "first_year", "last_year", "lam", "delay_years",
            "kappa", "kappa_lo", "kappa_hi", "delta", "delta_lo", "delta_hi", "relaxation_rate_per_year", "rmse", "r2_about_mean",
            "near_set_size", "lam_mode_frequency", "delay_mode_frequency"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in results:
            w.writerow([r["country_code"], r["pathogen"], r["antimicrobial_group"], r["atc_group"], r["sector"], r["years"][0], r["years"][-1],
                        r["identified"]["lam"], r["identified"]["delay_years"], r["identified"]["kappa"], *r["bootstrap"]["kappa_interval"],
                        r["identified"]["delta"], *r["bootstrap"]["delta_interval"], r["derived"]["relaxation_rate_per_year"],
                        r["fit"]["rmse"], r["fit"]["r2_about_mean"], r["near_equivalent_set"]["size"],
                        max(r["bootstrap"]["lam_frequency"].values()), max(r["bootstrap"]["delay_frequency"].values())])


if __name__ == "__main__":
    sys.exit(main())
