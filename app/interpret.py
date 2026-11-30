"""Why a policy got its result: parameter counterfactuals, mechanism attribution, diversity, and learned-agent interpretability.

Everything is computed from the repository's own code on the run's own episodes:
  counterfactuals   the policy re-run on the same seeds with one instance parameter changed,
                    paired against the run's own per-seed failure rates;
  attribution       the drop in the final quarter's expected failure when one mechanism's
                    resistance is set back to its initial value, exactly through
                    ocmdp.core.selection.failure_probability;
  diversity         entropy of the realised drug mix over drugs and, through
                    ocmdp.objectives.pushforward_entropy, over mechanism classes, beside the
                    occupancy entropies of ocmdp.eval.metrics;
  interpretability  for OC-SAC and SAC, torch autograd on the real Agent.policy: input
                    sensitivity per observation block, the class masses and class entropy per
                    quarter, and the policy's response to a raised observed resistance.
"""

import math
import time
from dataclasses import replace

import numpy as np

from app import explain
from ocmdp.core.selection import failure_probability
from ocmdp.eval.metrics import occupancy_entropy, pushforward_occupancy_entropy

COUNTERFACTUAL_BUDGET_S = 20.0  # the whole counterfactual panel of one run, over every policy
SENSITIVITY_STATES = 48  # observed states sampled along the rollouts for the gradient estimate
RESISTANCE_BUMP = 0.1
SYMBOL = {"lam": "λ", "delay": "delay", "kappa": "κ", "rho": "ρ", "resistance_noise": "σ"}


def counterfactual_settings(env_key: str, params: dict) -> list[dict]:
    """One parameter changed at a time, each only where the environment accepts the value and it differs from the run's.

    λ halved and doubled within [0, 0.99]; delay to 0 and one more; κ halved and doubled with
    κ + δ ≤ 1 and κ ≤ 0.95; ρ to 0 and 0.5 where the environment has ρ; σ to 0 and 0.2.
    """
    out = []

    def add(name, value, short, setting):
        if value != params[name]:
            out.append({"parameter": name, "label": SYMBOL[name], "value": value, "short": short, "setting": setting})

    lam = params["lam"]
    add("lam", round(lam / 2, 4), f"λ halved to {lam / 2:g}", f"half the occupancy memory (λ {lam / 2:g} instead of {lam:g})")
    if lam * 2 <= 0.99:
        add("lam", round(lam * 2, 4), f"λ doubled to {lam * 2:g}", f"double the occupancy memory (λ {lam * 2:g} instead of {lam:g})")
    delay = params["delay"]
    add("delay", 0, "delay set to 0", f"no delay between prescribing and selection pressure (0 instead of {delay})")
    if delay + 1 <= 8:
        add("delay", delay + 1, f"delay raised to {delay + 1}", f"one more quarter of delay ({delay + 1} instead of {delay})")
    kappa, delta = params["kappa"], params["delta"]
    add("kappa", round(kappa / 2, 4), f"κ halved to {kappa / 2:g}", f"half the acquisition rate (κ {kappa / 2:g} instead of {kappa:g})")
    if kappa * 2 + delta <= 1.0 and kappa * 2 <= 0.95:
        add("kappa", round(kappa * 2, 4), f"κ doubled to {kappa * 2:g}", f"double the acquisition rate (κ {kappa * 2:g} instead of {kappa:g})")
    if "rho" in params:
        rho = params["rho"]
        add("rho", 0.0, "ρ set to 0", f"no cross-resistance (ρ 0 instead of {rho:g})")
        add("rho", 0.5, "ρ set to 0.5", f"cross-resistance ρ 0.5 instead of {rho:g}")
    sigma = params["resistance_noise"]
    add("resistance_noise", 0.0, "σ set to 0", f"no resistance noise (σ 0 instead of {sigma:g})")
    add("resistance_noise", 0.2, "σ set to 0.2", f"resistance noise σ 0.2 instead of {sigma:g}")
    return out


def counterfactual_order(plan, order: list[str]) -> list[str]:
    """Cheap policies first and the planner last, so the panel cap falls on the planner rather than on the heuristics."""
    return [key for key in order if key != "planner"] + [key for key in order if key == "planner"]


def counterfactual_rows(simulator, plan, key: str, result: dict, budget_s: float) -> dict:
    """The policy's paired failure under each counterfactual setting, or why the set was skipped.

    The estimate is the policy's own runtime in the run times the number of settings; a set
    whose estimate exceeds what is left of the panel cap is skipped and says so, and a set
    that runs past the cap stops there, leaving its remaining rows not measured.
    """
    settings = counterfactual_settings(plan.env_key, plan.params)
    estimate = result["seconds"] * len(settings)
    label = result["label"]
    if estimate > budget_s:
        return {"key": key, "label": label, "rows": [], "skipped": True, "estimate_s": estimate, "seconds": 0.0, "finding": explain.NOT_MEASURED,
                "note": f"Counterfactuals for {label} not measured: {len(settings)} re-runs at about {result['seconds']:.1f} s each would take "
                        f"about {estimate:.0f} s, more than the {max(budget_s, 0.0):.0f} s left of the {COUNTERFACTUAL_BUDGET_S:.0f} s panel cap."}  # fmt: skip
    e = result["expected_failure_rate"]
    base = e["per_seed"]
    learned = key in plan.learned
    rows = []
    started = time.perf_counter()
    for setting in settings:
        params = dict(plan.params) | {setting["parameter"]: setting["value"]}
        row = {key_: setting[key_] for key_ in ("parameter", "label", "value", "short", "setting")} | {"baseline_value": plan.params[setting["parameter"]]}
        if learned and setting["parameter"] == "delay":
            row |= {"available": False, "sentence": f"{explain.NOT_MEASURED}: a different delay changes the length of the observation this agent was trained on."}
            rows.append(row)
            continue
        if time.perf_counter() - started > budget_s:
            row |= {"available": False, "sentence": f"{explain.NOT_MEASURED}: the {COUNTERFACTUAL_BUDGET_S:.0f} s panel cap was reached before this setting ran."}
            rows.append(row)
            continue
        try:
            other = simulator.run_policy(replace(plan, params=params), key)
        except Exception as exc:  # noqa: BLE001  one refused setting must not lose the rest of the table
            row |= {"available": False, "sentence": f"{explain.NOT_MEASURED}: {exc}"}
            rows.append(row)
            continue
        o = other["expected_failure_rate"]
        diff = simulator.interval([a - b for a, b in zip(o["per_seed"], base)])
        row |= {"available": True, "expected_failure_rate": {k: o[k] for k in ("mean", "lo", "hi", "n", "per_seed")}, "diff": diff,
                "sentence": explain.counterfactual_sentence(label, setting["setting"], e["mean"], o["mean"], diff["mean"], diff["lo"], diff["hi"], diff["n"])}  # fmt: skip
        rows.append(row)
    return {"key": key, "label": label, "rows": rows, "skipped": False, "seconds": time.perf_counter() - started, "estimate_s": estimate,
            "base": {k: e[k] for k in ("mean", "lo", "hi", "n")}, "finding": explain.counterfactual_finding(label, rows)}  # fmt: skip


def attribution(logs: list, coupling_matrix: np.ndarray, interval, label: str) -> dict:
    """Per mechanism j, F(r) − F(r with r_j set back to its initial value) in the final quarter, mean over seeds.

    F is the expected failure of the drugs given in the final quarter, Σ_a share_a ·
    failure_probability(r, C)_a, with r the resistance those patients met (the state at the
    start of the quarter, as the environment uses it).
    """
    C = np.asarray(coupling_matrix, dtype=np.float64)
    n_mech = C.shape[1]
    per_seed, totals = [], []
    for log in logs:
        last = int(log.decision_quarter.max())
        given = log.actions[log.decision_quarter == last]
        shares = np.bincount(given, minlength=C.shape[0]) / len(given)
        r_final, r_init = log.resistance[last], log.resistance[0]
        failure = float(shares @ failure_probability(r_final, C))
        drops = []
        for j in range(n_mech):
            reset = r_final.copy()
            reset[j] = r_init[j]
            drops.append(failure - float(shares @ failure_probability(reset, C)))
        per_seed.append(drops)
        totals.append(failure)
    stack = np.array(per_seed)
    contributions = [{"mechanism": j} | interval(stack[:, j]) for j in range(n_mech)]
    final = interval(totals)
    quarter = int(logs[0].decision_quarter.max()) + 1
    return {"quarter": quarter, "final_failure": final, "contributions": contributions, "per_seed": stack.tolist(),
            "sentence": explain.attribution_sentence(label, final["mean"], contributions, quarter, len(logs)),
            "finding": explain.attribution_finding(contributions)}  # fmt: skip


def diversity(logs: list, n_drugs: int, per_quarter: int, assignment: np.ndarray, interval) -> dict:
    """Entropy of the realised drug mix over drugs and over classes, and the occupancy entropies, mean over quarters then seeds."""
    import torch

    from ocmdp.objectives.pushforward_entropy import categorical_entropy, pushforward_entropy

    A = torch.as_tensor(np.asarray(assignment, dtype=np.float64))
    h_drug, h_class, h_occ, h_occ_class = [], [], [], []
    for log in logs:
        counts = np.zeros((int(log.decision_quarter.max()) + 1, n_drugs))
        np.add.at(counts, (log.decision_quarter, log.actions), 1.0)
        shares = torch.as_tensor(counts / per_quarter)
        h_drug.append(categorical_entropy(shares).mean().item())
        h_class.append(pushforward_entropy(shares, A).mean().item())
        h_occ.append(occupancy_entropy(log.occupancy))
        h_occ_class.append(pushforward_occupancy_entropy(log.occupancy, np.asarray(assignment)))
    n_classes = int(np.asarray(assignment).shape[1])
    out = {"drug": interval(h_drug), "class": interval(h_class), "occupancy": interval(h_occ), "occupancy_class": interval(h_occ_class),
           "drug_max": math.log(n_drugs), "class_max": math.log(n_classes) if n_classes else 0.0}  # fmt: skip
    out["sentence"] = explain.diversity_sentence(out["drug"]["mean"], out["drug_max"], out["class"]["mean"], out["class_max"],
                                                 out["occupancy"]["mean"], len(logs))  # fmt: skip
    return out


def observation_blocks(env) -> list[dict]:
    """Index ranges of the observation blocks as MechanismObservation lays them out.

    The layout is resistance (M), occupancy (K), time (1), this quarter's counts (K) and the
    pending occupancy (K · delay); time and counts are adjacent and reported as one block.
    """
    toy = env.unwrapped
    m = toy.coupling.n_mechanisms
    k = env.mechanism_map.shape[1]
    delay = toy.config.delay
    bounds = [("resistance", m), ("occupancy", k), ("time and counts", 1 + k), ("pending", k * delay)]
    out, start = [], 0
    for label, size in bounds:
        out.append({"label": label, "start": start, "end": start + size})
        start += size
    if start != env.observation_space.shape[0]:
        raise RuntimeError(f"observation blocks cover {start} entries but the observation has {env.observation_space.shape[0]}")
    return out


def sensitivity(agents: list, observations: list[np.ndarray], blocks: list[dict]) -> dict:
    """Mean |∂π_a/∂o_i| over sampled states and drugs a, averaged within each observation block.

    States are spread evenly over every (seed, quarter) pair the agents saw; each state's
    Jacobian is taken with torch.autograd on the agent that acted on that seed.
    """
    import torch

    all_states = [(i, q) for i, obs in enumerate(observations) for q in range(len(obs))]
    if len(all_states) > SENSITIVITY_STATES:
        all_states = [all_states[int(round(t))] for t in np.linspace(0, len(all_states) - 1, SENSITIVITY_STATES)]
    jac_sum = None
    for i, q in all_states:
        agent = agents[i]
        o = torch.as_tensor(observations[i][q], dtype=torch.float32)
        jac = torch.autograd.functional.jacobian(lambda x, agent=agent: agent.policy(x[None])[0], o)  # (A, obs_dim)
        jac_sum = jac.abs() if jac_sum is None else jac_sum + jac.abs()
    per_input = (jac_sum / len(all_states)).mean(dim=0).numpy()  # (obs_dim,), mean over drugs
    out = []
    for b in blocks:
        size = b["end"] - b["start"]
        value = float(per_input[b["start"]:b["end"]].mean()) if size else None
        out.append({"label": b["label"], "size": size, "start": b["start"], "end": b["end"], "mean_abs_gradient": value})
    return {"blocks": out, "states": len(all_states), "per_input": per_input.tolist(),
            "sentence": explain.sensitivity_sentence(out, len(all_states), len(agents)), "finding": explain.sensitivity_finding(out)}  # fmt: skip


def interpret_agent(agents: list, observations: list[np.ndarray], env, classes: list[dict], interval) -> dict:
    """Input sensitivity, class masses and entropy per quarter, and the local state counterfactual, for one learned policy's rollouts.

    `agents[i]` acted on seed i and `observations[i]` holds the observation it saw at each
    quarter boundary of that seed's episode, shape (Q, obs_dim).
    """
    import torch

    from ocmdp.objectives.pushforward_entropy import pushforward_entropy

    started = time.perf_counter()
    assignment = torch.as_tensor(env.unwrapped.coupling.mechanism_assignment(), dtype=torch.float32)
    n_classes = assignment.shape[1]
    n_mech = env.unwrapped.coupling.n_mechanisms
    class_labels = [c["label"] for c in classes]
    n = len(agents)

    # ---- policy over time: class masses and class entropy per quarter, mean over seeds
    masses, entropies = [], []
    with torch.no_grad():
        for agent, obs in zip(agents, observations):
            probs = agent.policy(torch.as_tensor(obs, dtype=torch.float32))  # (Q, A)
            masses.append((probs @ assignment).numpy())
            entropies.append(pushforward_entropy(probs, assignment).numpy())
    Q = min(len(m) for m in masses)
    mass_mean = np.stack([m[:Q] for m in masses]).mean(axis=0)
    ent_stack = np.stack([e[:Q] for e in entropies])
    halves = np.array([interval(ent_stack[:, q])["half_width"] for q in range(Q)])
    class_entropy = ent_stack.mean(axis=0)
    top_final = int(mass_mean[-1].argmax())
    over_time = {"quarters": list(range(1, Q + 1)), "class_mass_mean": mass_mean.tolist(), "class_entropy": class_entropy.tolist(),
                 "class_entropy_lo": (class_entropy - halves).tolist(), "class_entropy_hi": (class_entropy + halves).tolist(),
                 "class_max": math.log(n_classes), "sentence": explain.concentration_sentence(class_entropy.tolist(), math.log(n_classes), n),
                 "finding": explain.over_time_finding(class_labels[top_final], float(mass_mean[-1, top_final]), Q)}  # fmt: skip

    # ---- local counterfactual on the final-quarter state: resistance block entries are observation indices 0..M-1
    rows = []
    with torch.no_grad():
        for j in range(n_mech):
            before, after, top_before, top_after = [], [], [], []
            for agent, obs in zip(agents, observations):
                o = torch.as_tensor(obs[Q - 1], dtype=torch.float32)
                bumped = o.clone()
                bumped[j] = torch.clamp(bumped[j] + RESISTANCE_BUMP, max=1.0)
                p0 = agent.policy(o[None])[0] @ assignment
                p1 = agent.policy(bumped[None])[0] @ assignment
                top = int(p0.argmax())
                before.append(float(p0[top]))
                after.append(float(p1[top]))
                top_before.append(top)
                top_after.append(int(p1.argmax()))
            modal = max(set(top_before), key=top_before.count)
            rows.append({"mechanism": j, "top_class_before": class_labels[modal], "top_probability_before": float(np.mean(before)),
                         "top_probability_after": float(np.mean(after)), "change": interval([a - b for a, b in zip(after, before)]),
                         "top_class_changes": int(sum(a != b for a, b in zip(top_after, top_before))), "n": n})  # fmt: skip
    local = {"quarter": Q, "bump": RESISTANCE_BUMP, "rows": rows, "sentence": explain.local_counterfactual_sentence(rows, Q, RESISTANCE_BUMP),
             "finding": explain.local_finding(rows, RESISTANCE_BUMP)}  # fmt: skip
    return {"sensitivity": sensitivity(agents, observations, observation_blocks(env)), "over_time": over_time, "local": local,
            "seconds": time.perf_counter() - started}  # fmt: skip
