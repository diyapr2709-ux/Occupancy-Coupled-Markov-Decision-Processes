"""Simulator: the repository's policies on paired seeds of a toy OC-MDP, summarised with Student-t intervals.

Every number comes from running repository code. Environments are ocmdp.envs.toy instances;
the class panel is built the way experiments/train_agent.py builds line B's (its
cross_resistance, ENV_KWARGS, MechanismObservation and assert_pending_occupancy). Policies
are the comparators of ocmdp.eval.vv.comparators, which the validation reports use, plus
ocmdp.baselines.heuristics.MyopicGreedy and, on the class panel, OC-SAC and SAC agents
loaded from dev or val checkpoints. Episodes run through ocmdp.eval.rollout.rollout.

Seeds are dev-tier protocol seeds (seeds.yaml); each episode runs on its evaluation seed
(ocmdp.eval.seeds.eval_seed), as the comparator table does. The environment draws from its
own stream, independent of the policy, so every policy meets the same patients and the same
resistance shocks and per-seed differences are paired. Means carry 95% t-intervals
(experiments/stats.t_interval) and the interquartile mean (experiments/train_agent.iqm).
"""

import hashlib
import inspect
import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from app import explain, interpret
from app.repo import LEARNED_TIERS, experiment_module, read_header
from ocmdp.baselines.heuristics import Cycling, MyopicGreedy
from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
from ocmdp.envs.wrappers import MechanismObservation
from ocmdp.eval.metrics import expected_failure_rate
from ocmdp.eval.rollout import rollout
from ocmdp.eval.seeds import eval_seed
from ocmdp.eval.vv import comparators

MAX_SEEDS = 20
MIN_SEEDS = 2  # a t-interval needs at least two values
SCORED_TEST_PREREG = "2026-11-29-line-b-primary"  # the one test arm whose agents are offered, and only after scoring
SCORED_TEST_VARIANTS = ("oc-sac",)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scored_test_reports(root: Path) -> dict[str, str]:
    """Report name -> SHA-256, for every input a line B score printout lists: those reports have been scored."""
    out = {}
    for printout in sorted((root / "runs" / "line_b").glob("score_line_b_*.txt")):
        for line in printout.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == "input" and parts[2] == "sha256" and parts[1].endswith(".json"):
                out[parts[1]] = parts[3]
    return out
MAX_POLICIES = 8  # one validated series colour per policy in a run
MAX_MECHANISMS = 6
MAX_DRUGS = 30
TIME_BUDGET_S = 20.0  # a request whose estimated runtime exceeds this is refused before it starts
SECONDS_PER_DECISION = 8e-5  # conservative per-decision cost of a heuristic or learned rollout, for the estimate only
PLANNER_SECONDS_AT_40 = 4.5  # conservative cost of one planner episode at horizon 40, for the estimate only
PLANNER_MAX_HORIZON = 60
LINE_B_CLASS_SIZES = (8, 5, 4, 2, 1)  # line B's instance (preregistrations/2026-11-29-line-b-*.yaml, arm_arguments)
LEVEL = 0.95
WORKERS = (  # the two workers that run after the policies, in this order
    ("counterfactual", "Counterfactual worker", "re-runs each policy with one instance parameter changed at a time"),
    ("interpretability", "Interpretability worker", "autograd on each learned agent's policy along its own rollouts"),
)


class SimulationError(ValueError):
    """A request the simulator refuses, with a message fit to show the person who sent it."""


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    kind: str  # "float" or "int"
    minimum: float
    maximum: float
    step: float
    default: float
    help: str = ""

    def as_dict(self) -> dict:
        return {"name": self.name, "label": self.label, "kind": self.kind, "min": self.minimum, "max": self.maximum,
                "step": self.step, "default": self.default, "help": self.help}  # fmt: skip

    def parse(self, raw) -> float | int:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raise SimulationError(f"{self.label} must be a number")
        if self.kind == "int":
            if raw != int(raw):
                raise SimulationError(f"{self.label} must be a whole number")
            raw = int(raw)
        if not self.minimum <= raw <= self.maximum:
            raise SimulationError(f"{self.label} must lie in [{self.minimum}, {self.maximum}]")
        return raw if self.kind == "int" else float(raw)


_TOY = {f.name: f.default for f in fields(ToyConfig)}
_TWO_DRUG = inspect.signature(ToyConfig.two_drug).parameters
_PAIRED = inspect.signature(ToyConfig.paired).parameters

COMMON_PARAMS = (
    ParamSpec("kappa", "Acquisition rate κ", "float", 0.01, 0.95, 0.01, _TOY["kappa"], "how fast bacteria become resistant while a drug is used heavily (per quarter); κ + δ ≤ 1"),
    ParamSpec("delta", "Reversion rate δ", "float", 0.005, 0.5, 0.005, _TOY["delta"], "how fast resistance fades when the drug is rested, because resistance costs the bacteria (per quarter)"),
    ParamSpec("lam", "Occupancy memory λ", "float", 0.0, 0.99, 0.01, _TOY["lam"], "how long past prescribing keeps counting: 0 forgets at once, near 1 remembers for years"),
    ParamSpec("delay", "Delay", "int", 0, 8, 1, _TOY["delay"], "quarters before today's prescribing starts to push resistance"),
    ParamSpec("resistance_noise", "Resistance noise σ", "float", 0.0, 0.8, 0.01, _TOY["resistance_noise"], "random swings in resistance each quarter"),
    ParamSpec("horizon_quarters", "Horizon", "int", 4, 80, 1, _TOY["horizon_quarters"], "how many quarters each simulated run lasts"),
    ParamSpec("decisions_per_quarter", "Decisions per quarter", "int", 1, 50, 1, _TOY["decisions_per_quarter"], "patients treated each quarter"),
    ParamSpec("contraindication_rate", "Contraindication rate", "float", 0.0, 0.9, 0.01, _TOY["contraindication_rate"], "chance a patient cannot take a given drug"),
)
RHO = ParamSpec("rho", "Cross-resistance ρ", "float", 0.0, 1.0, 0.01, _TWO_DRUG["rho"].default, "how much using one drug also builds resistance to the other: 0 none, 1 fully shared")
N_MECHANISMS = ParamSpec("n_mechanisms", "Mechanisms", "int", 2, MAX_MECHANISMS, 1, _PAIRED["n_mechanisms"].default, "one class of drugs per mechanism")
DRUGS_PER_MECHANISM = ParamSpec("drugs_per_mechanism", "Drugs per mechanism", "int", 1, 4, 1, _PAIRED["drugs_per_mechanism"].default, "interchangeable drugs in each class")
CLASS_SIZE = ParamSpec("class_sizes", "Class size", "int", 1, 10, 1, 1, "")

ENVIRONMENTS = {
    "two_drug": {"label": "TwoDrug", "params": (RHO,),
                 "description": "Two drugs, two mechanisms; each drug also selects for the other's mechanism with weight ρ (ToyConfig.two_drug)."},
    "paired": {"label": "PairedDrugs", "params": (N_MECHANISMS, DRUGS_PER_MECHANISM, RHO),
               "description": "Several interchangeable drugs per mechanism, so entropy over drugs and over mechanisms come apart (ToyConfig.paired)."},
    "class_panel": {"label": "Class panel", "params": (),
                    "description": "One mechanism per class of interchangeable drugs, built as experiments/train_agent.py builds line B's: "
                                   "jittered starts, Markov observation with the pending occupancy, observation mapped through C."},
}  # fmt: skip

HEURISTICS = (  # key, label, name prefix in ocmdp.eval.vv.comparators (None: built here)
    ("fixed", "Fixed guideline", "fixed[0]"),
    ("within-class", "Within-class mixing", "within-class"),
    ("cross-class", "Cross-class mixing", "cross-class"),
    ("cycling", "Cycling", None),
    ("tuned-rotation", "Tuned rotation", "tuned-rotation"),
    ("uniform", "Uniform mixing", "uniform"),
    ("greedy", "Myopic greedy", None),
    ("planner", "Planner", "oracle"),
)
HEURISTIC_KEYS = tuple(key for key, _, _ in HEURISTICS)
POLICY_NOTES = {
    "fixed": "drug 1 for every patient over the whole horizon",
    "within-class": "half and half between two interchangeable drugs; only on instances with classes to mix within and across",
    "cross-class": "half and half between the first drugs of two classes; only on instances with classes to mix within and across",
    "cycling": "rotates the first-line drug every period quarters",
    "tuned-rotation": "the best blind rotation, chosen once on the mean-field model from the nominal start",
    "uniform": "the same uniform mix in every state",
    "greedy": "the drug with the lowest current failure probability",
    "planner": "reads the true state and replans the rest of the horizon every 4 quarters on the mean-field model: the best "
               "schedule its planner finds, not a proven optimum. It is the reference bound only at σ = 0 without contraindications; "
               "under noise it plans on the noise-free model and is not a bound. "
               f"Runs only up to horizon {PLANNER_MAX_HORIZON} and within the request time cap.",
}  # fmt: skip
VARIANT_LABEL = {"oc-sac": "OC-SAC", "sac": "SAC"}
CONDITION_MAPS = {"c-given", "no-c"}
INSTANCE_FIELDS = ("kappa", "delta", "lam", "delay", "horizon_quarters", "decisions_per_quarter", "contraindication_rate")


@dataclass(frozen=True)
class Checkpoint:
    seed: int
    path: Path
    sha256: str
    size: int
    weights_sha256: str | None
    decisions: int


@dataclass(frozen=True)
class LearnedSource:
    """One agent variant of one dev or val training report whose final checkpoints are on this machine."""

    key: str
    variant: str
    tier: str
    report: Path
    condition: str
    class_sizes: tuple[int, ...]
    sigma: float
    instance: dict
    config: dict
    checkpoints: tuple[Checkpoint, ...]

    @property
    def label(self) -> str:
        cfg = self.config
        temperature = f"fixed α {cfg['alpha']:g}" if cfg.get("temperature") == "fixed" else f"learned α, c {cfg.get('target_fraction')}"
        if self.tier == "test":
            return f"{VARIANT_LABEL[self.variant]} (Claim B test agent, {temperature}, σ {self.sigma:g})"
        return f"{VARIANT_LABEL[self.variant]} ({self.tier}, {temperature})"

    def describe(self, root: Path) -> dict:
        return {
            "key": self.key, "label": self.label, "variant": self.variant, "tier": self.tier,
            "report": self.report.relative_to(root).as_posix(), "condition": self.condition,
            "class_sizes": list(self.class_sizes), "sigma": self.sigma, "checkpoints": len(self.checkpoints),
            "trained_instance": {name: self.instance.get(name) for name in INSTANCE_FIELDS},
            "temperature": self.config.get("temperature"), "alpha": self.config.get("alpha"),
            "total_quarters": self.config.get("total_quarters"),
        }  # fmt: skip


class LearnedCatalog:
    """OC-SAC and SAC agents from dev or val training reports, plus the scored Claim B test agent, loaded only after
    their files check out.

    A dev or val report is considered when its header declares that tier and its checkpoint folder
    checkpoints/<tier>/<report>/ exists next to it. A test-tier report stays closed past its header until the scorer
    has scored it: only the primary arm of line B, whose exact bytes a runs/line_b/score_line_b_*.txt printout lists
    as an input, is opened, and only its OC-SAC agent is offered. Each checkpoint must match the size and SHA-256 the
    report records, and the rebuilt agent's weight hash must equal the run's recorded final hash, before it acts.
    """

    MAX_LOADED = 120

    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.Lock()
        self._stamp = None
        self._sources: list[LearnedSource] = []
        self._notes: list[str] = []
        self._agents: OrderedDict[Path, object] = OrderedDict()
        self._fit_cache: dict[tuple, tuple[bool, str]] = {}

    def sources(self) -> tuple[list[LearnedSource], list[str]]:
        folder = self.root / "runs" / "train"
        reports = sorted(folder.glob("*.json")) if folder.is_dir() else []
        stamp = tuple((p.name, p.stat().st_mtime_ns) for p in reports)
        with self._lock:
            if stamp != self._stamp:
                self._sources, self._notes = self._discover(reports)
                self._stamp = stamp
            return list(self._sources), list(self._notes)

    def _discover(self, reports: list[Path]) -> tuple[list[LearnedSource], list[str]]:
        sources, archived, refused = [], 0, []
        scored = scored_test_reports(self.root)
        for report in reports:
            header = read_header(report)
            tier = header["tier"]
            if tier == "test" and header["prereg_slug"] == SCORED_TEST_PREREG and scored.get(report.name) == file_sha256(report):
                local = report.parent / "checkpoints" / tier / report.stem
                if local.is_dir():
                    try:
                        sources += [s for s in self._read_report(report, tier) if s.variant in SCORED_TEST_VARIANTS]
                    except (KeyError, TypeError, ValueError) as exc:
                        refused.append(f"{report.name}: {exc}")
                continue
            if tier not in LEARNED_TIERS:
                continue  # an unscored test report, or no tier in the header: never opened
            local = report.parent / "checkpoints" / tier / report.stem
            if not local.is_dir():
                archived += 1
                continue
            try:
                sources += self._read_report(report, tier)
            except (KeyError, TypeError, ValueError) as exc:
                refused.append(f"{report.name}: {exc}")
        notes = []
        if archived:
            notes.append(f"{archived} dev or val training reports have no checkpoint folder on this machine, so their agents are not offered.")
        notes += [f"Not offered, report unreadable: {line}" for line in refused]
        return sources, notes

    def _read_report(self, report: Path, tier: str) -> list[LearnedSource]:
        data = json.loads(report.read_text(encoding="utf-8"))
        args = data["args"]
        if args.get("tier") != tier:
            raise ValueError("its header tier and args.tier disagree")
        condition = data.get("condition", args.get("condition"))
        if condition not in CONDITION_MAPS:
            raise ValueError(f"unknown condition {condition!r}")
        class_sizes = tuple(int(n) for n in data["class_structure"]["class_sizes"])
        prefix = f"checkpoints/{tier}/{report.stem}/"
        groups: dict[tuple[str, float], list[Checkpoint]] = {}
        for run in data["runs"]:
            entries = run.get("checkpoints") or []
            if "diverged" in run or not entries:
                continue
            final = max(entries, key=lambda entry: entry["decisions"])
            path = report.parent / final["path"]
            if not final["path"].startswith(prefix) or not path.is_file():
                continue
            groups.setdefault((run["variant"], float(run["sigma"])), []).append(Checkpoint(
                int(run["seed"]), path, final["sha256"], int(final["bytes"]), run.get("parameter_sha256", {}).get("final"), int(final["decisions"])))  # fmt: skip
        out = []
        for (variant, sigma), checkpoints in sorted(groups.items()):
            if variant not in VARIANT_LABEL or len(checkpoints) < MIN_SEEDS:
                continue
            out.append(LearnedSource(
                key=f"learned:{report.stem}:{variant}:{sigma:g}", variant=variant, tier=tier, report=report, condition=condition,
                class_sizes=class_sizes, sigma=sigma, instance=dict(data["instance"]), config=dict(data["sac_config"][variant]),
                checkpoints=tuple(sorted(checkpoints, key=lambda c: c.seed))))  # fmt: skip
        return out

    def agent(self, checkpoint: Checkpoint):
        """The agent a checkpoint holds, after its size, SHA-256 and rebuilt weight hash have been checked."""
        from ocmdp.agents.oc_sac import load_checkpoint, parameter_sha256

        with self._lock:
            if checkpoint.path in self._agents:
                self._agents.move_to_end(checkpoint.path)
                return self._agents[checkpoint.path]
        blob = checkpoint.path.read_bytes()
        if len(blob) != checkpoint.size or hashlib.sha256(blob).hexdigest() != checkpoint.sha256:
            raise SimulationError(f"{checkpoint.path.name}: size or SHA-256 differs from its report")
        agent, _ = load_checkpoint(blob)
        if checkpoint.weights_sha256 is not None and parameter_sha256(agent) != checkpoint.weights_sha256:
            raise SimulationError(f"{checkpoint.path.name}: rebuilt weights differ from the run's final hash")
        with self._lock:
            self._agents[checkpoint.path] = agent
            while len(self._agents) > self.MAX_LOADED:
                self._agents.popitem(last=False)
        return agent

    def fits(self, source: LearnedSource, env) -> tuple[bool, str]:
        """Whether the source's first checkpoint loads cleanly and fits this environment's observation and drugs."""
        import torch

        toy = env.unwrapped
        signature = (source.key, env.observation_space.shape, toy.coupling.matrix.tobytes())
        if signature in self._fit_cache:
            return self._fit_cache[signature]
        try:
            agent = self.agent(source.checkpoints[0])
        except (SimulationError, OSError, RuntimeError, ValueError, KeyError) as exc:
            result = (False, f"its checkpoint did not load cleanly ({exc})")
        else:
            embeddings = toy.coupling.matrix if source.condition == "c-given" else np.eye(toy.coupling.n_drugs)
            expected = torch.tensor(embeddings, dtype=torch.float32)
            assignment = torch.tensor(toy.coupling.mechanism_assignment(), dtype=torch.float32)
            if agent.obs_dim != env.observation_space.shape[0] or agent.embeddings.shape != expected.shape \
                    or not torch.equal(agent.embeddings, expected) or not torch.equal(agent.assignment, assignment):  # fmt: skip
                result = (False, f"it was trained on class sizes {' '.join(map(str, source.class_sizes))} with delay "
                                 f"{source.instance.get('delay')}, and its observation or drugs do not match this environment")  # fmt: skip
            else:
                result = (True, "")
        self._fit_cache[signature] = result
        return result


@dataclass
class Plan:
    env_key: str
    params: dict
    seeds: list[int]
    reference: str
    cycling_period: int
    policies: list[str]
    learned: dict[str, LearnedSource] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    classes: list[tuple[int, ...]] = field(default_factory=list)
    n_drugs: int = 0
    n_mechanisms: int = 0


class Simulator:
    def __init__(self, root: Path):
        self.root = root
        self.catalog = LearnedCatalog(root)
        self._dev = None

    # ------------------------------------------------------------------ options
    def dev_seeds(self) -> range:
        if self._dev is None:
            self._dev = experiment_module(self.root, "train_agent").load_tiers(self.root / "seeds.yaml")["dev"]
        return self._dev

    def options(self) -> dict:
        sources, notes = self.catalog.sources()
        learned = []
        for source in sources:
            params = {spec.name: spec.default for spec in COMMON_PARAMS}
            params |= {name: source.instance[name] for name in INSTANCE_FIELDS if name in source.instance}
            params |= {"class_sizes": list(source.class_sizes), "resistance_noise": source.sigma}
            try:
                ok, reason = self.catalog.fits(source, self.build_env("class_panel", params, source.condition))
            except SimulationError as exc:
                ok, reason = False, str(exc)
            if ok:
                learned.append(source.describe(self.root) | {"env": "class_panel"})
            else:
                notes.append(f"{source.label} from {source.report.name} is not offered: {reason}.")
        if not any(source["env"] == "class_panel" for source in learned):
            notes.append("No dev or val checkpoint on this machine loads cleanly for the class panel.")
        notes.append("No dev or val checkpoint was trained on TwoDrug or PairedDrugs, so learned agents are offered on the class panel only.")
        dev = self.dev_seeds()
        return {
            "environments": [
                {"key": key, "label": env["label"], "description": env["description"], "params": [p.as_dict() for p in env["params"]]}
                | ({"class_sizes": {"default": list(LINE_B_CLASS_SIZES), "min": CLASS_SIZE.minimum, "max": CLASS_SIZE.maximum,
                                    "max_classes": MAX_MECHANISMS, "max_drugs": MAX_DRUGS}} if key == "class_panel" else {})  # fmt: skip
                for key, env in ENVIRONMENTS.items()
            ],
            "params": [p.as_dict() for p in COMMON_PARAMS],
            "policies": [{"key": key, "label": label, "note": POLICY_NOTES[key], "kind": "planner" if key == "planner" else "heuristic"}
                         for key, label, _ in HEURISTICS],  # fmt: skip
            "cycling_period": {"default": 4, "min": 1, "max": 20},
            "learned": learned,
            "learned_notes": notes,
            "seeds": {"tier": "dev", "first": dev.start, "last": dev.stop - 1, "min": MIN_SEEDS, "max": MAX_SEEDS, "default": 4,
                      "episode_seed": "each protocol seed s runs on evaluation seed eval_seed(s), as the comparator table does"},  # fmt: skip
            "limits": {"max_policies": MAX_POLICIES, "time_budget_s": TIME_BUDGET_S, "planner_max_horizon": PLANNER_MAX_HORIZON},
            "level": LEVEL,
        }

    # ------------------------------------------------------------------ environments and policies
    def build_env(self, env_key: str, params: dict, condition: str = "c-given"):
        common = {spec.name: params[spec.name] for spec in COMMON_PARAMS}
        try:
            if env_key == "two_drug":
                return ToyOCMDPEnv(ToyConfig.two_drug(params["rho"], **common))
            if env_key == "paired":
                return ToyOCMDPEnv(ToyConfig.paired(params["n_mechanisms"], params["drugs_per_mechanism"], params["rho"], **common))
            script = experiment_module(self.root, "train_agent")
            config = ToyConfig(cross_resistance=script.cross_resistance(tuple(params["class_sizes"])), **common, **script.ENV_KWARGS)
            toy = ToyOCMDPEnv(config)
            env = MechanismObservation(toy) if condition == "c-given" else MechanismObservation(toy, mechanism_map=np.eye(toy.coupling.n_drugs))
            script.assert_pending_occupancy(env)
            return env
        except ValueError as exc:
            raise SimulationError(f"the environment refused these parameters: {exc}") from exc

    def make_policy(self, key: str, env, period: int):
        """The policy for `key`, taken from ocmdp.eval.vv.comparators where it is one of them."""
        n = env.action_space.n
        if key == "greedy":
            return MyopicGreedy()
        if key == "cycling":
            return Cycling(n, period=period)
        prefix = dict((k, p) for k, _, p in HEURISTICS)[key]
        for policy in comparators(env):
            if policy.name == prefix or policy.name.startswith(prefix + "["):
                return policy
        return None

    def label(self, key: str, plan: Plan, policy=None) -> str:
        if key in plan.learned:
            return plan.learned[key].label
        if key == "cycling":
            return f"Cycling every {plan.cycling_period} q"
        if key == "planner":
            return "Planner (full information)" if plan.params["resistance_noise"] == 0 else "Replanning planner"
        if key == "tuned-rotation" and policy is not None:
            return "Tuned rotation " + policy.name.removeprefix("tuned-rotation")
        return dict((k, label) for k, label, _ in HEURISTICS)[key]

    # ------------------------------------------------------------------ requests
    def prepare(self, request: dict) -> Plan:
        if not isinstance(request, dict):
            raise SimulationError("the request must be a JSON object")
        env_key = request.get("env")
        if env_key not in ENVIRONMENTS:
            raise SimulationError(f"env must be one of {', '.join(ENVIRONMENTS)}")
        raw = request.get("params") or {}
        if not isinstance(raw, dict):
            raise SimulationError("params must be an object")
        params = {}
        for spec in COMMON_PARAMS + ENVIRONMENTS[env_key]["params"]:
            params[spec.name] = spec.parse(raw.get(spec.name, spec.default))
        if env_key == "class_panel":
            sizes = raw.get("class_sizes", list(LINE_B_CLASS_SIZES))
            if not isinstance(sizes, list) or not 1 <= len(sizes) <= MAX_MECHANISMS:
                raise SimulationError(f"class sizes must be a list of 1 to {MAX_MECHANISMS} whole numbers")
            params["class_sizes"] = [CLASS_SIZE.parse(size) for size in sizes]
            if sum(params["class_sizes"]) > MAX_DRUGS:
                raise SimulationError(f"the class panel holds at most {MAX_DRUGS} drugs")
        if env_key == "paired" and params["n_mechanisms"] * params["drugs_per_mechanism"] > MAX_DRUGS:
            raise SimulationError(f"PairedDrugs holds at most {MAX_DRUGS} drugs")
        period = ParamSpec("cycling_period", "Cycling period", "int", 1, 20, 1, 4).parse(request.get("cycling_period", 4))

        dev = self.dev_seeds()
        n_seeds = ParamSpec("seeds", "Seeds", "int", MIN_SEEDS, MAX_SEEDS, 1, 4).parse(request.get("seeds", 4))
        first = ParamSpec("first_seed", "First seed", "int", dev.start, dev.stop - 1, 1, dev.start).parse(request.get("first_seed", dev.start))
        seeds = list(range(first, first + n_seeds))
        if seeds[-1] not in dev:
            raise SimulationError(f"seeds must stay inside the dev tier, {dev.start} to {dev.stop - 1}")

        wanted = request.get("policies")
        if not isinstance(wanted, list) or not wanted or not all(isinstance(k, str) for k in wanted):
            raise SimulationError("choose at least one policy")
        wanted = list(dict.fromkeys(wanted))
        if len(wanted) > MAX_POLICIES:
            raise SimulationError(f"at most {MAX_POLICIES} policies per run, so each keeps a distinct colour")
        sources = {source.key: source for source in self.catalog.sources()[0]}
        unknown = [k for k in wanted if k not in HEURISTIC_KEYS and k not in sources]
        if unknown:
            raise SimulationError(f"unknown or unavailable policy: {', '.join(unknown)}")

        probe = self.build_env(env_key, params)
        toy = probe.unwrapped
        plan = Plan(env_key, params, seeds, "", period, [], classes=toy.coupling.identical_row_classes(),
                    n_drugs=toy.coupling.n_drugs, n_mechanisms=toy.coupling.n_mechanisms)  # fmt: skip
        if plan.n_mechanisms > MAX_MECHANISMS:
            raise SimulationError(f"at most {MAX_MECHANISMS} mechanisms")
        offered = {p.name for p in comparators(probe)}
        for key in wanted:
            if key in sources:
                source = sources[key]
                if env_key != "class_panel":
                    plan.notes.append(f"{source.label} omitted: learned agents exist for the class panel only.")
                    continue
                ok, reason = self.catalog.fits(source, self.build_env(env_key, params, source.condition))
                if not ok:
                    plan.notes.append(f"{source.label} omitted: {reason}.")
                    continue
                if len(seeds) > len(source.checkpoints):
                    plan.notes.append(f"{source.label} omitted: it has {len(source.checkpoints)} checkpoints, fewer than the {len(seeds)} seeds asked for.")
                    continue
                differs = [f"{name} {source.instance.get(name)} → {params[name]}" for name in INSTANCE_FIELDS if source.instance.get(name) != params[name]]
                if source.sigma != params["resistance_noise"]:
                    differs.append(f"σ {source.sigma:g} → {params['resistance_noise']:g}")
                if differs:
                    plan.notes.append(f"{source.label} runs outside the instance it was trained on: {'; '.join(differs)}.")
                plan.learned[key] = source
            elif key in ("within-class", "cross-class") and key not in offered:
                plan.notes.append(f"{self.label(key, plan)} omitted: this instance has no classes to mix within and across (as in ocmdp.eval.vv.comparators).")
                continue
            elif key == "planner" and params["horizon_quarters"] > PLANNER_MAX_HORIZON:
                plan.notes.append(f"Planner omitted: it runs only up to horizon {PLANNER_MAX_HORIZON}.")
                continue
            plan.policies.append(key)
        if not plan.policies:
            raise SimulationError("none of the chosen policies can run on this instance: " + " ".join(plan.notes))
        reference = request.get("reference") or plan.policies[0]
        if reference not in plan.policies:
            raise SimulationError("the reference policy must be one of the policies that run")
        plan.reference = reference
        if plan.params["resistance_noise"] > 0 and "planner" in plan.policies:
            plan.notes.append("Under noise the planner plans on the noise-free model and is not an upper bound; it is labelled the replanning planner.")
        if self.estimated_seconds(plan) > TIME_BUDGET_S:
            raise SimulationError(f"this request would take longer than about {TIME_BUDGET_S:.0f} s: reduce the seeds or the horizon, or leave out the planner")
        return plan

    @staticmethod
    def estimated_seconds(plan: Plan) -> float:
        horizon, n = plan.params["horizon_quarters"], len(plan.seeds)
        decisions = horizon * plan.params["decisions_per_quarter"] * n
        planner = n * PLANNER_SECONDS_AT_40 * (horizon / 40) ** 2
        return sum(planner if key == "planner" else decisions * SECONDS_PER_DECISION for key in plan.policies)

    def interval(self, values) -> dict:
        return interval(values, self.root)

    def run(self, plan: Plan) -> Iterator[tuple[str, dict]]:
        """Events in order: "plan"; per policy "running" and "result" (the reference first); "summary"; then the
        counterfactual worker ("worker" running, one "counterfactual" per policy with the planner last, "worker" done),
        the interpretability worker (likewise, one "interpretability" per learned policy, or one note when there is
        none); and "done"."""
        order = [plan.reference] + [key for key in plan.policies if key != plan.reference]
        described = self.describe_plan(plan, order)
        yield "plan", described
        started, reference, results, internals = time.perf_counter(), None, {}, {}
        for key in order:
            yield "running", {"key": key}
            result = self.run_policy(plan, key)
            internals[key] = result.pop("_internal")
            e = result["expected_failure_rate"]
            if key == plan.reference:
                reference = e["per_seed"]
                result["paired"] = None
                result["sentence"] = explain.reference_sentence(result["label"], e["mean"], e["lo"], e["hi"], e["n"])
            else:
                paired = paired_difference(e["per_seed"], reference, plan.reference, self.root)
                result["paired"] = paired
                result["sentence"] = explain.paired_sentence(result["label"], e["mean"], results[plan.reference]["label"],
                                                            results[plan.reference]["expected_failure_rate"]["mean"],
                                                            paired["mean"], paired["lo"], paired["hi"], paired["n"])  # fmt: skip
            results[key] = result
            yield "result", result
        yield "summary", self.summary(plan, order, results)

        yield "worker", {"key": "counterfactual", "status": "running", "total": len(order)}
        cf_started = time.perf_counter()
        for i, key in enumerate(interpret.counterfactual_order(plan, order)):
            left = interpret.COUNTERFACTUAL_BUDGET_S - (time.perf_counter() - cf_started)
            yield "counterfactual", interpret.counterfactual_rows(self, plan, key, results[key], left) | {"index": i + 1, "total": len(order)}
        yield "worker", {"key": "counterfactual", "status": "done", "seconds": time.perf_counter() - cf_started}

        learned = [key for key in order if key in plan.learned]
        yield "worker", {"key": "interpretability", "status": "running", "total": len(learned)}
        ip_started = time.perf_counter()
        for i, key in enumerate(learned):
            agents, observations, env = internals[key]
            out = interpret.interpret_agent(agents, observations, env, described["classes"], self.interval)
            yield "interpretability", {"key": key, "label": results[key]["label"], "index": i + 1, "total": len(learned)} | out
        if not learned:
            yield "interpretability", {"key": None, "note": "No learned agent is in this run, so there is nothing to interpret. "
                                                            "OC-SAC and SAC agents are offered on the class panel."}  # fmt: skip
        yield "worker", {"key": "interpretability", "status": "done", "seconds": time.perf_counter() - ip_started}
        yield "done", {"seconds": time.perf_counter() - started}

    def summary(self, plan: Plan, order: list[str], results: dict) -> dict:
        """Every pair of policies as a paired difference, the ranking with ties where an interval includes zero, and
        the findings that title the run's charts."""
        items = [{"key": key, "label": results[key]["label"], "per_seed": results[key]["expected_failure_rate"]["per_seed"],
                  "mean": results[key]["expected_failure_rate"]["mean"]} for key in order]  # fmt: skip
        pairs = explain.pairwise(items, self.interval)
        groups = explain.ranking(items, pairs)
        quarter = plan.params["horizon_quarters"]
        last = {key: results[key]["bands"]["failure"]["mean"][-1] for key in order}
        end_leader = min(order, key=lambda key: last[key])
        leader = groups[0][0]
        return {
            "pairs": pairs, "ranking": groups, "n": len(plan.seeds),
            "sentence": explain.ranking_sentence(groups, len(plan.seeds)),
            "findings": {
                "failure": explain.failure_chart_finding(results[end_leader]["label"], last[end_leader], quarter, len(order), True),
                "summary": explain.summary_chart_finding(leader["label"], leader["mean"], len(groups[0])),
            },
        }  # fmt: skip

    def simulate(self, request: dict) -> dict:
        """The whole run as one response: the plan, every policy's result, the summary, the counterfactuals and the interpretability."""
        plan = self.prepare(request)
        out = {"results": [], "counterfactuals": [], "interpretability": [], "workers": {}}
        for event, payload in self.run(plan):
            if event == "plan":
                out["plan"] = payload
            elif event == "result":
                out["results"].append(payload)
            elif event == "summary":
                out["summary"] = payload
            elif event == "counterfactual":
                out["counterfactuals"].append(payload)
            elif event == "interpretability":
                out["interpretability"].append(payload)
            elif event == "worker" and payload["status"] == "done":
                out["workers"][payload["key"]] = payload["seconds"]
            elif event == "done":
                out["seconds"] = payload["seconds"]
        return out

    def describe_plan(self, plan: Plan, order: list[str]) -> dict:
        classes = []
        for i, members in enumerate(plan.classes):
            drugs = f"drug {members[0] + 1}" if len(members) == 1 else f"drugs {members[0] + 1}–{members[-1] + 1}"
            classes.append({"index": i, "drugs": list(members), "label": f"Class {i + 1} ({drugs})"})
        return {
            "env": plan.env_key, "env_label": ENVIRONMENTS[plan.env_key]["label"], "params": plan.params,
            "seeds": plan.seeds, "episode_seeds": [eval_seed(s) for s in plan.seeds], "reference": plan.reference,
            "cycling_period": plan.cycling_period, "n_drugs": plan.n_drugs, "n_mechanisms": plan.n_mechanisms, "classes": classes,
            "policies": [{"key": key, "label": self.label(key, plan), "status": "queued",
                          "kind": "learned" if key in plan.learned else ("planner" if key == "planner" else "heuristic")} for key in order],
            "notes": plan.notes, "level": LEVEL,
            "workers": [{"key": key, "label": label, "role": role} for key, label, role in WORKERS],
            "counterfactual_budget_s": interpret.COUNTERFACTUAL_BUDGET_S,
            "counterfactual_settings": interpret.counterfactual_settings(plan.env_key, plan.params),
        }  # fmt: skip

    def run_policy(self, plan: Plan, key: str) -> dict:
        """One policy on every seed. The "_internal" entry carries the agents, their observations and the environment
        for the interpretability worker; run() removes it before the result is sent."""
        start = time.perf_counter()
        logs, checkpoints, agents, observations = [], [], [], []
        if key in plan.learned:
            from ocmdp.agents.oc_sac import QuarterlyChoicePolicy

            source = plan.learned[key]
            env = self.build_env(plan.env_key, plan.params, source.condition)
            for checkpoint, seed in zip(source.checkpoints, plan.seeds):
                agent = self.catalog.agent(checkpoint)
                seen = []

                def choose(obs, rng, agent=agent, seen=seen):
                    seen.append(np.array(obs, dtype=np.float32))
                    return agent.choose(obs, rng)

                policy = QuarterlyChoicePolicy(choose, env.action_space.n, source.variant)
                logs.append(rollout(env, policy, eval_seed(seed)))
                agents.append(agent)
                observations.append(np.stack(seen))
                checkpoints.append({"seed": checkpoint.seed, "path": checkpoint.path.relative_to(self.root).as_posix()})
            policy_name = source.variant
        else:
            env = self.build_env(plan.env_key, plan.params)
            policy = self.make_policy(key, env, plan.cycling_period)
            logs = [rollout(env, policy, eval_seed(seed)) for seed in plan.seeds]
            policy_name = policy.name
        label = self.label(key, plan, None if key in plan.learned else policy)
        result = summarise_logs(self.root, logs, plan, env, label)
        kind = "learned" if key in plan.learned else ("planner" if key == "planner" else "heuristic")
        return {"key": key, "label": label, "name": policy_name, "kind": kind, "seconds": time.perf_counter() - start,
                "checkpoints": checkpoints, "_internal": (agents, observations, env)} | result  # fmt: skip


def interval(values, root: Path) -> dict:
    """Mean, 95% t-interval and n, from experiments/stats.t_interval."""
    ci = experiment_module(root, "stats").t_interval([float(v) for v in values], level=LEVEL)
    return {"mean": ci["mean"], "half_width": ci["half_width"], "lo": ci["mean"] - ci["half_width"], "hi": ci["mean"] + ci["half_width"], "n": ci["n"]}


def paired_difference(values, reference, reference_key: str, root: Path) -> dict:
    """Per-seed difference to the reference policy and its 95% t-interval."""
    d = [float(a) - float(b) for a, b in zip(values, reference)]
    return {"reference": reference_key, "per_seed": d} | interval(d, root)


def bands(stack: np.ndarray, root: Path) -> dict:
    """Mean and 95% t-band over seeds (axis 0) at every other index, with stats.t_quantile as t_interval uses it."""
    stats = experiment_module(root, "stats")
    n = stack.shape[0]
    mean = stack.mean(axis=0)
    half = stats.t_quantile(0.5 + LEVEL / 2, n - 1) * stack.std(axis=0, ddof=1) / math.sqrt(n)
    return {"mean": mean.tolist(), "lo": (mean - half).tolist(), "hi": (mean + half).tolist()}


def summarise_logs(root: Path, logs: list, plan: Plan, env, label: str) -> dict:
    """Per-seed traces and the per-policy summary of a policy's episodes, with the attribution, diversity and chart findings."""
    script = experiment_module(root, "train_agent")
    classes = env.unwrapped.coupling.identical_row_classes()
    quarters, per_quarter = plan.params["horizon_quarters"], plan.params["decisions_per_quarter"]
    traces, failure, resistance, occupancy, mix, occupancy_drug, mix_drug = [], [], [], [], [], [], []
    for seed, log in zip(plan.seeds, logs):
        counts = np.zeros((quarters, plan.n_drugs))
        np.add.at(counts, (log.decision_quarter, log.actions), 1.0)
        shares = counts / per_quarter
        by_class_occ = np.stack([log.occupancy[:, list(c)].sum(axis=1) for c in classes], axis=1)
        by_class_mix = np.stack([shares[:, list(c)].sum(axis=1) for c in classes], axis=1)
        quarterly = script.quarterly_failure(log)
        traces.append({
            "seed": seed, "episode_seed": eval_seed(seed), "expected_failure_rate": expected_failure_rate(log),
            "failure_by_quarter": quarterly.tolist(), "resistance": log.resistance.tolist(),
            "occupancy_by_class": by_class_occ.tolist(), "mix_by_class": by_class_mix.tolist(),
        })  # fmt: skip
        failure.append(quarterly)
        resistance.append(log.resistance)
        occupancy.append(by_class_occ)
        mix.append(by_class_mix)
        occupancy_drug.append(log.occupancy)
        mix_drug.append(shares)
    rates = [t["expected_failure_rate"] for t in traces]
    coupling = env.unwrapped.coupling
    ci = lambda values: interval(values, root)  # noqa: E731  the one interval function, handed to the attribution and diversity code
    resistance_end = np.mean(resistance, axis=0)[-1]
    occupancy_end = np.mean(occupancy, axis=0)[-1]
    top_mech, top_class = int(resistance_end.argmax()), int(occupancy_end.argmax())
    members = classes[top_class]
    class_label = f"class {top_class + 1} (drug {members[0] + 1})" if len(members) == 1 else f"class {top_class + 1} (drugs {members[0] + 1}–{members[-1] + 1})"
    return {
        "expected_failure_rate": {"per_seed": rates, "iqm": script.iqm(rates), "level": LEVEL} | interval(rates, root),
        "findings": {"resistance": explain.resistance_finding(label, top_mech + 1, float(resistance_end[top_mech]), quarters),
                     "occupancy": explain.occupancy_finding(label, class_label, float(occupancy_end[top_class]), quarters)},
        "attribution": interpret.attribution(logs, coupling.matrix, ci, label),
        "diversity": interpret.diversity(logs, plan.n_drugs, per_quarter, coupling.mechanism_assignment(), ci),
        "bands": {"failure": bands(np.stack(failure), root), "resistance": bands(np.stack(resistance), root)},
        "occupancy_by_class_mean": np.mean(occupancy, axis=0).tolist(),
        "mix_by_class_mean": np.mean(mix, axis=0).tolist(),
        "occupancy_by_drug_mean": np.mean(occupancy_drug, axis=0).tolist(),
        "mix_by_drug_mean": np.mean(mix_drug, axis=0).tolist(),
        "traces": traces,
    }
