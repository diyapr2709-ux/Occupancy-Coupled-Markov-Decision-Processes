"""OC-MDP Lab: endpoint shapes, exact agreement with ocmdp.eval.rollout, pairing, capabilities provenance and tier guards."""

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from app import explain
from app.board import ClusterStatus, parse_ps, parse_squeue
from app.capabilities import MANIFEST, capabilities
from app.repo import declares_test_tier, read_header
from app.server import serve
from app.simulator import LearnedCatalog
from ocmdp.baselines.heuristics import uniform_mixing
from ocmdp.baselines.oracle import tuned_cycling
from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
from ocmdp.eval.metrics import expected_failure_rate
from ocmdp.eval.rollout import rollout
from ocmdp.eval.seeds import eval_seed

ROOT = Path(__file__).resolve().parents[1]
SQUEUE = "\n".join([
    "24330423|test-2026-11-29-line-b-primary|RUNNING|2:43:10",
    "24331310|lt-probe|RUNNING|0:12",
    "24331908|lt-manager|PENDING|0:00",
    "24331999|launcher-check-a|PENDING|0:00",
    "24332000|someone-else|RUNNING|1-02:03:04",
])  # fmt: skip
SMALL = {"horizon_quarters": 8, "decisions_per_quarter": 5}


@pytest.fixture(scope="module")
def base_url():
    server = serve(ROOT, "127.0.0.1", 0, ClusterStatus(fetch=lambda: SQUEUE))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    yield f"http://{host}:{port}"
    server.shutdown()
    server.server_close()


def get(url: str):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.status, response.headers.get("Content-Type"), response.read()


BUSY_RETRY_SECONDS = 60  # how long a request answered 429 is retried


def post(url: str, body: dict):
    """POST and read the whole response, retrying while the server answers 429.

    The server runs one simulation at a time and releases its lock only after the previous
    response has been written, so under load the next test's request can arrive inside that
    window; 429 means "try again when it finishes", which is what a client does.
    """
    deadline = time.monotonic() + BUSY_RETRY_SECONDS
    while True:
        request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, response.headers.get("Content-Type"), response.read()
        except urllib.error.HTTPError as refused:
            if refused.code != 429 or time.monotonic() > deadline:
                raise
            time.sleep(0.2)


def simulate(base_url: str, body: dict) -> dict:
    status, _, raw = post(f"{base_url}/api/simulate", body)
    assert status == 200
    return json.loads(raw)


def test_server_starts_and_serves_the_page(base_url):
    status, content_type, body = get(f"{base_url}/")
    assert status == 200 and content_type.startswith("text/html") and b"OC-MDP Lab" in body
    for name in ("app.js", "app.css"):
        assert get(f"{base_url}/{name}")[0] == 200
    with pytest.raises(urllib.error.HTTPError) as missing:
        get(f"{base_url}/../CLAUDE.md")
    assert missing.value.code == 404


def test_options_shape(base_url):
    options = json.loads(get(f"{base_url}/api/simulator/options")[2])
    assert {e["key"] for e in options["environments"]} == {"two_drug", "paired", "class_panel"}
    assert {p["name"] for p in options["params"]} >= {"kappa", "delta", "lam", "delay", "resistance_noise", "horizon_quarters",
                                                      "decisions_per_quarter", "contraindication_rate"}  # fmt: skip
    keys = {p["key"] for p in options["policies"]}
    assert keys == {"fixed", "within-class", "cross-class", "cycling", "tuned-rotation", "uniform", "greedy", "planner"}
    assert options["seeds"]["tier"] == "dev" and options["seeds"]["max"] <= 20
    assert all(isinstance(note, str) for note in options["learned_notes"])
    for agent in options["learned"]:
        assert agent["tier"] in ("dev", "val", "test") and agent["env"] == "class_panel"  # test only once scored: see the tier test below


def test_simulate_shape_and_exact_agreement_with_rollout(base_url):
    out = simulate(base_url, {"env": "two_drug", "params": SMALL, "policies": ["uniform", "tuned-rotation"], "seeds": 2, "first_seed": 3,
                              "reference": "uniform"})  # fmt: skip
    assert out["plan"]["seeds"] == [3, 4] and out["plan"]["episode_seeds"] == [eval_seed(3), eval_seed(4)]
    results = {r["key"]: r for r in out["results"]}
    config = ToyConfig.two_drug(0.0, **SMALL)
    for key, policy in (("uniform", uniform_mixing(2)), ("tuned-rotation", tuned_cycling(config))):
        result = results[key]
        e = result["expected_failure_rate"]
        assert {"mean", "half_width", "lo", "hi", "iqm", "n", "per_seed"} <= set(e) and e["n"] == 2
        for trace, seed in zip(result["traces"], [3, 4]):
            log = rollout(ToyOCMDPEnv(config), policy, eval_seed(seed))
            assert trace["expected_failure_rate"] == expected_failure_rate(log)
            assert trace["resistance"] == log.resistance.tolist()
            assert len(trace["failure_by_quarter"]) == SMALL["horizon_quarters"]
    assert results["uniform"]["paired"] is None
    paired = results["tuned-rotation"]["paired"]
    assert paired["reference"] == "uniform"
    assert paired["per_seed"] == [a - b for a, b in zip(results["tuned-rotation"]["expected_failure_rate"]["per_seed"],
                                                        results["uniform"]["expected_failure_rate"]["per_seed"])]  # fmt: skip


def test_paired_seeds_are_identical_across_policies(base_url):
    out = simulate(base_url, {"env": "paired", "params": SMALL | {"rho": 0.3}, "policies": ["fixed", "within-class", "uniform"], "seeds": 3})
    seeds = [[(t["seed"], t["episode_seed"]) for t in r["traces"]] for r in out["results"]]
    assert all(s == seeds[0] for s in seeds)
    by_key = {r["key"]: r for r in out["results"]}
    # same patients and shocks: drugs with identical rows give the same paths, to the 1e-12 of ocmdp.eval.vv.env_factors_through_pushforward
    fixed = np.array([t["resistance"] for t in by_key["fixed"]["traces"]])
    within = np.array([t["resistance"] for t in by_key["within-class"]["traces"]])
    assert np.abs(fixed - within).max() <= 1e-12


def test_stream_emits_plan_running_result_done(base_url):
    _, content_type, raw = post(f"{base_url}/api/simulate/stream", {"env": "two_drug", "params": SMALL, "policies": ["fixed", "greedy"], "seeds": 2})
    assert content_type.startswith("text/event-stream")
    blocks = raw.decode().strip().split("\n\n")
    events = [block.split("\n")[0].removeprefix("event: ") for block in blocks]
    # the policy workers first, in order, then the summary, the explanation workers, and done last
    assert events[:6] == ["plan", "running", "result", "running", "result", "summary"]
    assert events[-1] == "done" and "error" not in events
    workers = [json.loads(block.split("\n", 1)[1].removeprefix("data: ")) for block, e in zip(blocks, events) if e == "worker"]
    assert workers and all({"key", "status"} <= set(w) for w in workers)
    assert {w["status"] for w in workers} <= {"queued", "running", "done", "skipped"}


def test_simulate_refuses_bad_requests(base_url):
    for body in ({"env": "nowhere", "policies": ["uniform"]}, {"env": "two_drug", "policies": ["uniform"], "first_seed": 1000},
                 {"env": "two_drug", "params": {"horizon_quarters": 80}, "policies": ["planner"], "seeds": 20}):  # fmt: skip
        with pytest.raises(urllib.error.HTTPError) as refused:
            post(f"{base_url}/api/simulate", body)
        assert refused.value.code == 400 and "error" in json.loads(refused.value.read())


def test_capabilities_values_equal_their_source_files(base_url):
    caps = json.loads(get(f"{base_url}/api/capabilities")[2])
    entries = {e["id"]: e for e in caps["entries"]}
    vv = json.loads((ROOT / "runs/vv/vv_20261025_201416_713126_29699.json").read_text())
    table = entries["planner-vs-baselines"]
    assert table["available"] and table["n"]["value"] == len(vv["seeds"])
    for row in table["rows"]:
        stats = vv["validation"]["ocmdp/TwoDrug-v0"][row["name"]]["expected_failure_rate"]
        assert row["value"] == stats["mean"] and row["lo"] == stats["mean"] - stats["ci95"] and row["hi"] == stats["mean"] + stats["ci95"]
    noise = entries["noise-robustness"]
    assert noise["n"]["value"] == len(vv["noise_robustness"]["seeds"])
    for series in noise["series"]:
        for point in series["points"]:
            assert point["value"] == vv["noise_robustness"][repr(point["x"])][series["name"]]["mean"]
    primary = json.loads((ROOT / "runs/claim_a/2026-11-29-claim-a-second-family/primary.json").read_text())
    fields = {f["name"]: f for f in entries["claim-a"]["fields"]}
    assert fields["D"]["value"] == primary["D"] and [fields["D"]["lo"], fields["D"]["hi"]] == primary["D_interval"] and fields["D"]["level"] == 0.975
    assert fields["E"]["value"] == primary["E"] and [fields["E"]["lo"], fields["E"]["hi"]] == primary["E_ci95"]
    assert fields["E_null"]["value"] == primary["E_null"]
    assert entries["claim-a"]["sentence"]["text"] == primary["sentence"]
    cells = json.loads((ROOT / "runs/sampling/score_sampling_20261129_204935_1498815_cells.json").read_text())
    rho = entries["claim-s"]["fields"][0]
    assert rho["value"] == cells["rho_mean"] and [rho["lo"], rho["hi"]] == cells["rho_interval"]
    assert [(p["x"], p["y"]) for p in entries["claim-s"]["points"]] == [(c["prediction"], c["gap_mean"]) for c in cells["per_cell"]]


def test_no_test_tier_item_in_options_or_capabilities(base_url):
    options = json.loads(get(f"{base_url}/api/simulator/options")[2])
    # a test-tier agent is offered only once a line B score printout lists its report's exact bytes, and only OC-SAC of the primary arm
    from app.simulator import file_sha256, scored_test_reports

    scored = scored_test_reports(ROOT)
    for agent in options["learned"]:
        report = ROOT / agent["report"]
        if agent["tier"] == "test" or declares_test_tier(report):
            assert agent["variant"] == "oc-sac" and scored.get(report.name) == file_sha256(report)
            assert read_header(report)["prereg_slug"] == "2026-11-29-line-b-primary"
    caps = json.loads(get(f"{base_url}/api/capabilities")[2])
    forbidden = ("does not matter", "suffices", "equal treatment cost", "trend", "promising")
    for entry in caps["entries"]:
        assert not declares_test_tier(ROOT / entry["source"])
        if entry["claim"] == "B":
            # only the scorer's printout, never a training report, and always with its caveat and flags
            assert entry["source"].startswith("runs/line_b/score_line_b_") and entry["source"].endswith(".txt")
            assert entry["caveat"]["text"] and entry["flags"]["items"]
            text = json.dumps(entry).lower()
            assert not any(phrase in text for phrase in forbidden)
        else:
            assert "line_b" not in entry["source"]


def test_board_shape_and_cluster_lane_excludes_other_projects(base_url):
    board = json.loads(get(f"{base_url}/api/board")[2])
    names = [column["name"] for column in board["columns"]]
    assert names == ["To do", "In progress", "Review", "Done"]
    assert sum(column["count"] for column in board["columns"]) == sum(len(e["tickets"]) for e in board["epics"])
    assert [e["title"] for e in board["epics"]] == ["Claim A", "Claim S", "Claim B"]
    for epic in board["epics"]:
        for ticket in epic["tickets"]:
            assert ticket["column"] in names and ticket["assignee"] in ("owner", "cluster", "scorer")
            assert set(ticket["stages"]) == {"written", "committed", "approved", "launched", "report", "scored"}
            assert all(set(report) == {"path", "tier"} for report in ticket["reports"])
    names = [job["name"] for job in board["cluster"]["jobs"]]
    assert names == ["test-2026-11-29-line-b-primary", "launcher-check-a"]
    assert {"decisions_file", "events", "actors"} <= set(board["timeline"])
    assert all({"key", "state"} <= set(agent) for agent in board["agents"])


def test_parse_squeue_keeps_only_this_projects_jobs():
    jobs = parse_squeue(SQUEUE)
    assert [j["name"] for j in jobs] == ["test-2026-11-29-line-b-primary", "launcher-check-a"]
    assert jobs[0]["elapsed_s"] == 2 * 3600 + 43 * 60 + 10
    assert not any(j["name"].startswith("lt-") for j in jobs)


def test_cluster_failure_is_reported_as_unavailable_and_cached():
    calls = []

    def failing():
        calls.append(1)
        raise RuntimeError("ssh: connect to host zaratan: timed out")

    cluster = ClusterStatus(fetch=failing)
    first, second = cluster.status(), cluster.status()
    assert first["available"] is False and first["message"] == "cluster status unavailable" and first["jobs"] == []
    assert second["available"] is False and len(calls) == 1


def write_test_tier_report(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / "train_x.json"
    report.write_text(json.dumps({"report_schema": 3, "launch_id": "train_x", "args": {"tier": "test", "prereg": "preregistrations/p.yaml"},
                                  "summary": {"value": 0.123}}, indent=2))  # fmt: skip
    return report


def test_capabilities_refuses_a_test_tier_source(tmp_path):
    write_test_tier_report(tmp_path / "runs" / "train")
    manifest = tmp_path / "manifest.json"
    spec = json.loads(MANIFEST.read_text())
    entry = spec["entries"][0] | {"source": "runs/train/train_x.json"}
    missing = spec["entries"][0] | {"id": "missing", "source": "runs/vv/absent.json"}
    manifest.write_text(json.dumps({"entries": [entry, missing], "pending": spec["pending"]}))
    out = capabilities(tmp_path, manifest)
    assert out["entries"][0]["available"] is False and "test tier" in out["entries"][0]["message"]
    assert "rows" not in out["entries"][0]
    assert out["entries"][1]["available"] is False and out["entries"][1]["message"] == "not measured"


def test_learned_catalog_never_offers_a_test_tier_report(tmp_path):
    report = write_test_tier_report(tmp_path / "runs" / "train")
    (report.parent / "checkpoints" / "test" / report.stem).mkdir(parents=True)
    sources, notes = LearnedCatalog(tmp_path).sources()
    assert sources == [] and not any("train_x" in note for note in notes)


def test_pairwise_comparisons_are_antisymmetric_and_explained(base_url):
    out = simulate(base_url, {"env": "two_drug", "params": SMALL, "policies": ["fixed", "uniform", "greedy"], "seeds": 3})
    pairs = {(p["a"], p["b"]): p for p in out["summary"]["pairs"]}
    assert len(pairs) == 6
    for (a, b), p in pairs.items():
        q = pairs[(b, a)]
        assert p["mean"] == pytest.approx(-q["mean"]) and p["lo"] == pytest.approx(-q["hi"]) and p["hi"] == pytest.approx(-q["lo"])
        assert p["separated"] == (p["lo"] > 0 or p["hi"] < 0) and p["sentence"]
    ranks = [r for group in out["summary"]["ranking"] for r in group]
    assert sorted(r["key"] for r in ranks) == ["fixed", "greedy", "uniform"]
    assert all(r["sentence"] for r in out["results"])


def test_counterfactual_equals_a_direct_rerun_on_the_same_seeds(base_url):
    body = {"env": "two_drug", "params": SMALL, "policies": ["uniform"], "seeds": 3}
    out = simulate(base_url, body)
    cf = {c["key"]: c for c in out["counterfactuals"]}["uniform"]
    row = next(r for r in cf["rows"] if r["parameter"] == "kappa" and r["available"] and r["value"] < 0.1)
    rerun = simulate(base_url, body | {"params": SMALL | {"kappa": row["value"]}})
    again = {r["key"]: r for r in rerun["results"]}["uniform"]["expected_failure_rate"]["per_seed"]
    assert row["expected_failure_rate"]["per_seed"] == pytest.approx(again, abs=1e-12)
    base = {r["key"]: r for r in out["results"]}["uniform"]["expected_failure_rate"]["per_seed"]
    assert row["diff"]["mean"] == pytest.approx(np.mean(np.array(again) - np.array(base)), abs=1e-12)


def test_explanation_templates_branch_on_sign_and_interval():
    assert explain.separation(0.1, 0.3) == "excludes zero"
    assert explain.separation(-0.1, 0.3).startswith("includes zero, so this run cannot separate them")
    lower = explain.counterfactual_sentence("Uniform mixing", "no delay", 0.4, 0.38, -0.02, -0.03, -0.01, 4)
    higher = explain.counterfactual_sentence("Uniform mixing", "no delay", 0.4, 0.42, 0.02, 0.01, 0.03, 4)
    unclear = explain.counterfactual_sentence("Uniform mixing", "no delay", 0.4, 0.41, 0.01, -0.01, 0.03, 4)
    assert "lower" in lower and "excludes zero" in lower
    assert "higher" in higher and "excludes zero" in higher
    assert "cannot separate" in unclear and "lower" not in unclear and "higher" not in unclear
    for sentence in (lower, higher, unclear):
        assert "trend" not in sentence and "promising" not in sentence


def test_agents_lane_matches_processes_by_command_only():
    ps = """  PID COMMAND
  101 bash /tmp/scratch/watch_slurm.sh
  102 /bin/zsh -c caffeinate -dimsu -t 100
  103 caffeinate -dimsu -t 100
  104 .venv/bin/python -m app.server --host 127.0.0.1 --port 8000
  105 python -m somethingelse
"""
    found = parse_ps(ps)
    assert [p["pid"] for p in found["watcher"]] == [101]
    assert [p["pid"] for p in found["caffeinate"]] == [103]
    assert [p["pid"] for p in found["server"]] == [104]

