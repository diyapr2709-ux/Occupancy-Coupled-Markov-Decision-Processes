"""Board: tickets per preregistration, derived only from repository state, plus the cluster queue and recent activity.

Each preregistration under preregistrations/ is a ticket in its claim's epic. Its stages are
facts about the repository, checked in order:
  written         the file exists;
  committed       git ls-files lists it and `git diff --quiet HEAD -- <file>` passes;
  approved        approvals/<slug>.ok exists;
  launched        runs/ledger.txt has a "|test|<slug>" line;
  report present  a JSON file under runs/ (launch records and checkpoints aside) whose header
                  names the preregistration, by prereg_slug or by args.prereg; only the header
                  is read (app.repo.read_header), never a value;
  scored          a non-empty score file exists for it and it was launched: for Claim A a
                  primary.json or score*.json in runs/claim_a/<folder>, where the folder is the
                  slug or a prefix of it ending at a hyphen; for Claim S a runs/sampling/score_*
                  file named after the launch id of one of its reports; for Claim B a
                  runs/line_b/score* file naming the slug or one of its reports' launch ids,
                  in its file name or among the inputs its last JSON line records.
A preregistration that another one names in its `supersedes:` line is superseded.

The cluster lane is the read-only queue of this project's jobs on the cluster host, fetched
with one ssh call and cached for 60 s.

The Agents lane has one card per actor. Local processes come from `ps -axo pid,command`,
matched on their command strings only (a job watcher runs watch_slurm.sh, caffeinate, the lab
server runs `-m app.server`); their outputs are never read. Each cluster job is a card. The
review roles (run-auditor, adversarial-reviewer, scorer) take their state from file presence
alone: a runs/line_b/score_line_b_*.txt file means the line-B result was scored and audited.
A card's last change is when this server first saw it in its current state, a running job's
start (its fetch time less its elapsed time), or a score file's modification time.

The timeline merges the newest decisions file's top-level bullets with recent commits. A
bullet's time is the first HH:MM it gives, else the time of the bullet before it; its actors
are the roles it names. Commits are the owner's: the repository's rules leave every commit to
the owner.
"""

import datetime as dt
import json
import re
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from app import explain
from app.repo import read_header

EPICS = (  # key, title, ticket prefix, filename test
    ("A", "Claim A", "CLA", lambda name: "claim-a" in name),
    ("S", "Claim S", "CLS", lambda name: "sampling-closed-form" in name),
    ("B", "Claim B", "CLB", lambda name: "line-b-" in name),
)
COLUMNS = ("To do", "In progress", "Review", "Done")
STAGES = ("written", "committed", "approved", "launched", "report", "scored")
CLUSTER_HOST = "zaratan"
SQUEUE = 'squeue -u $USER -h -o "%i|%j|%T|%M"'
CLUSTER_COMMAND = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", CLUSTER_HOST, SQUEUE)
CLUSTER_TTL_S = 60.0
PROJECT_JOB_PREFIXES = ("test-", "launcher-check-")  # this project's job names; anything else, lt-* among them, is another project's
PS_COMMAND = ("ps", "-axo", "pid,command")
SHELLS = {"sh", "bash", "zsh", "dash", "fish"}
PROCESS_ROLES = (  # key, role, what the process does, test on the argument list
    ("watcher", "Job watcher", "watches the cluster jobs through watch_slurm.sh", lambda argv: any(Path(a).name == "watch_slurm.sh" for a in argv)),
    ("caffeinate", "Caffeinate", "keeps the machine awake while jobs run", lambda argv: Path(argv[0]).name == "caffeinate"),
    ("server", "Lab server", "serves this page", lambda argv: "-m" in argv and "app.server" in argv),
)  # fmt: skip
REVIEW_ROLES = (("run-auditor", "Run auditor"), ("adversarial-reviewer", "Adversarial reviewer"), ("scorer", "Scorer"))
REVIEW_EVIDENCE = "runs/line_b/score_line_b_*.txt"
ACTOR_KEYWORDS = (  # timeline actor, lower-case fragments of a decisions bullet that name it
    ("owner", ("owner",)),
    ("run-auditor", ("auditor", "audit")),
    ("adversarial-reviewer", ("adversarial", "reviewer", "referee")),
    ("scorer", ("scorer", "scored", "score file")),
    ("cluster", ("job ", "jobs ", "slurm", "cluster", "zaratan")),
    ("watcher", ("watcher", "heartbeat", "caffeinate")),
)
TIMELINE_COMMITS = 15
TIMELINE_WIDTH = 220
_CLOCK = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_SUPERSEDES = re.compile(r"^supersedes:\s*([^\s#]+)", re.M)
_TITLE = re.compile(r"^#\s*Preregistration:\s*(.+)$", re.M)
_REVISION = re.compile(r"(.*?)(?:-(\d+))?$")


def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(("git", *args), cwd=root, capture_output=True, text=True, timeout=20)


def elapsed_seconds(text: str) -> int | None:
    """squeue's %M ("M:SS", "H:MM:SS" or "D-H:MM:SS") in seconds; None when it is not a time."""
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text.strip())
    if not match:
        return None
    days, hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def parse_squeue(text: str) -> list[dict]:
    """This project's jobs from `squeue -h -o "%i|%j|%T|%M"` output; every other job, lt-* among them, is dropped."""
    jobs = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 4:
            continue
        job_id, name, state, elapsed = (p.strip() for p in parts)
        if name.startswith("lt-") or not name.startswith(PROJECT_JOB_PREFIXES):
            continue
        jobs.append({"id": job_id, "name": name, "state": state, "elapsed": elapsed, "elapsed_s": elapsed_seconds(elapsed)})
    return jobs


def fetch_squeue() -> str:
    """The raw queue from the cluster host; raises when ssh fails or times out."""
    done = subprocess.run(CLUSTER_COMMAND, capture_output=True, text=True, timeout=20)
    if done.returncode != 0:
        raise RuntimeError((done.stderr or done.stdout).strip().splitlines()[-1] if (done.stderr or done.stdout).strip() else f"ssh exited {done.returncode}")
    return done.stdout


class ClusterStatus:
    """The project's cluster jobs, fetched at most once per CLUSTER_TTL_S; `fetch` returns squeue's text."""

    def __init__(self, fetch: Callable[[], str] = fetch_squeue, ttl: float = CLUSTER_TTL_S):
        self.fetch = fetch
        self.ttl = ttl
        self._lock = threading.Lock()
        self._cached: dict | None = None
        self._at = 0.0

    def status(self) -> dict:
        with self._lock:
            now = time.time()
            if self._cached is None or now - self._at >= self.ttl:
                try:
                    jobs = parse_squeue(self.fetch())
                    self._cached = {"available": True, "jobs": jobs, "host": CLUSTER_HOST}
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    self._cached = {"available": False, "jobs": [], "host": CLUSTER_HOST,
                                    "message": "cluster status unavailable", "detail": str(exc)[:200]}  # fmt: skip
                self._at = now
            return self._cached | {"fetched_at": self._at, "ttl_s": self.ttl}


def revision_order(path: Path) -> tuple[str, int]:
    """Sort key that puts a preregistration before its numbered revisions: x, x-2, x-3."""
    base, number = _REVISION.match(path.stem).groups()
    return base, int(number or 1)


def prereg_title(text: str, slug: str) -> str:
    match = _TITLE.search(text)
    return match.group(1).strip() if match else slug


def run_headers(root: Path) -> list[tuple[Path, dict]]:
    """Header fields of every JSON run file outside launches/ and checkpoints/ folders."""
    runs = root / "runs"
    out = []
    for path in sorted(runs.rglob("*.json")) if runs.is_dir() else []:
        relative = path.relative_to(runs).parts
        if "launches" in relative or "checkpoints" in relative:
            continue
        try:
            out.append((path, read_header(path)))
        except OSError:
            continue
    return out


def ledger_test_slugs(root: Path) -> set[str]:
    ledger = root / "runs" / "ledger.txt"
    if not ledger.is_file():
        return set()
    slugs = set()
    for line in ledger.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 3 and parts[1] == "test" and parts[2]:
            slugs.add(parts[2])
    return slugs


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def score_inputs(path: Path) -> set[str]:
    """The input file names a line-B score file records in the JSON object on its last line; empty when it records none."""
    lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    try:
        inputs = json.loads(lines[-1]).get("inputs", {}) if lines else {}
    except (ValueError, AttributeError):
        return set()
    return set(inputs) if isinstance(inputs, dict) else set()


def score_files(root: Path, epic: str, slug: str, launch_ids: list[str]) -> list[str]:
    runs = root / "runs"
    found = []
    if epic == "A" and (runs / "claim_a").is_dir():
        for folder in sorted((runs / "claim_a").iterdir()):
            if folder.is_dir() and (slug == folder.name or slug.startswith(folder.name + "-")):
                found += [p for p in sorted(folder.iterdir()) if (p.name == "primary.json" or p.name.startswith("score")) and nonempty(p)]
    elif epic == "S" and (runs / "sampling").is_dir():
        found += [p for p in sorted((runs / "sampling").glob("score_*")) if nonempty(p) and any(i in p.name for i in launch_ids)]
    elif epic == "B" and (runs / "line_b").is_dir():
        names = {f"{slug}.yaml"} | {f"{i}.json" for i in launch_ids}
        found += [p for p in sorted((runs / "line_b").rglob("score*"))
                  if nonempty(p) and (slug in p.name or any(i in p.name for i in launch_ids) or names & score_inputs(p))]  # fmt: skip
    return [p.relative_to(root).as_posix() for p in found]


def column(stages: dict, superseded_by: str | None) -> str:
    if stages["scored"] or superseded_by:
        return "Done"
    if stages["report"]:
        return "Review"
    if stages["launched"] or stages["approved"]:
        return "In progress"
    return "To do"


def assignee(stages: dict, superseded_by: str | None) -> str:
    """The system actor the next step waits on: the owner commits and approves, the cluster runs, the scorer scores."""
    if superseded_by or not stages["committed"] or not stages["approved"]:
        return "owner"
    if not stages["launched"]:
        return "owner"
    if not stages["report"]:
        return "cluster"
    return "scorer"


def tickets(root: Path) -> list[dict]:
    folder = root / "preregistrations"
    files = sorted(folder.glob("*.yaml"), key=revision_order) if folder.is_dir() else []
    tracked = set(git(root, "ls-files", "--", "preregistrations").stdout.splitlines())
    texts = {path: path.read_text(encoding="utf-8", errors="replace") for path in files}
    superseded: dict[str, str] = {}
    for path, text in texts.items():
        match = _SUPERSEDES.search(text)
        if match and match.group(1).lower() != "none":
            superseded[match.group(1).removesuffix(".yaml")] = path.stem
    launched = ledger_test_slugs(root)
    headers = run_headers(root)
    out, counters = [], {}
    for path in files:
        epic = next((e for e in EPICS if e[3](path.name)), None)
        if epic is None:
            continue
        key, title, prefix, _ = epic
        slug = path.stem
        relative = path.relative_to(root).as_posix()
        reports = [(p, h) for p, h in headers if h["prereg_slug"] == slug]
        launch_ids = [h["launch_id"] or p.stem for p, h in reports]
        stages = {
            "written": True,
            "committed": relative in tracked and git(root, "diff", "--quiet", "HEAD", "--", relative).returncode == 0,
            "approved": (root / "approvals" / f"{slug}.ok").is_file(),
            "launched": slug in launched,
            "report": bool(reports),
        }
        scores = score_files(root, key, slug, launch_ids) if stages["launched"] else []
        stages["scored"] = bool(scores)
        counters[key] = counters.get(key, 0) + 1
        by = superseded.get(slug)
        reached = sum(stages[s] for s in STAGES)
        pending = next((s for s in STAGES if not stages[s]), None)
        out.append({
            "key": f"{prefix}-{counters[key]}", "epic": key, "slug": slug, "file": relative,
            "title": prereg_title(texts[path], slug), "stages": stages, "superseded_by": by,
            "column": column(stages, by), "assignee": assignee(stages, by),
            "reports": [{"path": p.relative_to(root).as_posix(), "tier": h["tier"]} for p, h in reports],
            "score_files": scores,
            "progress": {"reached": reached, "total": len(STAGES), "next": pending,
                         "sentence": explain.ticket_sentence(reached, len(STAGES), pending, assignee(stages, by), by)},
        })  # fmt: skip
    return out


def actors_named(text: str) -> list[str]:
    lowered = text.lower()
    found = [actor for actor, fragments in ACTOR_KEYWORDS if any(f in lowered for f in fragments)]
    return found or ["decisions log"]


def timeline(root: Path) -> dict:
    """The newest decisions file's top-level bullets and the recent commits, newest first, each with its actors."""
    folder = root / "decisions"
    notes = sorted(folder.glob("*.md"), key=lambda p: (p.name[:10], p.stat().st_mtime)) if folder.is_dir() else []
    events, source = [], None
    if notes:
        source = notes[-1]
        try:
            day = dt.date.fromisoformat(source.name[:10])
        except ValueError:
            day = dt.date.fromtimestamp(source.stat().st_mtime)
        clock = dt.datetime.combine(day, dt.time())
        lines = [line[2:] for line in source.read_text(encoding="utf-8", errors="replace").splitlines() if line.startswith("- ")]
        for i, line in enumerate(lines):
            plain = re.sub(r"\*\*|`", "", line).strip()
            match = _CLOCK.search(plain[:160])
            if match:
                clock = dt.datetime.combine(day, dt.time(int(match.group(1)), int(match.group(2))))
            text = plain if len(plain) <= TIMELINE_WIDTH else plain[: TIMELINE_WIDTH - 1].rstrip() + "…"
            events.append({"kind": "decision", "time": clock.timestamp(), "exact": bool(match), "actors": actors_named(plain),
                           "text": text, "order": i})  # fmt: skip
    log = git(root, "log", f"-{TIMELINE_COMMITS}", "--format=%h%x1f%ct%x1f%s")
    for i, line in enumerate(log.stdout.splitlines() if log.returncode == 0 else []):
        sha, stamp, message = line.split("\x1f", 2)
        events.append({"kind": "commit", "time": float(stamp), "exact": True, "actors": ["owner"], "sha": sha,
                       "text": message, "order": -i})  # fmt: skip
    events.sort(key=lambda e: (e["time"], e["order"]), reverse=True)
    actors = sorted({a for e in events for a in e["actors"]})
    return {"decisions_file": source.relative_to(root).as_posix() if source else None, "events": events, "actors": actors}


def fetch_ps() -> str:
    """Every process's pid and command line; nothing else about a process is read."""
    return subprocess.run(PS_COMMAND, capture_output=True, text=True, timeout=10).stdout


def parse_ps(text: str) -> dict[str, list[dict]]:
    """Processes per role, matched on their command strings. A shell running `-c` is the wrapper of the command it
    starts and is skipped, so a matching child process is counted once."""
    found: dict[str, list[dict]] = {key: [] for key, _, _, _ in PROCESS_ROLES}
    for line in text.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid, command = int(parts[0]), parts[1]
        argv = command.split()
        if Path(argv[0]).name.lstrip("-") in SHELLS and len(argv) > 1 and argv[1] == "-c":
            continue
        for key, _, _, test in PROCESS_ROLES:
            if test(argv):
                found[key].append({"pid": pid, "argv": argv})
    return found


def shorten(argv: list[str], root: Path) -> str:
    """The command a process was started with: the program's file name, then its arguments with this repository and the
    home folder abbreviated."""
    home = str(Path.home())
    words = [Path(argv[0]).name] + [word.replace(str(root), ".").replace(home, "~") for word in argv[1:]]
    return " ".join(words)


class ProcessStatus:
    """The Agents lane's local processes, and when each actor last changed state as seen by this server."""

    def __init__(self, fetch: Callable[[], str] = fetch_ps):
        self.fetch = fetch
        self._lock = threading.Lock()
        self._seen: dict[str, tuple[str, float, bool]] = {}  # actor -> (state signature, since, observed the change)

    def since(self, actor: str, signature: str, now: float) -> dict:
        with self._lock:
            previous = self._seen.get(actor)
            if previous is None:
                self._seen[actor] = (signature, now, False)
            elif previous[0] != signature:
                self._seen[actor] = (signature, now, True)
            _, at, changed = self._seen[actor]
        return {"time": at, "basis": "changed while this server watched" if changed else "first seen by this server"}

    def cards(self, root: Path) -> list[dict]:
        now = time.time()
        try:
            found = parse_ps(self.fetch())
            available = True
        except (OSError, subprocess.SubprocessError):
            found, available = {key: [] for key, _, _, _ in PROCESS_ROLES}, False
        out = []
        for key, role, does, _ in PROCESS_ROLES:
            processes = found[key]
            if not available:
                state, work = "unknown", explain.NOT_MEASURED
            elif processes:
                state = "running" if len(processes) == 1 else f"running ×{len(processes)}"
                work = "; ".join(f"pid {p['pid']}: {shorten(p['argv'], root)}" for p in processes)
            else:
                state, work = "not running", "no process with this command"
            signature = state + "|" + ",".join(str(p["pid"]) for p in processes)
            out.append({"key": key, "kind": "process", "role": role, "does": does, "state": state, "work": work,
                        "last_change": self.since(key, signature, now), "pids": [p["pid"] for p in processes]})  # fmt: skip
        return out


def job_cards(cluster: dict, processes: ProcessStatus) -> list[dict]:
    out = []
    if not cluster.get("available"):
        return [{"key": "cluster", "kind": "job", "role": "Cluster jobs", "state": "unavailable", "work": cluster.get("message", explain.NOT_MEASURED),
                 "last_change": {"time": cluster.get("fetched_at"), "basis": "fetch time"}}]  # fmt: skip
    for job in cluster["jobs"]:
        running = job["state"] == "RUNNING" and job["elapsed_s"] is not None
        change = ({"time": cluster["fetched_at"] - job["elapsed_s"], "basis": "started, from squeue's elapsed time"} if running
                  else processes.since(f"job:{job['id']}", job["state"], time.time()))  # fmt: skip
        out.append({"key": f"job:{job['id']}", "kind": "job", "role": "Cluster job", "state": job["state"].lower(),
                    "work": f"{job['name']} (job {job['id']}, elapsed {job['elapsed']})", "last_change": change})  # fmt: skip
    if not cluster["jobs"]:
        out.append({"key": "cluster", "kind": "job", "role": "Cluster jobs", "state": "idle", "work": "no project jobs in the queue",
                    "last_change": {"time": cluster.get("fetched_at"), "basis": "fetch time"}})  # fmt: skip
    return out


def review_cards(root: Path) -> list[dict]:
    """The review roles, from file presence only: a line-B score file means scored and audited."""
    evidence = sorted(root.glob(REVIEW_EVIDENCE), key=lambda p: p.stat().st_mtime)
    out = []
    for key, role in REVIEW_ROLES:
        if evidence:
            latest = evidence[-1]
            state, work = "scored and audited", f"Claim B: {latest.relative_to(root).as_posix()}"
            change = {"time": latest.stat().st_mtime, "basis": "score file modified"}
        else:
            state, work, change = "waiting", f"no file matches {REVIEW_EVIDENCE}", {"time": None, "basis": explain.NOT_MEASURED}
        out.append({"key": key, "kind": "review", "role": role, "state": state, "work": work, "last_change": change})
    return out


def agents(root: Path, cluster: dict, processes: ProcessStatus) -> list[dict]:
    return processes.cards(root) + job_cards(cluster, processes) + review_cards(root)


def board(root: Path, cluster: ClusterStatus, processes: ProcessStatus) -> dict:
    items = tickets(root)
    lane = cluster.status()
    counts = {c: sum(t["column"] == c for t in items) for c in COLUMNS}
    return {
        "columns": [{"name": c, "count": counts[c], "sentence": explain.column_sentence(c, counts[c], len(items))} for c in COLUMNS],
        "stages": list(STAGES),
        "epics": [{"key": key, "title": title, "prefix": prefix, "tickets": [t for t in items if t["epic"] == key]} for key, title, prefix, _ in EPICS],
        "cluster": lane,
        "agents": agents(root, lane, processes),
        "timeline": timeline(root),
        "generated_at": time.time(),
    }
