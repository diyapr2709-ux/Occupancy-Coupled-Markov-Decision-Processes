# OC-MDP Lab

A small web app over this repository, with three pages:

- **Simulator** runs the repository's policies live on paired dev-tier seeds. It shows per-quarter traces and summaries with 95% t-intervals.
- **Board** derives a ticket board from the preregistrations, approvals, the run ledger and the run files, with a live cluster lane.
- **Capabilities** reads results from files under `runs/`, as `app/results_manifest.json` directs, with the source file and key for every value.

The backend uses only the Python standard library plus the packages the repository already needs (numpy, torch, gymnasium). The front end is plain HTML, CSS and JavaScript and loads nothing from the internet.

## Run locally

From the repository root:

    .venv/bin/python -m app.server --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000. The tabs are `#sim`, `#board` and `#caps`. A simulator link such as `#sim?env=two_drug&policies=uniform,planner&seeds=4&run=1` reproduces a run; the Run button writes one into the address bar.

## Run on another machine

Any machine with a checkout of the repository and its `.venv` can serve the app:

    .venv/bin/python -m app.server --host 0.0.0.0 --port 8000

`--host 0.0.0.0` listens on every interface, so other machines on the network can reach the app. It has no authentication. Bind to all interfaces only on a network you trust, or put it behind a proxy that authenticates.

## Repository root

The app reads `runs/`, `preregistrations/`, `approvals/`, `decisions/`, `seeds.yaml` and the git history of a repository root. It finds the root in this order:

1. the `--root PATH` flag;
2. the `OCMDP_LAB_ROOT` environment variable;
3. the folder that contains `app/`.

## Cluster lane

The Board's cluster lane runs one read-only command and caches the result for 60 s:

    ssh -o BatchMode=yes -o ConnectTimeout=5 zaratan 'squeue -u $USER -h -o "%i|%j|%T|%M"'

This needs non-interactive ssh access to the host alias `zaratan`, for example a key and an entry in `~/.ssh/config`. Without it, the lane shows "cluster status unavailable" and the rest of the Board still works. `--no-cluster` turns the lane off. Only jobs whose names start with `test-` or `launcher-check-` are shown; other projects' jobs, `lt-*` among them, are dropped.

## Limits and guards

- **Simulations.** One simulation runs at a time. A run takes at most 8 policies and 2 to 20 dev-tier seeds. A request estimated to take more than about 20 s is refused before it starts. The planner runs only up to horizon 60 and within that estimate.
- **Learned agents.** OC-SAC and SAC come only from dev or val training reports whose checkpoint folders are on this machine. Each checkpoint's SHA-256 and weight hash are checked against its report before it acts. An agent is offered only on the class panel, and only when its checkpoint fits the chosen instance.
- **Test tier.** The app never opens a run file whose header declares the test tier past that header. The Board shows only that such a report exists.
- **Missing results.** When a manifest source is missing, its value reads "not measured".
