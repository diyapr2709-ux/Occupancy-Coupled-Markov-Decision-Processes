"""OC-MDP Lab's HTTP server: the static front end and a JSON API over the repository.

    .venv/bin/python -m app.server --host 127.0.0.1 --port 8000

Endpoints:
  GET  /api/simulator/options   environments, parameter ranges, policies, learned agents and limits
  POST /api/simulate            run the chosen policies on paired seeds; one JSON response
  POST /api/simulate/stream     the same run as server-sent events: plan; running and result per policy; summary;
                                the counterfactual and interpretability workers; done
  GET  /api/board               tickets per preregistration, the Agents lane, the cluster lane and the timeline
  GET  /api/capabilities        results from runs/ as app/results_manifest.json directs

One simulation runs at a time; a second request while one runs gets 429.
"""

import argparse
import json
import sys
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from app.board import ClusterStatus, ProcessStatus, board
from app.capabilities import capabilities
from app.repo import ROOT_ENV, default_root
from app.simulator import SimulationError, Simulator

STATIC = Path(__file__).with_name("static")
MAX_BODY = 64 * 1024
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".svg": "image/svg+xml", ".ico": "image/x-icon"}  # fmt: skip


class Lab:
    """What the handlers share: the repository root, the simulator, the cluster and process status and the one-run lock."""

    def __init__(self, root: Path, cluster: ClusterStatus | None = None, processes: ProcessStatus | None = None):
        self.root = root
        self.simulator = Simulator(root)
        self.cluster = cluster or ClusterStatus()
        self.processes = processes or ProcessStatus()
        self.running = threading.Lock()


def disabled_cluster() -> str:
    raise RuntimeError("the cluster lane is disabled (--no-cluster)")


def make_handler(lab: Lab) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "OCMDPLab/1"

        def log_message(self, format, *args):
            sys.stderr.write(f"{self.address_string()} {format % args}\n")

        # ------------------------------------------------------------ responses
        def send_json(self, payload, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_error_json(self, status: HTTPStatus, message: str) -> None:
            self.send_json({"error": message}, status)

        def send_static(self, path: str) -> None:
            name = "index.html" if path in ("", "/") else path.lstrip("/")
            target = STATIC / name
            if "/" in name or not target.is_file() or target.suffix not in CONTENT_TYPES:
                self.send_error_json(HTTPStatus.NOT_FOUND, "not found")
                return
            body = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", CONTENT_TYPES[target.suffix])
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise SimulationError("the request body is too large")
            try:
                return json.loads(self.rfile.read(length) or b"{}")
            except ValueError as exc:
                raise SimulationError(f"the request body is not JSON: {exc}") from exc

        # ------------------------------------------------------------ routes
        def do_GET(self):
            path = urlsplit(self.path).path
            routes = {
                "/api/simulator/options": lab.simulator.options,
                "/api/board": lambda: board(lab.root, lab.cluster, lab.processes),
                "/api/capabilities": lambda: capabilities(lab.root),
            }
            if path in routes:
                self.guarded(lambda: self.send_json(routes[path]()))
            elif path.startswith("/api/"):
                self.send_error_json(HTTPStatus.NOT_FOUND, "no such endpoint")
            else:
                self.send_static(path)

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in ("/api/simulate", "/api/simulate/stream"):
                self.send_error_json(HTTPStatus.NOT_FOUND, "no such endpoint")
                return
            if not lab.running.acquire(blocking=False):
                self.send_error_json(HTTPStatus.TOO_MANY_REQUESTS, "a simulation is already running; try again when it finishes")
                return
            try:
                if path == "/api/simulate":
                    self.guarded(lambda: self.send_json(lab.simulator.simulate(self.read_json())))
                else:
                    self.guarded(self.stream)
            finally:
                lab.running.release()

        def guarded(self, action) -> None:
            try:
                action()
            except SimulationError as exc:
                self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:  # noqa: BLE001  reported to the client and logged, so the server keeps serving
                traceback.print_exc()
                self.send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"internal error: {type(exc).__name__}: {exc}")

        def stream(self) -> None:
            """Server-sent events; validation errors come back as a 400 before the stream starts."""
            plan = lab.simulator.prepare(self.read_json())
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            events = lab.simulator.run(plan)
            try:
                for event, payload in events:
                    self.wfile.write(f"event: {event}\ndata: {json.dumps(payload, allow_nan=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                events.close()  # the page went away: stop running the remaining policies
            except Exception as exc:  # noqa: BLE001  the stream has started, so the error travels as an event
                traceback.print_exc()
                self.wfile.write(f"event: error\ndata: {json.dumps({'error': f'{type(exc).__name__}: {exc}'})}\n\n".encode("utf-8"))
                self.wfile.flush()

    return Handler


def serve(root: Path, host: str = "127.0.0.1", port: int = 8000, cluster: ClusterStatus | None = None,
          processes: ProcessStatus | None = None) -> ThreadingHTTPServer:
    """A ready server (not yet serving) for `root`; port 0 picks a free port, read back from server_address."""
    server = ThreadingHTTPServer((host, port), make_handler(Lab(root, cluster, processes)))
    server.daemon_threads = True
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="OC-MDP Lab: Simulator, Board and Capabilities over this repository.")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind; 0.0.0.0 serves other machines")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--root", type=Path, default=None, help=f"repository root (default: ${ROOT_ENV}, else the folder containing app/)")
    parser.add_argument("--no-cluster", action="store_true", help="never contact the cluster host; the Board shows the lane as unavailable")
    args = parser.parse_args()
    root = (args.root or default_root()).resolve()
    if not (root / "ocmdp").is_dir() or not (root / "runs").is_dir():
        parser.error(f"{root} does not look like the repository root (needs ocmdp/ and runs/)")
    import torch

    torch.set_num_threads(1)  # small tensors: one thread is fastest and keeps planner runtimes steady
    server = serve(root, args.host, args.port, ClusterStatus(fetch=disabled_cluster) if args.no_cluster else None)
    host, port = server.server_address[:2]
    print(f"OC-MDP Lab serving {root} on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
