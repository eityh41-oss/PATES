"""Local HTTP server for the PATES interactive app (``pates-app``).

Only the standard library is used. The server binds to the loopback interface
by default, has no authentication and runs at most one model job at a time.
"""

from __future__ import annotations

import argparse
import errno
import ipaddress
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from pates import __version__
from pates.app import service

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "charts.js": "text/javascript; charset=utf-8",
    "network.js": "text/javascript; charset=utf-8",
    "i18n.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
DOWNLOAD_TYPES = {
    "summary.json": "application/json",
    "per_station.npz": "application/octet-stream",
    "per_link.npz": "application/octet-stream",
    "station_load.csv": "text/csv; charset=utf-8",
    "station_summary.csv": "text/csv; charset=utf-8",
    "bundle.zip": "application/zip",
}
MAX_BODY_BYTES = 20 * 1024 * 1024
MAX_WAIT_S = 10.0
JOB_ID = re.compile(r"^[0-9a-f]{12}$")
JOB_PATH = re.compile(r"^/api/job/([^/]+)(/download)?$")
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")


class HTTPError(Exception):
    """An error that maps directly onto a JSON error response."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def available_backends() -> list[str]:
    """Return ``cpu`` plus the CUDA backends when PyTorch sees a CUDA device."""
    backends = ["cpu"]
    try:
        import torch

        if torch.cuda.is_available():
            backends += ["cuda", "cuda-graph"]
    except Exception:  # any import or driver failure means CPU only
        pass
    return backends


class Job:
    """One model run and its outcome."""

    def __init__(self, job_id: str) -> None:
        self.id = job_id
        self.status = "running"
        self.started = time.monotonic()
        self.finished: float | None = None
        self.done = threading.Event()
        self.error: str | None = None
        self.result: dict | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return the public job status."""
        end = self.finished if self.finished is not None else time.monotonic()
        out: dict[str, Any] = {"id": self.id, "status": self.status,
                               "elapsed_s": round(end - self.started, 3)}
        if self.error is not None:
            out["error"] = self.error
        if self.result is not None:
            out["result"] = self.result
        return out


class AppState:
    """Shared server state: work directory, jobs and the single-job lock."""

    def __init__(self, workdir: Path, run_fn: service.RunFn | None = None,
                 verbose: bool = False) -> None:
        self.workdir = workdir
        self.run_fn = run_fn
        self.verbose = verbose
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.active: str | None = None

    def submit(self, inputs: dict[str, str], params: dict[str, Any]) -> Job:
        """Validate the inputs and start a background job (409 if one is running)."""
        with self.lock:
            if self.active is not None:
                raise HTTPError(HTTPStatus.CONFLICT,
                                "A run is already in progress; wait for it to finish.")
            job = Job(uuid.uuid4().hex[:12])
            job_dir = self.workdir / job.id
            try:
                service.build_run_inputs(
                    inputs["config_text"], inputs["config_name"], inputs["stations_text"],
                    params, stations_name=inputs["stations_name"],
                    scratch_dir=job_dir / "inputs")
            except service.InputError as exc:
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
            self.jobs[job.id] = job
            self.active = job.id
        thread = threading.Thread(target=self._run, args=(job, job_dir, inputs, params),
                                  name=f"pates-job-{job.id}", daemon=True)
        thread.start()
        return job

    def _run(self, job: Job, job_dir: Path, inputs: dict[str, str],
             params: dict[str, Any]) -> None:
        try:
            outcome = service.run_job(
                job_dir, inputs["config_text"], inputs["config_name"], inputs["stations_text"],
                params, stations_name=inputs["stations_name"], run_fn=self.run_fn)
            job.error = outcome.get("error")
            job.result = outcome.get("result")
            job.status = outcome["status"]
        finally:
            job.finished = time.monotonic()
            job.done.set()
            with self.lock:
                self.active = None


class Handler(BaseHTTPRequestHandler):
    """Request handler; every error response is a JSON ``{"error": ...}`` body."""

    server_version = "pates-app"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> AppState:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        if self.app.verbose:
            sys.stderr.write(f"{self.address_string()} - {format % args}\n")

    # -- responses -------------------------------------------------------
    def _send(self, status: HTTPStatus, body: bytes, content_type: str,
              extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self.close_connection = True
        self._json({"error": message}, status)

    def _dispatch(self, routes: dict[str, Any]) -> None:
        url = urlsplit(self.path)
        try:
            handler = routes.get(url.path)
            if handler is not None:
                handler(parse_qs(url.query))
                return
            match = JOB_PATH.match(url.path)
            if match and self.command == "GET":
                self._job(match.group(1), bool(match.group(2)), parse_qs(url.query))
                return
            if url.path.startswith("/static/") and self.command == "GET":
                self._static(url.path[len("/static/"):])
                return
            raise HTTPError(HTTPStatus.NOT_FOUND, f"Not found: {url.path}")
        except HTTPError as exc:
            self._error(exc.status, exc.message)
        except Exception as exc:
            service.LOGGER.exception("Request failed")
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def do_GET(self) -> None:
        """Serve the page, static files and read-only API endpoints."""
        self._dispatch({
            "/": lambda q: self._static("index.html"),
            "/index.html": lambda q: self._static("index.html"),
            "/api/meta": self._meta,
            "/api/example": self._example,
        })

    def do_POST(self) -> None:
        """Serve the input-inspection and run-submission endpoints."""
        self._dispatch({"/api/inspect": self._inspect, "/api/run": self._submit})

    # -- endpoints -------------------------------------------------------
    def _static(self, name: str) -> None:
        if name not in STATIC_FILES:
            raise HTTPError(HTTPStatus.NOT_FOUND, f"Not found: /static/{name}")
        self._send(HTTPStatus.OK, (STATIC_DIR / name).read_bytes(), STATIC_FILES[name])

    def _meta(self, query: dict[str, list[str]]) -> None:
        self._json({"version": __version__, "backends": available_backends(),
                    "examples": service.list_examples()})

    def _example(self, query: dict[str, list[str]]) -> None:
        name = (query.get("name") or [""])[0]
        try:
            self._json(service.load_example(name))
        except service.InputError as exc:
            raise HTTPError(HTTPStatus.NOT_FOUND, str(exc)) from exc

    def _body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError as exc:
            raise HTTPError(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required.") from exc
        if length > MAX_BODY_BYTES:
            raise HTTPError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            f"Request body exceeds {MAX_BODY_BYTES // (1024 * 1024)} MB.")
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPError(HTTPStatus.BAD_REQUEST, "Request body is not valid JSON.") from exc
        if not isinstance(data, dict):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object.")
        return data

    @staticmethod
    def _inputs(data: dict[str, Any]) -> dict[str, str]:
        if data.get("example"):
            try:
                ex = service.load_example(str(data["example"]))
            except service.InputError as exc:
                raise HTTPError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
            return {k: ex[k] for k in ("config_text", "config_name", "stations_text", "stations_name")}
        inputs = {}
        for key, default in (("config_text", None), ("config_name", "config.yaml"),
                             ("stations_text", None), ("stations_name", "stations.json")):
            value = data.get(key, default)
            if not isinstance(value, str):
                raise HTTPError(HTTPStatus.BAD_REQUEST, f"Missing or invalid field {key!r}.")
            inputs[key] = value
        return inputs

    def _inspect(self, query: dict[str, list[str]]) -> None:
        inputs = self._inputs(self._body())
        self._json(service.inspect_inputs(inputs["config_text"], inputs["config_name"],
                                          inputs["stations_text"], inputs["stations_name"]))

    def _submit(self, query: dict[str, list[str]]) -> None:
        data = self._body()
        params = data.get("params") or {}
        if not isinstance(params, dict):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "params must be a JSON object.")
        job = self.app.submit(self._inputs(data), params)
        self._json({"job_id": job.id}, HTTPStatus.ACCEPTED)

    def _job(self, job_id: str, download: bool, query: dict[str, list[str]]) -> None:
        if not JOB_ID.match(job_id):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "Invalid job id.")
        job = self.app.jobs.get(job_id)
        if job is None:
            raise HTTPError(HTTPStatus.NOT_FOUND, f"Unknown job {job_id}.")
        if not download:
            wait = (query.get("wait") or ["0"])[0]
            try:
                seconds = min(max(float(wait), 0.0), MAX_WAIT_S)
            except ValueError as exc:
                raise HTTPError(HTTPStatus.BAD_REQUEST, "wait must be a number of seconds.") from exc
            job.done.wait(seconds)
            self._json(job.as_dict())
            return
        name = (query.get("file") or [""])[0]
        if name not in DOWNLOAD_TYPES:
            raise HTTPError(HTTPStatus.BAD_REQUEST,
                            f"file must be one of {sorted(DOWNLOAD_TYPES)}.")
        path = self.app.workdir / job_id / name
        if job.status != "done" or not path.is_file():
            raise HTTPError(HTTPStatus.NOT_FOUND, f"{name} is not available for this job.")
        self._send(HTTPStatus.OK, path.read_bytes(), DOWNLOAD_TYPES[name],
                   {"Content-Disposition": f'attachment; filename="pates_{job_id}_{name}"'})


class AppServer(ThreadingHTTPServer):
    """Threading HTTP server carrying the shared :class:`AppState`."""

    daemon_threads = True
    # SO_REUSEADDR lets a restart bind past TIME_WAIT sockets on POSIX; on Windows it
    # would allow two servers on one port, so it stays off there.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: tuple[str, int], app: AppState) -> None:
        super().__init__(address, Handler)
        self.app = app

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Ignore clients that disconnect early; log other errors."""
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError)) and not self.app.verbose:
            return
        super().handle_error(request, client_address)

    @property
    def url(self) -> str:
        """Browser address of the running server."""
        host, port = self.server_address[:2]
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        if ":" in str(host):
            host = f"[{host}]"
        return f"http://{host}:{port}/"


def create_server(host: str = "127.0.0.1", port: int = 8765, workdir: str | None = None,
                  *, verbose: bool = False, run_fn: service.RunFn | None = None) -> AppServer:
    """Create (but do not start) the app server; ``port=0`` picks a free port."""
    root = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="pates-app-"))
    root.mkdir(parents=True, exist_ok=True)
    return AppServer((host, port), AppState(root.resolve(), run_fn=run_fn, verbose=verbose))


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point of ``pates-app``."""
    parser = argparse.ArgumentParser(
        prog="pates-app",
        description="Run PATES from a local web page: choose inputs, edit parameters, "
                    "run and download the charging-load results.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="interface to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765,
                        help="port to listen on; 0 picks a free port (default: 8765)")
    parser.add_argument("--workdir", default=None,
                        help="directory for run outputs (default: a new temporary directory)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a web browser")
    parser.add_argument("--verbose", action="store_true", help="log every HTTP request")
    args = parser.parse_args(argv)

    try:
        server = create_server(args.host, args.port, args.workdir, verbose=args.verbose)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            print(f"pates-app: port {args.port} on {args.host} is already in use; "
                  "choose another with --port (or --port 0 for any free port).", file=sys.stderr)
        else:
            print(f"pates-app: cannot listen on {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 2
    if not _is_loopback(args.host):
        print(f"pates-app: warning: listening on {args.host}; the app has no authentication "
              "and should not be exposed to a network.", file=sys.stderr)
    print(f"PATES app {__version__} running at {server.url}", flush=True)
    print(f"Results are written to {server.app.workdir}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping PATES app.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
