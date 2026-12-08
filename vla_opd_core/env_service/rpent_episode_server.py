
from __future__ import annotations

import argparse
import base64
import logging
import json
import os
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

class Episode:
    pass

    def __init__(self, toolkit, daemons, prompts: dict[str, Any], out_dir: Path,
                 env_proc=None):
        self.toolkit = toolkit
        self.daemons = daemons

        self.env_proc = env_proc
        self.prompts = prompts
        self.out_dir = out_dir
        self.closed = False

        self.lock = threading.Lock()

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
                "readonly": bool(t.readonly),
            }
            for t in self.toolkit.list_tools()
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            result = self.toolkit.execute_tool(name, arguments)
        data = result.to_dict()
        return {

            "text": result.to_text(),
            "data": _jsonable(data),
            "images": [base64.b64encode(img).decode("ascii") for img in result.images],
            "is_error": bool(result.is_error),

            "terminal": bool(data.get("terminated")),
        }

    def solved(self) -> bool:
        with self.lock:
            return bool(self.toolkit.solved())

    def close(self) -> dict[str, Any]:
        pass
        with self.lock:
            if self.closed:
                return {"ok": True, "already_closed": True}

            verdict = bool(self.toolkit.solved())
            self.closed = True
        errors = []
        try:
            self.toolkit.close()
        except Exception as exc:
            errors.append(f"toolkit.close: {type(exc).__name__}: {exc}")
        for daemon in self.daemons:
            try:
                daemon.stop()
            except Exception as exc:
                errors.append(f"{daemon.name}.stop: {type(exc).__name__}: {exc}")
        if self.env_proc is not None and self.env_proc.poll() is None:
            import subprocess

            self.env_proc.terminate()
            try:
                self.env_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.env_proc.kill()
                errors.append("env_server did not exit on SIGTERM; killed")
        return {"ok": not errors, "solved": verdict, "errors": errors}

def _jsonable(value: Any) -> Any:
    pass

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return _jsonable(tolist())
        except Exception:
            pass
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return str(value)

class Handler(BaseHTTPRequestHandler):
    episode: Episode | None = None
    shutdown_event: threading.Event | None = None

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:

        pass

    def _send(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        ep = Handler.episode
        if self.path == "/healthz":

            self._send(200, {"ok": ep is not None, "ready": ep is not None})
            return
        if ep is None:
            self._send(503, {"ok": False, "error": "episode not ready"})
            return
        if self.path == "/prompts":
            self._send(200, {"ok": True, **ep.prompts})
        elif self.path == "/tools":
            self._send(200, {"ok": True, "tools": ep.tools()})
        elif self.path == "/solved":
            self._send(200, {"ok": True, "solved": ep.solved()})
        else:
            self._send(404, {"ok": False, "error": f"unknown path {self.path}"})

    def do_POST(self) -> None:
        ep = Handler.episode
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except ValueError as exc:
            self._send(400, {"ok": False, "error": f"bad JSON: {exc}"})
            return
        if ep is None:
            self._send(503, {"ok": False, "error": "episode not ready"})
            return

        if self.path == "/execute":
            name = body.get("name")
            if not isinstance(name, str):
                self._send(400, {"ok": False, "error": "'name' must be a string"})
                return
            arguments = body.get("arguments") or {}
            if not isinstance(arguments, dict):
                self._send(400, {"ok": False, "error": "'arguments' must be an object"})
                return
            try:
                payload = ep.execute(name, arguments)
            except Exception as exc:

                self._send(500, {"ok": False,
                                 "error": f"{type(exc).__name__}: {exc}"})
                return
            self._send(200, {"ok": True, **payload})
        elif self.path == "/close":
            result = ep.close()
            self._send(200, result)
            if Handler.shutdown_event is not None:
                Handler.shutdown_event.set()
        else:
            self._send(404, {"ok": False, "error": f"unknown path {self.path}"})

def egl_available() -> bool:
    pass

    icd_dir = Path("/usr/share/glvnd/egl_vendor.d")
    if not icd_dir.is_dir():
        return False
    return any("nvidia" in p.name for p in icd_dir.glob("*.json"))

def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]

def _die_with_parent() -> None:
    pass

    import ctypes
    import signal

    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)
    except Exception:

        pass

def start_env_server_osmesa(rpent_root: Path, opts, out_dir: Path):
    pass

    import subprocess

    port = _free_port()
    log = out_dir / "env_server.osmesa.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(rpent_root / "robots" / "libero" / "env_server.py"),
        "--suite", opts.suite,
        "--task", str(opts.task),
        "--seed", str(opts.seed),
        "--max-episode-steps", str(opts.max_episode_steps),
        "--transport", "http",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    env = os.environ.copy()

    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    env["LIBERO_TYPE"] = opts.libero_type
    env["ROBOT_PLATFORM"] = "LIBERO"

    from rpent.utils.config import get_rlinf_repo_path

    rlinf = str(get_rlinf_repo_path())
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{rlinf}{os.pathsep}{existing}" if existing else rlinf

    proc = subprocess.Popen(
        cmd, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        preexec_fn=_die_with_parent,
    )
    return proc, f"127.0.0.1:{port}"

def _rpent_root() -> Path:
    root = os.environ.get("VLA_OPD_RPENT")
    if not root:
        raise SystemExit("VLA_OPD_RPENT is not set -- source scripts/env.sh")
    path = Path(root)
    if not (path / "pyproject.toml").is_file():
        raise SystemExit(f"{path} is not an RPent checkout")

    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path

def _build_rpent_args(rpent_root: Path, argv: list[str]):
    pass

    from rpent.cli.main import _build_argparser
    from rpent.robots import get_robot_spec

    parser = _build_argparser()
    spec = get_robot_spec("libero")
    spec.add_cli_args(parser, use_dashboard=False)
    return parser.parse_args(argv), spec

def build_episode(opts) -> tuple[Episode, int]:
    rpent_root = _rpent_root()
    out_dir = Path(opts.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = [
        "--robot", "libero",
        "--libero-type", opts.libero_type,
        "--suite", opts.suite,
        "--task", str(opts.task),
        "--seed", str(opts.seed),
        "--max-episode-steps", str(opts.max_episode_steps),

        "--planner", "api",
        "--model", opts.planner_model,
        "--output-dir", str(out_dir),
    ]

    if opts.memory_dir:
        argv += ["--memory-profile", "local", "--memory-dir", opts.memory_dir]
    elif opts.memory_version:

        argv += ["--memory-version", opts.memory_version]
    if opts.vla_endpoint:
        argv += ["--vla-endpoint", opts.vla_endpoint]
    if opts.sam3_endpoint:
        argv += ["--sam3-endpoint", opts.sam3_endpoint]

    env_proc = None
    env_endpoint = opts.env_endpoint
    if not env_endpoint and not egl_available():
        env_proc, env_endpoint = start_env_server_osmesa(rpent_root, opts, out_dir)
    if env_endpoint:
        argv += ["--env-endpoint", env_endpoint]
    if opts.cuda_device >= 0:
        argv += ["--cuda-device", str(opts.cuda_device)]

    attempts = 1 if opts.env_endpoint else 3
    last_error: BaseException | None = None
    for attempt in range(attempts):
        env_proc = None
        env_endpoint = opts.env_endpoint
        if not env_endpoint and not egl_available():
            env_proc, env_endpoint = start_env_server_osmesa(rpent_root, opts, out_dir)
        attempt_argv = list(argv)
        if env_endpoint:
            attempt_argv += ["--env-endpoint", env_endpoint]

        try:
            return _build_episode_inner(
                rpent_root, opts, out_dir, attempt_argv, env_proc
            )
        except BaseException as exc:

            if env_proc is not None and env_proc.poll() is None:
                env_proc.terminate()
                try:
                    env_proc.wait(timeout=15)
                except Exception:
                    env_proc.kill()
            last_error = exc
            if attempt + 1 >= attempts:
                raise

            if not _is_env_startup_race(exc, env_log=out_dir / "env_server.log"):
                raise
            logger.warning(
                "env bring-up failed (%s); retrying on a new port (%d/%d)",
                type(exc).__name__, attempt + 2, attempts,
            )
    raise last_error

def _is_env_startup_race(exc: BaseException, env_log: Path | None = None) -> bool:
    pass

    markers = ("env_meta mismatch", "Connection refused", "before becoming ready")
    messages: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = f"{type(current).__name__}: {current}"
        messages.append(text)
        if any(marker in text for marker in markers):
            return True
        current = current.__cause__ or current.__context__

    if env_log is None or not any("env.get_env_meta" in msg and "timed out" in msg for msg in messages):
        return False
    try:
        with env_log.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 65536))
            tail = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return False
    return "OSError: [Errno 98] Address already in use" in tail

def _build_episode_inner(rpent_root: Path, opts, out_dir: Path,
                         argv: list[str], env_proc):
    import time as _time

    _marks: list[tuple[str, float]] = []

    def _mark(label: str) -> None:
        _marks.append((label, _time.perf_counter()))

    _mark("enter")
    args, spec = _build_rpent_args(rpent_root, argv)
    _mark("parse_args")

    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory.loading import prepare_run_memory
    from rpent.utils.logging import init_output_dir
    from robots.libero.robot_spec import get_toolkit

    _mark("imports")
    run_config = spec.parse_config(args)

    resolved_out = init_output_dir(out_dir, verbose=False)
    _mark("init_output_dir")
    prepare_run_memory(args, spec, run_config)
    _mark("prepare_run_memory")

    prompt_vars = {**run_config.prompt_vars, "output_dir": resolved_out}
    prompts = {
        "system_prompt": spec.prompts.render("system", variables=prompt_vars),
        "user_message": spec.prompts.render("user", variables=prompt_vars),
        "max_turns": opts.max_turns,
        "recipe_tag": run_config.recipe_tag,
        "memory_dir": str(prompt_vars.get("memory_dir") or ""),
        "output_dir": str(resolved_out),
    }

    sink = NullDashboardEventSink()

    _mark("prompts")
    daemons, runtime_kwargs = spec.init_runtime(
        args, resolved_out, sink, {"env", "vla", "sam3"}
    )
    _mark("init_runtime")

    env = runtime_kwargs.get("env")
    prompts["task_language"] = env.get_task_language() if env is not None else None

    toolkit = get_toolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=sink,
        config=run_config,
        mode="evaluation",
        state_output_dir=resolved_out / "state",
    )

    if not opts.keep_video:

        primitives = getattr(toolkit, "_primitives", None)
        if primitives is not None:
            primitives._recording = False
            primitives._frames = []

    _mark("get_toolkit")

    base = _marks[0][1]
    parts = " ".join(
        f"{label}={_marks[i][1] - (_marks[i - 1][1] if i else base):.1f}s"
        for i, (label, _) in enumerate(_marks)
    )
    print(f"TIMING total={_marks[-1][1] - base:.1f}s {parts}", flush=True)
    return Episode(toolkit, daemons, prompts, resolved_out, env_proc), opts.port

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--port", type=int, default=0,
                    help="0 picks a free port; the chosen one is printed as "
                         "'LISTENING <port>' on stdout for the parent to read")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--libero-type", choices=("standard", "pro", "plus"),
                    default=os.environ.get("VLA_OPD_LIBERO_TYPE", "pro"))
    ap.add_argument("--max-episode-steps", type=int,
                    default=int(os.environ.get("VLA_OPD_MAX_EPISODE_STEPS", "10000")))
    ap.add_argument("--max-turns", type=int,
                    default=int(os.environ.get("VLA_OPD_MAX_TURNS", "50")))
    ap.add_argument("--memory-version",
                    default=os.environ.get("VLA_OPD_RPENT_MEMORY_VERSION", "GPT_5.5_xhigh"))
    ap.add_argument("--memory-dir", default=os.environ.get("VLA_OPD_RPENT_MEMORY_DIR"))
    ap.add_argument("--planner-model", default="openai-chat:vla-opd-bridge")
    ap.add_argument("--vla-endpoint", default=os.environ.get("VLA_OPD_VLA_ENDPOINT"))
    ap.add_argument("--sam3-endpoint", default=os.environ.get("VLA_OPD_SAM3_ENDPOINT"))
    ap.add_argument("--env-endpoint", default=None)
    ap.add_argument("--cuda-device", type=int,
                    default=int(os.environ.get("VLA_OPD_CUDA_DEVICE", "0")))
    ap.add_argument("--keep-video", action="store_true",
                    help="keep frame recording on (costs ~7%% wall time and "
                         "196 KiB/step of RAM); off by default")
    opts = ap.parse_args()

    episode, port = build_episode(opts)
    Handler.episode = episode
    Handler.shutdown_event = threading.Event()

    server = ThreadingHTTPServer((opts.host, port), Handler)
    server.daemon_threads = True
    actual = server.socket.getsockname()[1]

    print(f"LISTENING {actual}", flush=True)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        Handler.shutdown_event.wait()
    except KeyboardInterrupt:
        pass
    finally:

        episode.close()
        server.shutdown()
        server.server_close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
