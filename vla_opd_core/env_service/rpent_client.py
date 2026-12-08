
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vla_opd_core.env_service.base import (
    EpisodeHandle,
    EpisodeOutcome,
    Observation,
    ObservationKind,
    TerminationReason,
    ToolSchema,
)

logger = logging.getLogger(__name__)

_LISTENING = re.compile(rb"^LISTENING (\d+)\s*$", re.MULTILINE)

class EnvServiceError(RuntimeError):
    pass

def _endpoint_list(plural: str, singular: str) -> tuple[str, ...]:
    pass

    raw = os.environ.get(plural) or os.environ.get(singular) or ""
    return tuple(part.strip() for part in raw.split(",") if part.strip())

@dataclass(frozen=True, slots=True)
class RPentConfig:
    pass

    rpent_python: Path
    repo_root: Path
    runs_root: Path

    vla_endpoints: tuple[str, ...] = ()
    sam3_endpoints: tuple[str, ...] = ()
    libero_type: str = "pro"
    memory_dir: str | None = None
    memory_version: str = "GPT_5.5_xhigh"
    cuda_device: int = 0
    max_turns: int = 50
    max_episode_steps: int = 10000
    keep_video: bool = False

    startup_timeout_s: float = 600.0
    request_timeout_s: float = 300.0

    max_inflight: int = 192

    @classmethod
    def from_env(cls) -> RPentConfig:
        pass
        venv = os.environ.get("VLA_OPD_RPENT_VENV", "/opt/opd/venvs/sim")
        repo = Path(__file__).resolve().parents[2]
        return cls(
            rpent_python=Path(venv) / "bin" / "python",
            repo_root=repo,
            runs_root=Path(os.environ.get("VLA_OPD_RUNS", repo / "runs")),
            vla_endpoints=_endpoint_list("VLA_OPD_VLA_ENDPOINTS", "VLA_OPD_VLA_ENDPOINT"),
            sam3_endpoints=_endpoint_list("VLA_OPD_SAM3_ENDPOINTS", "VLA_OPD_SAM3_ENDPOINT"),
            libero_type=os.environ.get("VLA_OPD_LIBERO_TYPE", "pro"),
            memory_dir=os.environ.get("VLA_OPD_RPENT_MEMORY_DIR") or None,
            memory_version=os.environ.get("VLA_OPD_RPENT_MEMORY_VERSION", "GPT_5.5_xhigh"),
            cuda_device=int(os.environ.get("VLA_OPD_CUDA_DEVICE", "0")),
            max_turns=int(os.environ.get("VLA_OPD_MAX_TURNS", "50")),
            max_episode_steps=int(os.environ.get("VLA_OPD_MAX_EPISODE_STEPS", "10000")),
            max_inflight=int(os.environ.get("VLA_OPD_MAX_INFLIGHT", "192")),
        )

class RPentEnvService:
    pass

    def __init__(self, config: RPentConfig | None = None) -> None:
        self.config = config or RPentConfig.from_env()
        if not self.config.rpent_python.is_file():
            raise EnvServiceError(
                f"no RPent interpreter at {self.config.rpent_python}; run "
                "scripts/setup_env_rpent.sh (or set VLA_OPD_RPENT_VENV)"
            )

        self._episodes: dict[str, tuple[subprocess.Popen, str, Path]] = {}
        self._lock = threading.Lock()

        self._schema_cache: dict[str, list[ToolSchema]] = {}

        self._pair_cursor = 0
        self._pair_lock = threading.Lock()

        self._executor = ThreadPoolExecutor(
            max_workers=self.config.max_inflight,
            thread_name_prefix="rpent-io",
        )

    def _next_pair(self) -> tuple[str, str | None] | None:
        pass

        vla = self.config.vla_endpoints
        if not vla:
            return None
        sam3 = self.config.sam3_endpoints
        with self._pair_lock:
            index = self._pair_cursor % len(vla)
            self._pair_cursor += 1
        sam3_ep = sam3[index % len(sam3)] if sam3 else None
        return vla[index], sam3_ep

    async def reset(self, spec) -> EpisodeHandle:
        import asyncio

        return await asyncio.get_running_loop().run_in_executor(
            self._executor, self._reset_blocking, spec
        )

    def _reset_blocking(self, spec) -> EpisodeHandle:
        from uuid import uuid4

        episode_id = f"{spec.suite}-t{spec.task_id}-s{spec.env_seed}-{uuid4().hex[:8]}"
        out_dir = self.config.runs_root / episode_id
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "episode_server.log"

        cmd = [
            str(self.config.rpent_python),
            "-m", "vla_opd_core.env_service.rpent_episode_server",
            "--libero-type", self.config.libero_type,
            "--suite", str(spec.suite),
            "--task", str(spec.task_id),
            "--seed", str(spec.env_seed),
            "--output-dir", str(out_dir),
            "--port", "0",
            "--max-turns", str(self.config.max_turns),
            "--max-episode-steps", str(self.config.max_episode_steps),
            "--cuda-device", str(self.config.cuda_device),
        ]
        if self.config.memory_dir:
            cmd += ["--memory-dir", self.config.memory_dir]
        elif self.config.memory_version:
            cmd += ["--memory-version", self.config.memory_version]

        pair = self._next_pair()

        render_devices = os.environ.get("VLA_OPD_RENDER_DEVICES", "")
        if render_devices:
            devices = [int(x.strip()) for x in render_devices.split(",")]
            if pair is None or len(devices) != len(self.config.vla_endpoints):
                raise ValueError("render device list must match resident endpoint pairs")
            device = devices[self.config.vla_endpoints.index(pair[0])]
            cmd[cmd.index("--cuda-device") + 1] = str(device)
        if pair is not None:
            vla_ep, sam3_ep = pair
            cmd += ["--vla-endpoint", vla_ep]
            if sam3_ep:
                cmd += ["--sam3-endpoint", sam3_ep]
        if self.config.keep_video:
            cmd.append("--keep-video")

        env = dict(os.environ)

        env["PYTHONPATH"] = os.pathsep.join(
            [str(self.config.repo_root), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)

        log = log_path.open("wb")
        proc = subprocess.Popen(
            cmd, cwd=str(self.config.repo_root), env=env,
            stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL,
        )
        try:
            port = self._await_port(proc, log_path)
        except BaseException:
            self._kill(proc)
            log.close()
            raise
        base_url = f"http://127.0.0.1:{port}"
        with self._lock:
            self._episodes[episode_id] = (proc, base_url, out_dir)

        prompts = self._get(base_url, "/prompts")
        return EpisodeHandle(
            episode_id=episode_id,
            spec=spec,
            backend="rpent",
            session={
                "base_url": base_url,
                "output_dir": str(out_dir),

                "system_prompt": prompts.get("system_prompt"),
                "user_message": prompts.get("user_message"),
                "task_language": prompts.get("task_language"),
                "recipe_tag": prompts.get("recipe_tag"),
                "memory_dir": prompts.get("memory_dir"),
                "max_turns": prompts.get("max_turns"),
            },
        )

    def _await_port(self, proc: subprocess.Popen, log_path: Path) -> int:
        pass

        deadline = time.monotonic() + self.config.startup_timeout_s
        buf = bytearray()
        assert proc.stdout is not None
        os.set_blocking(proc.stdout.fileno(), False)
        while time.monotonic() < deadline:
            chunk = proc.stdout.read(4096)
            if chunk:
                buf.extend(chunk)
                match = _LISTENING.search(bytes(buf))
                if match:
                    return int(match.group(1))
                continue
            if proc.poll() is not None:
                raise EnvServiceError(
                    f"episode server exited with code {proc.returncode} before "
                    f"binding a port; see {log_path}"
                )
            time.sleep(0.2)
        raise EnvServiceError(
            f"episode server did not report a port within "
            f"{self.config.startup_timeout_s:.0f}s; see {log_path}"
        )

    async def step(self, handle: EpisodeHandle, call) -> Observation:
        import asyncio

        return await asyncio.get_running_loop().run_in_executor(
            self._executor, self._step_blocking, handle, call
        )

    def _step_blocking(self, handle: EpisodeHandle, call) -> Observation:
        base_url = handle.session["base_url"]
        payload = self._post(
            base_url, "/execute",
            {"name": call.name, "arguments": dict(call.arguments or {})},
        )
        return self._to_observation(call, payload)

    async def close(self, handle: EpisodeHandle) -> EpisodeOutcome:
        import asyncio

        return await asyncio.get_running_loop().run_in_executor(
            self._executor, self._close_blocking, handle
        )

    def _close_blocking(self, handle: EpisodeHandle) -> EpisodeOutcome:
        episode_id = handle.episode_id
        with self._lock:
            entry = self._episodes.pop(episode_id, None)
        self._schema_cache.pop(episode_id, None)
        if entry is None:

            return EpisodeOutcome(
                native_success=False, planner_finish=False,
                termination=TerminationReason.ABORTED,
                error=f"episode {episode_id} was already closed",
            )
        proc, base_url, out_dir = entry
        solved = False
        error: str | None = None
        try:
            result = self._post(base_url, "/close", {})
            solved = bool(result.get("solved"))
            if result.get("errors"):
                error = "; ".join(str(e) for e in result["errors"])
        except Exception as exc:
            error = f"close failed: {type(exc).__name__}: {exc}"
        finally:

            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self._kill(proc)
                error = (error + "; " if error else "") + "server did not exit; killed"
        return EpisodeOutcome(
            native_success=solved,
            planner_finish=False,
            termination=(TerminationReason.ERROR if error
                         else TerminationReason.ENV_TERMINATED),
            error=error,
            metadata={"output_dir": str(out_dir), "episode_id": episode_id},
        )

    def tool_schemas(self, spec) -> list[ToolSchema]:
        pass

        raise EnvServiceError(
            "RPent tool schemas come from a live toolkit; call "
            "tool_schemas_for_handle(handle) after reset()"
        )

    def tool_schemas_for_handle(self, handle: EpisodeHandle) -> list[ToolSchema]:
        cached = self._schema_cache.get(handle.episode_id)
        if cached is not None:
            return cached
        payload = self._get(handle.session["base_url"], "/tools")
        schemas = [
            ToolSchema(
                name=t["name"],
                description=t.get("description") or "",
                input_schema=t.get("input_schema") or {},
            )
            for t in payload.get("tools", [])
        ]
        self._schema_cache[handle.episode_id] = schemas
        return schemas

    def _to_observation(self, call, payload: dict[str, Any]) -> Observation:
        data = payload.get("data") or {}
        is_error = bool(payload.get("is_error"))
        terminal = bool(payload.get("terminal"))

        if call.name == "finish":

            accepted = bool(data.get("_finish"))
            kind = (ObservationKind.FINISH_ACCEPTED if accepted
                    else ObservationKind.FINISH_REJECTED)
            terminal = accepted
        elif is_error:
            kind = ObservationKind.TOOL_ERROR

            if terminal:
                kind = ObservationKind.TOOL_RESULT
        else:
            kind = ObservationKind.TOOL_RESULT

        return Observation(

            text=payload.get("text") or "",
            images=tuple(_decode_png(b) for b in payload.get("images") or ()),
            kind=kind,
            tool_call_id=getattr(call, "tool_call_id", None),
            terminal=terminal and kind is not ObservationKind.FINISH_REJECTED,
            metadata=data,
        )

    def _get(self, base_url: str, path: str) -> dict[str, Any]:
        return self._request(base_url, path, None)

    def _post(self, base_url: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._request(base_url, path, body)

    def _request(self, base_url: str, path: str,
                 body: dict[str, Any] | None) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"{base_url}{path}", data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if body is not None else "GET",
        )
        try:
            with urllib.request.urlopen(
                req, timeout=self.config.request_timeout_s
            ) as resp:
                payload = json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode("utf-8", "replace")
            raise EnvServiceError(
                f"{path} -> HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise EnvServiceError(
                f"{path} -> {type(exc).__name__}: {exc}") from exc
        if not payload.get("ok", True):
            raise EnvServiceError(f"{path} -> {payload.get('error', payload)}")
        return payload

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

def _decode_png(b64: str):
    pass

    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(b64)))

    image.load()
    return image

def create_env_service(endpoint: str | None = None):
    pass

    if endpoint:
        raise EnvServiceError(
            f"create_env_service takes no endpoint (got {endpoint!r}); episode "
            "servers are spawned per episode. Configure resident daemons with "
            "VLA_OPD_VLA_ENDPOINT / VLA_OPD_SAM3_ENDPOINT."
        )
    return RPentEnvService()
