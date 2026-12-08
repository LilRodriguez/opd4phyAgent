
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, runtime_checkable

if TYPE_CHECKING:
    from PIL.Image import Image

    from vla_opd_core.datasets.task_spec import TaskSpec
else:
    Image = Any
    TaskSpec = Any

__all__ = [
    "FINISH_TOOL_NAME",
    "ToolSchema",
    "ToolCall",
    "ObservationKind",
    "Observation",
    "TerminationReason",
    "EpisodeOutcome",
    "EpisodeHandle",
    "EnvService",
    "ValidationError",
    "build_validators",
    "validate_arguments",
    "validate_tool_call",
    "validation_error_observation",
    "finish_rejected_observation",
    "JSONSCHEMA_AVAILABLE",
]

FINISH_TOOL_NAME = "finish"

_EMPTY: Mapping[str, Any] = MappingProxyType({})

@dataclass(frozen=True, slots=True)
class ToolSchema:
    pass

    name: str
    description: str
    input_schema: Mapping[str, Any] = field(default_factory=lambda: _EMPTY)

    def to_dict(self) -> dict[str, Any]:
        pass
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": dict(self.input_schema),
        }

    def to_openai_dict(self) -> dict[str, Any]:
        pass
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.input_schema),
            },
        }

@dataclass(frozen=True, slots=True)
class ToolCall:
    pass

    name: str
    arguments: Mapping[str, Any] = field(default_factory=lambda: _EMPTY)
    tool_call_id: str | None = None

    @property
    def is_finish(self) -> bool:
        return self.name == FINISH_TOOL_NAME

class ObservationKind(str, enum.Enum):
    pass

    TOOL_RESULT = "tool_result"

    VALIDATION_ERROR = "validation_error"

    TOOL_ERROR = "tool_error"

    FINISH_REJECTED = "finish_rejected"

    FINISH_ACCEPTED = "finish_accepted"

    ENV_TERMINATED = "env_terminated"

@dataclass(frozen=True, slots=True)
class Observation:
    pass

    text: str
    images: tuple[Image, ...] = ()
    kind: ObservationKind = ObservationKind.TOOL_RESULT
    tool_call_id: str | None = None

    terminal: bool = False
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY)

    def __post_init__(self) -> None:
        if not isinstance(self.images, tuple):
            object.__setattr__(self, "images", tuple(self.images))
        non_terminal = {
            ObservationKind.VALIDATION_ERROR,
            ObservationKind.TOOL_ERROR,
            ObservationKind.FINISH_REJECTED,
        }
        if self.terminal and self.kind in non_terminal:
            raise ValueError(
                f"{self.kind.value} observations are never terminal; see RPent "
                "semantics (1) and (2) at the top of base.py"
            )

    @property
    def has_images(self) -> bool:
        return bool(self.images)

    @property
    def is_error(self) -> bool:
        return self.kind in (
            ObservationKind.VALIDATION_ERROR,
            ObservationKind.TOOL_ERROR,
        )

    def content_blocks(self) -> list[dict[str, Any]]:
        pass

        blocks: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        blocks.extend({"type": "image", "image": img} for img in self.images)
        return blocks

class TerminationReason(str, enum.Enum):
    pass

    PLANNER_FINISH = "planner_finish"

    MAX_TURNS = "max_turns"

    ENV_TERMINATED = "env_terminated"

    ERROR = "error"

    ABORTED = "aborted"

@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    pass

    native_success: bool
    planner_finish: bool
    termination: TerminationReason
    num_turns: int = 0
    num_tool_calls: int = 0

    error: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY)

    @property
    def hit_turn_limit(self) -> bool:
        pass
        return self.termination is TerminationReason.MAX_TURNS

    @property
    def is_error(self) -> bool:
        return self.termination in (
            TerminationReason.ERROR,
            TerminationReason.ABORTED,
        )

    @property
    def completed_normally(self) -> bool:
        pass
        return not self.is_error

    @property
    def false_claim(self) -> bool:
        pass
        return self.planner_finish and not self.native_success

    def to_dict(self) -> dict[str, Any]:
        pass
        return {
            "native_success": self.native_success,
            "planner_finish": self.planner_finish,
            "termination": self.termination.value,
            "hit_turn_limit": self.hit_turn_limit,
            "num_turns": self.num_turns,
            "num_tool_calls": self.num_tool_calls,
            "error": self.error,
            **dict(self.metadata),
        }

@dataclass(frozen=True, slots=True)
class EpisodeHandle:
    pass

    episode_id: str
    spec: TaskSpec
    backend: str = "unknown"
    session: Mapping[str, Any] = field(default_factory=lambda: _EMPTY)

    def __str__(self) -> str:
        return f"<EpisodeHandle {self.backend}:{self.episode_id}>"

@runtime_checkable
class EnvService(Protocol):
    pass

    async def reset(self, spec: TaskSpec) -> EpisodeHandle: ...

    async def step(self, h: EpisodeHandle, call: ToolCall) -> Observation: ...

    async def close(self, h: EpisodeHandle) -> EpisodeOutcome: ...

    def tool_schemas(self, spec: TaskSpec) -> list[ToolSchema]: ...

try:
    from jsonschema import Draft202012Validator as _Draft202012Validator

    JSONSCHEMA_AVAILABLE = True
except ImportError:
    _Draft202012Validator = None
    JSONSCHEMA_AVAILABLE = False

class ValidationError(Exception):
    pass

_JSON_TYPES: Mapping[str, Any] = MappingProxyType(
    {
        "object": dict,
        "array": (list, tuple),
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "null": type(None),
    }
)

class _MinimalValidator:
    pass

    def __init__(self, schema: Mapping[str, Any]) -> None:
        self.schema = dict(schema or {})

    def first_error(self, instance: Any) -> str | None:
        return self._check(self.schema, instance, "")

    def _check(self, schema: Mapping[str, Any], value: Any, path: str) -> str | None:
        if not isinstance(schema, Mapping) or not schema:
            return None
        where = f" at {path}" if path else ""

        expected = schema.get("type")
        if isinstance(expected, str):
            expected = [expected]
        if expected:
            ok = False
            for name in expected:
                py = _JSON_TYPES.get(name)
                if py is None:
                    ok = True
                    break
                if name in ("integer", "number") and isinstance(value, bool):
                    continue
                if isinstance(value, py):
                    ok = True
                    break
            if not ok:
                got = type(value).__name__
                return f"{value!r} is not of type {'/'.join(expected)}{where} (got {got})"

        if "enum" in schema and value not in schema["enum"]:
            return f"{value!r} is not one of {schema['enum']}{where}"
        if "minimum" in schema and isinstance(value, (int, float)):
            if value < schema["minimum"]:
                return f"{value!r} is less than the minimum of {schema['minimum']}{where}"
        if "maximum" in schema and isinstance(value, (int, float)):
            if value > schema["maximum"]:
                return f"{value!r} is greater than the maximum of {schema['maximum']}{where}"

        if isinstance(value, Mapping):
            props = schema.get("properties") or {}
            for name in schema.get("required", ()):
                if name not in value:
                    return f"{name!r} is a required property{where}"
            if schema.get("additionalProperties") is False:
                for key in value:
                    if key not in props:
                        return f"Additional properties are not allowed ({key!r} was unexpected){where}"
            for key, sub in props.items():
                if key in value:
                    err = self._check(sub, value[key], f"{path}.{key}" if path else key)
                    if err:
                        return err

        if isinstance(value, (list, tuple)) and isinstance(schema.get("items"), Mapping):
            for i, item in enumerate(value):
                err = self._check(schema["items"], item, f"{path}[{i}]")
                if err:
                    return err
        return None

def _make_validator(schema: Mapping[str, Any]):
    if JSONSCHEMA_AVAILABLE:
        return _Draft202012Validator(dict(schema or {}))
    return _MinimalValidator(schema)

def _first_error(validator: Any, arguments: Mapping[str, Any]) -> str | None:
    if isinstance(validator, _MinimalValidator):
        return validator.first_error(arguments)
    error = next(validator.iter_errors(arguments), None)
    return None if error is None else error.message

def build_validators(schemas: Sequence[ToolSchema]) -> dict[str, Any]:
    pass

    return {s.name: _make_validator(s.input_schema) for s in schemas}

def validate_arguments(
    name: str,
    arguments: Mapping[str, Any],
    validators: Mapping[str, Any],
    *,
    raise_on_error: bool = False,
) -> str | None:
    pass

    validator = validators.get(name)
    if validator is None:
        known = ", ".join(sorted(validators)) or "(none)"
        message = f"Unknown tool {name!r}. Available tools: {known}"
    else:
        error = _first_error(validator, arguments)
        message = None if error is None else f"Invalid arguments for {name}: {error}"
    if message is not None and raise_on_error:
        raise ValidationError(message)
    return message

def validation_error_observation(call: ToolCall, message: str) -> Observation:
    pass
    return Observation(
        text=message,
        kind=ObservationKind.VALIDATION_ERROR,
        tool_call_id=call.tool_call_id,
        terminal=False,
    )

def validate_tool_call(
    call: ToolCall, validators: Mapping[str, Any]
) -> Observation | None:
    pass

    message = validate_arguments(call.name, call.arguments, validators)
    if message is None:
        return None
    return validation_error_observation(call, message)

def finish_rejected_observation(call: ToolCall, reason: str) -> Observation:
    pass
    return Observation(
        text=reason,
        kind=ObservationKind.FINISH_REJECTED,
        tool_call_id=call.tool_call_id,
        terminal=False,
    )

def create_env_service(endpoint: str | None = None):
    pass

    from vla_opd_core.env_service.rpent_client import (
        create_env_service as _create,
    )

    return _create(endpoint)
