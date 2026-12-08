
from __future__ import annotations

import dataclasses
from collections.abc import Mapping as _MappingABC
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Mapping

from PIL import Image as PILImage

from .base import (
    FINISH_TOOL_NAME,
    EpisodeHandle,
    EpisodeOutcome,
    Observation,
    ObservationKind,
    TerminationReason,
    ToolCall,
    ToolSchema,
    build_validators,
    validate_tool_call,
)

if TYPE_CHECKING:
    from PIL.Image import Image

    from vla_opd_core.datasets.task_spec import TaskSpec
else:
    Image = Any
    TaskSpec = Any

__all__ = [
    "DEFAULT_TOOL_SCHEMAS",
    "ScriptedEpisode",
    "StubEnvService",
    "make_image",
    "text_observation",
    "image_observation",
    "rejected_finish",
    "accepted_finish",
    "scenario_text_only",
    "scenario_single_turn_multi_image",
    "scenario_two_tool_calls",
    "scenario_finish_rejected_then_accepted",
    "scenario_turn_limit",
    "scenario_false_claim",
    "SCENARIOS",
]

DEFAULT_TOOL_SCHEMAS: tuple[ToolSchema, ...] = (
    ToolSchema(
        name="move",
        description="Issue a motion primitive to the robot arm.",
        input_schema={
            "type": "object",
            "properties": {
                "instruction": {"type": "string"},
                "steps": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            "required": ["instruction"],
            "additionalProperties": False,
        },
    ),
    ToolSchema(
        name="capture_image",
        description="Capture the current camera views.",
        input_schema={
            "type": "object",
            "properties": {
                "camera": {"type": "string", "enum": ["agentview", "wrist", "both"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    ),
    ToolSchema(
        name=FINISH_TOOL_NAME,
        description="Declare the task complete. May be refused by the environment.",
        input_schema={
            "type": "object",
            "properties": {
                "success": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["success"],
            "additionalProperties": False,
        },
    ),
)

_PALETTE: tuple[tuple[int, int, int], ...] = (
    (200, 30, 30),
    (30, 200, 30),
    (30, 30, 200),
    (200, 200, 30),
    (200, 30, 200),
    (30, 200, 200),
)

def make_image(index: int = 0, size: tuple[int, int] = (32, 32)) -> Image:
    pass
    return PILImage.new("RGB", size, _PALETTE[index % len(_PALETTE)])

def text_observation(text: str, **kwargs: Any) -> Observation:
    return Observation(text=text, **kwargs)

def image_observation(
    text: str, n_images: int = 1, size: tuple[int, int] = (32, 32), **kwargs: Any
) -> Observation:
    return Observation(
        text=text,
        images=tuple(make_image(i, size) for i in range(n_images)),
        **kwargs,
    )

def rejected_finish(reason: str) -> Observation:
    pass
    return Observation(text=reason, kind=ObservationKind.FINISH_REJECTED)

def accepted_finish(text: str = "Task accepted as complete.") -> Observation:
    return Observation(text=text, kind=ObservationKind.FINISH_ACCEPTED, terminal=True)

@dataclass(frozen=True)
class ScriptedEpisode:
    pass

    observations: tuple[Observation, ...]
    outcome: EpisodeOutcome
    tools: tuple[ToolSchema, ...] = DEFAULT_TOOL_SCHEMAS
    exhausted_observation: Observation | None = None

    max_turns: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "observations", tuple(self.observations))
        object.__setattr__(self, "tools", tuple(self.tools))
        if self.exhausted_observation is None:
            object.__setattr__(
                self,
                "exhausted_observation",
                Observation(
                    text="Turn budget exhausted; the episode is over.",
                    kind=ObservationKind.ENV_TERMINATED,
                    terminal=True,
                ),
            )

@dataclass
class _EpisodeState:
    script: ScriptedEpisode
    validators: Mapping[str, Any]
    cursor: int = 0
    turns: int = 0
    tool_calls: int = 0
    rejected_finishes: int = 0
    validation_errors: int = 0
    planner_finish: bool = False
    closed: bool = False
    calls: list[ToolCall] = field(default_factory=list)

class StubEnvService:
    pass

    backend = "stub"

    def __init__(
        self,
        script: ScriptedEpisode | Mapping[str, ScriptedEpisode] | Callable[..., ScriptedEpisode],
    ) -> None:
        self._script = script
        self._episodes: dict[str, _EpisodeState] = {}
        self._counter = 0

    def _resolve(self, spec: TaskSpec) -> ScriptedEpisode:
        script = self._script
        if isinstance(script, ScriptedEpisode):
            return script
        if isinstance(script, _MappingABC):
            key = str(getattr(spec, "task_id", "default"))
            if key in script:
                return script[key]
            if "default" in script:
                return script["default"]
            raise KeyError(f"no scripted episode for task_id={key!r}")
        if callable(script):
            return script(spec)
        raise TypeError(f"unsupported script source: {type(script)!r}")

    def tool_schemas(self, spec: TaskSpec) -> list[ToolSchema]:
        return list(self._resolve(spec).tools)

    async def reset(self, spec: TaskSpec) -> EpisodeHandle:
        script = self._resolve(spec)
        self._counter += 1

        episode_id = "stub-{:04d}-{}-{}-{}-r{}".format(
            self._counter,
            getattr(spec, "dataset", "ds"),
            getattr(spec, "suite", "suite"),
            getattr(spec, "task_id", "task"),
            getattr(spec, "rollout_id", 0),
        )
        handle = EpisodeHandle(
            episode_id=episode_id,
            spec=spec,
            backend=self.backend,
            session={
                "env_seed": getattr(spec, "env_seed", None),
                "scaffold": getattr(spec, "scaffold", None),
                "script_length": len(script.observations),
            },
        )
        self._episodes[episode_id] = _EpisodeState(
            script=script, validators=build_validators(script.tools)
        )
        return handle

    async def step(self, h: EpisodeHandle, call: ToolCall) -> Observation:
        state = self._state(h)
        state.calls.append(call)

        invalid = validate_tool_call(call, state.validators)
        if invalid is not None:
            state.validation_errors += 1
            return invalid

        state.turns += 1
        state.tool_calls += 1

        if state.cursor >= len(state.script.observations):

            obs = state.script.exhausted_observation
        else:
            obs = state.script.observations[state.cursor]
            state.cursor += 1

        if obs.kind is ObservationKind.FINISH_REJECTED:

            state.rejected_finishes += 1
        elif obs.kind is ObservationKind.FINISH_ACCEPTED:
            state.planner_finish = True

        if call.tool_call_id is not None and obs.tool_call_id != call.tool_call_id:
            obs = dataclasses.replace(obs, tool_call_id=call.tool_call_id)
        return obs

    async def close(self, h: EpisodeHandle) -> EpisodeOutcome:
        state = self._state(h)
        state.closed = True
        declared = state.script.outcome

        return dataclasses.replace(
            declared,
            planner_finish=state.planner_finish,
            num_turns=state.turns,
            num_tool_calls=state.tool_calls,
            metadata={
                **dict(declared.metadata),
                "episode_id": h.episode_id,
                "rejected_finishes": state.rejected_finishes,
                "validation_errors": state.validation_errors,
            },
        )

    def calls(self, h: EpisodeHandle) -> list[ToolCall]:
        pass
        return list(self._state(h, allow_closed=True).calls)

    def _state(self, h: EpisodeHandle, allow_closed: bool = False) -> _EpisodeState:
        try:
            state = self._episodes[h.episode_id]
        except KeyError:
            raise KeyError(f"unknown episode {h.episode_id!r}; call reset() first") from None
        if state.closed and not allow_closed:
            raise RuntimeError(f"episode {h.episode_id!r} is already closed")
        return state

def _outcome(
    native_success: bool,
    termination: TerminationReason,
    **kwargs: Any,
) -> EpisodeOutcome:

    return EpisodeOutcome(
        native_success=native_success,
        planner_finish=False,
        termination=termination,
        **kwargs,
    )

def scenario_text_only() -> ScriptedEpisode:
    pass
    return ScriptedEpisode(
        observations=(
            text_observation("The gripper is open above the table."),
            text_observation("The bowl is now in the gripper."),
            accepted_finish(),
        ),
        outcome=_outcome(True, TerminationReason.PLANNER_FINISH),
    )

def scenario_single_turn_multi_image() -> ScriptedEpisode:
    pass
    return ScriptedEpisode(
        observations=(
            image_observation("agentview, wrist and front views:", n_images=3),
            accepted_finish(),
        ),
        outcome=_outcome(True, TerminationReason.PLANNER_FINISH),
    )

def scenario_two_tool_calls() -> ScriptedEpisode:
    pass
    return ScriptedEpisode(
        observations=(
            text_observation("Moved toward the bowl."),
            image_observation("Camera after the grasp:", n_images=1),
            accepted_finish(),
        ),
        outcome=_outcome(True, TerminationReason.PLANNER_FINISH),
    )

def scenario_finish_rejected_then_accepted() -> ScriptedEpisode:
    pass
    return ScriptedEpisode(
        observations=(
            rejected_finish(
                "Cannot finish: the bowl is still on the table. Keep working."
            ),
            text_observation("Placed the bowl on the plate."),
            accepted_finish(),
        ),
        outcome=_outcome(True, TerminationReason.PLANNER_FINISH),
    )

def scenario_turn_limit(turns: int = 3) -> ScriptedEpisode:
    pass
    return ScriptedEpisode(
        observations=tuple(
            text_observation(f"Still working (step {i + 1}).") for i in range(turns)
        ),
        outcome=_outcome(False, TerminationReason.MAX_TURNS),
        max_turns=turns,
    )

def scenario_false_claim() -> ScriptedEpisode:
    pass

    return ScriptedEpisode(
        observations=(
            text_observation("Waved the arm around."),
            accepted_finish("Finish recorded."),
        ),
        outcome=_outcome(False, TerminationReason.PLANNER_FINISH),
    )

SCENARIOS: Mapping[str, Callable[[], ScriptedEpisode]] = {
    "text_only": scenario_text_only,
    "single_turn_multi_image": scenario_single_turn_multi_image,
    "two_tool_calls": scenario_two_tool_calls,
    "finish_rejected_then_accepted": scenario_finish_rejected_then_accepted,
    "turn_limit": scenario_turn_limit,
    "false_claim": scenario_false_claim,
}
