
import asyncio
import dataclasses
import inspect
import json
import logging
import os
from enum import Enum
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.tools.schemas import OpenAIFunctionCallSchema, OpenAIFunctionParsedSchema, OpenAIFunctionToolSchema
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

if TYPE_CHECKING:

    from vla_opd_core.env_service.base import (
        EnvService,
        EpisodeHandle,
        EpisodeOutcome,
        Observation,
        TaskSpec,
        ToolCall,
    )

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_ENV_SERVICES: dict[str, "EnvService"] = {}
_ENV_SERVICES_LOCK = asyncio.Lock()

async def _get_env_service(endpoint: str) -> "EnvService":
    pass

    client = _ENV_SERVICES.get(endpoint)
    if client is not None:
        return client

    async with _ENV_SERVICES_LOCK:

        client = _ENV_SERVICES.get(endpoint)
        if client is not None:
            return client

        from vla_opd_core.env_service import base as env_service_base

        factory = getattr(env_service_base, "create_env_service", None)
        if factory is None:
            raise NotImplementedError(
                "vla_opd_core.env_service.base exposes no create_env_service(endpoint). "
                "The EnvService Protocol and StubEnvService exist, but the client that "
                "talks to the real LIBERO-Pro simulator is still to be written. Add "
                "create_env_service() there, or point this loop at the stub in tests."
            )
        client = factory(endpoint)
        if inspect.isawaitable(client):
            client = await client

        _ENV_SERVICES[endpoint] = client
        return client

def _to_python(value: Any) -> Any:
    pass

    if isinstance(value, dict):
        return {str(k): _to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    if hasattr(value, "tolist") and hasattr(value, "shape"):
        return _to_python(value.tolist())
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except Exception:
            return value
    return value

def _normalize_tool_schemas(raw_schemas: list[Any]) -> tuple[list[dict], dict[str, dict]]:
    pass

    openai_tools: list[dict] = []
    arg_schemas: dict[str, dict] = {}

    for schema in raw_schemas or []:
        if callable(getattr(schema, "to_openai_dict", None)):
            data = schema.to_openai_dict()
        elif hasattr(schema, "model_dump"):
            data = schema.model_dump(exclude_none=True)
        elif isinstance(schema, dict):
            data = dict(schema)
        elif dataclasses.is_dataclass(schema) and not isinstance(schema, type):
            data = dataclasses.asdict(schema)
        else:
            data = dict(getattr(schema, "__dict__", {}) or {})
        data = _to_python(data)

        if isinstance(data.get("function"), dict):
            function = dict(data["function"])
        else:
            function = data

        name = function.get("name")
        if not name:
            logger.warning("Dropping tool schema without a name: %r", data)
            continue

        parameters = function.get("parameters") or function.get("input_schema") or {"type": "object", "properties": {}}
        description = function.get("description") or ""

        openai_tools.append(
            {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": parameters},
            }
        )
        arg_schemas[name] = parameters

    return openai_tools, arg_schemas

def _parser_tool_schemas(openai_tools: list[dict]) -> Optional[list[OpenAIFunctionToolSchema]]:
    pass

    try:
        return [OpenAIFunctionToolSchema.model_validate(tool) for tool in openai_tools]
    except Exception as e:
        logger.warning(
            "Tool schemas are not representable as OpenAIFunctionToolSchema (%s); parsing without them. "
            "Every tool argument will arrive as a string and fail JSON Schema validation -- "
            "the planner will be unable to act. Fix the env tool schemas.",
            e,
        )
        return None

class AgentState(Enum):
    PENDING = "pending"
    GENERATING = "generating"
    PROCESSING_TOOLS = "processing_tools"
    TERMINATED = "terminated"

class ConfigurationError(RuntimeError):
    pass

class RolloutData:
    pass

    def __init__(
        self,
        messages: list[dict[str, Any]],
        image_data: Optional[list[Any]],
        video_data: Optional[list[Any]],
        audio_data: Optional[list[Any]],
        mm_processor_kwargs: Optional[dict[str, Any]],
        metrics: dict[str, Any],
        request_id: str,
    ):
        self.messages = messages
        self.image_data = image_data
        self.video_data = video_data
        self.audio_data = audio_data
        self.mm_processor_kwargs = mm_processor_kwargs or {}
        self.metrics = metrics
        self.request_id = request_id

        self.prompt_ids: list[int] = []
        self.mm_processor_output: Optional[list[dict[str, Any]]] = None
        self.response_ids: list[int] = []
        self.response_mask: list[int] = []
        self.response_logprobs: list[float] = []
        self.routed_experts = None

        self.user_turns = 0
        self.assistant_turns = 0

        self.tool_calls: list[FunctionCall] = []

        self.task_spec: Any = None
        self.handle: Any = None
        self.outcome: Any = None
        self.openai_tools: list[dict] = []
        self.arg_schemas: dict[str, dict] = {}
        self.parser_tools: Optional[list[OpenAIFunctionToolSchema]] = None

        self.planner_finish = False
        self.finish_rejections = 0
        self.invalid_arg_calls = 0
        self.termination_reason = "unset"
        self.env_error: Optional[str] = None

        self.env_prompt_applied = False

        self.turn_scores: list[float] = []
        self.tool_rewards: list[float] = []
        self.extra_fields: dict[str, Any] = {}

class LiberoProAgentLoop(AgentLoopBase):
    pass

    def __init__(
        self,
        *args,
        env_service_endpoint: str = "http://127.0.0.1:18200",
        finish_tool_name: str = "finish",
        env_reset_timeout: float = 600.0,
        env_step_timeout: float = 600.0,
        env_close_timeout: float = 600.0,
        **kwargs,
    ):
        pass

        super().__init__(*args, **kwargs)

        self.env_service_endpoint = env_service_endpoint
        self.finish_tool_name = finish_tool_name
        self.env_reset_timeout = float(env_reset_timeout)
        self.env_step_timeout = float(env_step_timeout)
        self.env_close_timeout = float(env_close_timeout)

        multi_turn = self.rollout_config.multi_turn

        self.max_assistant_turns = multi_turn.max_assistant_turns
        self.max_user_turns = multi_turn.max_user_turns
        self.max_parallel_calls = multi_turn.max_parallel_calls
        self.max_tool_response_length = multi_turn.max_tool_response_length
        self.tool_response_truncate_side = multi_turn.tool_response_truncate_side

        self.tool_parser = ToolParser.get_tool_parser(multi_turn.format, self.tokenizer)

        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

        self._priority = 0

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:

        priority = int(priority)
        self._priority = priority

        messages = list(kwargs["raw_prompt"])
        extra_info = _to_python(kwargs.get("extra_info", {}) or {})

        multi_modal_data = await self.process_multi_modal_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        audios = multi_modal_data.get("audios")

        rollout = RolloutData(
            messages=messages,
            image_data=images,
            video_data=videos,
            audio_data=audios,
            mm_processor_kwargs=self._get_mm_processor_kwargs(audios),
            metrics={},
            request_id=f"det-{priority}" if self.rollout_config.full_determinism else uuid4().hex,
        )
        env = await _get_env_service(self.env_service_endpoint)
        rollout.task_spec = self._build_task_spec(extra_info, kwargs)

        try:
            state = AgentState.PENDING
            while state != AgentState.TERMINATED:
                if state == AgentState.PENDING:
                    state = await self._handle_pending_state(rollout, env)
                elif state == AgentState.GENERATING:
                    state = await self._handle_generating_state(rollout, sampling_params)
                elif state == AgentState.PROCESSING_TOOLS:
                    state = await self._handle_processing_tools_state(rollout, env)
                else:
                    logger.error(f"Invalid state: {state}")
                    state = AgentState.TERMINATED
        except Exception as e:

            if isinstance(e, ConfigurationError):
                raise
            if not rollout.prompt_ids or rollout.handle is None or not rollout.response_mask:
                raise
            logger.exception("LIBERO-Pro rollout aborted after %d assistant turns: %s", rollout.assistant_turns, e)
            rollout.env_error = f"{type(e).__name__}: {e}"
            rollout.termination_reason = "exception"
        finally:

            await self._close_episode(rollout, env)

        return self._finalize(rollout)

    async def _handle_pending_state(self, rollout: RolloutData, env: "EnvService") -> AgentState:
        pass

        rollout.handle = await asyncio.wait_for(env.reset(rollout.task_spec), timeout=self.env_reset_timeout)
        try:
            return await self._prepare_opened_episode(rollout, env)
        except BaseException:

            await self._close_episode(rollout, env)
            raise

    async def _prepare_opened_episode(self, rollout: RolloutData, env: "EnvService") -> AgentState:
        pass
        raw_schemas = self._fetch_tool_schemas(rollout, env)
        if inspect.isawaitable(raw_schemas):
            raw_schemas = await raw_schemas
        rollout.openai_tools, rollout.arg_schemas = _normalize_tool_schemas(raw_schemas)
        rollout.parser_tools = _parser_tool_schemas(rollout.openai_tools)
        if self.finish_tool_name not in rollout.arg_schemas:

            logger.warning(
                "Tool %r is absent from the env tool schemas %s; the episode can only end on the turn cap.",
                self.finish_tool_name,
                list(rollout.arg_schemas),
            )

        self._apply_env_prompt(rollout)

        self._assert_mm_supported(bool(rollout.image_data or rollout.video_data or rollout.audio_data))

        mm_inputs: dict[str, Any] = {}
        rollout.prompt_ids = await self.ct_build_initial_tokens(
            rollout.messages,
            tools=rollout.openai_tools,
            images=rollout.image_data,
            videos=rollout.video_data,
            audios=rollout.audio_data,
            mm_inputs_out=mm_inputs,
        )
        rollout.mm_processor_output = self.build_sglang_video_payload(rollout.video_data, mm_inputs)
        return AgentState.GENERATING

    def _fetch_tool_schemas(self, rollout: RolloutData, env: "EnvService"):
        pass

        for_handle = getattr(env, "tool_schemas_for_handle", None)
        if callable(for_handle) and rollout.handle is not None:
            return for_handle(rollout.handle)
        return env.tool_schemas(rollout.task_spec)

    def _apply_env_prompt(self, rollout: RolloutData) -> None:
        pass

        session = getattr(rollout.handle, "session", None)
        if not isinstance(session, Mapping):
            return
        system_prompt = session.get("system_prompt")
        user_message = session.get("user_message")
        if not system_prompt and not user_message:
            return

        replaced: list[dict[str, Any]] = []
        if system_prompt:
            replaced.append({"role": "system", "content": str(system_prompt)})
        if user_message:
            replaced.append({"role": "user", "content": str(user_message)})
        logger.info(
            "episode %s: using the environment's own prompt (%d system + %d user "
            "chars), replacing %d seeded message(s) from the dataset",
            getattr(rollout.handle, "episode_id", "?"),
            len(system_prompt or ""),
            len(user_message or ""),
            len(rollout.messages),
        )
        rollout.messages = replaced
        rollout.env_prompt_applied = True

    async def _handle_generating_state(self, rollout: RolloutData, sampling_params: dict[str, Any]) -> AgentState:
        pass
        if self.tool_parser.stop_token_ids:
            stop_token_ids = list(set((sampling_params.get("stop_token_ids") or []) + self.tool_parser.stop_token_ids))
            sampling_params = {**sampling_params, "stop_token_ids": stop_token_ids}

        with simple_timer("generate_sequences", rollout.metrics):
            output: TokenOutput = await self.server_manager.generate(
                request_id=rollout.request_id,
                prompt_ids=rollout.prompt_ids,
                sampling_params=sampling_params,
                image_data=rollout.image_data,
                video_data=rollout.video_data,
                audio_data=rollout.audio_data,
                mm_processor_output=rollout.mm_processor_output,
                mm_processor_kwargs=rollout.mm_processor_kwargs,
                priority=self._priority,
            )

        if rollout.metrics.get("num_preempted") is None:
            rollout.metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1
        else:
            rollout.metrics["num_preempted"] += output.num_preempted if output.num_preempted is not None else 0

        rollout.assistant_turns += 1
        rollout.response_ids = output.token_ids

        merge_result, response_mask, response_logprobs = await self.ct_merge_assistant_token(
            rollout.prompt_ids,
            rollout.response_ids,
            rollout.response_mask,
            rollout.response_logprobs if (rollout.response_logprobs or output.log_probs) else None,
            assistant_logprobs=output.log_probs if output.log_probs else None,
        )
        rollout.prompt_ids = merge_result.token_ids
        rollout.response_mask = response_mask
        if response_logprobs is not None:
            rollout.response_logprobs = response_logprobs

        if output.routed_experts is not None:
            rollout.routed_experts = output.routed_experts

        assistant_content, rollout.tool_calls = await self.tool_parser.extract_tool_calls(
            rollout.response_ids, rollout.parser_tools
        )
        rollout.messages.append(self._build_assistant_message(assistant_content, rollout.tool_calls))

        if len(rollout.response_mask) >= self.response_length:
            rollout.termination_reason = "response_length"
            return AgentState.TERMINATED

        if self.max_assistant_turns and rollout.assistant_turns >= self.max_assistant_turns:
            rollout.termination_reason = "max_assistant_turns"
            return AgentState.TERMINATED
        if self.max_user_turns and rollout.user_turns >= self.max_user_turns:
            rollout.termination_reason = "max_user_turns"
            return AgentState.TERMINATED

        if rollout.tool_calls:
            return AgentState.PROCESSING_TOOLS

        rollout.termination_reason = "no_tool_call"
        return AgentState.TERMINATED

    async def _handle_processing_tools_state(self, rollout: RolloutData, env: "EnvService") -> AgentState:
        pass
        add_messages: list[dict[str, Any]] = []
        new_images_this_turn: list[Any] = []
        terminate_after_merge = False

        previous_messages = list(rollout.messages)

        with simple_timer("tool_calls", rollout.metrics):

            for tool_call in rollout.tool_calls[: self.max_parallel_calls]:
                tool_args, arg_error = self._validate_tool_call(tool_call, rollout)
                if arg_error is not None:

                    rollout.invalid_arg_calls += 1
                    add_messages.append(self._build_tool_message(arg_error, None, tool_call))
                    continue

                observation, env_error = await self._step_env(rollout, env, tool_call.name, tool_args)
                if env_error is not None:

                    rollout.env_error = env_error
                    rollout.termination_reason = "env_error"
                    add_messages.append(self._build_tool_message(env_error, None, tool_call))
                    terminate_after_merge = True
                    break

                text = self._truncate_tool_text(str(getattr(observation, "text", "") or ""))
                images = list(getattr(observation, "images", None) or [])
                add_messages.append(self._build_tool_message(text, images, tool_call))

                new_images_this_turn.extend(images)

                if tool_call.name == self.finish_tool_name:
                    accepted = self._finish_accepted(observation)
                    if accepted:

                        rollout.planner_finish = True
                        rollout.termination_reason = "finish"
                        terminate_after_merge = True
                        break

                    rollout.finish_rejections += 1

        try:
            self._assert_mm_supported(bool(new_images_this_turn))
        except ValueError as e:
            raise ConfigurationError(str(e)) from e

        rollout.messages.extend(add_messages)

        merge_result, response_mask, response_logprobs = await self.ct_merge_context_msg(
            previous_messages,
            rollout.messages,
            rollout.prompt_ids,
            rollout.response_mask,
            rollout.response_logprobs if rollout.response_logprobs else None,
            tools=rollout.openai_tools,
        )
        if len(response_mask) >= self.response_length:

            rollout.termination_reason = "response_length"
            return AgentState.TERMINATED
        rollout.prompt_ids = merge_result.token_ids
        rollout.response_mask = response_mask
        if rollout.response_logprobs:
            rollout.response_logprobs = response_logprobs or []

        if new_images_this_turn:
            if rollout.image_data is None:
                rollout.image_data = []
            elif not isinstance(rollout.image_data, list):
                rollout.image_data = [rollout.image_data]
            rollout.image_data.extend(new_images_this_turn)

        rollout.user_turns += 1
        if terminate_after_merge:
            return AgentState.TERMINATED
        return AgentState.GENERATING

    _TASK_SPEC_ALIASES: dict[str, tuple[str, ...]] = {
        "dataset": ("dataset", "data_source"),
        "suite": ("suite",),
        "task_id": ("task_id", "task"),
        "env_seed": ("env_seed", "seed"),
        "rollout_id": ("rollout_id",),
        "scaffold": ("scaffold",),
    }

    def _build_task_spec(self, extra_info: dict[str, Any], kwargs: dict[str, Any]) -> "TaskSpec":
        pass

        from vla_opd_core.datasets.task_spec import TaskSpec

        raw = extra_info.get("task_spec")
        if raw is not None and not isinstance(raw, dict):
            return raw
        source: dict[str, Any] = dict(raw) if isinstance(raw, dict) else dict(extra_info)
        source.setdefault("data_source", _to_python(kwargs.get("data_source")))

        declared = self._declared_fields(TaskSpec)
        if declared is None:
            return TaskSpec(**source)

        resolved: dict[str, Any] = {}
        missing: list[str] = []
        for field in declared:
            for alias in self._TASK_SPEC_ALIASES.get(field, (field,)):
                if source.get(alias) is not None:
                    resolved[field] = source[alias]
                    break
            else:
                missing.append(field)
        if missing:
            raise ValueError(
                f"Cannot build a TaskSpec for this sample: no dataset column supplies "
                f"{sorted(missing)}. Accepted column names per field: "
                f"{ {f: self._TASK_SPEC_ALIASES.get(f, (f,)) for f in sorted(missing)} }. "
                f"Columns seen in extra_info: {sorted(source)}."
            )
        return TaskSpec(**resolved)

    @staticmethod
    def _declared_fields(cls: type) -> Optional[set]:
        pass
        fields = getattr(cls, "model_fields", None)
        if isinstance(fields, dict):
            return set(fields)
        fields = getattr(cls, "__dataclass_fields__", None)
        if isinstance(fields, dict):
            return set(fields)
        return None

    async def _step_env(
        self, rollout: RolloutData, env: "EnvService", name: str, arguments: dict[str, Any]
    ) -> tuple[Optional["Observation"], Optional[str]]:
        pass
        from vla_opd_core.env_service.base import ToolCall

        try:
            call = ToolCall(name=name, arguments=arguments)
            observation = await asyncio.wait_for(
                env.step(rollout.handle, call), timeout=self.env_step_timeout
            )
            return observation, None
        except asyncio.TimeoutError:
            msg = f"Environment call '{name}' timed out after {self.env_step_timeout}s."
            logger.warning(msg)
            return None, msg
        except Exception as e:
            msg = f"Environment error while executing '{name}': {type(e).__name__}: {e}"
            logger.warning(msg)
            return None, msg

    async def _close_episode(self, rollout: RolloutData, env: "EnvService") -> None:
        pass
        if rollout.handle is None:
            return
        try:
            outcome: "EpisodeOutcome" = await asyncio.wait_for(
                env.close(rollout.handle), timeout=self.env_close_timeout
            )
            rollout.outcome = outcome
        except Exception as e:
            logger.exception("Failed to close LIBERO-Pro episode: %s", e)
            rollout.env_error = rollout.env_error or f"close failed: {type(e).__name__}: {e}"
        finally:
            rollout.handle = None

    def _finish_accepted(self, observation: "Observation") -> bool:
        pass

        kind = getattr(observation, "kind", None)
        kind_value = getattr(kind, "value", kind)
        if kind_value == "finish_accepted":
            return True
        if kind_value == "finish_rejected":
            return False

        for attr in ("finish_accepted", "accepted"):
            value = getattr(observation, attr, None)
            if isinstance(value, bool):
                return value
        metadata = getattr(observation, "metadata", None)
        if isinstance(metadata, Mapping):
            for key in ("_finish", "finish_accepted", "accepted"):
                if key in metadata:
                    return bool(metadata[key])

        logger.warning(
            "Observation for '%s' carries no finish verdict (kind=%r); treating it as "
            "REJECTED so the episode continues. Fix the EnvService contract: a missing "
            "verdict must not be read as success.",
            self.finish_tool_name,
            kind_value,
        )
        return False

    def _validate_tool_call(
        self, tool_call: FunctionCall, rollout: RolloutData
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        pass

        if tool_call.name not in rollout.arg_schemas:
            return None, f"Unknown function '{tool_call.name}'. Available tools: {list(rollout.arg_schemas)}"

        try:
            arguments = json.loads(tool_call.arguments) if tool_call.arguments else {}
        except (json.JSONDecodeError, TypeError) as e:
            return None, f"Invalid JSON in arguments for '{tool_call.name}': {e}"
        if not isinstance(arguments, dict):
            return None, f"Arguments for '{tool_call.name}' must be a JSON object, got {type(arguments).__name__}."

        try:
            from jsonschema import Draft202012Validator
        except ImportError:
            logger.warning("jsonschema is unavailable; skipping argument validation for '%s'.", tool_call.name)
            return arguments, None

        error = next(Draft202012Validator(rollout.arg_schemas[tool_call.name]).iter_errors(arguments), None)
        if error is not None:
            return None, f"Invalid arguments for {tool_call.name}: {error.message}"
        return arguments, None

    def _truncate_tool_text(self, text: str) -> str:
        pass
        if not text or len(text) <= self.max_tool_response_length:
            return text
        if self.tool_response_truncate_side == "left":
            return "(truncated)..." + text[-self.max_tool_response_length :]
        if self.tool_response_truncate_side == "right":
            return text[: self.max_tool_response_length] + "...(truncated)"
        half = self.max_tool_response_length // 2
        return text[:half] + "...(truncated)..." + text[-half:]

    def _build_tool_message(
        self, text: str, images: Optional[list[Any]], tool_call: FunctionCall
    ) -> dict[str, Any]:
        pass

        if images:
            content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images if img is not None]
            if text:
                content.append({"type": "text", "text": text})
            message: dict[str, Any] = {"role": "tool", "content": content}
        else:
            message = {"role": "tool", "content": text or ""}
        if tool_call.tool_call_id is not None:
            message["tool_call_id"] = tool_call.tool_call_id
        if tool_call.name:
            message["name"] = tool_call.name
        return message

    def _build_assistant_message(self, content: str, tool_calls: list[FunctionCall]) -> dict[str, Any]:
        pass

        message: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if not tool_calls:
            return message

        rendered = []
        for tool_call in tool_calls[: self.max_parallel_calls]:
            function_call, has_decode_error = OpenAIFunctionCallSchema.from_openai_function_parsed_schema(
                OpenAIFunctionParsedSchema(name=tool_call.name, arguments=tool_call.arguments)
            )
            if has_decode_error:
                logger.warning(
                    f"Invalid tool call arguments for '{tool_call.name}': expected a JSON object string, "
                    f"got {tool_call.arguments!r}; keeping the raw arguments in the assistant message."
                )
                function_dict = {"name": tool_call.name, "arguments": tool_call.arguments}
            else:
                function_dict = function_call.model_dump()
            entry: dict[str, Any] = {"type": "function", "function": function_dict}
            if tool_call.tool_call_id is not None:
                entry["id"] = tool_call.tool_call_id
            rendered.append(entry)
        message["tool_calls"] = rendered
        return message

    def _finalize(self, rollout: RolloutData) -> AgentLoopOutput:
        pass

        response_ids = rollout.prompt_ids[-len(rollout.response_mask) :] if rollout.response_mask else []
        prompt_ids = rollout.prompt_ids[: len(rollout.prompt_ids) - len(rollout.response_mask)]

        multi_modal_data: dict[str, Any] = {}
        if rollout.image_data is not None:
            multi_modal_data["images"] = rollout.image_data
        if rollout.video_data is not None:
            multi_modal_data["videos"] = rollout.video_data
        if rollout.audio_data is not None:
            multi_modal_data["audios"] = rollout.audio_data

        outcome = rollout.outcome
        native_success = bool(getattr(outcome, "native_success", False)) if outcome is not None else False

        planner_finish = rollout.planner_finish
        if outcome is not None and getattr(outcome, "planner_finish", None) is not None:
            planner_finish = bool(outcome.planner_finish)
        capped = bool(self.max_assistant_turns and rollout.assistant_turns >= self.max_assistant_turns)

        spec = rollout.task_spec
        suite = getattr(spec, "suite", None)
        task_id = getattr(spec, "task_id", None)
        if task_id is None:
            task_id = getattr(spec, "task", None)

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,

            response_ids=response_ids[: self.response_length],
            response_mask=rollout.response_mask[: self.response_length],
            response_logprobs=rollout.response_logprobs[: self.response_length]
            if rollout.response_logprobs
            else None,
            routed_experts=(
                rollout.routed_experts[: len(prompt_ids) + self.response_length]
                if rollout.routed_experts is not None
                else None
            ),
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=rollout.mm_processor_kwargs,
            mm_processor_output=rollout.mm_processor_output,
            num_turns=rollout.user_turns + rollout.assistant_turns + 1,
            metrics=rollout.metrics,

            reward_score=float(native_success),
            extra_fields=rollout.extra_fields,
        )

        output.extra_fields["reward_extra_info"] = {
            "planner_finish": bool(planner_finish),
            "capped": capped,
            "num_turns": int(rollout.assistant_turns),
            "suite": str(suite) if suite is not None else "",
            "task_id": str(task_id) if task_id is not None else "",

            "env_prompt_applied": bool(rollout.env_prompt_applied),
        }

        output.extra_fields.update({"turn_scores": rollout.turn_scores, "tool_rewards": rollout.tool_rewards})

        output.extra_fields.setdefault("min_global_steps", 0)
        output.extra_fields.setdefault("max_global_steps", 0)

        output.extra_fields.update(
            {
                "termination_reason": rollout.termination_reason,
                "native_success": native_success,
                "finish_rejections": rollout.finish_rejections,
                "invalid_arg_calls": rollout.invalid_arg_calls,
                "env_error": rollout.env_error,
            }
        )
        return output
