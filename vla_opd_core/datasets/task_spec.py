
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

__all__ = [
    "MEMORY_ROOT",
    "MEMORY_LIBERO_ROOT",
    "MEMORY_SCOPE_DIRS",
    "SCAFFOLD_DIRS",
    "memory_manifest",
    "memory_scaffold_versions",
    "memory_layer_counts",
    "SUITES",
    "BENCHMARK_SUITE_NAMES",
    "TASKS_PER_SUITE",
    "DEFAULT_ROLLOUTS_PER_SEED",
    "SPLIT_SEEDS",
    "SCAFFOLDS",
    "TaskSpec",
    "memory_tag",
    "cell_key",
    "generation_seed",
    "plan_cells",
    "filesystem_probes",
    "LIBERO_CHECKOUT",
    "libero_checkout_probes",
    "draw_extra_rollout_cells",
    "rollout_ids",
    "expand_rollouts",
    "build_task_specs",
]

MEMORY_LIBERO_ROOT = Path(
    os.environ.get(
        "VLA_OPD_MEMORY_ROOT",
        "/opt/opd/deps/RPent/memory/libero",
    )
)

SCAFFOLD_DIRS = {"gpt55_xhigh": "GPT_5.5_xhigh", "gpt6_astra_low": "GPT_6_astra_low"}

MEMORY_ROOT = MEMORY_LIBERO_ROOT / SCAFFOLD_DIRS["gpt55_xhigh"]

SUITES = (
    "libero_spatial_task", "libero_spatial_swap", "libero_object_task", "libero_object_swap",
    "libero_goal_task", "libero_goal_swap", "libero_10_task", "libero_10_swap",
)

BENCHMARK_SUITE_NAMES = {
    "libero_spatial_task": "libero_spatial",
    "libero_spatial_swap": "libero_spatial",
    "libero_object_task": "libero_object",
    "libero_object_swap": "libero_object",
    "libero_goal_task": "libero_goal",
    "libero_goal_swap": "libero_goal",
    "libero_10_task": "libero_10",
    "libero_10_swap": "libero_10",
}

TASKS_PER_SUITE = 10

DEFAULT_ROLLOUTS_PER_SEED = 3

SPLIT_SEEDS = {"train": [1, 2, 3], "eval": [4, 5]}

SCAFFOLDS = ("gpt55_xhigh", "none")

def memory_tag(suite: str, task: int) -> str:
    pass

    return f"{suite.replace('libero_', '')}_t{task}_s0"

def cell_key(cell: Mapping[str, object]) -> tuple:
    pass

    return cell["suite"], cell["task"], cell["seed"]

def generation_seed(suite: str, task: int, environment_seed: int, rollout_id: int) -> int:
    pass

    key = f"libero-pro|{suite}|{task}|env{environment_seed}|rollout{rollout_id}"
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)

def plan_cells(
    seeds: Sequence[int],
    suite_tasks: Mapping[str, Iterable[int]] | None = None,
    *,
    has_memory: Callable[[str, int], bool],
    init_state_count: Callable[[str, int], int],
    allow_missing_memory: bool = False,
) -> tuple[list[dict], list[dict], list[dict]]:
    pass

    selection = suite_tasks or {suite: range(TASKS_PER_SUITE) for suite in SUITES}
    tasks: list[tuple[str, int]] = []
    excluded: list[dict] = []
    memoryless: list[dict] = []
    for suite, task_ids in selection.items():
        for task in task_ids:
            reasons: list[str] = []
            if not has_memory(suite, task):
                if allow_missing_memory:
                    memoryless.append({"suite": suite, "task": task})
                else:
                    reasons.append("no official task memory")

            if init_state_count(suite, task) == 0:
                reasons.append("upstream init-state file is empty")
            if reasons:
                excluded.append({"suite": suite, "task": task, "reasons": reasons})
            else:
                tasks.append((suite, task))
    plan = [
        {"suite": suite, "task": task, "seed": seed}
        for seed in seeds
        for suite, task in tasks
    ]
    return plan, excluded, memoryless

def filesystem_probes(
    memory_root: Path | str = MEMORY_ROOT,
) -> tuple[Callable[[str, int], bool], Callable[[str, int], int]]:
    pass

    root = Path(memory_root)

    def has_memory(suite: str, task: int) -> bool:
        return (root / "task-specific" / f"{memory_tag(suite, task)}.json").is_file()

    cache: dict[str, object] = {}

    def _bench(suite: str):
        if suite not in cache:
            try:
                from liberopro.liberopro import benchmark

                pro_benchmark = True
            except ImportError:
                from rlinf.envs.sim.libero.utils import benchmark

                pro_benchmark = False

            name = suite if pro_benchmark else BENCHMARK_SUITE_NAMES.get(suite, suite)
            cache[suite] = benchmark.get_benchmark(name)()
        return cache[suite]

    def init_state_count(suite: str, task: int) -> int:
        return len(_bench(suite).get_task_init_states(task))

    return has_memory, init_state_count

MEMORY_SCOPE_DIRS = {
    "global": "global",
    "task-family": "task-family",
    "task": "task-specific",
}

def memory_manifest(libero_root: Path | str = MEMORY_LIBERO_ROOT) -> dict:
    pass

    path = Path(libero_root) / "manifest.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text())

def memory_scaffold_versions(libero_root: Path | str = MEMORY_LIBERO_ROOT) -> list[str]:
    pass

    return sorted((memory_manifest(libero_root).get("versions") or {}))

def memory_layer_counts(scaffold_root: Path | str = MEMORY_ROOT) -> dict[str, int]:
    pass

    root = Path(scaffold_root)
    counts = {
        scope: sum(1 for p in (root / directory).rglob("*") if p.is_file())
        for scope, directory in MEMORY_SCOPE_DIRS.items()
    }
    counts["flash"] = sum(1 for p in (root / "flash").rglob("*") if p.is_file())
    return counts

LIBERO_CHECKOUT = Path(__file__).resolve().parents[2] / "LIBERO" / "libero" / "libero"

_LIBERO_DEFAULT_TASK_ORDER = tuple(range(10))

def _libero_task_map(checkout: Path) -> Mapping[str, Sequence[str]]:
    pass

    import importlib.util

    path = checkout / "benchmark" / "libero_suite_task_map.py"
    spec = importlib.util.spec_from_file_location("_libero_suite_task_map", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"cannot load the LIBERO task map from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.libero_task_map

def libero_checkout_probes(
    checkout: Path | str = LIBERO_CHECKOUT,
    memory_root: Path | str = MEMORY_ROOT,
) -> tuple[Callable[[str, int], bool], Callable[[str, int], int]]:
    pass

    checkout = Path(checkout)
    root = Path(memory_root)

    def has_memory(suite: str, task: int) -> bool:
        return (root / "task-specific" / f"{memory_tag(suite, task)}.json").is_file()

    task_map: dict[str, Sequence[str]] = {}
    counts: dict[tuple[str, int], int] = {}

    def init_state_count(suite: str, task: int) -> int:
        key = (suite, task)
        if key in counts:
            return counts[key]
        if not task_map:
            task_map.update(_libero_task_map(checkout))
        base = BENCHMARK_SUITE_NAMES.get(suite, suite)
        names = task_map[base]
        index = _LIBERO_DEFAULT_TASK_ORDER[task] if len(names) == 10 else task
        path = checkout / "init_files" / base / f"{names[index]}.pruned_init"
        if not path.is_file():
            counts[key] = 0
            return 0

        import torch

        counts[key] = len(torch.load(path, weights_only=False))
        return counts[key]

    return has_memory, init_state_count

def draw_extra_rollout_cells(
    plan: Sequence[Mapping[str, object]],
    total_rollouts: int,
    rollout_draw_seed: int,
) -> list[list]:
    pass

    n_extra = total_rollouts - len(plan)
    if not 0 <= n_extra <= len(plan):
        raise ValueError(
            f"total_rollouts must be between {len(plan)} and {2 * len(plan)} "
            f"for {len(plan)} cells"
        )
    rng = random.Random(rollout_draw_seed)
    return sorted(list(cell_key(plan[i])) for i in rng.sample(range(len(plan)), n_extra))

def rollout_ids(
    cell: Mapping[str, object],
    rollouts_per_seed: int = DEFAULT_ROLLOUTS_PER_SEED,
    extra_rollout_cells: Iterable[Sequence] | None = None,
) -> range:
    pass

    if extra_rollout_cells is None:
        return range(1, rollouts_per_seed + 1)
    extra = {tuple(entry) for entry in extra_rollout_cells}
    return range(1, 2 + (tuple(cell_key(cell)) in extra))

def expand_rollouts(
    plan: Sequence[Mapping[str, object]],
    rollouts_per_seed: int = DEFAULT_ROLLOUTS_PER_SEED,
    extra_rollout_cells: Iterable[Sequence] | None = None,
) -> list[tuple[dict, int]]:
    pass

    extra = None if extra_rollout_cells is None else [tuple(e) for e in extra_rollout_cells]
    return [
        (dict(cell), rollout_id)
        for cell in plan
        for rollout_id in rollout_ids(cell, rollouts_per_seed, extra)
    ]

@dataclass(frozen=True)
class TaskSpec:
    pass

    dataset: str
    suite: str
    task_id: int
    env_seed: int
    rollout_id: int
    scaffold: str

    @property
    def generation_seed(self) -> int:
        pass
        return generation_seed(self.suite, self.task_id, self.env_seed, self.rollout_id)

    @property
    def memory_tag(self) -> str:
        pass
        return memory_tag(self.suite, self.task_id)

def build_task_specs(
    plan: Sequence[Mapping[str, object]],
    dataset: str,
    scaffold: str = "gpt55_xhigh",
    rollouts_per_seed: int = DEFAULT_ROLLOUTS_PER_SEED,
    extra_rollout_cells: Iterable[Sequence] | None = None,
) -> list[TaskSpec]:
    pass
    if scaffold not in SCAFFOLDS:
        raise ValueError(f"unknown scaffold {scaffold!r}; expected one of {SCAFFOLDS}")
    return [
        TaskSpec(
            dataset=dataset,
            suite=str(cell["suite"]),
            task_id=int(cell["task"]),
            env_seed=int(cell["seed"]),
            rollout_id=rollout_id,
            scaffold=scaffold,
        )
        for cell, rollout_id in expand_rollouts(plan, rollouts_per_seed, extra_rollout_cells)
    ]
