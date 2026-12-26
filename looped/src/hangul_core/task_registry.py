"""Small registry that dispatches all HANGUL-CORE tasks by knowledge.task.

The three tasks share the reasoning-core classes but historically had
task-specific modules (color/branch via KoreanKnowledgePack+HangulCoreSystem,
box via BoxKnowledgePack+BoxCoreSystem).  This registry gives callers one
entry point for loading knowledge, rebuilding a checkpointed system, and
evaluating it, without changing the per-task modules.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from .box_task import BoxCoreSystem, BoxKnowledgePack, load_box_knowledge
from .knowledge import KoreanKnowledgePack, load_knowledge
from .orchestrator import HangulCoreSystem


@dataclass(frozen=True)
class TaskSpec:
    task: str
    knowledge_class: type
    system_class: type
    prompt_parser: str
    evaluator: Callable[..., dict[str, Any]]
    default_knowledge: str


def _color_evaluator(system, examples):
    from .evaluation import evaluate_color_system

    return evaluate_color_system(system, examples)


def _box_evaluator(system, examples):
    from .box_data import evaluate_box_system

    return evaluate_box_system(system, examples)


TASKS: dict[str, TaskSpec] = {
    "color_rewrite": TaskSpec(
        task="color_rewrite",
        knowledge_class=KoreanKnowledgePack,
        system_class=HangulCoreSystem,
        prompt_parser="parse_color_prompt",
        evaluator=_color_evaluator,
        default_knowledge="knowledge/ko_color_v1.json",
    ),
    "color_branch": TaskSpec(
        task="color_branch",
        knowledge_class=KoreanKnowledgePack,
        system_class=HangulCoreSystem,
        prompt_parser="parse_color_prompt",
        evaluator=_color_evaluator,
        default_knowledge="knowledge/ko_branch_v1.json",
    ),
    "number_mod10": TaskSpec(
        task="number_mod10",
        knowledge_class=KoreanKnowledgePack,
        system_class=HangulCoreSystem,
        prompt_parser="parse_color_prompt",
        evaluator=_color_evaluator,
        default_knowledge="knowledge/ko_number_v1.json",
    ),
    "bracket_depth": TaskSpec(
        task="bracket_depth",
        knowledge_class=KoreanKnowledgePack,
        system_class=HangulCoreSystem,
        prompt_parser="parse_color_prompt",
        evaluator=_color_evaluator,
        default_knowledge="knowledge/ko_bracket_v1.json",
    ),
    "box_move": TaskSpec(
        task="box_move",
        knowledge_class=BoxKnowledgePack,
        system_class=BoxCoreSystem,
        prompt_parser="parse_box_prompt",
        evaluator=_box_evaluator,
        default_knowledge="knowledge/ko_box_v1.json",
    ),
}


class TaskRegistryError(ValueError):
    pass


def task_from_knowledge_path(path: str | Path) -> str:
    try:
        task = json.loads(Path(path).read_text(encoding="utf-8")).get("task")
    except Exception as exc:
        raise TaskRegistryError(f"cannot read knowledge pack {path!s}: {exc}") from exc
    if task not in TASKS:
        raise TaskRegistryError(f"unsupported task in knowledge pack: {task!r}")
    return task


def load_task_knowledge(path: str | Path) -> Any:
    task = task_from_knowledge_path(path)
    return load_knowledge(path) if task in ("color_rewrite", "color_branch", "number_mod10", "bracket_depth") else load_box_knowledge(path)


def system_from_checkpoint(
    checkpoint_path: str | Path,
    knowledge_path: str | Path | None = None,
    *,
    device: str | torch.device = "cpu",
) -> tuple[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    kp = knowledge_path if knowledge_path is not None else Path(payload["knowledge_path"])
    task = task_from_knowledge_path(kp)
    if task in ("color_rewrite", "color_branch", "number_mod10", "bracket_depth"):
        system = HangulCoreSystem.from_checkpoint(checkpoint_path, kp, device=device)
    else:
        system = BoxCoreSystem.from_checkpoint(checkpoint_path, kp, device=device)
    return task, system


def evaluate_system(system, examples) -> dict[str, Any]:
    task = system.knowledge.task
    if task not in TASKS:
        raise TaskRegistryError(f"unsupported task: {task!r}")
    return TASKS[task].evaluator(system, examples)


__all__ = [
    "TaskSpec", "TASKS", "TaskRegistryError", "task_from_knowledge_path",
    "load_task_knowledge", "system_from_checkpoint", "evaluate_system",
]
